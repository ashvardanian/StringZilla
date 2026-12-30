"""Hashing and cryptography: sz.hash / Hasher, hash_multiseed, bytesum, SHA-256, HMAC-SHA-256.

Mirrors the C++ test/hash.cpp translation unit.

Covers: seeded hash and the incremental Hasher, multiseed tuples and output buffers, bytesum,
one-shot and progressive SHA-256, and HMAC-SHA-256 including its keyword-argument surface.
Baselines: Python hashlib and hmac, and self-consistency between the standalone
functions, the String methods, and the incremental engines.

Run:
    uv pip install numpy pyarrow pytest pytest-repeat
    uv pip install -e . --force-reinstall --no-build-isolation
    uv run --no-project python -m pytest test/hash.py -q
    STRINGZILLA_SEED=42 STRINGZILLA_SCALE=10 uv run --no-project python -m pytest test/hash.py -q

File: test/hash.py
Author: Ash Vardanian
Date: December 1, 2024
"""

import hashlib
import hmac
from array import array
from random import Random

import pytest
from base import (
    VECTOR_WIDTH_LENGTHS,
    assert_backends_agree,
    differential_bodies,
    enabled_gpus,
    get_random_string,
    numpy_available,
)

import stringzilla as sz
from stringzilla import String

if numpy_available:
    import numpy as np

# region Unit


@pytest.mark.parametrize("body", ["", "hello", "world", "abcdefg", "a" * 32])
def test_hash_basic_equivalence(body: str, seed: int):
    """The standalone `sz.hash` and the `String.hash` method return the same seeded digest for the same body."""
    hash_seeded = sz.hash(body, seed=seed)
    hash_member = sz.String(body).hash(seed=seed)
    assert hash_seeded == hash_member


def test_hasher_incremental_vs_one_shot(seed: int):
    """The incremental Hasher digest equals the one-shot sz.hash of the concatenated input."""
    data_full = b"hello world"
    data_prefix = b"hello "
    data_suffix = b"world"

    hasher = sz.Hasher(seed=seed)
    hasher.update(data_prefix)
    hasher.update(data_suffix)
    streamed_hash = hasher.digest()

    expected_hash = sz.hash(data_full, seed=seed)
    assert isinstance(streamed_hash, int)
    assert streamed_hash == expected_hash


def test_hasher_reset_and_hexdigest(seed: int):
    """`Hasher.hexdigest()` matches `format(digest, "016x")`, and `reset()` followed by the same update
    reproduces the same digest."""
    data = b"some test payload"
    hasher = sz.Hasher(seed=seed)
    hasher.update(data)
    streamed_hash = hasher.digest()
    streamed_hex = hasher.hexdigest()
    assert isinstance(streamed_hex, str)
    assert len(streamed_hex) == 16
    assert streamed_hex == format(streamed_hash, "016x")

    hasher.reset()
    hasher.update(data)
    re_streamed_hash = hasher.digest()
    re_streamed_hex = hasher.hexdigest()
    assert streamed_hash == re_streamed_hash
    assert streamed_hex == re_streamed_hex


@pytest.mark.parametrize("body", ["", "x", "hello", "abcdefg", "a" * 17, "a" * 32, "a" * 64, "a" * 100])
def test_hash_multiseed_equivalence(body: str):
    """`sz.hash_multiseed`, in its tuple-returning and output-buffer forms, matches calling `sz.hash`
    once per seed."""
    from array import array

    seeds_list = [0, 1, 42, 314159, 7, 8, 9, 10, 11]  # > 4 to exercise the 4-wide tail handling
    seeds = array("Q", seeds_list)
    expected = tuple(sz.hash(body, s) for s in seeds_list)

    # Tuple-returning form, standalone and as a member of `String`
    assert sz.hash_multiseed(body, seeds) == expected
    assert sz.String(body).hash_multiseed(seeds) == expected

    # Output-buffer form fills in place and returns None
    out = array("Q", [0] * len(seeds))
    assert sz.hash_multiseed(body, seeds, out=out) is None
    assert tuple(out) == expected


def test_hash_multiseed_errors():
    """`sz.hash_multiseed` rejects a plain int list, a 32-bit buffer, and an undersized output buffer."""
    from array import array

    seeds = array("Q", [1, 2, 3])
    with pytest.raises(TypeError):  # A plain list of ints is not a uint64 buffer
        sz.hash_multiseed("x", [1, 2, 3])
    with pytest.raises(TypeError):  # Wrong item size (32-bit) is rejected
        sz.hash_multiseed("x", array("I", [1, 2, 3]))
    with pytest.raises(ValueError, match="need 24 for 3 seeds"):
        sz.hash_multiseed("x", seeds, out=array("Q", [0]))


@pytest.mark.parametrize("length", [0, 1, 3, 7, 15, 31, 63, 64, 65, 127, 128, 129, 255, 256, 1000, 4096, 10000])
def test_sha256(length: int, rng: Random):
    """One-shot, progressive, reset, and copied `sz.SHA256` all match `hashlib.sha256` for the same input."""

    text = get_random_string(rng, length=length)
    expected = hashlib.sha256(text.encode()).digest()

    # One-shot: standalone function
    assert sz.sha256(text) == expected

    # One-shot: String method
    assert String(text).sha256() == expected

    # One-shot: bytes input
    assert sz.sha256(text.encode()) == expected

    # Progressive: single update
    h = sz.SHA256()
    h.update(text)
    assert h.digest() == expected
    assert h.hexdigest() == expected.hex()

    # Progressive: chunked updates
    if length > 0:
        h = sz.SHA256()
        chunk_size = max(1, length // 3)
        for i in range(0, length, chunk_size):
            h.update(text[i : i + chunk_size])
        assert h.digest() == expected
        assert h.hexdigest() == expected.hex()

    # Reset
    h.reset().update(text)
    assert h.digest() == expected

    # Copy
    mid = length // 2
    h1 = sz.SHA256().update(text[:mid])
    h2 = h1.copy()
    h1.update(text[mid:])
    h2.update(text[mid:])
    assert h1.digest() == h2.digest() == expected


@pytest.mark.parametrize("lanes_count", [0, 1, 7, 8, 9, 15, 16, 17, 33])
def test_sha256_lanes(lanes_count: int, rng: Random):
    """`sz.SHA256Multistate` matches per-message `hashlib.sha256` across lane counts, ragged lengths and streaming."""

    # Lengths span empty lanes, sub-block lanes, block-boundary straddles and multi-block lanes
    lengths = [(index * 137) % 4096 for index in range(lanes_count)]
    messages = [get_random_string(rng, length=length).encode() for length in lengths]
    expected = [hashlib.sha256(message).digest() for message in messages]

    lanes = sz.SHA256Multistate(lanes_count)
    assert len(lanes) == lanes_count

    # Feed every lane in three uneven slices, so buffered partial blocks carry across calls
    offsets = [0] * lanes_count
    for call_index in range(3):
        chunks = []
        for lane_index in range(lanes_count):
            remaining = len(messages[lane_index]) - offsets[lane_index]
            take = remaining if call_index == 2 else remaining // 3
            chunks.append(messages[lane_index][offsets[lane_index] : offsets[lane_index] + take])
            offsets[lane_index] += take
        lanes.update(chunks)

    assert lanes.digest() == expected

    # Digesting must not consume the state, so a second call agrees with the first
    assert lanes.digest() == expected

    # Every lane's digest is also reachable on its own, and as hex
    assert [lane.digest() for lane in lanes] == expected
    assert lanes.hexdigest() == [digest.hex() for digest in expected]

    # Copying forks the lanes: advancing one copy must not disturb the other
    clone = lanes.copy()
    clone.update([b"!"] * lanes_count)
    assert clone.digest() == [hashlib.sha256(message + b"!").digest() for message in messages]
    assert lanes.digest() == expected

    # Reset returns every lane to the empty message
    lanes.reset()
    assert lanes.digest() == [hashlib.sha256(b"").digest()] * lanes_count


@pytest.mark.parametrize("lanes_count", [0, 1, 8, 17])
def test_sha256_lanes_strings(lanes_count: int, rng: Random):
    """`sz.SHA256Multistate.update` reads a `Strings` in place, whether it owns its tape or borrows a slice of one,
    and a GPU's lanes read one from `Strings.to_tape`."""

    messages = [get_random_string(rng, length=(index * 137) % 4096) for index in range(lanes_count)]

    padded = sz.Strings([""] + messages)
    for texts in (sz.Strings(messages), padded[1:]):
        expected = [hashlib.sha256(str(text).encode()).digest() for text in texts]
        assert sz.SHA256Multistate(lanes_count).update(texts).digest() == expected
    for vendor, gpu in enabled_gpus.items():
        stream = getattr(sz.Stream, vendor)(0)
        tape = sz.Strings(messages).to_tape(gpu, stream=stream)
        lanes = sz.SHA256Multistate(lanes_count, capabilities=gpu, stream=stream).update(
            tape, capabilities=gpu, stream=stream
        )
        assert lanes.hexdigest(capabilities=gpu, stream=stream) == [digest.hex() for digest in expected]
        sz.stream_synchronize(gpu, stream)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("lanes_count", [0, 1, 8, 17])
def test_sha256_digests_into_matrix(lanes_count: int):
    """Digests land in a caller's `(lanes, 32)` byte matrix, one row per lane, with no allocation."""

    messages = [f"message-{index}".encode() * (index + 1) for index in range(lanes_count)]
    expected = [hashlib.sha256(message).digest() for message in messages]

    lanes = sz.SHA256Multistate(lanes_count)
    digests = np.empty((lanes_count, sz.SHA256.digest_length), np.uint8)
    assert lanes.update(messages).digest(out=digests) is digests
    assert [bytes(row) for row in digests] == expected


def test_sha256_lanes_recycling():
    """A finished lane can be replaced mid-stream without disturbing the lanes around it."""

    lanes = sz.SHA256Multistate(4)
    lanes.update([b"aa", b"bb", b"cc", b"dd"])
    lanes[1] = sz.SHA256()
    lanes.update([b"11", b"22", b"33", b"44"])

    digests = lanes.digest()
    assert digests[1] == hashlib.sha256(b"22").digest(), "the recycled lane kept its old data"
    assert digests[0] == hashlib.sha256(b"aa11").digest(), "a neighbouring lane was disturbed"
    assert digests[3] == hashlib.sha256(b"dd44").digest(), "a neighbouring lane was disturbed"


def test_sha256_lanes_errors():
    """`sz.SHA256Multistate` rejects mismatched lane counts and unusable output buffers."""

    with pytest.raises(ValueError, match="one chunk per lane"):
        sz.SHA256Multistate(2).update([b"only-one-chunk"])
    with pytest.raises(ValueError, match="one chunk per lane"):
        sz.SHA256Multistate(2).update(sz.Strings(["only-one-chunk"]))
    with pytest.raises(ValueError, match="need 64 for 2 digests"):
        sz.SHA256Multistate(2).digest(out=bytearray(63))
    with pytest.raises(TypeError):
        sz.SHA256Multistate(2).digest(out=array("Q", [0] * 8))
    hashers = sz.SHA256Multistate(2)
    with pytest.raises(TypeError):
        hashers[0] = b"not-a-hasher"
    with pytest.raises(RuntimeError, match="already initialized"):
        sz.SHA256Multistate(2).__init__(2)


# endregion Unit


# region Oracles


@pytest.mark.parametrize("length", VECTOR_WIDTH_LENGTHS + [4096, 100000])
def test_bytesum_random(length: int, rng: Random):
    """`sz.bytesum` matches a plain Python sum of byte values for random bodies."""

    def sum_bytes(body: str) -> int:
        return sum([ord(c) for c in body])

    body = get_random_string(rng, length=length)
    assert sum_bytes(body) == sz.bytesum(body)


@pytest.mark.parametrize("key_length", [0, 1, 16, 32, 64, 65, 128])
@pytest.mark.parametrize("message_length", [0, 1, 63, 64, 65, 127, 128, 1000])
def test_hmac_sha256(key_length: int, message_length: int, rng: Random):
    """`sz.hmac_sha256` matches `hmac.new(key, message, hashlib.sha256)` for both bytes and string inputs."""

    key = get_random_string(rng, length=key_length).encode()
    message = get_random_string(rng, length=message_length).encode()

    # Test against Python's hmac module
    expected = hmac.new(key, message, hashlib.sha256).digest()
    result = sz.hmac_sha256(key, message)
    assert result == expected

    # Test with string inputs
    key_str = key.decode("latin1")
    message_str = message.decode("latin1")
    result_str = sz.hmac_sha256(key_str, message_str)
    assert result_str == expected


@pytest.mark.parametrize("messages_count", [0, 1, 8, 17, 129])
@pytest.mark.parametrize("key_length", [16, 65])
def test_hmac_sha256_many(messages_count: int, key_length: int, rng: Random):
    """`sz.hmac_sha256` authenticates many messages under one key, matching the one-at-a-time result."""

    key = get_random_string(rng, length=key_length).encode()
    messages = [get_random_string(rng, length=(index * 37) % 512) for index in range(messages_count)]
    expected = [hmac.new(key, message.encode(), hashlib.sha256).digest() for message in messages]

    # Both a plain sequence and a `Strings`, whose tape is read in place
    assert sz.hmac_sha256(key, [message.encode() for message in messages]) == expected
    assert sz.hmac_sha256(key, sz.Strings(messages)) == expected


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_hmac_sha256_into_matrix():
    """Tags land in a caller's `(messages, 32)` byte matrix, one row per message."""

    key = b"secret"
    messages = [f"message-{index}".encode() for index in range(9)]
    expected = [hmac.new(key, message, hashlib.sha256).digest() for message in messages]

    tags = np.empty((len(messages), sz.SHA256.digest_length), np.uint8)
    assert sz.hmac_sha256(key, messages, out=tags) is tags
    assert [bytes(row) for row in tags] == expected

    one = bytearray(sz.SHA256.digest_length)
    sz.hmac_sha256(key, messages[0], out=one)
    assert bytes(one) == expected[0]


def test_hmac_sha256_kwargs():
    """`sz.hmac_sha256` accepts positional, keyword, and mixed arguments interchangeably, and rejects
    missing, duplicate, or unknown keyword arguments with TypeError."""
    key = b"secret"
    message = b"Hello, world!"

    # Test against Python's hmac module
    expected = hmac.new(key, message, hashlib.sha256).digest()

    # Test with positional arguments
    result_positional = sz.hmac_sha256(key, message)
    assert result_positional == expected

    # Test with keyword arguments (as shown in README line 483)
    result_kwargs = sz.hmac_sha256(key=key, message=message)
    assert result_kwargs == expected

    # Test with mixed arguments
    result_mixed = sz.hmac_sha256(key, message=message)
    assert result_mixed == expected

    # Test with reversed keyword arguments
    result_reversed = sz.hmac_sha256(message=message, key=key)
    assert result_reversed == expected

    # Missing argument
    with pytest.raises(TypeError, match="missing required arguments"):
        sz.hmac_sha256(key=key)

    # Duplicate argument
    with pytest.raises(TypeError, match="key specified twice"):
        sz.hmac_sha256(key, key=key)

    # Unknown keyword argument (only detected when total args == 2)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        sz.hmac_sha256(key=key, unknown=b"test")

    # An unknown keyword is named, rather than reported as a bad argument count
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        sz.hmac_sha256(key=key, message=message, unknown=b"test")


# endregion Oracles


# region Backend differential


@pytest.mark.parametrize("length", VECTOR_WIDTH_LENGTHS)
def test_bytesum_agrees_across_backends(backend_results, length: int, rng: Random):
    """`sz.bytesum` must agree across every backend and match a plain Python byte-sum oracle."""
    for body in differential_bodies(length, rng):
        oracle = sum(body.encode())
        assert_backends_agree(
            backend_results(lambda capabilities, body=body: sz.bytesum(body, capabilities=capabilities)),
            oracle=oracle,
        )


@pytest.mark.parametrize("length", VECTOR_WIDTH_LENGTHS)
def test_hash_agrees_across_backends(backend_results, length: int, seed: int, rng: Random):
    """`sz.hash` has no Python-native oracle, so every backend must at least agree with every other one,
    for the standalone function and the `String` method alike, across random/tiled/all-same-char bodies."""
    for body in differential_bodies(length, rng):
        assert_backends_agree(
            backend_results(lambda capabilities, body=body: sz.hash(body, seed=seed, capabilities=capabilities))
        )
        assert_backends_agree(
            backend_results(lambda capabilities, body=body: String(body).hash(seed=seed, capabilities=capabilities))
        )


@pytest.mark.parametrize("length", VECTOR_WIDTH_LENGTHS)
def test_hash_multiseed_agrees_across_backends(backend_results, length: int, rng: Random):
    """`sz.hash_multiseed` (both the tuple-returning and output-buffer forms) must agree across every
    backend, for random/tiled/all-same-char bodies."""
    from array import array

    seeds_list = [0, 1, 42, 314159, 7, 8, 9, 10, 11]  # > 4 to exercise the 4-wide tail handling
    seeds = array("Q", seeds_list)

    for body in differential_bodies(length, rng):
        assert_backends_agree(
            backend_results(lambda capabilities, body=body: sz.hash_multiseed(body, seeds, capabilities=capabilities))
        )

        def filled(capabilities, body=body):
            out = array("Q", [0] * len(seeds_list))
            sz.hash_multiseed(body, seeds, out=out, capabilities=capabilities)
            return tuple(out)

        assert_backends_agree(backend_results(filled))


@pytest.mark.parametrize("length", VECTOR_WIDTH_LENGTHS)
def test_sha256_matches_hashlib_on_every_backend(capabilities, length: int, rng: Random):
    """`sz.sha256` and the `String.sha256()` method must match `hashlib.sha256`, and so must the
    incremental `sz.SHA256` class under every individual backend config, not merely agree with each
    other, since SHA-256 has a fully independent, standard-library oracle."""
    text = get_random_string(rng, length=length)
    expected_digest = hashlib.sha256(text.encode()).digest()
    expected_hex = expected_digest.hex()
    assert sz.sha256(text) == expected_digest
    assert sz.sha256(text.encode()) == expected_digest
    assert String(text).sha256() == expected_digest

    incremental = sz.SHA256(capabilities=capabilities)
    incremental.update(text, capabilities=capabilities)
    assert incremental.digest(capabilities=capabilities) == expected_digest
    assert incremental.hexdigest(capabilities=capabilities) == expected_hex


@pytest.mark.parametrize("length", [0, 1, 31, 32, 33, 64, 65, 128, 257, 1024])
def test_chunked_sha256_matches_hashlib_on_every_backend(capabilities, length: int, rng: Random):
    """Chunked `sz.SHA256.update()`, `.reset()`, and `.copy()` must reach the oracle digest under every
    backend config, exercising the streaming state machine rather than just the one-shot entry point."""
    text = get_random_string(rng, length=length)
    expected_digest = hashlib.sha256(text.encode()).digest()

    chunk_size = max(1, length // 3)

    chunked = sz.SHA256(capabilities=capabilities)
    for chunk_start in range(0, length, chunk_size):
        chunked.update(text[chunk_start : chunk_start + chunk_size], capabilities=capabilities)
    assert chunked.digest(capabilities=capabilities) == expected_digest

    # Reset and re-run on the same instance must reach the same digest.
    chunked.reset(capabilities=capabilities).update(text, capabilities=capabilities)
    assert chunked.digest(capabilities=capabilities) == expected_digest

    # A `.copy()` taken mid-stream must independently reach the same digest as the original.
    midpoint = length // 2
    first_half = sz.SHA256(capabilities=capabilities).update(text[:midpoint], capabilities=capabilities)
    second_half = first_half.copy()
    first_half.update(text[midpoint:], capabilities=capabilities)
    second_half.update(text[midpoint:], capabilities=capabilities)
    assert first_half.digest(capabilities=capabilities) == second_half.digest(capabilities=capabilities)
    assert first_half.digest(capabilities=capabilities) == expected_digest


# endregion Backend differential
