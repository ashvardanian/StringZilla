"""Hashes, SHA-256 digests, byte sums and reproducible random bytes.

File: mojo/stringzilla/hash.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Capabilities,
    Error,
    Input,
    Output,
    Size,
    StreamHandle,
    StringView,
    StringsView,
    _check,
    _input,
    _input_slot,
    _output,
    _output_slot,
    _require,
    _slot,
)

# region Signatures

comptime BytesumKernel = def(Input, Size, Pointer[UInt64, MutAnyOrigin], Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, and the sum."""

comptime HashKernel = def(Input, Size, UInt64, Pointer[UInt64, MutAnyOrigin], Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The text, its length, the seed, and the hash."""

comptime HashStringsKernel = def(Input, Optional[Input], Size, UInt64, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The strings, their order, how many to hash, the seed, and a hash per string."""

comptime HashMultiseedKernel = def(Input, Size, Input, Size, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The text, its length, the seeds, their count, and a hash per seed."""

comptime FillRandomKernel = def(Output, Size, UInt64, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The bytes to fill, their count, and the nonce."""

comptime HashStateInitKernel = def(Output, UInt64, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state and the seed."""

comptime SHA256StateInitKernel = def(Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state."""

comptime StateUpdateKernel = def(Output, Input, Size, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, and the next bytes with their count."""

comptime StateDigestKernel = def(Input, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, and where its digest lands."""

comptime SHA256MultistateUpdateKernel = def(Output, Input, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The states, and the next string of each."""

comptime SHA256MultistateDigestKernel = def(Input, Size, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The states, their count, and where their digests land."""

# endregion Signatures

# region Hashes


def bytesum(text: StringView[_], stream: Stream[_]) raises Error -> UInt64:
    """Sums the values of all bytes. Calls `sz_bytesum_best`.

    Args:
        text: The bytes.
        stream: Where to compute.

    Returns:
        The sum.
    """
    var result = UInt64(0)
    _check(
        stream.library()
        .symbols()
        .bytesum(text._input(), len(text), _slot(result), stream.capabilities(), stream.handle()),
        "sz_bytesum",
    )
    return result


def hash(text: StringView[_], seed: UInt64, stream: Stream[_]) raises Error -> UInt64:
    """Hashes a string, the same on every platform but not for cryptography. Calls `sz_hash_best`.

    Args:
        text: The bytes.
        seed: Makes one hash function independent of another.
        stream: Where to compute.

    Returns:
        The hash.
    """
    var result = UInt64(0)
    _check(
        stream.library()
        .symbols()
        .hash(text._input(), len(text), seed, _slot(result), stream.capabilities(), stream.handle()),
        "sz_hash",
    )
    return result


def hash_multiseed(
    text: StringView[_], seeds: Span[UInt64, _], hashes: Span[mut=True, UInt64, _], stream: Stream[_]
) raises Error:
    """Hashes one string under many seeds, preparing it once. Calls `sz_hash_multiseed_best`.

    Args:
        text: The bytes.
        seeds: The seeds.
        hashes: As many hashes, each as `hash` gives under its seed.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` when the seeds and the hashes differ in count.
    """
    _require(len(seeds) == len(hashes), "sz_hash_multiseed")
    _check(
        stream.library()
        .symbols()
        .hash_multiseed(
            text._input(),
            len(text),
            _input(seeds),
            len(seeds),
            _output(hashes),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_hash_multiseed",
    )


def hashes(strings: StringsView[_], hashes: Span[mut=True, UInt64, _], seed: UInt64, stream: Stream[_]) raises Error:
    """Hashes every string under one seed. Calls `sz_hash_strings_best`.

    Args:
        strings: The strings.
        hashes: A hash per string, each as `hash` gives.
        seed: Makes one hash function independent of another.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for fewer hashes than strings.
    """
    _require(len(hashes) >= len(strings), "sz_hash_strings")
    _check(
        stream.library()
        .symbols()
        .hash_strings(
            _input_slot(strings),
            None,
            len(strings),
            seed,
            _output(hashes),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_hash_strings",
    )


def fill_random(string: Span[mut=True, UInt8, _], nonce: UInt64, stream: Stream[_]) raises Error:
    """Fills bytes with noise the nonce alone decides, for tests and never for keys. Calls `sz_fill_random_best`.

    Args:
        string: The bytes to overwrite.
        nonce: Picks the noise.
        stream: Where to compute.
    """
    _check(
        stream.library()
        .symbols()
        .fill_random(_output(string), len(string), nonce, stream.capabilities(), stream.handle()),
        "sz_fill_random",
    )


struct Hasher(Copyable):
    """The hash of a text that arrives in chunks: `sz_hash_state_t`."""

    var _state: Array[UInt8, 216]

    def __init__(out self, seed: UInt64, stream: Stream[_]) raises Error:
        """Starts a text. Calls `sz_hash_state_init_best`.

        Args:
            seed: The seed `hash` would take.
            stream: Where to compute.
        """
        self._state = Array[UInt8, 216](fill=0)
        _check(
            stream.library()
            .symbols()
            .hash_state_init(_output_slot(self._state), seed, stream.capabilities(), stream.handle()),
            "sz_hash_state_init",
        )

    def update(mut self, text: StringView[_], stream: Stream[_]) raises Error:
        """Adds a chunk. Calls `sz_hash_state_update_best`.

        Args:
            text: The next bytes.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .hash_state_update(
                _output_slot(self._state), text._input(), len(text), stream.capabilities(), stream.handle()
            ),
            "sz_hash_state_update",
        )

    def digest(self, stream: Stream[_]) raises Error -> UInt64:
        """Hashes the chunks so far, leaving the state open to more. Calls `sz_hash_state_digest_best`.

        Args:
            stream: Where to compute.

        Returns:
            What `hash` gives for all of them back to back.
        """
        var result = UInt64(0)
        _check(
            stream.library()
            .symbols()
            .hash_state_digest(_input_slot(self._state), _output_slot(result), stream.capabilities(), stream.handle()),
            "sz_hash_state_digest",
        )
        return result


# endregion Hashes

# region SHA-256

comptime SHA256Digest = Array[UInt8, 32]
"""The bytes of one digest, as FIPS 180-4 orders them."""


struct SHA256(Copyable):
    """The SHA-256 checksum of a message that arrives in chunks: `sz_sha256_state_t`."""

    var _state: Array[UInt64, 16]

    def __init__(out self, stream: Stream[_]) raises Error:
        """Starts a message. Calls `sz_sha256_state_init_best`.

        Args:
            stream: Where to compute.
        """
        self._state = Array[UInt64, 16](fill=0)
        _check(
            stream.library()
            .symbols()
            .sha256_state_init(_output_slot(self._state), stream.capabilities(), stream.handle()),
            "sz_sha256_state_init",
        )

    def update(mut self, text: StringView[_], stream: Stream[_]) raises Error:
        """Adds a chunk. Calls `sz_sha256_state_update_best`.

        Args:
            text: The next bytes.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .sha256_state_update(
                _output_slot(self._state), text._input(), len(text), stream.capabilities(), stream.handle()
            ),
            "sz_sha256_state_update",
        )

    def digest(self, stream: Stream[_]) raises Error -> SHA256Digest:
        """Digests the chunks so far, leaving the state open to more. Calls `sz_sha256_state_digest_best`.

        Args:
            stream: Where to compute.

        Returns:
            The digest.
        """
        var result = SHA256Digest(fill=0)
        _check(
            stream.library()
            .symbols()
            .sha256_state_digest(
                _input_slot(self._state), _output_slot(result), stream.capabilities(), stream.handle()
            ),
            "sz_sha256_state_digest",
        )
        return result^


def sha256_multistate_update(states: Span[mut=True, SHA256, _], texts: StringsView[_], stream: Stream[_]) raises Error:
    """Adds a chunk to each of many messages, in parallel lanes. Calls `sz_sha256_multistate_update_best`.

    Args:
        states: The messages.
        texts: The next chunk of each, a tape on a GPU.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless every message has a chunk.
    """
    _require(len(states) == len(texts), "sz_sha256_multistate_update")
    _check(
        stream.library()
        .symbols()
        .sha256_multistate_update(_output(states), _input_slot(texts), stream.capabilities(), stream.handle()),
        "sz_sha256_multistate_update",
    )


def sha256_multistate_digest(
    states: Span[SHA256, _], digests: Span[mut=True, SHA256Digest, _], stream: Stream[_]
) raises Error:
    """Digests many messages, leaving each open to more. Calls `sz_sha256_multistate_digest_best`.

    Args:
        states: The messages.
        digests: A digest per message.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` unless every message has a digest.
    """
    _require(len(states) == len(digests), "sz_sha256_multistate_digest")
    _check(
        stream.library()
        .symbols()
        .sha256_multistate_digest(
            _input(states), len(states), _output(digests), stream.capabilities(), stream.handle()
        ),
        "sz_sha256_multistate_digest",
    )


# endregion SHA-256
