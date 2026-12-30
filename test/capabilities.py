"""Capability tests: the sz.capabilities_{detected,compiled,enabled}_{cpu,cuda,rocm,metal} producers,
the sz.stream_{init,free}_{cuda,rocm,metal} producers, sz.Stream, configure_thread_cpu,
Strings.to_tape, memory_copy and stream_synchronize.

Capabilities are reported along two independent axes, `detected` (what a device can execute) and
`compiled` (what the ISA probes baked into this build), plus `enabled` (what dispatch uses, their
intersection, which one call narrows with `capabilities=`).

Conflating the axes is a silent performance cliff rather than a build error: `detected` is true of
the machine no matter what was compiled in.

Run:
    uv pip install numpy pyarrow pytest pytest-repeat
    uv pip install -e . --force-reinstall --no-build-isolation
    uv run --no-project python -m pytest test/capabilities.py -q

File: test/capabilities.py
Author: Ash Vardanian
Date: September 29, 2026
"""

import concurrent.futures
import threading
import time

import pytest
from base import SETTINGS, enabled_gpus, get_random_string, numpy_available, requires_cuda, scaled_iterations

import stringzilla as sz

if numpy_available:
    import numpy as np


def test_capability_names_match_the_c_table():
    """`Capability` has one member per CPU capability, in bit order, and none for the GPU capabilities.

    A name missing or moved here means the names drifted from the `sz_cap_*_k` bits.
    """
    # fmt: off
    expected = [
        "serial",
        "westmere", "goldmont", "haswell", "skylake", "icelake",
        "neon", "neonaes", "neonsha", "sve", "sve2", "sve2aes",
        "rvv", "rvvcrypto", "v128", "v128relaxed", "loongsonasx", "powervsx",
    ]
    # fmt: on
    assert list(sz.Capability.__members__) == [name.upper() for name in expected], "members follow the bit order"


def test_enabled_is_both_detected_and_compiled():
    """What dispatch uses by default is what this CPU runs and this build holds, serial included."""
    detected, compiled, enabled = (
        sz.capabilities_detected_cpu,
        sz.capabilities_compiled_cpu,
        sz.capabilities_enabled_cpu,
    )
    assert enabled & ~(detected | sz.Capability.SERIAL) == 0, "enabled never exceeds what the CPU detects"
    assert enabled & ~compiled == 0, "enabled never exceeds what the build compiled"
    assert sz.Capability.SERIAL in enabled


def test_masks_past_this_cpu_are_clamped():
    """A call asking for every capability runs only what this CPU detects and this build compiled.

    Without the clamp in the library's lookup, an ISA that was compiled in but that this CPU lacks
    would point dispatch at instructions the hardware refuses to execute.
    """
    text = "The quick brown fox jumps over the lazy dog" * 8
    everything = sz.capabilities_detected_cpu | sz.capabilities_compiled_cpu
    assert sz.find(text, "lazy", capabilities=everything) == text.find("lazy")
    assert sz.hash(text, capabilities=everything) == sz.hash(text)


@pytest.mark.skipif(not SETTINGS.expect_simd, reason="built without SIMD on purpose: STRINGZILLA_EXPECT_SIMD=0")
def test_compiled_covers_the_baseline_this_machine_detects(detected_baseline: sz.Capability):
    """A build whose ISA probes failed is scalar, and only `compiled` can see it.

    Skips where there is no SIMD to expect, so genuinely serial targets stay green: a 32-bit
    or exotic arch, or a CPU too old for the baseline. Set `STRINGZILLA_EXPECT_SIMD=0` to skip a
    deliberately scalar build on a SIMD-capable machine.
    """
    assert detected_baseline in sz.capabilities_compiled_cpu, (
        f"this CPU reports {detected_baseline.name} but no {detected_baseline.name} kernels were compiled in - "
        f"the ISA probes failed at build time and this build is scalar"
    )


def test_configure_thread_prepares_another_thread():
    """A thread other than the importing one prepares itself for the CPU's enabled capabilities."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(sz.configure_thread_cpu, sz.capabilities_enabled_cpu).result() is None


def test_capabilities_keyword_narrows_one_call():
    """`capabilities=` picks the capabilities of one call and leaves the default of every other call alone.

    The keyword keeps no serial fallback, so a mask of no capability finds no kernel.
    """
    text = "The quick brown fox jumps over the lazy dog" * 8
    assert sz.find(text, "lazy", capabilities=sz.Capability.SERIAL) == sz.find(text, "lazy") == text.find("lazy")
    assert sz.hash(text, capabilities=sz.Capability.SERIAL) == sz.hash(text)
    with pytest.raises(LookupError):
        sz.find(text, "lazy", capabilities=sz.Capability(0))


def test_engine_capabilities_narrow_the_cpu():
    """A CPU engine's `capabilities=` is clamped to what this CPU runs, and neither it nor its verbs take a stream."""
    queries = sz.Strings(["kitten", "saturday"])
    everything = sz.capabilities_detected_cpu | sz.capabilities_compiled_cpu
    for capabilities in (sz.Capability.SERIAL, everything):
        distances = memoryview(bytearray(4 * 8)).cast("Q", (2, 2))
        sz.LevenshteinEngine(queries, capabilities=capabilities).distances(queries, distances)
        assert distances[0, 0] == distances[1, 1] == 0
        assert distances[0, 1] == distances[1, 0] == 7
    with pytest.raises(TypeError):
        sz.LevenshteinEngine(queries, device=0)
    for not_a_stream in (0, 1):
        with pytest.raises(TypeError):
            sz.LevenshteinEngine(queries, stream=not_a_stream)
        with pytest.raises(TypeError):
            sz.stream_synchronize(sz.capabilities_enabled_cpu, not_a_stream)
    with pytest.raises(LookupError):
        sz.LevenshteinEngine(queries, capabilities=sz.Capability(0))


def test_cpu_only_calls_refuse_a_gpu_mask():
    """A call with host kernels alone names the wrong device for a GPU mask, instead of finding no kernel."""
    gpu = 1 << 48
    for call in (
        lambda mask: sz.find("kitten", "t", capabilities=mask),
        lambda mask: sz.hash("kitten", capabilities=mask),
        lambda mask: sz.SHA256(capabilities=mask),
    ):
        with pytest.raises(BufferError):
            call(gpu)
        with pytest.raises(BufferError):
            call(gpu | sz.capabilities_enabled_cpu)


def test_engines_report_what_they_hold():
    """Every engine reports the queries it holds, the bytes they take, and the capabilities it runs with."""
    serial = sz.Capability.SERIAL
    for engine, count in (
        (sz.LevenshteinEngine(sz.Strings(["kitten", "sitting"]), capabilities=serial), 2),
        (sz.NgramsEngine(sz.Strings(["kitten", "sitting", "sunday"]), [3], capabilities=serial), 3),
        (sz.SubstringsEngine(sz.Strings(["cat", "dog"]), capabilities=serial), 2),
        (sz.RegexEngine(sz.Strings(["a+", "b", "c?d"]), capabilities=serial), 3),
        (sz.SubdocumentsEngine(sz.Strings(["$.name"]), capabilities=serial), 1),
    ):
        assert engine.count == count
        assert engine.nbytes > 0
        assert engine.capabilities == serial
        with pytest.raises(AttributeError):
            engine.count = 0


def test_producers_report_clamped_capabilities():
    """Each GPU vendor counts its devices, zero without one, raises ValueError for any other, enables what is both
    detected and compiled, and makes a stream on its last device that synchronizes."""
    for vendor in ("cuda", "rocm", "metal"):
        count = getattr(sz, f"count_devices_{vendor}")()
        detected = getattr(sz, f"capabilities_detected_{vendor}")
        compiled = getattr(sz, f"capabilities_compiled_{vendor}")
        enabled = getattr(sz, f"capabilities_enabled_{vendor}")
        stream_type = getattr(sz.Stream, vendor)
        for producer in (detected, compiled, enabled, stream_type):
            for ordinal in (-1, count):
                with pytest.raises(ValueError):  # noqa: PT011
                    producer(ordinal)
        if not count:
            continue
        assert enabled(count - 1) == detected(count - 1) & compiled(count - 1)
        assert sz.stream_synchronize(enabled(count - 1), stream_type(count - 1)) is None


def test_streams_come_only_from_their_vendor():
    """`sz.Stream` refuses direct construction, and a stream made or adopted past the last device."""
    with pytest.raises(TypeError):
        sz.Stream()
    for vendor in ("cuda", "rocm", "metal"):
        count = getattr(sz, f"count_devices_{vendor}")()
        adopt = getattr(sz.Stream, f"adopt_{vendor}")
        with pytest.raises(ValueError):  # noqa: PT011
            getattr(sz.Stream, vendor)(count)
        with pytest.raises(ValueError):  # noqa: PT011
            adopt(count, 1)
        with pytest.raises(TypeError):
            adopt(1)


@requires_cuda
def test_an_adopted_stream_serves_like_an_owned_one():
    """An engine queues on the device's default stream, PyTorch's own, as on one of the library's."""
    stream = sz.Stream.adopt_cuda(0, 0)
    gpu = sz.capabilities_enabled_cuda(0)
    queries, texts = sz.Strings(["kitten"]), sz.Strings(["sitting", "kitten"])
    distances = sz.memory_copy(2 * 8, gpu)
    engine = sz.LevenshteinEngine(queries, capabilities=gpu, stream=stream)
    assert engine.capabilities & gpu
    engine.distances(texts.to_tape(gpu, stream=stream), memoryview(distances).cast("Q", (1, 2)), stream=stream)
    sz.stream_synchronize(gpu, stream)
    assert memoryview(distances).cast("Q").tolist() == [3, 0]


@requires_cuda
def test_engines_refuse_streams_of_the_other_kind():
    """A CPU engine refuses a GPU stream and a GPU engine a CPU one, instead of running elsewhere."""
    gpu, gpu_stream, cpu_stream = sz.capabilities_enabled_cuda(0), sz.Stream.cuda(0), sz.Stream.cpu(1)
    queries, texts = sz.Strings(["kitten"]), sz.Strings(["sitting"])
    distances = memoryview(sz.memory_copy(8, gpu)).cast("Q", (1, 1))
    with pytest.raises(BufferError):
        sz.LevenshteinEngine(queries).distances(texts, distances, stream=gpu_stream)
    engine = sz.LevenshteinEngine(queries, capabilities=gpu, stream=gpu_stream)
    with pytest.raises(BufferError):
        engine.distances(texts.to_tape(gpu, stream=gpu_stream), distances, stream=cpu_stream)


def test_cpu_copies_read_like_their_strings():
    """A tape copied for the CPU reads like the strings it came from, on the host and in an engine."""
    texts = ["kitten", "", "sitting"]
    capabilities = sz.capabilities_enabled_cpu
    tape = sz.Strings(texts).to_tape(capabilities)
    assert tape == sz.Strings(texts)
    assert [str(text) for text in tape[1:]] == texts[1:]
    queries = sz.Strings(["kitten"])
    from_strings = memoryview(bytearray(len(texts) * 8)).cast("Q", (1, len(texts)))
    from_tape = memoryview(bytearray(len(texts) * 8)).cast("Q", (1, len(texts)))
    engine = sz.LevenshteinEngine(queries)
    engine.distances(sz.Strings(texts), from_strings)
    engine.distances(tape, from_tape)
    assert from_tape.tolist() == from_strings.tolist()
    assert sz.stream_synchronize(capabilities) is None
    assert sz.stream_synchronize(capabilities, stream=None) is None
    with pytest.raises(TypeError):
        sz.Strings(texts).to_tape()


def test_cpu_copies_of_buffers_are_writable_bytes():
    """`sz.memory_copy` for the CPU owns the bytes of any buffer, which the host and a host engine write in place."""
    capabilities = sz.capabilities_enabled_cpu
    source = bytearray(b"kitten")
    copied = sz.memory_copy(source, capabilities)
    assert isinstance(copied, sz.Buffer)
    assert bytes(sz.memory_copy(b"kitten", capabilities)) == b"kitten"
    view = memoryview(copied)
    assert not view.readonly
    view[0] = ord("m")
    assert bytes(copied) == b"mitten"
    assert source == b"kitten", "the copy owns its bytes"
    assert bytes(sz.memory_copy(b"", capabilities)) == b""
    assert len(memoryview(sz.memory_copy(bytearray(), capabilities))) == 0

    texts = ["kitten", "sitting"]
    distances = sz.memory_copy(bytearray(len(texts) * 8), capabilities)
    sz.LevenshteinEngine(sz.Strings(["kitten"])).distances(
        sz.Strings(texts), memoryview(distances).cast("Q", (1, len(texts)))
    )
    assert memoryview(distances).cast("Q").tolist() == [0, 3]

    # On the CPU every memory is the heap, so every kind of block reads the same.
    for memory in sz.MemoryKind:
        assert bytes(sz.memory_copy(b"kitten", capabilities, memory=memory)) == b"kitten"
        assert len(memoryview(sz.memory_copy(6, capabilities, memory=memory))) == 6
    target = sz.memory_copy(6, capabilities, memory=sz.MemoryKind.PINNED, stream=None)
    assert bytes(target) == bytes(6), "a new host-visible block reads as zeros"
    assert sz.memory_copy(b"sunday", capabilities, memory=sz.MemoryKind.DEVICE, out=target) is target
    assert bytes(target) == b"sunday"
    target_view = memoryview(target)
    assert sz.memory_copy(target_view[1:], capabilities, out=target) is target
    assert bytes(target) == b"undayy"
    assert sz.memory_copy(target_view[::-1], capabilities, out=target) is target
    assert bytes(target) == b"yyadnu"
    sz.memory_copy(b"sunday", capabilities, out=target)
    # A device block on the CPU is the heap, so a host copy reads and writes it.
    device = sz.memory_copy(6, capabilities, memory=sz.MemoryKind.DEVICE)
    assert sz.memory_copy(target, capabilities, out=device) is device
    assert bytes(sz.memory_copy(device, capabilities)) == b"sunday"
    # A GPU mask without a stream fails as the device verbs do, before anything allocates.
    cuda = 1 << 48
    for source in (6, b"kitten"):
        with pytest.raises(ValueError):  # noqa: PT011
            sz.memory_copy(source, cuda, memory=sz.MemoryKind.DEVICE)
    with pytest.raises(RuntimeError, match="no GPU"):
        sz.memory_copy(b"kitten", cuda, memory=sz.MemoryKind.PINNED)
    with pytest.raises(RuntimeError, match="no GPU"):
        sz.LevenshteinEngine(sz.Strings(["kitten"]), capabilities=cuda)
    # A CPU stream names the wrong device instead of none.
    with pytest.raises(BufferError):
        sz.LevenshteinEngine(sz.Strings(["kitten"]), capabilities=cuda, stream=sz.Stream.cpu(8))
    with pytest.raises(RuntimeError, match="no GPU"):
        sz.Strings(texts).to_rows(memoryview(bytearray(16)).cast("B", (2, 8)), capabilities=cuda)
    for not_a_kind in ("pinned", 0):
        with pytest.raises(TypeError, match="MemoryKind"):
            sz.memory_copy(b"kitten", capabilities, memory=not_a_kind)
        with pytest.raises(TypeError, match="MemoryKind"):
            sz.Strings(texts).to_tape(capabilities, memory=not_a_kind)
    with pytest.raises(ValueError):
        sz.memory_copy(b"kittens", capabilities, out=target)
    assert bytes(sz.memory_copy(6, capabilities)) == bytes(6), "a byte count makes a pinned block by default"
    with pytest.raises(TypeError):
        sz.memory_copy(6, capabilities, out=target)
    with pytest.raises(ValueError):
        sz.Strings(texts).to_tape(capabilities, memory=sz.MemoryKind.DEVICE)
    assert [str(text) for text in sz.Strings(texts).to_tape(capabilities, memory=sz.MemoryKind.PINNED)] == texts

    with pytest.raises(TypeError):
        sz.memory_copy(b"kitten", "cpu")
    with pytest.raises(TypeError):
        sz.memory_copy(b"kitten")
    with pytest.raises(TypeError):
        sz.memory_copy("kitten", capabilities)
    with pytest.raises(TypeError, match="at most 2 positional"):
        sz.memory_copy(b"kitten", capabilities, None)
    with pytest.raises(TypeError, match="at most 1 positional"):
        sz.Strings(texts).to_tape(capabilities, None)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_cpu_copies_of_arrays_follow_c_order():
    """A strided array is copied in C order, so the bytes read back as the array it views."""
    transposed = np.arange(12, dtype=np.uint32).reshape(3, 4).T
    copied = sz.memory_copy(transposed, sz.capabilities_enabled_cpu)
    assert np.frombuffer(copied, dtype=np.uint32).reshape(4, 3).tolist() == transposed.tolist()
    assert np.frombuffer(sz.memory_copy(np.empty(0), sz.capabilities_enabled_cpu), dtype=np.uint8).size == 0


def test_levenshtein_bound_clips_distances_past_it():
    """A candidate within the bound or at it is exact, and one past it reports the bound plus one."""
    engine = sz.LevenshteinEngine(sz.Strings(["kitten"]))
    candidates = sz.Strings(["kitten", "mitten", "mittens", "sitting"])

    def distances_for(**kwargs):
        distances = memoryview(bytearray(len(candidates) * 8)).cast("Q", (1, len(candidates)))
        engine.distances(candidates, distances, **kwargs)
        (row,) = distances.tolist()
        return row

    exact = [0, 1, 2, 3]
    assert distances_for() == exact
    assert distances_for(bound=None) == exact
    assert distances_for(bound=3) == exact
    assert distances_for(bound=2) == exact
    assert distances_for(bound=1) == [0, 1, 2, 2]
    assert distances_for(bound=0) == [0, 1, 1, 1]
    assert distances_for(bound=2**64 - 1) == exact
    with pytest.raises(TypeError):
        distances_for(bound="1")
    with pytest.raises(OverflowError):
        distances_for(bound=-1)
    hints = {"symbol_counts": memoryview(bytearray(32)).cast("Q"), "order": memoryview(bytearray(32)).cast("Q")}
    for index, (count, rank) in enumerate(zip((6, 6, 7, 7), (3, 1, 0, 2))):
        hints["symbol_counts"][index], hints["order"][index] = count, rank
    assert distances_for(**hints) == exact
    hints["order"][0] = 4
    with pytest.raises(ValueError, match="order holds index 4"):
        distances_for(**hints)
    with pytest.raises(ValueError, match="symbol_counts holds 1 entries"):
        distances_for(symbol_counts=memoryview(bytearray(8)).cast("Q"))


def test_ngrams_radius_zeroes_pairs_past_it():
    """A pair is exact while its misses over the query's distinct N-grams stay in the radius, else 0.0 everywhere."""
    engine = sz.NgramsEngine(sz.Strings(["abcdefgh"]), [3, 4])
    # Misses over the query's eleven distinct N-grams at both widths: none, two, and eight.
    candidates = sz.Strings(["abcdefgh", "abcdefgx", "abcdxxxx"])

    def overlaps_for(**kwargs):
        overlaps = memoryview(bytearray(len(candidates) * 2 * 4)).cast("f", (1, len(candidates), 2))
        engine.overlaps(candidates, overlaps, **kwargs)
        (query_overlaps,) = overlaps.tolist()
        return [list(row) for row in query_overlaps]

    exact = overlaps_for()
    assert exact[0] == [1.0, 1.0]
    assert all(0.0 < share < 1.0 for share in exact[1] + exact[2])
    assert overlaps_for(radius=None) == exact
    assert overlaps_for(radius=1.0) == exact
    assert overlaps_for(radius=2) == exact
    assert overlaps_for(radius=8 / 11) == exact
    assert overlaps_for(radius=7 / 11) == [exact[0], exact[1], [0.0, 0.0]]
    assert overlaps_for(radius=2 / 11) == [exact[0], exact[1], [0.0, 0.0]]
    assert overlaps_for(radius=1 / 11) == [exact[0], [0.0, 0.0], [0.0, 0.0]]
    assert overlaps_for(radius=0) == [exact[0], [0.0, 0.0], [0.0, 0.0]]
    with pytest.raises(TypeError):
        overlaps_for(radius="1")
    with pytest.raises(ValueError, match="radius must be a share"):
        overlaps_for(radius=-0.5)

    # A workspace for the longest candidate scores alike, a byte less is refused, and the engine is
    # never rebuilt under the calls that share it.
    needed = engine.overlaps_workspace(len(candidates), 8).device.smallest_bytes
    assert overlaps_for(workspace=bytearray(needed)) == exact
    with pytest.raises(ValueError, match="workspace needs at least"):
        overlaps_for(workspace=bytearray(needed - 1))
    with pytest.raises(RuntimeError, match="already initialized"):
        engine.__init__(sz.Strings(["abc"]), [3])
    assert overlaps_for() == exact


def test_ngrams_sketches_agree_on_shared_ngrams():
    """Equal texts sketch alike, a near text agrees at more slots than a far one, a short one is 0x4A, the output's
    width sets the slots, and an engine of no queries sketches as one of many does."""
    texts = sz.Strings(["Hello, world", "Hello, world", "Hello, word", "Привет, мир", "Hi"])

    def sketches_for(widths=(5, 8), queries=(), slots=512, sized=False, **kwargs):
        engine = sz.NgramsEngine(sz.Strings(list(queries)), widths, **kwargs)
        sketches = memoryview(bytearray(len(texts) * slots)).cast("B", (len(texts), slots))
        workspace = bytearray(engine.sketches_workspace(len(texts), 0, slots).device.smallest_bytes) if sized else None
        engine.sketches(texts, sketches, workspace=workspace)
        return sketches.tolist()

    def agreements(first, second):
        return sum(left == right for left, right in zip(first, second))

    for widths in ((5, 8), [4], (3, 5, 8)):
        for slots in (128, 512, 2048):
            rows = sketches_for(widths, slots=slots)
            assert rows[0] == rows[1]
            assert agreements(rows[0], rows[2]) > agreements(rows[0], rows[3])
            assert rows[4] == [0x4A] * slots
    assert sketches_for(capabilities=sz.Capability.SERIAL) == sketches_for()
    assert sketches_for(queries=["kitten", "sitting"]) == sketches_for()
    assert sketches_for(sized=True) == sketches_for()
    with pytest.raises(ValueError, match="disagree on shape"):
        sketches_for(widths=[3, 0])
    with pytest.raises(TypeError):
        sketches_for(widths=["3"])
    engine = sz.NgramsEngine(sz.Strings([]), [5])
    if numpy_available:
        with pytest.raises(ValueError, match="out axis"):
            engine.sketches(texts, np.zeros((len(texts), 0), dtype=np.uint8))
    with pytest.raises(TypeError):
        engine.sketches(["Hello"], memoryview(bytearray(512)).cast("B", (1, 512)))
    with pytest.raises(TypeError):
        engine.sketches(texts)
    with pytest.raises(ValueError, match="no prepared queries"):
        engine.overlaps(texts, memoryview(bytearray(4)).cast("f", (1, 1, 1)))


def test_engine_calls_from_many_threads_agree():
    """Threads scoring through one shared engine and through engines of their own all get the one-thread answer,
    and an engine refuses to be rebuilt under them."""
    queries = sz.Strings(["kitten", "saturday", "sunday"])
    candidates = sz.Strings(["sitting", "sunday", "monday", "", "kitten"] * 64)

    def score(engine):
        distances = memoryview(bytearray(len(queries) * len(candidates) * 8)).cast("Q", (len(queries), len(candidates)))
        for _ in range(16):
            engine.distances(candidates, distances)
        return distances.tolist()

    expected = score(sz.LevenshteinEngine(queries))
    shared = sz.LevenshteinEngine(queries)
    engines = [shared] * 4 + [sz.LevenshteinEngine(queries) for _ in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(engines)) as pool:
        assert all(result == expected for result in pool.map(score, engines))
    for engine in (shared, sz.RegexEngine(sz.Strings(["kit"])), sz.SubstringsEngine(sz.Strings(["kit"]))):
        with pytest.raises(RuntimeError, match="already initialized"):
            engine.__init__(queries)


def assert_releases_the_gil(call):
    """Another Python thread keeps running through a long `call`, which holds no lock."""
    ticks, stop = [0], threading.Event()

    def spin():
        while not stop.is_set():
            ticks[0] += 1

    spinner = threading.Thread(target=spin)
    spinner.start()
    try:
        before, started = ticks[0], time.perf_counter()
        time.sleep(0.05)
        rate = (ticks[0] - before) / (time.perf_counter() - started)
        before, started = ticks[0], time.perf_counter()
        call()
        elapsed, during = time.perf_counter() - started, ticks[0] - before
    finally:
        stop.set()
        spinner.join()
    # Holding the GIL would leak the spinner one switch interval of 5 ms at most, a sliver of this call.
    assert during > rate * elapsed / 4, f"spinner ran {during} ticks in a {elapsed:.3f} s call, at {rate:.0f}/s"


@pytest.mark.thread_unsafe  # Times one call against a spinning thread, which other test threads would slow down.
def test_engine_verbs_release_the_gil(rng):
    """Another Python thread keeps running through a long engine call."""
    queries = sz.Strings([get_random_string(rng, 60, alphabet="acgt") for _ in range(scaled_iterations(64))])
    candidates = sz.Strings([get_random_string(rng, 60, alphabet="acgt") for _ in range(scaled_iterations(8192))])
    engine = sz.LevenshteinEngine(queries)
    distances = memoryview(bytearray(len(queries) * len(candidates) * 8)).cast("Q", (len(queries), len(candidates)))
    assert_releases_the_gil(lambda: engine.distances(candidates, distances))


@requires_cuda
def test_gpu_engine_reads_gpu_tapes():
    """A CUDA engine scores `Strings.to_tape` candidates as the CPU engine does, once the stream is synchronized.

    The CPU engine reads the same tape, while the strings in host memory are refused by the device.
    """
    gpu, stream = sz.capabilities_enabled_cuda(0), sz.Stream.cuda(0)
    texts = ["sitting", "sunday", "monday", "", "kitten"]
    candidates = sz.Strings(texts).to_tape(gpu, stream=stream)
    assert len(candidates) == len(texts)
    assert [str(text) for text in candidates] == texts
    assert candidates == sz.Strings(texts)
    assert str(candidates[1]) == "sunday"
    assert str(candidates[-1]) == "kitten"

    queries = sz.Strings(["kitten", "saturday"])
    expected = memoryview(bytearray(len(queries) * len(texts) * 8)).cast("Q", (len(queries), len(texts)))
    from_tape = memoryview(bytearray(len(queries) * len(texts) * 8)).cast("Q", (len(queries), len(texts)))
    sz.LevenshteinEngine(queries).distances(sz.Strings(texts), expected)
    sz.LevenshteinEngine(queries).distances(candidates, from_tape)
    assert from_tape.tolist() == expected.tolist()
    engine = sz.LevenshteinEngine(queries, capabilities=gpu, stream=stream)
    pinned = sz.memory_copy(len(queries) * len(texts) * 8, gpu, memory=sz.MemoryKind.PINNED, stream=None)
    distances = memoryview(pinned).cast("Q", (len(queries), len(texts)))
    engine.distances(candidates, distances, stream=stream)
    sz.stream_synchronize(gpu, stream)
    assert distances.tolist() == expected.tolist()
    with pytest.raises(BufferError):
        engine.distances(sz.Strings(texts), distances, stream=stream)
    with pytest.raises(RuntimeError, match="no GPU"):
        engine.distances(candidates, distances)
    with pytest.raises(RuntimeError, match="no GPU"):
        engine.distances(candidates, distances, workspace=bytearray(8))

    assert bytes(sz.memory_copy(b"kitten", gpu, stream=stream)) == b"kitten", "a GPU copy returns completed bytes"
    device = sz.memory_copy(b"kitten", gpu, memory=sz.MemoryKind.DEVICE, stream=stream)
    with pytest.raises(BufferError):
        memoryview(device)
    with pytest.raises(ValueError, match="disjoint"):
        sz.memory_copy(device, gpu, out=device, stream=stream)
    with pytest.raises(ValueError):
        sz.memory_copy(device, sz.capabilities_enabled_cpu)
    with pytest.raises(BufferError):
        sz.memory_copy(6, sz.capabilities_enabled_cpu, stream=stream)
    with pytest.raises(BufferError):
        sz.Strings(texts).to_tape(sz.capabilities_enabled_cpu, stream=stream)
    sz.stream_synchronize(gpu, stream)


def regex_scratch(engine: sz.RegexEngine, texts: list, gpu, stream: sz.Stream) -> dict:
    """The device `workspace=` and pinned `overflow=` a GPU regex call over `texts` takes, as `sz.memory_copy`
    buffers."""
    needed = engine.workspace(len(texts), sum(len(text) for text in texts), stream=stream)
    assert needed.device.smallest_bytes <= needed.device.fastest_bytes
    overflow = memoryview(sz.memory_copy(8, gpu, memory=sz.MemoryKind.PINNED)).cast("Q")
    workspace = sz.memory_copy(needed.device.smallest_bytes, gpu, memory=sz.MemoryKind.DEVICE, stream=stream)
    return {"workspace": workspace, "overflow": overflow}


def subdocuments_scratch(engine: sz.SubdocumentsEngine, documents: list, gpu, stream: sz.Stream) -> dict:
    """The device `workspace=` and pinned `malformed=` and `overflow=` a GPU subdocuments call over `documents`."""
    needed = engine.workspace(len(documents), sum(len(document) for document in documents), stream=stream)
    assert needed.device.smallest_bytes <= needed.device.fastest_bytes
    malformed, overflow = (
        memoryview(sz.memory_copy(8, gpu, memory=sz.MemoryKind.PINNED)).cast("Q"),
        memoryview(sz.memory_copy(8, gpu, memory=sz.MemoryKind.PINNED)).cast("Q"),
    )
    workspace = sz.memory_copy(needed.device.fastest_bytes, gpu, memory=sz.MemoryKind.DEVICE, stream=stream)
    return {"workspace": workspace, "malformed": malformed, "overflow": overflow}


def test_subdocuments_workspace_and_malformed_word():
    """A CPU call runs in a workspace of exactly the fastest bytes and names no malformed document by the count,
    the smallest skips a document nesting deeper than it seats and counts it, a byte less is refused, a malformed
    document raises, and the engine is never rebuilt under its calls."""
    documents = ['{"name": "a"}', '{"b": {"name": "c"}}']
    engine = sz.SubdocumentsEngine(sz.Strings(["$..name"]))
    counts = memoryview(bytearray(16)).cast("Q")
    malformed, overflow = memoryview(bytearray(8)).cast("Q"), memoryview(bytearray(8)).cast("Q")
    needed = engine.workspace(len(documents), sum(len(document) for document in documents))
    engine.counts(
        sz.Strings(documents),
        counts,
        workspace=bytearray(needed.device.fastest_bytes),
        malformed=malformed,
        overflow=overflow,
    )
    assert counts.tolist() == [1, 1] and malformed[0] == 2 and overflow[0] == 0
    # The binding aligns a workspace starting anywhere, so one 8 bytes off still runs.
    padded = memoryview(bytearray(needed.device.fastest_bytes + 8))
    engine.counts(sz.Strings(documents), counts, workspace=padded[8:], malformed=malformed, overflow=overflow)
    assert counts.tolist() == [1, 1] and malformed[0] == 2
    deep = ["[" * 40 + '{"name": "a"}' + "]" * 40, documents[0]]
    smallest = engine.workspace(len(deep), sum(len(document) for document in deep)).device.smallest_bytes
    engine.counts(sz.Strings(deep), counts, workspace=bytearray(smallest), malformed=malformed, overflow=overflow)
    assert counts[1] == 1 and overflow[0] == 1
    with pytest.raises(RuntimeError, match="past its workspace"):
        engine.counts(sz.Strings(deep), counts, workspace=bytearray(smallest))
    with pytest.raises(ValueError, match="workspace needs at least"):
        engine.counts(sz.Strings(documents), counts, workspace=bytearray(8))
    with pytest.raises(ValueError, match="document 1"):
        engine.counts(sz.Strings(["{}", "{"]), counts)
    with pytest.raises(RuntimeError, match="already initialized"):
        engine.__init__(sz.Strings(["$.a"]))


@pytest.mark.parametrize("vendor", enabled_gpus)
def test_gpu_engines_mark_and_rewrite_on_a_stream(vendor: str):
    """GPU engines queue `contains` and regex `replace` on a stream of their own, into `sz.memory_copy` buffers,
    and agree with the CPU engines once it is synchronized; a GPU regex call takes its workspace."""
    gpu, stream = enabled_gpus[vendor], getattr(sz.Stream, vendor)(0)
    texts, documents = ["bob@host", "nobody", "ann@desk"], ['{"name": "bob"}', '{"id": 1}', "[]"]
    for engine_type, needles, haystacks in (
        (sz.RegexEngine, ["(\\w+)@(\\w+)"], texts),
        (sz.SubstringsEngine, ["@"], texts),
        (sz.SubdocumentsEngine, ["$.name"], documents),
    ):
        expected, marked = bytearray(1), sz.memory_copy(1, gpu, memory=sz.MemoryKind.PINNED)
        engine_type(sz.Strings(needles)).contains(sz.Strings(haystacks), expected)
        engine = engine_type(sz.Strings(needles), capabilities=gpu, stream=stream)
        scratch = {sz.RegexEngine: regex_scratch, sz.SubdocumentsEngine: subdocuments_scratch}.get(
            engine_type, lambda *_: {}
        )(engine, haystacks, gpu, stream)
        resident = sz.Strings(haystacks).to_tape(gpu, stream=stream)
        engine.contains(resident, marked, stream=stream, **scratch)
        sz.stream_synchronize(gpu, stream)
        assert bytes(marked) == bytes(expected) == bytes([0b101 if haystacks is texts else 0b001])
        assert "malformed" not in scratch or scratch["malformed"][0] == len(haystacks)

    regex = sz.RegexEngine(sz.Strings(["(\\w+)@(\\w+)"]), capabilities=gpu, stream=stream)
    target = sz.memory_copy(32, gpu, memory=sz.MemoryKind.PINNED)
    offsets = memoryview(sz.memory_copy(4 * 8, gpu, memory=sz.MemoryKind.PINNED)).cast("Q")
    haystacks = sz.Strings(texts).to_tape(gpu, stream=stream)
    replacements = sz.Strings(["$2/$1"]).to_tape(gpu, stream=stream)
    with pytest.raises(TypeError, match="workspace="):
        regex.replace(haystacks, replacements, target, offsets, stream=stream)
    scratch = regex_scratch(regex, texts, gpu, stream)
    regex.replace(haystacks, replacements, target, offsets, stream=stream, **scratch)
    sz.stream_synchronize(gpu, stream)
    assert offsets[3] == 22
    assert bytes(target).startswith(b"host/bobnobodydesk/ann")
    assert scratch["overflow"][0] == 0
