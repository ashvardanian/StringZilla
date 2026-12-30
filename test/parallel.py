"""CPU stream tests: every batch verb on `sz.Stream.cpu(threads)` against the same call on one thread.

Run:
    uv pip install pytest
    uv run --no-project python -m pytest test/parallel.py -q

File: test/parallel.py
Author: Ash Vardanian
Date: December 29, 2026
"""

import math

import pytest

import stringzilla as sz

THREAD_COUNTS = [2, 7, 64]
"""Counts below, at and past the strings of the smaller batches, and one splitting them unevenly."""

BATCHES = {
    "empty": [],
    "one": ["kitten sitting"],
    "under a byte of bits": ["kit", "", "sit"],
    "one huge first": ["kitten " * 20_000] + ["kit", "sit", "", "sat"] * 50,
    "one huge last": ["kit", "sit", "", "sat"] * 50 + ["kitten " * 20_000],
    "many": [("kitten " if index % 3 else "sat ") * (index % 11) for index in range(1009)],
}


def sizes(*shape):
    """Zeroed pointer-width integers, one at least along every axis, as no buffer view is empty."""
    shape = [max(extent, 1) for extent in shape]
    return memoryview(bytearray(math.prod(shape) * 8)).cast("Q", shape)


def packed_rows(verb, rows_shape, count, capacity, stream):
    """Runs a verb that packs its rows, once to size them and once into `capacity` rows, or into all."""
    offsets = sizes(count + 1)
    verb(None, offsets, stream=stream)
    total = offsets.tolist()[-1]
    room = total if capacity is None else min(capacity, total)
    if not room:
        return offsets.tolist(), None
    rows = rows_shape(room)
    filled = sizes(count + 1)
    verb(rows, filled, stream=stream)
    assert filled.tolist() == offsets.tolist()
    return offsets.tolist(), rows.tolist()


def matches(room):
    """Room for that many matches."""
    return sizes(room, 4)


def target(room):
    """Room for that many bytes."""
    return memoryview(bytearray(room))


def outputs(texts, stream):
    """Every batch verb's outputs over `texts`, on `stream`."""
    strings, count, results = sz.Strings(texts), len(texts), {}

    def fixed(name, verb, out):
        verb(strings, out, stream=stream)
        results[name] = out.tolist()

    levenshtein = sz.LevenshteinEngine(sz.Strings(["kitten", "sat"]), symbol="runes")
    fixed("distances", levenshtein.distances, sizes(2, count))
    ngrams = sz.NgramsEngine(sz.Strings(["kitten", "sitting"]), [3, 4])
    fixed("overlaps", ngrams.overlaps, memoryview(bytearray(max(count, 1) * 16)).cast("f", (2, max(count, 1), 2)))
    fixed("sketches", ngrams.sketches, memoryview(bytearray(max(count, 1) * 128)).cast("B", (max(count, 1), 128)))

    needles = sz.Strings(["kit", "it"])
    substrings, regex = sz.SubstringsEngine(needles), sz.RegexEngine(sz.Strings(["k(i)t+", "a"]))
    leftmost = sz.SubstringsEngine(needles, overlap_policy="leftmost-first")
    for name, engine in (("substrings", substrings), ("leftmost", leftmost), ("regex", regex)):
        fixed(f"{name} contains", engine.contains, memoryview(bytearray(count // 8 + 1)))
        fixed(f"{name} counts", engine.counts, sizes(count))
        for capacity in (None, 3):
            results[f"{name} search {capacity}"] = packed_rows(
                lambda rows, offsets, stream, engine=engine: engine.search(strings, rows, offsets, stream=stream),
                matches,
                count,
                capacity,
                stream,
            )
            if engine is substrings:
                continue  # Overlapping matches leave no one rewrite
            results[f"{name} replace {capacity}"] = packed_rows(
                lambda rows, offsets, stream, engine=engine: engine.replace(
                    strings, sz.Strings(["<long>", ""]), rows, offsets, stream=stream
                ),
                target,
                count,
                capacity,
                stream,
            )
    results["regex extract"] = packed_rows(
        lambda rows, offsets, stream: regex.extract(strings, 0, rows, offsets, stream=stream),
        matches,
        count,
        None,
        stream,
    )
    weights = memoryview(bytearray(8)).cast("f")
    weights[0], weights[1] = 1.0, 0.5
    scores = memoryview(bytearray(max(count, 1) * 4)).cast("f")
    substrings.bm25_scores(strings, weights, scores, average_document_length=10.0, stream=stream)
    results["scores"] = scores.tolist()

    documents = sz.Strings([f'{{"kit": [{", ".join(["1"] * (len(text) % 9))}]}}' for text in texts])
    subdocuments = sz.SubdocumentsEngine(sz.Strings(["$.kit[*]"]))
    marks, counts = memoryview(bytearray(count // 8 + 1)), sizes(count)
    subdocuments.contains(documents, marks, stream=stream)
    subdocuments.counts(documents, counts, stream=stream)
    results["subdocuments"] = marks.tolist(), counts.tolist()
    results["subdocuments search"] = packed_rows(
        lambda rows, offsets, stream: subdocuments.search(documents, rows, offsets, stream=stream),
        matches,
        count,
        None,
        stream,
    )
    return results


@pytest.mark.parametrize("threads", THREAD_COUNTS)
@pytest.mark.parametrize("batch", BATCHES)
def test_every_thread_count_gives_the_same_outputs(batch: str, threads: int):
    """A CPU stream changes no output, whatever the batch and however many threads share it."""
    expected = outputs(BATCHES[batch], None)
    split = outputs(BATCHES[batch], sz.Stream.cpu(threads))
    for name, output in expected.items():
        assert split[name] == output, name


def test_a_split_batch_names_its_first_malformed_document():
    """The document a failure names is the batch's first malformed one, whichever thread fails first."""
    engine = sz.SubdocumentsEngine(sz.Strings(["$.a"]))
    texts = ["{}"] * 500
    for index in (499, 250, 77):
        texts[index] = "{"
        with pytest.raises(ValueError, match=f"document {index}"):
            engine.counts(sz.Strings(texts), sizes(len(texts)), stream=sz.Stream.cpu(8))


def test_a_split_batch_skips_only_the_document_past_its_workspace():
    """A document nesting past the workspace is counted and skipped, and the others keep their matches."""
    engine = sz.SubdocumentsEngine(sz.Strings(["$..name"]))
    texts = ['{"name": "a"}'] * 200
    texts[77] = "[" * 90 + texts[0] + "]" * 90
    found = {}
    for threads in (1, 8):
        stream, rows, offsets = sz.Stream.cpu(threads), sizes(len(texts), 4), sizes(len(texts) + 1)
        smallest = engine.workspace(len(texts), len(texts[77]), stream=stream).device.smallest_bytes
        words = {"malformed": sizes(1), "overflow": sizes(1)}
        engine.search(sz.Strings(texts), rows, offsets, stream=stream, workspace=bytearray(smallest), **words)
        assert words["overflow"].tolist() == [1]
        found[threads] = rows.tolist(), offsets.tolist()
    assert found[8] == found[1]
    assert found[1][1][-1] == len(texts) - 1


def test_a_workspace_covers_the_threads_it_was_sized_for():
    """A workspace sized with a stream serves that stream, and one thread's is refused on eight."""
    texts = BATCHES["many"]
    strings, total = sz.Strings(texts), sum(len(text) for text in texts)
    engine, stream = sz.RegexEngine(sz.Strings(["k(i)t+"])), sz.Stream.cpu(8)
    alone, shared, counts = sizes(len(texts)), engine.workspace(len(texts), total, stream=stream), sizes(len(texts))
    engine.counts(strings, alone)
    engine.counts(strings, counts, stream=stream, workspace=bytearray(shared.device.fastest_bytes))
    assert counts.tolist() == alone.tolist()
    single = engine.workspace(len(texts), total).device.smallest_bytes
    with pytest.raises(ValueError, match="workspace needs at least"):
        engine.counts(strings, counts, stream=stream, workspace=bytearray(single))


def test_cpu_streams_refuse_bad_thread_counts():
    """A CPU stream takes one non-negative count, zero meaning every processor."""
    sz.stream_synchronize(sz.capabilities_enabled_cpu, sz.Stream.cpu())
    with pytest.raises(ValueError, match="non-negative"):
        sz.Stream.cpu(-1)
    with pytest.raises(TypeError):
        sz.Stream.cpu(1, 2)
