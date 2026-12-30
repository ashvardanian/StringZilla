/**
 *  @file javascript/engines.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief The batch engines, over whichever runtime an entry hands them.
 *
 *  An engine prepares a batch of queries or a vocabulary once, and each verb runs it over a whole
 *  {@link StringsTape} of texts in one call. The addon and the WASM module each implement
 *  {@link EngineRuntime} once, and everything else, the options, the outputs and the errors, is
 *  here.
 */

import { SizeArray, StringsTape, ThreadsStream } from "./types.js";

/** What a C function takes: a `bigint` for a size, a `number` for a float or an enumeration, an
 *  array or a tape by its address, and `undefined` for a null pointer. */
export type EngineArgument =
    | bigint
    | number
    | SizeArray
    | Float32Array
    | Uint8Array
    | StringsTape
    | undefined;

/** The five engine families, in the order the addon numbers them. */
export const engineFamilies = [
    "levenshtein",
    "ngrams",
    "substrings",
    "regex",
    "subdocuments",
] as const;
export type EngineFamily = (typeof engineFamilies)[number];

export type EngineVerb =
    | "levenshteinDistances"
    | "ngramsOverlaps"
    | "ngramsSketches"
    | "substringsContains"
    | "substringsCounts"
    | "substringsSearch"
    | "substringsReplace"
    | "substringsBm25Scores"
    | "regexContains"
    | "regexCounts"
    | "regexSearch"
    | "regexReplace"
    | "regexExtract"
    | "subdocumentsContains"
    | "subdocumentsCounts"
    | "subdocumentsSearch";

/** How a C call ended: its status and the two words it may write beside its outputs. */
export interface Verdict {
    status: number;

    /** The first text that broke its grammar, when the status says one did. */
    malformed: number;

    /** Texts or matches that outgrew the scratch. */
    overflow: number;
}

/** A prepared engine, freed once nothing refers to it. */
export interface PreparedEngine {
    /** What the runtime finds the engine by. */
    readonly handle: unknown;
    readonly byteLength: number;
    readonly capabilities: bigint;
}

/** The C calls behind the engines, which allocate their own scratch. */
export interface EngineRuntime {
    readonly SizeArray: Uint32ArrayConstructor | BigUint64ArrayConstructor;

    /** Prepares an engine from `texts` and the settings of its family. */
    prepare(
        family: EngineFamily,
        texts: StringsTape,
        settings: readonly EngineArgument[],
    ): Verdict & PreparedEngine;

    /** Runs a verb with its arguments in the order C takes them, of which it writes the
     *  `outputs`. */
    run(
        engine: PreparedEngine,
        verb: EngineVerb,
        threads: number,
        texts: StringsTape,
        parameters: readonly EngineArgument[],
        outputs: readonly EngineArgument[],
    ): Verdict;

    /** Throws the name of a failed status. */
    checkStatus(status: number): void;
}

/** What every verb takes. */
export interface CallOptions<Output> {
    /** Memory to write to and return, instead of a new allocation. */
    out?: Output;

    /** A `Stream.cpu(threads)` to split the texts over threads, instead of running on the
     *  calling one. */
    stream?: ThreadsStream;
}

/** Matches packed back to back, four integers a row: the index of the text, the index of what
 *  matched, the byte offset and the byte length. */
export interface Matches {
    matches: SizeArray;

    /** Where the rows of each text start, and one past the end of the last. */
    offsets: SizeArray;
}

/** Capture groups packed like {@link Matches}, with the index of the group second. */
export interface Groups {
    groups: SizeArray;

    /** Where the rows of each text start, and one past the end of the last. */
    offsets: SizeArray;
}

/** Rewritten texts as a tape, which `new Strings(bytes, offsets)` takes. */
export interface Rewritten {
    bytes: Uint8Array;
    offsets: SizeArray;
}

/** The largest `sz_size_t`, which C reads as no bound or as an automatic choice. */
export const sizeMax = (1n << 64n) - 1n;

/** The position of `value` among `choices`, as C numbers them. */
function choose(
    name: string,
    value: string,
    choices: readonly string[],
): number {
    const index = choices.indexOf(value);
    if (index < 0)
        throw new TypeError(
            `Unknown ${name}: ${value}, expected one of ${choices.join(", ")}`,
        );
    return index;
}

function requireSize(name: string, value: number): bigint {
    if (!Number.isSafeInteger(value) || value < 0)
        throw new RangeError(
            `Expected ${name} to be a non-negative integer, got ${value}`,
        );
    return BigInt(value);
}

function requireStrings(strings: StringsTape): StringsTape {
    if (!(strings instanceof StringsTape))
        throw new TypeError("Expected a Strings");
    return strings;
}

/** Returns `array`, or throws unless it is a `Type` of at least `length` items. */
function requireArray<Type extends { length: number }>(
    name: string,
    array: Type,
    Type: { name: string; new (length: number): unknown },
    length: number,
): Type {
    if (!(array instanceof Type))
        throw new TypeError(`Expected ${name} to be a ${Type.name}`);
    if (array.length < length)
        throw new RangeError(
            `Expected at least ${length} items in ${name}, got ${array.length}`,
        );
    return array;
}

/** What the engines share: preparing, calling and checking the verdict. */
abstract class Engine {
    /** Queries, needles, patterns or paths prepared. */
    readonly count: number;

    protected readonly prepared: PreparedEngine;

    protected constructor(
        protected readonly runtime: EngineRuntime,
        family: EngineFamily,
        texts: StringsTape,
        subject: string,
        ...settings: EngineArgument[]
    ) {
        this.count = requireStrings(texts).count;
        const prepared = runtime.prepare(family, texts, settings);
        this.requireSuccess(prepared, subject);
        this.prepared = prepared;
    }

    /** Bytes of the prepared tables. */
    get byteLength(): number {
        return this.prepared.byteLength;
    }

    /** The one capability every call runs with, as a bitmask. */
    get capabilities(): bigint {
        return this.prepared.capabilities;
    }

    protected get SizeArray(): new (length: number) => SizeArray {
        return this.runtime.SizeArray;
    }

    protected get sizeBytes(): number {
        return this.runtime.SizeArray.BYTES_PER_ELEMENT;
    }

    private requireSuccess(
        { status, malformed, overflow }: Verdict,
        subject: string,
    ): void {
        const isMalformed = status === -25; // `sz_invalid_syntax_k`
        if (isMalformed)
            throw new SyntaxError(
                `${subject} ${malformed} breaks its grammar or leaves the supported subset`,
            );
        this.runtime.checkStatus(status);
        if (overflow)
            throw new Error(
                `${overflow} texts outgrew the scratch of the call, so its outputs are undefined`,
            );
    }

    protected run(
        verb: EngineVerb,
        texts: StringsTape,
        stream: ThreadsStream | undefined,
        parameters: EngineArgument[],
        outputs: EngineArgument[],
    ): void {
        if (stream !== undefined && !(stream instanceof ThreadsStream))
            throw new TypeError("Expected a Stream");
        const threads = stream?.threads ?? 1;
        this.requireSuccess(
            this.runtime.run(
                this.prepared,
                verb,
                threads,
                texts,
                parameters,
                outputs,
            ),
            "Text",
        );
    }

    /** One bit per text, set when it holds a match. */
    protected marks(
        verb: EngineVerb,
        texts: StringsTape,
        { out, stream }: CallOptions<Uint8Array>,
    ): Uint8Array {
        const bytes = Math.ceil(requireStrings(texts).count / 8);
        const marks = requireArray(
            "out",
            out ?? new Uint8Array(bytes),
            Uint8Array,
            bytes,
        );
        this.run(verb, texts, stream, [marks], [marks]);
        return marks;
    }

    /** One count per text. */
    protected tally(
        verb: EngineVerb,
        texts: StringsTape,
        { out, stream }: CallOptions<SizeArray>,
    ): SizeArray {
        const { count } = requireStrings(texts);
        const counts = requireArray(
            "out",
            out ?? new this.SizeArray(count),
            this.SizeArray,
            count,
        );
        this.run(
            verb,
            texts,
            stream,
            [counts, BigInt(this.sizeBytes)],
            [counts],
        );
        return counts;
    }

    /** Items packed text after text, sized by a first call when the caller brings no memory. */
    protected pack<Items extends SizeArray | Uint8Array>(
        verb: EngineVerb,
        texts: StringsTape,
        leading: EngineArgument[],
        Items: new (length: number) => Items,
        itemsPerRow: number,
        out: { items: Items; offsets: SizeArray } | undefined,
        stream: ThreadsStream | undefined,
    ): { items: Items; offsets: SizeArray } {
        const { count } = requireStrings(texts);
        const offsets = requireArray(
            "offsets",
            out?.offsets ?? new this.SizeArray(count + 1),
            this.SizeArray,
            count + 1,
        );
        const fill = (items: Items) => {
            const rows = Math.floor(items.length / itemsPerRow);
            const target = rows ? items : undefined;
            this.run(
                verb,
                texts,
                stream,
                [...leading, target, BigInt(rows), offsets],
                [target, offsets],
            );
            return { items, offsets };
        };
        if (out) return fill(requireArray("out", out.items, Items, 0));
        const { items: empty } = fill(new Items(0));
        const rows = Number(offsets[count]);
        return rows
            ? fill(new Items(rows * itemsPerRow))
            : { items: empty, offsets };
    }

    /** Rows of {@link Matches}. */
    protected locate(
        verb: EngineVerb,
        texts: StringsTape,
        { out, stream }: CallOptions<Matches>,
    ): Matches {
        const given = out && { items: out.matches, offsets: out.offsets };
        const { items, offsets } = this.pack(
            verb,
            texts,
            [],
            this.SizeArray,
            4,
            given,
            stream,
        );
        return { matches: items, offsets };
    }

    /** Texts with every match replaced. */
    protected rewrite(
        verb: EngineVerb,
        texts: StringsTape,
        replacements: StringsTape,
        { out, stream }: CallOptions<Rewritten>,
    ): Rewritten {
        if (requireStrings(replacements).count !== this.count)
            throw new RangeError(
                `Expected ${this.count} replacements, got ${replacements.count}`,
            );
        const given = out && { items: out.bytes, offsets: out.offsets };
        const { items, offsets } = this.pack(
            verb,
            texts,
            [replacements],
            Uint8Array,
            1,
            given,
            stream,
        );
        return { bytes: items, offsets };
    }
}

export interface LevenshteinSettings {
    /** Whether a distance counts byte edits, the default, or UTF-8 rune edits. */
    symbol?: "bytes" | "runes";
}

export interface DistancesOptions extends CallOptions<SizeArray> {
    /** Each candidate's exact length in the engine's symbols, read instead of counted. */
    symbolCounts?: SizeArray;

    /** A permutation of the candidates to visit them in, faster when it groups similar lengths. */
    order?: SizeArray;

    /** The largest distance reported exactly: a candidate past it reports `bound + 1`. */
    bound?: number;
}

/** Edit distances from a batch of queries, prepared once, to any number of candidates. */
export abstract class LevenshteinVerbs extends Engine {
    /** @param queries - Patterns every candidate is scored against */
    protected constructor(
        runtime: EngineRuntime,
        queries: StringsTape,
        { symbol = "bytes" }: LevenshteinSettings,
    ) {
        super(
            runtime,
            "levenshtein",
            queries,
            "Query",
            choose("symbol", symbol, ["bytes", "runes"]),
        );
    }

    /**
     *  Scores every query against every candidate.
     *
     *  @returns The `count * candidates.count` distances, one row of candidates per query
     */
    distances(
        candidates: StringsTape,
        options: DistancesOptions = {},
    ): SizeArray {
        const { symbolCounts, order, bound, out, stream } = options;
        const { count } = requireStrings(candidates);
        const { SizeArray, sizeBytes } = this;
        const length = this.count * count;
        const distances = requireArray(
            "out",
            out ?? new SizeArray(length),
            SizeArray,
            length,
        );
        if (symbolCounts)
            requireArray("symbolCounts", symbolCounts, SizeArray, count);
        if (
            order &&
            requireArray("order", order, SizeArray, count)
                .subarray(0, count)
                .some((index) => index >= count)
        )
            throw new RangeError(
                `An index of the order is past the ${count} candidates`,
            );
        const limit =
            bound === undefined ? sizeMax : requireSize("bound", bound);
        const stride = BigInt(count * sizeBytes);
        const parameters = [symbolCounts, order, limit, distances, stride];
        this.run("levenshteinDistances", candidates, stream, parameters, [
            distances,
        ]);
        return distances;
    }
}

export interface OverlapsOptions extends CallOptions<Float32Array> {
    /** The furthest distance scored exactly, as a share of the query's distinct N-grams missed over
     *  every width: a pair past it scores 0 at every width. */
    radius?: number;
}

/** N-gram overlaps with a batch of queries, and MinHash sketches of any texts. */
export abstract class NgramsVerbs extends Engine {
    private readonly widthsCount: number;

    /**
     *  @param queries - Texts whose distinct N-grams fill the tables, none for an engine that
     *      only sketches
     *  @param widths - N-gram widths in bytes
     */
    protected constructor(
        runtime: EngineRuntime,
        queries: StringsTape,
        widths: readonly number[],
    ) {
        const sizes = new runtime.SizeArray(widths.length);
        widths.forEach((width, index) => {
            const size = requireSize("width", width);
            sizes[index] =
                sizes instanceof BigUint64Array ? size : Number(size);
            if (BigInt(sizes[index]) !== size)
                throw new RangeError(`Width ${width} exceeds 32 bits`);
        });
        super(
            runtime,
            "ngrams",
            queries,
            "Query",
            sizes,
            BigInt(widths.length),
            0n,
        );
        this.widthsCount = widths.length;
    }

    /**
     *  Scores the share of each query's distinct N-grams that every candidate holds.
     *
     *  @returns The `count * candidates.count * widths.length` shares from 0 to 1, by query, then
     *      candidate, then width
     */
    overlaps(
        candidates: StringsTape,
        { radius = 1, out, stream }: OverlapsOptions = {},
    ): Float32Array {
        if (!(radius >= 0))
            throw new RangeError(
                `Expected radius to be a share of at least 0, got ${radius}`,
            );
        const { count } = requireStrings(candidates);
        const { widthsCount } = this;
        const length = this.count * count * widthsCount;
        const shares = requireArray(
            "out",
            out ?? new Float32Array(length),
            Float32Array,
            length,
        );
        const candidateStride = widthsCount * Float32Array.BYTES_PER_ELEMENT;
        const strides = [
            BigInt(count * candidateStride),
            BigInt(candidateStride),
        ];
        this.run(
            "ngramsOverlaps",
            candidates,
            stream,
            [radius, shares, ...strides],
            [shares],
        );
        return shares;
    }

    /**
     *  Summarizes the N-grams of every text. The share of slots where two sketches differ estimates
     *  one minus the Jaccard similarity of their N-grams.
     *
     *  @param slots - Bytes of one sketch, more of them estimating finer
     *  @returns The `texts.count * slots` bytes, one row per text
     */
    sketches(
        texts: StringsTape,
        slots: number,
        { out, stream }: CallOptions<Uint8Array> = {},
    ): Uint8Array {
        const width = requireSize("slots", slots);
        const length = requireStrings(texts).count * slots;
        const sketches = requireArray(
            "out",
            out ?? new Uint8Array(length),
            Uint8Array,
            length,
        );
        this.run(
            "ngramsSketches",
            texts,
            stream,
            [width, sketches, width],
            [sketches],
        );
        return sketches;
    }
}

/** Whether both sides compare as written or after full Unicode case folding. */
export type CaseSensitivity = "cased" | "uncased";
const caseSensitivities: readonly CaseSensitivity[] = ["cased", "uncased"];

export interface SubstringsSettings {
    /** Defaults to `cased`. */
    caseSensitivity?: CaseSensitivity;

    /** Which matches to keep where they overlap, defaulting to all. */
    overlapPolicy?: "overlapping" | "leftmost-longest" | "leftmost-first";

    /** States to keep in the dense hot rows, chosen automatically by default. */
    hotStates?: number;
}

export interface BM25Options extends CallOptions<Float32Array> {
    /** One length per haystack to normalize by, instead of its bytes. */
    documentLengths?: Float32Array;

    /** The literature's k₁, 1.2 by default. */
    termFrequencySaturation?: number;

    /** The literature's b, from 0 to 1, 0.75 by default. */
    lengthNormalization?: number;

    /** The corpus-wide mean of the lengths, required unless `lengthNormalization` is 0. */
    averageDocumentLength?: number;
}

/** A vocabulary of needles found in one pass over each haystack. */
export abstract class SubstringsVerbs extends Engine {
    /** @param needles - The vocabulary, with no empty needle */
    protected constructor(
        runtime: EngineRuntime,
        needles: StringsTape,
        settings: SubstringsSettings,
    ) {
        const {
            caseSensitivity = "cased",
            overlapPolicy = "overlapping",
            hotStates,
        } = settings;
        const policies = ["overlapping", "leftmost-longest", "leftmost-first"];
        super(
            runtime,
            "substrings",
            needles,
            "Needle",
            choose("case sensitivity", caseSensitivity, caseSensitivities),
            choose("overlap policy", overlapPolicy, policies),
            hotStates === undefined
                ? sizeMax
                : requireSize("hotStates", hotStates),
            0n,
            0n,
        );
    }

    /** Marks which haystacks hold a needle, one bit each, eight to a byte, the lowest first. */
    contains(
        haystacks: StringsTape,
        options: CallOptions<Uint8Array> = {},
    ): Uint8Array {
        return this.marks("substringsContains", haystacks, options);
    }

    /** Counts the matches of all needles in each haystack. */
    counts(
        haystacks: StringsTape,
        options: CallOptions<SizeArray> = {},
    ): SizeArray {
        return this.tally("substringsCounts", haystacks, options);
    }

    /** Locates every match. An `out.matches` too short keeps the leading rows, and the last offset
     *  is still the total. */
    search(haystacks: StringsTape, options: CallOptions<Matches> = {}): Matches {
        return this.locate("substringsSearch", haystacks, options);
    }

    /**
     *  Rewrites every haystack, which needs a leftmost policy. An `out.bytes` too short keeps the
     *  leading bytes, and the last offset is still the total.
     *
     *  @param replacements - One per needle, an empty one deleting the match
     */
    replace(
        haystacks: StringsTape,
        replacements: StringsTape,
        options: CallOptions<Rewritten> = {},
    ): Rewritten {
        return this.rewrite(
            "substringsReplace",
            haystacks,
            replacements,
            options,
        );
    }

    /**
     *  Scores every haystack by BM25, the vocabulary being the query.
     *
     *  @param needleWeights - One weight per needle, like its inverse document frequency
     *  @returns One score per haystack
     */
    bm25Scores(
        haystacks: StringsTape,
        needleWeights: Float32Array,
        options: BM25Options = {},
    ): Float32Array {
        const {
            documentLengths,
            termFrequencySaturation = 1.2,
            lengthNormalization = 0.75,
        } = options;
        const { averageDocumentLength = 0, out, stream } = options;
        const { count } = requireStrings(haystacks);
        requireArray("needleWeights", needleWeights, Float32Array, this.count);
        if (documentLengths)
            requireArray(
                "documentLengths",
                documentLengths,
                Float32Array,
                count,
            );
        const scores = requireArray(
            "out",
            out ?? new Float32Array(count),
            Float32Array,
            count,
        );
        const constants = [
            termFrequencySaturation,
            lengthNormalization,
            averageDocumentLength,
        ];
        const stride = BigInt(Float32Array.BYTES_PER_ELEMENT);
        const parameters = [
            documentLengths,
            ...constants,
            needleWeights,
            scores,
            stride,
        ];
        this.run("substringsBm25Scores", haystacks, stream, parameters, [
            scores,
        ]);
        return scores;
    }
}

export interface RegexSettings {
    /** Defaults to `cased`. */
    caseSensitivity?: CaseSensitivity;
}

/** A vocabulary of RE2 patterns, whose matches are leftmost first, the lower index winning ties. */
export abstract class RegexVerbs extends Engine {
    /** @param patterns - The vocabulary, a malformed one throwing a `SyntaxError` with its index */
    protected constructor(
        runtime: EngineRuntime,
        patterns: StringsTape,
        { caseSensitivity = "cased" }: RegexSettings,
    ) {
        const sensitivity = choose(
            "case sensitivity",
            caseSensitivity,
            caseSensitivities,
        );
        super(runtime, "regex", patterns, "Pattern", sensitivity, 0n);
    }

    /** Marks which haystacks hold a match, one bit each, eight to a byte, the lowest first. */
    contains(
        haystacks: StringsTape,
        options: CallOptions<Uint8Array> = {},
    ): Uint8Array {
        return this.marks("regexContains", haystacks, options);
    }

    /** Counts the matches of all patterns in each haystack. */
    counts(
        haystacks: StringsTape,
        options: CallOptions<SizeArray> = {},
    ): SizeArray {
        return this.tally("regexCounts", haystacks, options);
    }

    /** Locates every match. An `out.matches` too short keeps the leading rows, and the last offset
     *  is still the total. */
    search(haystacks: StringsTape, options: CallOptions<Matches> = {}): Matches {
        return this.locate("regexSearch", haystacks, options);
    }

    /**
     *  Rewrites every haystack. An `out.bytes` too short keeps the leading bytes, and the last
     *  offset is still the total.
     *
     *  @param replacements - One per pattern, naming groups as `$1`, `${1}` or `${name}`, with `$0`
     *      for the whole match and `$$` for a dollar
     */
    replace(
        haystacks: StringsTape,
        replacements: StringsTape,
        options: CallOptions<Rewritten> = {},
    ): Rewritten {
        return this.rewrite("regexReplace", haystacks, replacements, options);
    }

    /**
     *  Locates the groups of each haystack's first match of one pattern: a row for the whole match,
     *  group 0, then one per group that took part. A haystack without a match gets no rows.
     *
     *  @param patternIndex - The pattern whose groups to locate
     */
    extract(
        haystacks: StringsTape,
        patternIndex: number,
        { out, stream }: CallOptions<Groups> = {},
    ): Groups {
        const leading = [requireSize("patternIndex", patternIndex)];
        if (patternIndex >= this.count)
            throw new RangeError(
                `No pattern at ${patternIndex} among ${this.count}`,
            );
        const given = out && { items: out.groups, offsets: out.offsets };
        const { items, offsets } = this.pack(
            "regexExtract",
            haystacks,
            leading,
            this.SizeArray,
            4,
            given,
            stream,
        );
        return { groups: items, offsets };
    }
}

export interface SubdocumentsSettings {
    /** The grammar of every document, `json` by default. */
    format?: "json" | "xml";
}

/** JSONPath or XPath queries, evaluated in one walk over each document. */
export abstract class SubdocumentsVerbs extends Engine {
    /**
     *  @param paths - RFC 9535 JSONPath queries, or for XML, XPath 1.0 location paths along
     *      forward axes, a malformed one throwing a `SyntaxError` with its index
     */
    protected constructor(
        runtime: EngineRuntime,
        paths: StringsTape,
        { format = "json" }: SubdocumentsSettings,
    ) {
        super(
            runtime,
            "subdocuments",
            paths,
            "Path",
            choose("format", format, ["json", "xml"]),
            0,
        );
    }

    /** Marks which documents hold a node some path selects, one bit each, eight to a byte, the
     *  lowest first. */
    contains(
        documents: StringsTape,
        options: CallOptions<Uint8Array> = {},
    ): Uint8Array {
        return this.marks("subdocumentsContains", documents, options);
    }

    /** Counts the selected nodes of each document, once per path selecting them. */
    counts(
        documents: StringsTape,
        options: CallOptions<SizeArray> = {},
    ): SizeArray {
        return this.tally("subdocumentsCounts", documents, options);
    }

    /** Locates every selected node by the bytes it spans. An `out.matches` too short keeps the
     *  leading rows, and the last offset is still the total. */
    search(documents: StringsTape, options: CallOptions<Matches> = {}): Matches {
        return this.locate("subdocumentsSearch", documents, options);
    }
}
