//! Multi-pattern substring search: one compiled Aho-Corasick automaton walked over many haystacks.
//!
//! File: rust/stringzilla/substrings.rs
//! Author: Ash Vardanian
//! Date: September 24, 2026

use core::ffi::c_void;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::*;

/// The `hot_states` argument's "size the hot tier yourself" value, so zero stays a
/// real all-cold request.
pub const SUBSTRINGS_HOT_STATES_AUTO: usize = usize::MAX;

/// The `matches_budget` argument's "let the tier choose" value; a host tier reads no budget at all.
pub const SUBSTRINGS_MATCHES_BUDGET_AUTO: usize = 0;

/// Whether a vocabulary matches needles byte-for-byte, or folds both sides to a shared case first.
///
/// Corresponds to `sz_case_sensitivity_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseSensitivity {
    /// Byte-exact matching; needles may be arbitrary bytes, including malformed UTF-8.
    Cased = 0,
    /// Full Unicode case folding as `CaseFolding.txt` defines it; a malformed byte of a needle or a
    /// haystack equals only the same malformed byte.
    Uncased = 1,
}

/// How matches that share bytes resolve: reported in full, or thinned to a leftmost run.
///
/// The policy sizes the round's workspace, so it is fixed at construction rather than travelling
/// per call, and one engine runs exactly one of the three.
///
/// Corresponds to `sz_substrings_overlap_policy_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubstringsOverlapPolicy {
    /// Every match of every needle, including ones that share bytes and ones nested in others.
    Overlapping = 0,
    /// Matches sharing no bytes: earliest start, then longest span, then lower needle index.
    LeftmostLongest = 1,
    /// Matches sharing no bytes: earliest start, then lower needle index, however long the rival.
    LeftmostFirst = 2,
}

/// One reported match, locating it by haystack, by needle, and by byte span.
///
/// Under case folding a needle's own byte length is not the length of every match - needle `k`
/// matches both the 1-byte `k` and the 3-byte Kelvin sign `U+212A` - so the span travels per match.
///
/// Corresponds to `sz_match_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Match {
    /// Which haystack of the sequence this match was found in.
    pub haystack_index: usize,
    /// Which needle of the vocabulary matched.
    pub needle_index: usize,
    /// Where the match starts inside that haystack, in its own bytes.
    pub byte_offset: usize,
    /// Haystack bytes the match spans, which folding can make differ from the needle's own length.
    pub byte_length: usize,
}

/// BM25's continuous parameters.
///
/// There is no correct default for the corpus mean, so there is no `Default`: reach for
/// [`SubstringsBM25::normalized`] or [`SubstringsBM25::unnormalized`], which name the two
/// configurations that exist. A positive `length_normalization` beside a non-positive
/// `average_document_length` is refused, since it would divide by a mean that is not there.
///
/// Corresponds to `sz_substrings_bm25_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubstringsBM25 {
    /// The literature's `k1`: how slowly repeated occurrences stop adding score; 1.2 is customary.
    pub term_frequency_saturation: f32,
    /// The literature's `b`, in `[0, 1]`: 0 ignores document length, 1 normalizes it fully.
    pub length_normalization: f32,
    /// The corpus-wide mean document length, in the unit of the lengths scored; read only when
    /// `length_normalization` is positive.
    pub average_document_length: f32,
}

impl SubstringsBM25 {
    /// Classic BM25 with the literature's customary `k1 = 1.2` and `b = 0.75`, normalized against a
    /// corpus whose mean document length is `average_document_length`, in the unit the per-document
    /// lengths use.
    pub const fn normalized(average_document_length: f32) -> Self {
        Self { term_frequency_saturation: 1.2, length_normalization: 0.75, average_document_length }
    }

    /// BM25 with length normalization switched off, for a corpus whose mean length is unknown or
    /// whose documents are uniform enough not to need it; the per-document lengths then go unread.
    pub const fn unnormalized() -> Self {
        Self { term_frequency_saturation: 1.2, length_normalization: 0.0, average_document_length: 0.0 }
    }
}

/// A vocabulary compiled into one automaton, walked over as many batches of haystacks as
/// a caller has.
///
/// Building the automaton is the expensive half and every verb below reuses it, so one long-lived
/// engine amortizes that across every later batch: a dictionary of thousands of terms costs one
/// pass over a haystack rather than thousands.
///
/// The fields mirror `sz_substrings_engine_t` one for one and only `needles_count` and
/// `overlap_policy` are read from Rust, so the layout is load-bearing and the engine travels to C
/// by pointer. No round writes the engine, so every verb below takes `&self`, and threads may share
/// it, each walking with a workspace of its own.
///
/// # Examples
///
/// ```rust
/// use stringzilla::{
///     CaseSensitivity, DeviceBuffer, Stream, StringsView, SubstringsEngine, SubstringsOverlapPolicy,
///     VectorSpan, SUBSTRINGS_HOT_STATES_AUTO, SUBSTRINGS_MATCHES_BUDGET_AUTO,
/// };
///
/// let cpu = Stream::default();
/// let engine = SubstringsEngine::new(
///     &["cat", "catalog"],
///     CaseSensitivity::Cased,
///     SubstringsOverlapPolicy::Overlapping,
///     SUBSTRINGS_HOT_STATES_AUTO,
///     SUBSTRINGS_MATCHES_BUDGET_AUTO,
///     0,
///     &cpu,
/// )
/// .unwrap();
///
/// let documents = StringsView::from_slices(&["a catalog of cats", "nothing here"]);
/// let workspace_bytes = engine.workspace(documents.len(), 29, &cpu).unwrap().device.fastest_bytes;
/// let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
/// let mut storage = [0usize; 2];
/// let mut overflow = 0usize;
/// let mut counts = VectorSpan::from_slice(&mut storage).unwrap();
/// cpu.scope(|scope| engine.counts(documents, &mut counts, &mut overflow, &mut workspace, scope)).unwrap();
/// assert_eq!(storage, [3, 0]); // "catalog", the "cat" inside it, and the "cat" of "cats"
/// assert_eq!(overflow, 0);
/// ```
#[repr(C)]
#[allow(dead_code)] // Every member is the C side's to write; the layout is what Rust keeps.
pub struct SubstringsEngine<V: Vendor = CPU> {
    hot_rows: *const u32,
    byte_to_class: *const u8,
    base: *const u32,
    check: *const u32,
    fail: *const u32,
    accepts_words: *const u32,
    outputs: *const c_void,
    outputs_counts: *const u32,
    outputs_offsets: *const usize,
    slots_count: usize,
    hot_count: u32,
    classes_count: u32,
    needles_count: u32,
    max_source_match_bytes: u32,
    case_sensitivity: CaseSensitivity,
    root_live: [u64; 4],
    overlap_policy: SubstringsOverlapPolicy,
    matches_budget: usize,
    chunk_budget: usize,
    haystacks_budget: usize,
    capability: Capabilities,
    tables: EngineTables,
    vendor: PhantomData<V>,
}

// No round writes the engine, so threads may walk it at once, each with its own workspace, and its
// block goes back to the allocator that built it from whichever thread drops it.
unsafe impl<V: Vendor> Send for SubstringsEngine<V> {}
unsafe impl<V: Vendor> Sync for SubstringsEngine<V> {}

impl<V: Vendor> SubstringsEngine<V> {
    /// Compiles `needles` into an automaton the matching verbs read, with the capabilities of
    /// `stream`, on the device it names, which it may join.
    ///
    /// An empty needle is refused rather than skipped, since it would match at every position
    /// and dropping it would shift every later needle's reported index. `hot_states` is the
    /// count kept in the dense hot rows, or [`SUBSTRINGS_HOT_STATES_AUTO`] to fill a fixed byte
    /// budget instead.
    ///
    /// The budgets are read by a device kernel alone, so a host engine takes
    /// [`SUBSTRINGS_MATCHES_BUDGET_AUTO`] and zero and walks straight into the caller's output.
    /// `matches_budget` is what a device round may emit before any cover and before every later
    /// kernel retires, and `haystacks_budget` how many haystacks it may carry, zero asking for a
    /// default; [`SubstringsEngine::workspace`] sizes the workspace for both, a round carrying
    /// more haystacks is refused, and matches past the budget surface as a nonzero `overflow`.
    pub fn new<Needle>(
        needles: &[Needle],
        case_sensitivity: CaseSensitivity,
        overlap_policy: SubstringsOverlapPolicy,
        hot_states: usize,
        matches_budget: usize,
        haystacks_budget: usize,
        stream: &Stream<V>,
    ) -> Result<Self>
    where
        Needle: AsRef<[u8]>,
    {
        let mut engine = MaybeUninit::<Self>::uninit();
        unsafe {
            sz_substrings_engine_init(
                engine.as_mut_ptr().cast(),
                &StringsView::from_slices(needles).view,
                case_sensitivity,
                overlap_policy,
                hot_states,
                matches_budget,
                haystacks_budget,
                core::ptr::null(),
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(unsafe { engine.assume_init() })
    }

    /// Needles the vocabulary holds, which bounds every reported `needle_index`.
    pub fn needles_count(&self) -> usize {
        self.needles_count as usize
    }

    /// The cover every round runs, fixed at construction.
    pub fn overlap_policy(&self) -> SubstringsOverlapPolicy {
        self.overlap_policy
    }

    /// The workspace every verb below takes for up to `haystacks_count` haystacks of
    /// `haystacks_bytes` bytes together, from those sizes alone, on the device of `stream`, which
    /// is never joined. One size serves every verb, so one workspace runs any sequence of rounds.
    pub fn workspace(&self, haystacks_count: usize, haystacks_bytes: usize, stream: &Stream<V>) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            sz_substrings_workspace(
                (self as *const Self).cast(),
                haystacks_count,
                haystacks_bytes,
                &mut workspace,
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Queues on the stream of `scope` one bit per haystack, eight to a byte and lowest first, set
    /// when that haystack holds some needle.
    ///
    /// `contained` holds at least `haystacks.len().div_ceil(8)` bytes, refused with
    /// [`Status::UnexpectedDimensions`] otherwise.
    ///
    /// `workspace` holds at least the `device.smallest_bytes` of [`SubstringsEngine::workspace`]
    /// for these haystacks, in a [`DeviceBuffer`] on the engine's device, and a shorter one is
    /// refused with [`Status::UnexpectedDimensions`] before anything is queued, here and by every
    /// verb below.
    pub fn contains<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        contained: &'scope mut [u8],
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        if contained.len() < haystacks.len().div_ceil(8) {
            return Err(fail(Status::UnexpectedDimensions, "the output must hold a bit per haystack"));
        }
        unsafe {
            sz_substrings_contains(
                (self as *const Self).cast(),
                &haystacks.view,
                contained.as_mut_ptr(),
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` the count of every needle's matches in every haystack, one
    /// count per haystack.
    ///
    /// `counts` holds one entry per haystack, refused with [`Status::UnexpectedDimensions`]
    /// otherwise, so a strided span writes one column of a `[haystacks, vocabularies]` feature
    /// matrix.
    ///
    /// Once the scope joins, `overflow` holds the matches a device round found past the engine's
    /// `matches_budget`, before any cover, and zero when every match fit; a nonzero one leaves
    /// `counts` undefined, here and in the offsets of [`SubstringsEngine::search`] and
    /// [`SubstringsEngine::replace`]. A host round has no budget and always writes zero. On a
    /// device it is memory the device reaches, like `workspace`.
    pub fn counts<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        counts: &'scope mut VectorSpan<'_, usize>,
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        if counts.dims() != haystacks.len() {
            return Err(fail(Status::UnexpectedDimensions, "the counts must hold one entry per haystack"));
        }
        unsafe {
            sz_substrings_counts(
                (self as *const Self).cast(),
                &haystacks.view,
                counts.as_mut_ptr(),
                counts.stride_bytes() as usize,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` a report of every match of every needle in every haystack,
    /// ascending by haystack.
    ///
    /// `matches_offsets` holds one boundary per haystack plus a final total after the cover, filled
    /// whether or not the matches fit, which is what sizes the next call, and undefined when
    /// `overflow` is not zero, as [`SubstringsEngine::counts`] writes it. A capacity too small is
    /// not an error: the first `matches.len()` matches are written, so a sizing call with an empty
    /// `matches` followed by one filling call needs no walk in between.
    pub fn search<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        matches: &'scope mut [Match],
        matches_offsets: &'scope mut [usize],
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        if matches_offsets.len() < haystacks.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the offsets must hold one entry more than the haystacks"));
        }
        let capacity = matches.len();
        unsafe {
            sz_substrings_search(
                (self as *const Self).cast(),
                &haystacks.view,
                optional_mut_ptr(matches),
                capacity,
                matches_offsets.as_mut_ptr(),
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` a rewrite of every haystack into one `target` buffer,
    /// substituting one replacement per needle.
    ///
    /// `replacements` is indexed by needle and an empty one deletes the match, so it holds exactly
    /// [`SubstringsEngine::needles_count`] entries. `offsets` holds one boundary per haystack plus
    /// a final total and is filled whether or not `target` held the result, which is what sizes the
    /// next call; a `target` too small receives the rewrite's first `target.len()` bytes rather
    /// than failing. `offsets` is undefined when `overflow` is not zero, as
    /// [`SubstringsEngine::counts`] writes it.
    ///
    /// The engine's policy must be a cover, since a substitution over matches that share bytes is
    /// not a function.
    #[allow(clippy::too_many_arguments)] // One argument per buffer the C verb reads or writes.
    pub fn replace<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        replacements: StringsView<'scope>,
        target: &'scope mut [u8],
        offsets: &'scope mut [usize],
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        if replacements.len() != self.needles_count() || offsets.len() < haystacks.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the replacements or offsets have the wrong length"));
        }
        let capacity = target.len();
        let output = optional_mut_ptr(target);
        unsafe {
            sz_substrings_replace(
                (self as *const Self).cast(),
                &haystacks.view,
                &replacements.view,
                output,
                capacity,
                offsets.as_mut_ptr(),
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` the score of every haystack against the whole vocabulary
    /// as one BM25 query, one score per haystack.
    ///
    /// The vocabulary is the query and `needle_weights` holds each needle's IDF or boost, so a
    /// many-term query over a large corpus never materializes per-term frequency rows. Term
    /// frequencies are raw overlapping counts, since a cover would suppress genuine occurrences of
    /// a needle nested in another, so the engine's own policy does not apply here.
    /// `document_lengths` is `None` to normalize by each haystack's byte length instead.
    ///
    /// `scores` holds one entry per haystack, on the same convention as
    /// [`SubstringsEngine::counts`].
    #[allow(clippy::too_many_arguments)] // One argument per buffer the C verb reads or writes.
    pub fn bm25_scores<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        document_lengths: Option<&'scope [f32]>,
        parameters: &'scope SubstringsBM25,
        needle_weights: &'scope [f32],
        scores: &'scope mut VectorSpan<'_, f32>,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        if needle_weights.len() < self.needles_count() {
            return Err(fail(Status::UnexpectedDimensions, "the weights must hold one entry per needle"));
        }
        let stream = scope.stream();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        if scores.dims() != haystacks.len() {
            return Err(fail(Status::UnexpectedDimensions, "the scores must hold one entry per haystack"));
        }
        let lengths = match document_lengths {
            Some(lengths) if lengths.len() < haystacks.len() => {
                return Err(fail(
                    Status::UnexpectedDimensions,
                    "the document lengths must hold one entry per haystack",
                ));
            }
            Some(lengths) => lengths.as_ptr(),
            None => core::ptr::null(),
        };
        unsafe {
            sz_substrings_bm25_scores(
                (self as *const Self).cast(),
                &haystacks.view,
                lengths,
                parameters as *const SubstringsBM25,
                needle_weights.as_ptr(),
                scores.as_mut_ptr(),
                scores.stride_bytes() as usize,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl<V: Vendor> Drop for SubstringsEngine<V> {
    fn drop(&mut self) {
        unsafe { sz_substrings_engine_free((self as *mut Self).cast(), core::ptr::null_mut()) };
    }
}

/// The C verbs read a null output as a pure size query, which an empty slice's dangling
/// pointer is not.
pub(crate) fn optional_mut_ptr<Element>(buffer: &mut [Element]) -> *mut Element {
    if buffer.is_empty() { core::ptr::null_mut() } else { buffer.as_mut_ptr() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::status_of;

    /// Counts fill a strided column, one entry per haystack, and refuse a column of another length.
    #[test]
    fn counts_fill_a_strided_column() {
        let cpu = Stream::default();
        let engine = SubstringsEngine::new(
            &["cat"],
            CaseSensitivity::Cased,
            SubstringsOverlapPolicy::Overlapping,
            SUBSTRINGS_HOT_STATES_AUTO,
            SUBSTRINGS_MATCHES_BUDGET_AUTO,
            0,
            &cpu,
        )
        .unwrap();
        let haystacks = StringsView::from_slices(&["cat cat", "dog", "cat"]);
        let workspace_bytes = engine.workspace(haystacks.len(), 13, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
        let mut overflow = usize::MAX;
        let mut storage = [usize::MAX; 5];
        let mut counts = VectorSpan::from_slice_strided(&mut storage, 3, 2 * size_of::<usize>() as isize).unwrap();
        cpu.scope(|scope| engine.counts(haystacks, &mut counts, &mut overflow, &mut workspace, scope)).unwrap();
        assert_eq!(storage, [2, usize::MAX, 0, usize::MAX, 1]);
        assert_eq!(overflow, 0);
        let mut counts = VectorSpan::from_slice(&mut storage[..2]).unwrap();
        assert_eq!(
            status_of(cpu.scope(|scope| engine.counts(haystacks, &mut counts, &mut overflow, &mut workspace, scope))),
            Some(Status::UnexpectedDimensions)
        );
    }

    /// A target shorter than the rewrite receives its leading bytes, while the offsets still name
    /// the whole, and a workspace shorter than the sizing verb's answer is refused.
    #[test]
    fn replace_writes_the_fitting_prefix() {
        let cpu = Stream::default();
        let engine = SubstringsEngine::new(
            &["cat"],
            CaseSensitivity::Cased,
            SubstringsOverlapPolicy::LeftmostLongest,
            SUBSTRINGS_HOT_STATES_AUTO,
            SUBSTRINGS_MATCHES_BUDGET_AUTO,
            0,
            &cpu,
        )
        .unwrap();
        let haystacks = StringsView::from_slices(&["a cat", "cat!"]);
        let replacements = StringsView::from_slices(&["tiger"]);
        let bytes = engine.workspace(haystacks.len(), 9, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new(bytes).unwrap();
        let mut overflow = usize::MAX;
        let mut offsets = [0usize; 3];
        let mut target = [0u8; 9];
        cpu.scope(|scope| {
            engine.replace(haystacks, replacements, &mut target, &mut offsets, &mut overflow, &mut workspace, scope)
        })
        .unwrap();
        assert_eq!((offsets, overflow), ([0, 7, 13], 0));
        assert_eq!(&target, b"a tigerti");
        let mut short = DeviceBuffer::<u8>::new(bytes - 1).unwrap();
        assert_eq!(
            status_of(cpu.scope(|scope| {
                engine.replace(haystacks, replacements, &mut target, &mut offsets, &mut overflow, &mut short, scope)
            })),
            Some(Status::UnexpectedDimensions)
        );
    }
}
