//! Multi-pattern regular expressions: one compiled pair of automata walked over many haystacks.
//!
//! File: rust/stringzilla/regex.rs
//! Author: Ash Vardanian
//! Date: October 14, 2026

use core::ffi::c_void;
use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::*;

unsafe extern "C" {
    fn sz_regex_engine_init(
        engine: *mut RegexEngine,
        patterns: *const sz_strings_view_t,
        case_sensitivity: CaseSensitivity,
        matches_budget: sz_size_t,
        malformed_index: *mut sz_size_t,
        allocator: *const c_void,
        capabilities: sz_capability_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_engine_free(engine: *mut RegexEngine, stream: sz_stream_t);
    fn sz_regex_workspace(
        engine: *const RegexEngine,
        haystacks_count: sz_size_t,
        haystacks_bytes: sz_size_t,
        workspace: *mut Workspace,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_contains(
        engine: *const RegexEngine,
        haystacks: *const sz_strings_view_t,
        contained: *mut u8,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_counts(
        engine: *const RegexEngine,
        haystacks: *const sz_strings_view_t,
        counts: *mut sz_size_t,
        counts_stride: sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_search(
        engine: *const RegexEngine,
        haystacks: *const sz_strings_view_t,
        matches: *mut Match,
        matches_capacity: sz_size_t,
        matches_offsets: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_replace(
        engine: *const RegexEngine,
        haystacks: *const sz_strings_view_t,
        replacements: *const sz_strings_view_t,
        target: *mut u8,
        target_capacity: sz_size_t,
        offsets: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_regex_extract(
        engine: *const RegexEngine,
        haystacks: *const sz_strings_view_t,
        pattern_index: sz_size_t,
        groups: *mut Match,
        groups_capacity: sz_size_t,
        groups_offsets: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
}

/// A vocabulary of RE2-syntax patterns compiled into two automata, walked over as many batches of
/// haystacks as a caller has.
///
/// Matches are leftmost-first across the union of patterns, ties going to the lower pattern index,
/// which is what Rust's `regex`, RE2 and Python's `re` report; a [`Match`] names its pattern as
/// `needle_index`. Every haystack streams through the automata once whatever the pattern count.
///
/// The fields mirror `sz_regex_engine_t` one for one and only `patterns_count` is read from Rust,
/// so the layout is load-bearing and the engine travels to C by pointer. No verb writes the engine,
/// so any number of threads or streams may run calls at once, each in its own workspace of
/// [`RegexEngine::workspace`].
///
/// # Examples
///
/// ```rust
/// use stringzilla::{
///     CaseSensitivity, DeviceBuffer, Match, RegexEngine, Stream, StringsView,
/// };
///
/// let cpu = Stream::default();
/// let engine = RegexEngine::new(&["[0-9]+", "[a-z]+"], CaseSensitivity::Cased, 0, &mut 0, &cpu).unwrap();
///
/// let documents = StringsView::from_slices(&["abc 123 de", "!"]);
/// let workspace_bytes = engine.workspace(2, 11, &cpu).unwrap().device.fastest_bytes;
/// let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
/// let (mut matches, mut offsets, mut overflow) = ([Match::default(); 4], [0usize; 3], 0usize);
/// cpu.scope(|scope| engine.search(documents, &mut matches, &mut offsets, &mut overflow, &mut workspace, scope)).unwrap();
/// assert_eq!(offsets, [0, 3, 3]);
/// assert_eq!((matches[1].needle_index, matches[1].byte_offset, matches[1].byte_length), (0, 4, 3));
/// ```
#[repr(C)]
#[allow(dead_code)] // Every member is the C side's to write; the layout is what Rust keeps.
pub struct RegexEngine<V: Vendor = CPU> {
    byte_to_class: *const u8,
    reverse_rows: *const u32,
    forward_rows: *const u32,
    forward_patterns: *const u32,
    forward_escapes: *const Byteset,
    prefixes: *const c_void,
    forward_starts: [u32; 4],
    reverse_starts: [u32; 4],
    forward_accepts_begin: u32,
    reverse_accepts_begin: u32,
    classes_count: u32,
    forward_states_count: u32,
    reverse_states_count: u32,
    patterns_count: u32,
    reverse_live: Byteset,
    positions_words: u32,
    positions_shifts_count: u32,
    positions_groups_count: u32,
    positions_ranges_count: u32,
    positions_reach: *const u64,
    positions_shifts: *const u64,
    positions_groups: *const u64,
    positions_all: *const u64,
    positions_initial: *const u64,
    positions_ascii: *const u32,
    positions_ranges: *const u32,
    nfa_states: *const c_void,
    nfa_links: *const c_void,
    nfa_states_count: u32,
    nfa_links_count: u32,
    nfa_start: u32,
    patterns_starts: *const u32,
    patterns_groups: *const u32,
    lookarounds: *const c_void,
    bodies: *const c_void,
    looks_bytes: *const u32,
    lookarounds_count: u32,
    groups_most: u32,
    bodies_begin: u32,
    captures_entries: u32,
    groups_names: sz_strings_view_t,
    case_sensitivity: CaseSensitivity,
    capability: Capabilities,
    matches_budget: usize,
    tables: EngineTables,
    vendor: PhantomData<V>,
}

// No verb writes the engine, so threads may walk it at once, each with its own workspace, and its
// blocks go back to the allocator that built them from whichever thread drops it.
unsafe impl<V: Vendor> Send for RegexEngine<V> {}
unsafe impl<V: Vendor> Sync for RegexEngine<V> {}

impl<V: Vendor> RegexEngine<V> {
    /// Compiles `patterns` with the capabilities of `stream`, on the device it names.
    ///
    /// A pattern outside the supported syntax, like a backreference, a capturing group inside a
    /// lookaround or an inline `(?i)`, is refused with [`Status::InvalidSyntax`], its index written
    /// into `malformed_index`; case folding is the engine-wide `case_sensitivity` instead.
    ///
    /// `matches_budget` is read by a device kernel alone: the candidate starts one segment of a
    /// device call may mark before every later kernel retires, zero asking for a default, so a
    /// host engine takes zero. [`RegexEngine::workspace`] sizes the workspace by it, and starts
    /// past it surface as a nonzero `overflow`.
    pub fn new<Pattern>(
        patterns: &[Pattern],
        case_sensitivity: CaseSensitivity,
        matches_budget: usize,
        malformed_index: &mut usize,
        stream: &Stream<V>,
    ) -> Result<Self>
    where
        Pattern: AsRef<[u8]>,
    {
        let mut engine = MaybeUninit::<Self>::uninit();
        unsafe {
            sz_regex_engine_init(
                engine.as_mut_ptr().cast(),
                &StringsView::from_slices(patterns).view,
                case_sensitivity,
                matches_budget,
                malformed_index,
                core::ptr::null(),
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(unsafe { engine.assume_init() })
    }

    /// Patterns the vocabulary holds, which bounds every reported `needle_index`.
    pub fn patterns_count(&self) -> usize {
        self.patterns_count as usize
    }

    /// The workspace every verb below takes for up to `haystacks_count` haystacks of
    /// `haystacks_bytes` bytes together, from those sizes alone, on the device of `stream`, which
    /// is never joined. One size serves every verb, so one workspace runs any sequence of calls.
    pub fn workspace(&self, haystacks_count: usize, haystacks_bytes: usize, stream: &Stream<V>) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            sz_regex_workspace(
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
    /// when that haystack holds a match, stopping each walk at its first match.
    ///
    /// `contained` holds at least `haystacks.len().div_ceil(8)` bytes, refused with
    /// [`Status::UnexpectedDimensions`] otherwise.
    ///
    /// `workspace` holds at least the `device.smallest_bytes` of [`RegexEngine::workspace`] for
    /// these haystacks, in a [`DeviceBuffer`] on the engine's device, and a shorter one is refused
    /// with [`Status::UnexpectedDimensions`] before anything is queued, here and by every verb
    /// below.
    /// Once the scope joins, `overflow` is zero when the call ran whole; a device call whose corpus
    /// passes the workspace or whose segment marks more starts than the engine's `matches_budget`
    /// writes how many, leaving the outputs undefined.
    /// On a device it is memory the device reaches, like `workspace`.
    pub fn contains<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        contained: &'scope mut [u8],
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if contained.len() < haystacks.len().div_ceil(8) {
            return Err(fail(Status::UnexpectedDimensions, "the output must hold a bit per haystack"));
        }
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_regex_contains(
                (self as *const Self).cast(),
                &haystacks.view,
                contained.as_mut_ptr(),
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` the count of every haystack's leftmost-first matches, one
    /// count per haystack.
    ///
    /// `counts` holds one entry per haystack, refused with [`Status::UnexpectedDimensions`]
    /// otherwise.
    pub fn counts<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        counts: &'scope mut VectorSpan<'_, usize>,
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if counts.dims() != haystacks.len() {
            return Err(fail(Status::UnexpectedDimensions, "the counts must hold one entry per haystack"));
        }
        let stride = counts.stride_bytes() as usize;
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_regex_counts(
                (self as *const Self).cast(),
                &haystacks.view,
                counts.as_mut_ptr(),
                stride,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` a report of every leftmost-first match, ascending by
    /// haystack, then by start.
    ///
    /// `matches_offsets` holds one boundary per haystack plus a final total, filled whether or not
    /// the matches fit, which sizes the next call; an empty `matches` makes the call a size query.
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
        if matches_offsets.len() < haystacks.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the offsets must hold one entry more than the haystacks"));
        }
        let capacity = matches.len();
        let output = optional_mut_ptr(matches);
        let offsets = matches_offsets.as_mut_ptr();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_regex_search(
                (self as *const Self).cast(),
                &haystacks.view,
                output,
                capacity,
                offsets,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` a rewrite of every haystack into one `target` buffer,
    /// substituting each match with its pattern's replacement.
    ///
    /// `replacements` is indexed by pattern, so it holds exactly [`RegexEngine::patterns_count`]
    /// entries; a replacement names groups as `$1`, `${1}` or `${name}`, `$0` being the whole match
    /// and `$$` one dollar. `offsets` holds one boundary per haystack plus a final total and is
    /// filled whether or not `target` held the result, which sizes the next call.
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
        if replacements.len() != self.patterns_count() || offsets.len() < haystacks.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the replacements or offsets have the wrong length"));
        }
        let capacity = target.len();
        let output = optional_mut_ptr(target);
        unsafe {
            sz_regex_replace(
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

    /// Queues on the stream of `scope` the groups of each haystack's first match of
    /// `pattern_index`, as Pandas `str.extract` reads them.
    ///
    /// A haystack with such a match gets a [`Match`] row for the whole match, `needle_index` zero,
    /// then one per group that took part, `needle_index` naming the group, so a group left out
    /// differs from an empty one; a haystack without one gets no rows. `groups_offsets` holds one
    /// boundary per haystack plus a final total, filled whether or not the rows fit, which sizes
    /// the next call; an empty `groups` makes the call a size query.
    ///
    /// ```rust
    /// use stringzilla::{
    ///     CaseSensitivity, DeviceBuffer, Match, RegexEngine, Stream, StringsView,
    /// };
    ///
    /// let cpu = Stream::default();
    /// let engine = RegexEngine::new(&["(\\d+)-(\\d+)"], CaseSensitivity::Cased, 0, &mut 0, &cpu).unwrap();
    ///
    /// let documents = StringsView::from_slices(&["a 12-34", "none"]);
    /// let workspace_bytes = engine.workspace(2, 11, &cpu).unwrap().device.fastest_bytes;
    /// let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
    /// let (mut groups, mut offsets, mut overflow) = ([Match::default(); 3], [0usize; 3], 0usize);
    /// cpu.scope(|scope| engine.extract(documents, 0, &mut groups, &mut offsets, &mut overflow, &mut workspace, scope))
    ///     .unwrap();
    /// assert_eq!(offsets, [0, 3, 3]);
    /// assert_eq!((groups[2].needle_index, groups[2].byte_offset, groups[2].byte_length), (2, 5, 2));
    /// ```
    pub fn extract<'scope>(
        &'scope self,
        haystacks: StringsView<'scope>,
        pattern_index: usize,
        groups: &'scope mut [Match],
        groups_offsets: &'scope mut [usize],
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if pattern_index >= self.patterns_count() || groups_offsets.len() < haystacks.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the pattern index or offsets do not match the call"));
        }
        let capacity = groups.len();
        let output = optional_mut_ptr(groups);
        let offsets = groups_offsets.as_mut_ptr();
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_regex_extract(
                (self as *const Self).cast(),
                &haystacks.view,
                pattern_index,
                output,
                capacity,
                offsets,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl<V: Vendor> Drop for RegexEngine<V> {
    fn drop(&mut self) {
        unsafe { sz_regex_engine_free((self as *mut Self).cast(), core::ptr::null_mut()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::status_of;

    #[test]
    fn malformed_patterns_are_refused_by_index() {
        let mut malformed = usize::MAX;
        let refused =
            RegexEngine::new(&["[a-z]+", "(?=("], CaseSensitivity::Cased, 0, &mut malformed, &Stream::default());
        assert_eq!((status_of(refused), malformed), (Some(Status::InvalidSyntax), 1));
    }
}
