//! Path queries: RFC 9535 JSONPath over JSON and XPath over XML.
//!
//! One compiled engine walks over many documents.
//!
//! File: rust/stringzilla/subdocuments.rs
//! Author: Ash Vardanian
//! Date: October 14, 2026

use core::ffi::{c_char, c_void};
use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit};

use super::*;

unsafe extern "C" {
    fn sz_subdocuments_engine_init(
        engine: *mut SubdocumentsEngine,
        paths: *const sz_strings_view_t,
        format: SubdocumentsFormat,
        options: u32,
        malformed_index: *mut sz_size_t,
        allocator: *const c_void,
        capabilities: sz_capability_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_subdocuments_engine_free(engine: *mut SubdocumentsEngine, stream: sz_stream_t);
    fn sz_subdocuments_workspace(
        engine: *const SubdocumentsEngine,
        documents_count: sz_size_t,
        documents_bytes: sz_size_t,
        workspace: *mut Workspace,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_subdocuments_contains(
        engine: *const SubdocumentsEngine,
        documents: *const sz_strings_view_t,
        contained: *mut u8,
        malformed_index: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_subdocuments_counts(
        engine: *const SubdocumentsEngine,
        documents: *const sz_strings_view_t,
        counts: *mut sz_size_t,
        counts_stride: sz_size_t,
        malformed_index: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
    fn sz_subdocuments_search(
        engine: *const SubdocumentsEngine,
        documents: *const sz_strings_view_t,
        matches: *mut Match,
        matches_capacity: sz_size_t,
        matches_offsets: *mut sz_size_t,
        malformed_index: *mut sz_size_t,
        overflow: *mut sz_size_t,
        workspace: *mut c_void,
        workspace_bytes: sz_size_t,
        stream: sz_stream_t,
    ) -> sz_status_t;
}

/// The grammar of every document an engine reads, and the path language that addresses it.
///
/// Corresponds to `sz_subdocuments_format_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubdocumentsFormat {
    /// RFC 8259 documents, addressed by RFC 9535 JSONPath.
    Json = 0,
    /// XML 1.0 documents, addressed by XPath 1.0 location paths along forward axes.
    Xml = 1,
}

/// A vocabulary of paths compiled into one automaton over keys, walked over as many batches of
/// documents as a caller has.
///
/// Every document is walked once whatever the path count, and no tree is built: a container no path
/// can enter is skipped by counting its brackets. A [`Match`] spans the selected node's exact bytes
/// inside its document, in JSON a string with its quotes, a number or literal, or a container
/// through its closing bracket, and in XML an element, an attribute's value or a text node, which a
/// caller reads in place or hands to another parser.
///
/// The fields mirror `sz_subdocuments_engine_t` one for one and only `paths_count` and `format` are
/// read from Rust, so the layout is load-bearing and the engine travels to C by pointer. The regex
/// engine of `match()` and `search()` filters is embedded by value and freed by the C side, hence
/// `ManuallyDrop`. No verb writes the engine, so every verb takes `&self` and any number of threads
/// or streams may run calls at once, each in its own workspace, sized by
/// [`SubdocumentsEngine::workspace`].
///
/// # Examples
///
/// ```rust
/// use stringzilla::{
///     DeviceBuffer, Match, Stream, StringsView, SubdocumentsEngine, SubdocumentsFormat,
/// };
///
/// let cpu = Stream::default();
/// let paths = ["$.store.book[?@.price < 10].title"];
/// let engine = SubdocumentsEngine::new(&paths, SubdocumentsFormat::Json, &mut 0, &cpu).unwrap();
///
/// let document = r#"{"store": {"book": [{"title": "A", "price": 8}, {"title": "B", "price": 12}]}}"#;
/// let documents = [document];
/// let documents = StringsView::from_slices(&documents);
/// let workspace_bytes = engine.workspace(1, document.len(), &cpu).unwrap().device.fastest_bytes;
/// let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
/// let (mut matches, mut offsets) = ([Match::default(); 4], [0usize; 2]);
/// let (mut malformed_index, mut overflow) = (0usize, 0usize);
/// cpu.scope(|scope| {
///     engine.search(documents, &mut matches, &mut offsets, &mut malformed_index, &mut overflow, &mut workspace, scope)
/// })
/// .unwrap();
/// assert_eq!((offsets[1], malformed_index, overflow), (1, 1, 0));
/// let title = &matches[0];
/// assert_eq!(&document[title.byte_offset..title.byte_offset + title.byte_length], "\"A\"");
/// ```
#[repr(C)]
#[allow(dead_code)] // Every member is the C side's to write; the layout is what Rust keeps.
pub struct SubdocumentsEngine<V: Vendor = CPU> {
    names_data: *const c_char,
    names_offsets: *const u32,
    names_slots: *const u32,
    names_steps: *const u64,
    wildcard_steps: *const u64,
    descendant_steps: *const u64,
    relative_steps: *const u64,
    attribute_steps: *const u64,
    text_steps: *const u64,
    filter_steps: *const u64,
    filters_roots: *const u64,
    filters: *const c_void,
    instructions: *const c_void,
    strings_data: *const c_char,
    final_steps: *const u64,
    root_steps: *const u64,
    holder_steps: *const u64,
    slices: *const c_void,
    slices_offsets: *const u32,
    steps_paths: *const u32,
    steps_count: u32,
    words_count: u32,
    names_slots_count: u32,
    paths_count: u32,
    filters_count: u32,
    regex: ManuallyDrop<RegexEngine<V>>,
    format: SubdocumentsFormat,
    options: u32,
    capability: Capabilities,
    tables: EngineTables,
    vendor: PhantomData<V>,
}

// No verb writes the engine, so threads may walk it at once, each with its own workspace, and its
// blocks go back to the allocator that built them from whichever thread drops it.
unsafe impl<V: Vendor> Send for SubdocumentsEngine<V> {}
unsafe impl<V: Vendor> Sync for SubdocumentsEngine<V> {}

impl<V: Vendor> SubdocumentsEngine<V> {
    /// Compiles `paths` for `format` with the capabilities of `stream`, on the device it names.
    ///
    /// JSON paths follow RFC 9535, filters and their functions included, and XML paths follow
    /// XPath 1.0 along forward axes. A path that breaks its grammar, or that no single walk can
    /// evaluate, like an absolute query inside a filter, is refused with
    /// [`Status::InvalidSyntax`], its index written into `malformed_index`.
    pub fn new<Path>(
        paths: &[Path],
        format: SubdocumentsFormat,
        malformed_index: &mut usize,
        stream: &Stream<V>,
    ) -> Result<Self>
    where
        Path: AsRef<[u8]>,
    {
        let mut engine = MaybeUninit::<Self>::uninit();
        unsafe {
            sz_subdocuments_engine_init(
                engine.as_mut_ptr().cast(),
                &StringsView::from_slices(paths).view,
                format,
                0, // `sz_subdocuments_options_none_k`
                malformed_index,
                core::ptr::null(),
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(unsafe { engine.assume_init() })
    }

    /// Paths the vocabulary holds, which bounds every reported `needle_index`.
    pub fn paths_count(&self) -> usize {
        self.paths_count as usize
    }

    /// The grammar every document of every verb follows.
    pub fn format(&self) -> SubdocumentsFormat {
        self.format
    }

    /// The workspace every verb below takes for up to `documents_count` documents of
    /// `documents_bytes` bytes together, from those sizes alone, on the device `stream` names,
    /// which is never joined. One size serves every verb, so one workspace runs any sequence of
    /// calls. The fastest walks every document whole; any size from the smallest walks what fits
    /// and counts the documents nesting deeper than it seats in `overflow`. On a device, which
    /// documents count as overflow at such a size can differ between calls.
    pub fn workspace(&self, documents_count: usize, documents_bytes: usize, stream: &Stream<V>) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            sz_subdocuments_workspace(
                (self as *const Self).cast(),
                documents_count,
                documents_bytes,
                &mut workspace,
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Queues on the stream of `scope` one bit per document, eight to a byte and lowest first, set
    /// when some path selects a node of that document.
    ///
    /// `contained` holds at least `documents.len().div_ceil(8)` bytes, refused with
    /// [`Status::UnexpectedDimensions`] otherwise. `malformed_index`, `overflow` and `workspace`
    /// are as [`SubdocumentsEngine::counts`] takes them.
    pub fn contains<'scope>(
        &'scope self,
        documents: StringsView<'scope>,
        contained: &'scope mut [u8],
        malformed_index: &'scope mut usize,
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if contained.len() < documents.len().div_ceil(8) {
            return Err(fail(Status::UnexpectedDimensions, "the output must hold a bit per document"));
        }
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_subdocuments_contains(
                (self as *const Self).cast(),
                &documents.view,
                contained.as_mut_ptr(),
                malformed_index,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` the count of every document's nodes that some path selects,
    /// once per path, one count per document.
    ///
    /// `counts` holds one entry per document, refused with [`Status::UnexpectedDimensions`]
    /// otherwise. `workspace` holds at least the `device.smallest_bytes` of
    /// [`SubdocumentsEngine::workspace`] for these documents, in memory the engine's device
    /// reaches. Once the scope joins, `malformed_index` names the first malformed document, or is
    /// the documents' count when none is, and `overflow` is zero when the call ran whole; a call
    /// whose documents nest deeper than its workspace seats counts them there and leaves their
    /// outputs undefined. A host call refuses a malformed document with [`Status::InvalidSyntax`]
    /// as well; a device one only reports it.
    pub fn counts<'scope>(
        &'scope self,
        documents: StringsView<'scope>,
        counts: &'scope mut VectorSpan<'_, usize>,
        malformed_index: &'scope mut usize,
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if counts.dims() != documents.len() {
            return Err(fail(Status::UnexpectedDimensions, "the counts must hold one entry per document"));
        }
        let stride = counts.stride_bytes() as usize;
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_subdocuments_counts(
                (self as *const Self).cast(),
                &documents.view,
                counts.as_mut_ptr(),
                stride,
                malformed_index,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }

    /// Queues on the stream of `scope` a report of every node of every document that some path
    /// selects, by document, then by start offset, then by path, so a container precedes what it
    /// holds.
    ///
    /// `matches_offsets` holds one boundary per document plus a final total, and is filled whether
    /// or not the matches fit, which is what sizes the next call; an empty `matches` makes the call
    /// a pure size query. `malformed_index`, `overflow` and `workspace` are as
    /// [`SubdocumentsEngine::counts`] takes them.
    pub fn search<'scope>(
        &'scope self,
        documents: StringsView<'scope>,
        matches: &'scope mut [Match],
        matches_offsets: &'scope mut [usize],
        malformed_index: &'scope mut usize,
        overflow: &'scope mut usize,
        workspace: impl StreamWrite<'scope, u8, V>,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()> {
        let stream = scope.stream();
        if matches_offsets.len() < documents.len() + 1 {
            return Err(fail(Status::UnexpectedDimensions, "the offsets must hold one entry more than the documents"));
        }
        let capacity = matches.len();
        let output = optional_mut_ptr(matches);
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        unsafe {
            sz_subdocuments_search(
                (self as *const Self).cast(),
                &documents.view,
                output,
                capacity,
                matches_offsets.as_mut_ptr(),
                malformed_index,
                overflow,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl<V: Vendor> Drop for SubdocumentsEngine<V> {
    fn drop(&mut self) {
        unsafe { sz_subdocuments_engine_free((self as *mut Self).cast(), core::ptr::null_mut()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::status_of;

    #[test]
    fn malformed_paths_are_refused_by_index() {
        let mut malformed = usize::MAX;
        let refused =
            SubdocumentsEngine::new(&["$.id", "$["], SubdocumentsFormat::Json, &mut malformed, &Stream::default());
        assert_eq!((status_of(refused), malformed), (Some(Status::InvalidSyntax), 1));
    }
}
