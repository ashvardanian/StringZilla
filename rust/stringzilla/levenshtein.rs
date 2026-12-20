//! Cross-product Levenshtein edit distances over a batch of prepared queries.
//!
//! File: rust/stringzilla/levenshtein.rs
//! Author: Ash Vardanian
//! Date: September 24, 2026

use core::ffi::c_void;
use core::mem::MaybeUninit;

use super::*;

/// Which symbols a batch counts, since the alphabet picks the transpose and the mask layout alike.
///
/// Corresponds to `sz_levenshtein_symbol_t` in the C API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevenshteinSymbol {
    /// Every byte is its own symbol, and a distance counts bytes.
    Bytes = 0,
    /// Every UTF-8 rune is one symbol, each maximal ill-formed subpart decoding to one `U+FFFD`.
    Runes = 1,
}

/// A batch of prepared queries, scored against as many batches of candidates as a caller has.
///
/// Myers' bit-parallel masks are built once per batch and reused by every round, so the preparation
/// a one-shot distance repeats per pair is paid here exactly once. Construction also fixes the
/// capability and, on a GPU, the launch geometry.
///
/// The fields mirror `sz_levenshtein_engine_t` one for one and only `count`, `symbol` and
/// `capability` are read from Rust, so the layout is load-bearing and the engine travels to C by
/// pointer. No round writes the engine, so every verb below takes `&self`, and threads may share
/// it, each scoring with a workspace of its own.
///
/// # Examples
///
/// ```rust
/// use stringzilla::{
///     Capabilities, DeviceAllocator, DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, Stream,
///     StringsView,
/// };
///
/// let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
/// let engine = LevenshteinEngine::new(&["kitten", "saturday"], LevenshteinSymbol::Bytes, &cpu).unwrap();
/// let candidates = StringsView::from_slices(&["sitting", "sunday"]);
/// let bytes = engine.distances_workspace(candidates.len(), "sittingsunday".len(), &cpu).unwrap().device.fastest_bytes;
/// let mut workspace = DeviceBuffer::<u8>::new_in(bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
///
/// // A `[queries, candidates]` block.
/// let mut storage = [0usize; 4];
/// let mut distances = MatrixSpan::from_slice(&mut storage, [2, 2]).unwrap();
/// cpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, &mut workspace)).unwrap();
/// assert_eq!(storage, [3, 6, 6, 3]); // kitten vs sitting, saturday vs sunday
///
/// // A candidate past a bound of 1 reports exactly 2.
/// let mut distances = MatrixSpan::from_slice(&mut storage, [2, 2]).unwrap();
/// cpu.scope(|scope| engine.distances(scope, candidates, None, None, Some(1), &mut distances, &mut workspace)).unwrap();
/// assert_eq!(storage, [2, 2, 2, 2]);
/// ```
#[repr(C)]
#[allow(dead_code)] // Every member is the C side's to write; the layout is what Rust keeps.
pub struct LevenshteinEngine {
    masks: *const u64,
    masks_offsets: *const usize,
    symbol_to_class: *const c_void,
    lengths: *const u32,
    count: usize,
    symbol: LevenshteinSymbol,
    capability: Capabilities,
    allocator: sz_allocator_t,
    memory: *mut c_void,
    memory_bytes: usize,
    memory_device: *mut c_void,
}

// No round writes the engine, so threads may score it at once, each with its own workspace, and its
// blocks go back to the allocator that built them from whichever thread drops it.
unsafe impl Send for LevenshteinEngine {}
unsafe impl Sync for LevenshteinEngine {}

impl LevenshteinEngine {
    /// Prepares `queries` with the capabilities of `stream`, like [`Capabilities::enabled_cpu`] or
    /// a GPU's [`Capabilities::enabled_cuda`], fixing the capability and, on a GPU, the launch
    /// geometry once for every round that follows, on the device `stream` names, which it may join.
    ///
    /// The queries themselves are read on the host, so they need no device residency; everything
    /// the engine builds from them does. Ice Lake answers a [`LevenshteinSymbol::Runes`] batch
    /// through its Skylake kernel, because Ice Lake's byte lanes have no rune arm.
    pub fn new<Query>(queries: &[Query], symbol: LevenshteinSymbol, stream: &Stream) -> Result<Self, Status>
    where
        Query: AsRef<[u8]>,
    {
        let mut engine = MaybeUninit::<Self>::uninit();
        unsafe {
            sz_levenshtein_engine_init(
                engine.as_mut_ptr(),
                &StringsView::from_slices(queries).view,
                symbol,
                stream.capabilities().bits(),
                core::ptr::null(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(unsafe { engine.assume_init() })
    }

    /// Queries the batch holds, which is the first axis of every output.
    pub fn queries_count(&self) -> usize {
        self.count
    }

    /// The alphabet the batch was prepared over.
    pub fn symbol(&self) -> LevenshteinSymbol {
        self.symbol
    }

    /// The workspace [`LevenshteinEngine::distances`] takes for up to `candidates_count`
    /// candidates of `candidates_bytes` bytes together, from those sizes alone, on the device of
    /// `stream`, which is never joined. A GPU engine ignores `candidates_bytes`.
    pub fn distances_workspace(
        &self,
        candidates_count: usize,
        candidates_bytes: usize,
        stream: &Stream,
    ) -> Result<Workspace, Status> {
        let mut workspace = Workspace::default();
        unsafe {
            sz_levenshtein_distances_workspace(
                self,
                candidates_count,
                candidates_bytes,
                &mut workspace,
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Queues on the stream of `scope` the edit distances from every prepared query to every
    /// candidate, on the capability the constructor fixed.
    ///
    /// `distances` is a `[queries, candidates]` block, query `q` against candidate `c` landing at
    /// its entry `[q, c]`, and any other shape is refused with [`Status::UnexpectedDimensions`].
    /// `workspace` holds at least the `device.smallest_bytes` of
    /// [`LevenshteinEngine::distances_workspace`] for these candidates, in a [`DeviceBuffer`] on
    /// the engine's device, and a shorter one is refused with [`Status::UnexpectedDimensions`]
    /// before anything is queued.
    ///
    /// `symbol_counts` holds each candidate's exact length in the engine's symbols, as
    /// [`utf8_count`](StringsView::utf8_count) counts runes, which a host sweep trusts, so a wrong
    /// one yields a wrong distance, as against an empty query, whose distance is that count.
    /// `order` holds a permutation of the candidate indices to visit them in, grouping similar
    /// lengths so a host sweep runs shorter, and changes no distance. A GPU engine reads neither,
    /// and `None` lets the round count and order them itself; one whose length is not the
    /// candidates' count, or an index past them, is refused with [`Status::UnexpectedDimensions`].
    ///
    /// A `bound` of `Some(limit)` keeps a distance exact up to `limit` and reports `limit + 1` for
    /// every candidate past it, on every backend, which lets a round stop early. `None` keeps every
    /// distance exact.
    ///
    /// A stream of another group than the engine's is refused with
    /// [`Status::DeviceCodeMismatch`].
    #[allow(clippy::too_many_arguments)]
    pub fn distances<'scope>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        candidates: StringsView<'scope>,
        symbol_counts: Option<&'scope [usize]>,
        order: Option<&'scope [usize]>,
        bound: Option<usize>,
        distances: &'scope mut MatrixSpan<'_, usize>,
        workspace: impl StreamWrite<'scope, u8>,
    ) -> Result<(), Status> {
        let stream = scope.stream_for(self.capability)?;
        let (scratch, scratch_bytes) = workspace.as_raw_mut(stream)?;
        let count = candidates.len();
        if distances.shape() != [self.count, count]
            || symbol_counts.is_some_and(|counts| counts.len() != count)
            || order.is_some_and(|order| order.len() != count || order.iter().any(|&index| index >= count))
        {
            return Err(Status::UnexpectedDimensions);
        }
        unsafe {
            sz_levenshtein_distances(
                self,
                &candidates.view,
                symbol_counts.map_or(core::ptr::null(), <[usize]>::as_ptr),
                order.map_or(core::ptr::null(), <[usize]>::as_ptr),
                bound.unwrap_or(usize::MAX),
                distances.as_mut_ptr(),
                distances.stride_bytes(0) as usize,
                scratch.cast(),
                scratch_bytes,
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl Drop for LevenshteinEngine {
    fn drop(&mut self) {
        unsafe { sz_levenshtein_engine_free(self as *mut Self, core::ptr::null_mut()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate within the bound or at it is exact, one past it reports the bound plus one, and
    /// a host workspace off the default alignment is refused.
    #[test]
    fn bound_clips_distances_past_it() {
        extern crate alloc;

        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &cpu).unwrap();
        let candidates = StringsView::from_slices(&["kitten", "mitten", "mittens", "sitting"]);
        let bytes = engine.distances_workspace(candidates.len(), 26, &cpu).unwrap().device.fastest_bytes;
        let mut host = alloc::vec::Vec::new_in(PinnedAllocator::new(&cpu).unwrap());
        host.resize(bytes + 8, 0u8);
        let mut storage = [0usize; 4];
        let mut distances = MatrixSpan::from_slice(&mut storage, [1, 4]).unwrap();
        let shifted = &mut host[8..];
        let refused = cpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, shifted));
        assert_eq!(refused, Err(Status::Misaligned));
        let aligned = &mut host[..bytes];
        cpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, aligned)).unwrap();
        assert_eq!(storage, [0, 1, 2, 3]);
        let mut workspace = DeviceBuffer::<u8>::new_in(bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
        let mut distances_for = |bound: Option<usize>| {
            let mut storage = [0usize; 4];
            let mut distances = MatrixSpan::from_slice(&mut storage, [1, 4]).unwrap();
            cpu.scope(|scope| engine.distances(scope, candidates, None, None, bound, &mut distances, &mut workspace))
                .unwrap();
            storage
        };
        let exact = [0, 1, 2, 3];
        assert_eq!(distances_for(None), exact);
        assert_eq!(distances_for(Some(usize::MAX)), exact);
        assert_eq!(distances_for(Some(3)), exact);
        assert_eq!(distances_for(Some(2)), exact);
        assert_eq!(distances_for(Some(1)), [0, 1, 2, 2]);
        assert_eq!(distances_for(Some(0)), [0, 1, 1, 1]);
    }

    /// A window into a wider block fills its own entries and leaves the rest untouched.
    #[test]
    fn distances_fill_a_window_of_a_wider_block() {
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let engine = LevenshteinEngine::new(&["kitten", "saturday"], LevenshteinSymbol::Bytes, &cpu).unwrap();
        let candidates = StringsView::from_slices(&["sitting", "sunday"]);
        let workspace_bytes = engine.distances_workspace(2, 13, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new_in(workspace_bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
        let entry_bytes = size_of::<usize>() as isize;
        let mut storage = [usize::MAX; 6];
        let mut distances =
            MatrixSpan::from_slice_strided(&mut storage, [2, 2], [3 * entry_bytes, entry_bytes]).unwrap();
        cpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, &mut workspace))
            .unwrap();
        assert_eq!(storage, [3, 6, usize::MAX, 6, 3, usize::MAX]);
    }
}
