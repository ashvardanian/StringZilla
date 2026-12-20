//! Shared value types, status codes, capabilities and the memory GPUs read, and library
//! introspection.
//!
//! The producers report the [`Capabilities`] of the CPU or of one GPU, by its runtime's ordinal,
//! along two axes that have nothing to do with each other, plus the set dispatch uses:
//!
//! - [`Capabilities::detected_cpu`], [`Capabilities::detected_cuda`]: what the device can
//!   execute, from CPUID / `getauxval` / HWCAP on the CPU and from the runtime on a GPU
//! - [`Capabilities::compiled_cpu`], [`Capabilities::compiled_cuda`]: what this binary contains,
//!   from the build's probes
//! - [`Capabilities::enabled_cpu`], [`Capabilities::enabled_cuda`]: what dispatch uses — both axes
//!   at once, which the library clamps every CPU mask to
//!
//! ROCm and Metal have the same three. Reach for the enabled set unless you specifically mean one
//! of the raw axes. Every consumer, an engine, a [`StringsView`] conversion or an allocator, takes
//! a [`Stream`] of that mask, which names the device it queues work on: [`Stream::default`] on the
//! CPU, and on a GPU [`Stream::new`] on any device by its ordinal or [`Stream::adopt`] over a
//! vendor stream.
//!
//! File: rust/stringzilla/types.rs
//! Author: Ash Vardanian
//! Date: August 7, 2026

use core::alloc::{AllocError, Allocator, Layout};
use core::ffi::{CStr, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::ops::BitOr;
use core::ptr::NonNull;

use super::*;

#[allow(non_camel_case_types)]
pub(crate) type sz_capability_t = u64;
#[allow(non_camel_case_types)]
pub(crate) type sz_size_t = usize;
#[allow(non_camel_case_types)]
pub(crate) type sz_stream_t = *mut c_void;
#[allow(non_camel_case_types)]
pub(crate) type sz_status_t = i32;
#[allow(non_camel_case_types)]
pub(crate) type sz_bool_t = i32;
#[allow(non_camel_case_types)]
pub(crate) type sz_ordering_t = i32;

/// A simple semantic version structure.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SemVer {
    /// The major version.
    pub major: i32,
    /// The minor version.
    pub minor: i32,
    /// The patch version.
    pub patch: i32,
}

/// Why a StringZilla call failed: C's `sz_status_t`, each variant holding the header's value.
///
/// Success has no variant, being the `Ok` side of every `Result` this crate returns. A code the
/// header this crate was built from does not list reads as [`Status::Unrecognized`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Status {
    /// `sz_bad_alloc_k`: a memory allocation failed.
    BadAlloc = -10,
    /// `sz_invalid_utf8_k`: an input that must be UTF-8 is not.
    InvalidUtf8 = -12,
    /// `sz_contains_duplicates_k`: a collection of unique elements holds duplicates.
    ContainsDuplicates = -13,
    /// `sz_overflow_risk_k`: an input is too large for the integer types the algorithm counts in.
    OverflowRisk = -14,
    /// `sz_unexpected_dimensions_k`: input and output sizes contradict each other.
    UnexpectedDimensions = -15,
    /// `sz_missing_gpu_k`: no GPU device answers, so nothing can be prepared or scheduled on one.
    MissingGpu = -16,
    /// `sz_device_code_mismatch_k`: no kernel for the call, like a device engine handed to a host
    /// verb or the reverse, no GPU runtime compiled in, or a launch the device refused.
    DeviceCodeMismatch = -17,
    /// `sz_device_memory_mismatch_k`: an operand lies in memory the device cannot address.
    DeviceMemoryMismatch = -18,
    /// `sz_missing_kernel_k`: no capability in the mask the call dispatched on has its kernel.
    MissingKernel = -19,
    /// `sz_misaligned_k`: a workspace part off [`DEFAULT_ALIGNMENT`].
    Misaligned = -20,
    /// `sz_missing_library_k`: a dispatch point reached from a header-only build, which links no
    /// library.
    MissingLibrary = -22,
    /// `sz_unsupported_k`: the build leaves out the kernel's family, through
    /// `STRINGZILLA_FAMILIES`.
    Unsupported = -23,
    /// `sz_authentication_failed_k`: a tag does not match the ciphertext it accompanies.
    AuthenticationFailed = -24,
    /// `sz_invalid_syntax_k`: a pattern, path or document that breaks its grammar, or needs a
    /// construct no automaton runs.
    InvalidSyntax = -25,
    /// `sz_status_unknown_k`: a failure the C core has no specific code for.
    Unknown = -1,
    /// A code outside this list, which only a library built from another header returns.
    Unrecognized = i32::MIN,
}

impl Status {
    /// Every variant C defines, which a raw code is matched against.
    const LISTED: [Status; 15] = [
        Status::BadAlloc,
        Status::InvalidUtf8,
        Status::ContainsDuplicates,
        Status::OverflowRisk,
        Status::UnexpectedDimensions,
        Status::MissingGpu,
        Status::DeviceCodeMismatch,
        Status::DeviceMemoryMismatch,
        Status::MissingKernel,
        Status::Misaligned,
        Status::MissingLibrary,
        Status::Unsupported,
        Status::AuthenticationFailed,
        Status::InvalidSyntax,
        Status::Unknown,
    ];

    /// The variant holding a failing `code`, or [`Status::Unrecognized`] for
    /// a value C does not list.
    fn from_code(code: sz_status_t) -> Self {
        Self::LISTED.into_iter().find(|&status| status as sz_status_t == code).unwrap_or(Status::Unrecognized)
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let description = unsafe { CStr::from_ptr(sz_status_name(*self as sz_status_t)) };
        f.pad(description.to_str().map_err(|_| fmt::Error)?)
    }
}

impl core::error::Error for Status {}

/// Reads the `sz_status_t` a C call returns, matching it against [`Status`] rather than
/// transmuting, so a code the header does not list never lands in an enum it isn't a variant of.
///
/// Every status is either checked or dropped through [`StatusCode::infallible`], and a status is
/// dropped only where the call is proven to return `sz_success_k` on every path: a capability query
/// that only reads CPUID, HWCAP or the build's probes, or a CPU dispatch point called with
/// [`Capabilities::CPUS`], which the library clamps to a set always holding [`Capability::Serial`]
/// and so always picks a kernel, where every kernel of that dispatch point returns nothing but
/// `sz_success_k`.
pub(crate) trait StatusCode {
    /// `Ok(())` on success, so a method returning `Result` returns the status through `?`.
    fn check(self) -> Result<(), Status>;

    /// Drops a status the rule above proves to be `sz_success_k`.
    fn infallible(self);
}

impl StatusCode for sz_status_t {
    fn check(self) -> Result<(), Status> {
        match self {
            0 => Ok(()),
            code => Err(Status::from_code(code)),
        }
    }

    fn infallible(self) {}
}

/// Unicode normalization forms for UTF-8 normalization operations.
///
/// Corresponds to `sz_normal_form_t` in the C API.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalForm {
    /// Canonical Decomposition. Decomposes precomposed characters into base + combining marks.
    Nfd = 0,
    /// Canonical Decomposition followed by Canonical Composition. The most common Unicode form.
    Nfc = 1,
    /// Compatibility Decomposition. Decomposes ligatures and compatibility characters.
    Nfkd = 2,
    /// Compatibility Decomposition followed by Canonical Composition.
    Nfkc = 3,
    /// NFKC with full case folding and without default-ignorable codepoints, the Unicode
    /// `toNFKC_Casefold` that caseless identifiers and search keys are matched on.
    NfkcCasefold = 4,
}

/// A set of byte values, held as a 256-bit mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Byteset {
    pub(crate) bits: [u64; 4],
}

/// Represents a byte span with offset and length.
///
/// Used for matches of UTF-8 characters, substrings, or any byte-level operations.
/// Stores the byte offset from the start of the text and the length in bytes.
///
/// # Examples
///
/// ```
/// use stringzilla::IndexSpan;
///
/// let text = "Hello\nWorld";
/// let span = IndexSpan::new(5, 1);
/// assert_eq!(span.offset, 5);
/// assert_eq!(span.length, 1);
/// let matched = span.extract(text.as_bytes());
/// assert_eq!(matched, Some(&b"\n"[..]));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IndexSpan {
    /// Byte offset from the start of the text
    pub offset: usize,
    /// Length in bytes of the matched span
    pub length: usize,
}

impl IndexSpan {
    /// Creates a new IndexSpan with the given offset and length.
    #[inline]
    pub const fn new(offset: usize, length: usize) -> Self {
        Self { offset, length }
    }

    /// Returns the range of bytes covered by this span, ending at [`Self::end`].
    ///
    /// # Examples
    ///
    /// ```
    /// use stringzilla::IndexSpan;
    ///
    /// let span = IndexSpan::new(5, 3);
    /// assert_eq!(span.range(), 5..8);
    /// ```
    #[inline]
    pub const fn range(&self) -> core::ops::Range<usize> {
        self.offset..self.end()
    }

    /// Extracts the matched bytes from the source text, or `None` if the span runs past its end.
    ///
    /// # Examples
    ///
    /// ```
    /// use stringzilla::IndexSpan;
    ///
    /// let text = b"Hello World";
    /// assert_eq!(IndexSpan::new(6, 5).extract(text), Some(&b"World"[..]));
    /// assert_eq!(IndexSpan::new(6, 6).extract(text), None);
    /// ```
    #[inline]
    pub fn extract<'a>(&self, text: &'a [u8]) -> Option<&'a [u8]> {
        text.get(self.range())
    }

    /// Returns the end offset, `offset + length`, saturating at `usize::MAX`.
    ///
    /// # Examples
    ///
    /// ```
    /// use stringzilla::IndexSpan;
    ///
    /// let span = IndexSpan::new(5, 3);
    /// assert_eq!(span.end(), 8);
    /// ```
    #[inline]
    pub const fn end(&self) -> usize {
        self.offset.saturating_add(self.length)
    }
}

impl Byteset {
    /// Initializes a bit-set to an empty collection, banning all characters.
    #[inline]
    pub const fn new() -> Self {
        Self { bits: [0; 4] }
    }

    /// Initializes a bit-set to contain all ASCII characters.
    #[inline]
    pub const fn new_ascii() -> Self {
        Self { bits: [u64::MAX, u64::MAX, 0, 0] }
    }

    /// Adds a byte to the set.
    #[inline]
    pub const fn add(&mut self, byte: u8) {
        let word = (byte >> 6) as usize; // Divide by 64.
        let bit = byte & 63; // Remainder modulo 64.
        self.bits[word] |= 1 << bit;
    }

    /// Inverts the bit-set so that all set bits become unset and vice versa.
    #[inline]
    pub const fn invert(&mut self) {
        let mut word = 0;
        while word < 4 {
            self.bits[word] = !self.bits[word];
            word += 1;
        }
    }

    /// Returns a new Byteset with all bits inverted, leaving self unchanged.
    #[inline]
    pub const fn inverted(&self) -> Self {
        Self { bits: [!self.bits[0], !self.bits[1], !self.bits[2], !self.bits[3]] }
    }

    /// Constructs a Byteset from a slice of bytes.
    ///
    /// Usable in a `const`, so a hot loop can name a set instead of rebuilding one per call:
    ///
    /// ```rust
    /// use stringzilla::Byteset;
    /// const WHITESPACE: Byteset = Byteset::from_bytes(b" \t\r\n");
    /// assert_eq!(stringzilla::find_byteset("ab cd", WHITESPACE), Some(2));
    /// ```
    #[inline]
    pub const fn from_bytes(bytes: &[u8]) -> Self {
        let mut set = Self::new();
        let mut index = 0;
        while index < bytes.len() {
            set.add(bytes[index]);
            index += 1;
        }
        set
    }
}

impl Default for Byteset {
    fn default() -> Self {
        Self::new()
    }
}

impl<Source: AsRef<[u8]>> From<Source> for Byteset {
    #[inline]
    fn from(bytes: Source) -> Self {
        Self::from_bytes(bytes.as_ref())
    }
}

impl SemVer {
    /// Builds a version from its three components.
    pub const fn new(major: i32, minor: i32, patch: i32) -> Self {
        Self { major, minor, patch }
    }
}

/// Returns the semantic version information.
pub fn version() -> SemVer {
    SemVer {
        major: unsafe { sz_version_major() },
        minor: unsafe { sz_version_minor() },
        patch: unsafe { sz_version_patch() },
    }
}

/// One capability, numbered like the C `sz_cap_<capability>_k` bits: each architecture's in a run,
/// ascending by dispatch preference, with the GPU vendors' groups above bit 47.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Capability {
    /// Always: fallback.
    Serial = 1 << 0,
    /// Intel SSE4.2 + AES-NI.
    Westmere = 1 << 1,
    /// Intel SHA-NI.
    Goldmont = 1 << 2,
    /// Intel AVX2.
    Haswell = 1 << 3,
    /// Intel AVX-512.
    Skylake = 1 << 4,
    /// Intel AVX-512 VBMI2 + VAES.
    IceLake = 1 << 5,
    /// Arm NEON.
    Neon = 1 << 6,
    /// Arm NEON + AES.
    NeonAes = 1 << 7,
    /// Arm NEON + SHA-256.
    NeonSha = 1 << 8,
    /// Arm SVE.
    Sve = 1 << 9,
    /// Arm SVE2.
    Sve2 = 1 << 10,
    /// Arm SVE2 + AES.
    Sve2Aes = 1 << 11,
    /// RISC-V Vector.
    Rvv = 1 << 12,
    /// RISC-V Vector Crypto.
    RvvCrypto = 1 << 13,
    /// WASM SIMD128.
    V128 = 1 << 14,
    /// WASM Relaxed SIMD.
    V128Relaxed = 1 << 15,
    /// LoongArch LASX 256-bit SIMD.
    LoongsonAsx = 1 << 16,
    /// Power VSX 128-bit SIMD.
    PowerVsx = 1 << 17,
    /// NVIDIA: every CUDA device.
    Cuda = 1 << 48,
    /// NVIDIA: warp reductions and asynchronous shared-memory copies, from compute capability 8.0.
    Ampere = 1 << 49,
    /// NVIDIA: clusters, from compute capability 9.0.
    Hopper = 1 << 51,
    /// NVIDIA: cluster launch control, from compute capability 10.0.
    Blackwell = 1 << 52,
    /// AMD: every ROCm device.
    Rocm = 1 << 56,
    /// AMD: DPP wavefront shifts, on gfx942.
    Cdna3 = 1 << 57,
    /// AMD: the DPP wavefront shifts of `Cdna3`, on gfx950.
    Cdna4 = 1 << 58,
    /// AMD: DPP row shifts bridged by `v_permlanex16`, on gfx1250 and gfx1251.
    Cdna5 = 1 << 59,
    /// Apple: every Metal device.
    Metal = 1 << 60,
}

/// Every [`Capability`], in bit order.
const CAPABILITIES: [Capability; 27] = [
    Capability::Serial,
    Capability::Westmere,
    Capability::Goldmont,
    Capability::Haswell,
    Capability::Skylake,
    Capability::IceLake,
    Capability::Neon,
    Capability::NeonAes,
    Capability::NeonSha,
    Capability::Sve,
    Capability::Sve2,
    Capability::Sve2Aes,
    Capability::Rvv,
    Capability::RvvCrypto,
    Capability::V128,
    Capability::V128Relaxed,
    Capability::LoongsonAsx,
    Capability::PowerVsx,
    Capability::Cuda,
    Capability::Ampere,
    Capability::Hopper,
    Capability::Blackwell,
    Capability::Rocm,
    Capability::Cdna3,
    Capability::Cdna4,
    Capability::Cdna5,
    Capability::Metal,
];

/// A set of capabilities, printed as comma-separated names like `serial,haswell`.
///
/// # Examples
///
/// ```
/// use stringzilla::{Capabilities, Capability};
///
/// let enabled = Capabilities::enabled_cpu();
/// enabled.configure_thread_cpu()?;
/// println!("dispatching to {enabled}");
/// assert!(enabled.contains(Capability::Serial));
/// let narrowed = enabled.without(Capability::Haswell);
/// assert!(!narrowed.contains(Capability::Haswell));
///
/// // Counting a vendor with no devices fails with `Status::MissingGpu`.
/// for ordinal in 0..Capabilities::count_devices_cuda().unwrap_or(0) {
///     println!("CUDA device {ordinal} runs {}", Capabilities::enabled_cuda(ordinal)?);
/// }
/// # Ok::<(), stringzilla::Status>(())
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Capabilities(sz_capability_t);

impl Capabilities {
    /// Every capability, C's `sz_cap_any_k`.
    pub const ANY: Self = Capabilities(sz_capability_t::MAX);

    /// Every CPU capability, the bits below the first GPU vendor's, C's `sz_cap_cpus_k`.
    pub const CPUS: Self = Capabilities(Capability::Cuda as sz_capability_t - 1);

    /// Every GPU capability, which the CPU never detects or enables, C's `sz_cap_gpus_k`.
    pub const GPUS: Self = Capabilities(
        Capability::Cuda as sz_capability_t
            | Capability::Ampere as sz_capability_t
            | Capability::Hopper as sz_capability_t
            | Capability::Blackwell as sz_capability_t
            | Capability::Rocm as sz_capability_t
            | Capability::Cdna3 as sz_capability_t
            | Capability::Cdna4 as sz_capability_t
            | Capability::Cdna5 as sz_capability_t
            | Capability::Metal as sz_capability_t,
    );

    /// The raw `sz_capability_t` mask.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Whether `capability` is in this set.
    pub const fn contains(self, capability: Capability) -> bool {
        self.0 & capability as sz_capability_t != 0
    }

    /// This set less `capability`, like `enabled.without(Capability::Skylake)`.
    pub const fn without(self, capability: Capability) -> Self {
        Capabilities(self.0 & !(capability as sz_capability_t))
    }

    /// The capabilities in this set, in bit order.
    pub fn iter(self) -> impl Iterator<Item = Capability> {
        CAPABILITIES.into_iter().filter(move |&capability| self.contains(capability))
    }

    /// The GPU vendor whose bit tops this set, which C's dispatch reads as the set's group, or none
    /// for the CPU's.
    pub(crate) fn vendor(self) -> Option<Capability> {
        [Capability::Metal, Capability::Rocm, Capability::Cuda]
            .into_iter()
            .find(|&vendor| self.0 >= vendor as sz_capability_t)
    }
}

/// Offset of a non-null match `result` inside the haystack starting at `haystack_pointer`.
#[allow(clippy::cast_sign_loss)] // A match never precedes its haystack, so the offset is non-negative.
pub(crate) fn match_offset<T>(result: *const T, haystack_pointer: *const T) -> usize {
    (unsafe { result.offset_from(haystack_pointer) }) as usize
}

/// One GPU vendor's stream producer, its adopter of a vendor stream, and the release of either.
type StreamProducers = (
    unsafe extern "C" fn(sz_size_t, *mut sz_stream_t) -> sz_status_t,
    unsafe extern "C" fn(*mut c_void, *mut sz_stream_t) -> sz_status_t,
    unsafe extern "C" fn(sz_stream_t),
);

/// The stream producers of the vendor `capabilities` belong to, none for the CPU's.
fn stream_producers(capabilities: Capabilities) -> Option<StreamProducers> {
    match capabilities.vendor() {
        Some(Capability::Cuda) => Some((sz_stream_init_cuda, sz_stream_adopt_cuda, sz_stream_free_cuda)),
        Some(Capability::Rocm) => Some((sz_stream_init_rocm, sz_stream_adopt_rocm, sz_stream_free_rocm)),
        Some(Capability::Metal) => Some((sz_stream_init_metal, sz_stream_adopt_metal, sz_stream_free_metal)),
        _ => None,
    }
}

impl Capabilities {
    /// Capabilities this CPU supports, whether or not their kernels were compiled in.
    pub fn detected_cpu() -> Self {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_cpu(&mut capabilities) }.infallible();
        Capabilities(capabilities)
    }

    /// CPU capabilities whose kernels were compiled in, whether or not this CPU supports them.
    pub fn compiled_cpu() -> Self {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_cpu(&mut capabilities) }.infallible();
        Capabilities(capabilities)
    }

    /// CPU capabilities dispatch runs: [`Capabilities::detected_cpu`] &
    /// [`Capabilities::compiled_cpu`], always with [`Capability::Serial`]. The library clamps every
    /// CPU mask to this set itself, so calls without a mask pass [`Capabilities::CPUS`].
    pub fn enabled_cpu() -> Self {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_cpu(&mut capabilities) }.infallible();
        Capabilities(capabilities)
    }

    /// Sets up the calling thread for the CPU kernels in this set, usually
    /// [`Capabilities::enabled_cpu`]. Call it once per thread before using those kernels; it is
    /// idempotent.
    pub fn configure_thread_cpu(self) -> Result<(), Status> {
        unsafe { sz_configure_thread_cpu(self.0) }.check()
    }

    /// How many CUDA devices this process sees, failing with [`Status::MissingGpu`] where the
    /// runtime finds none or this build lacks its kernels.
    pub fn count_devices_cuda() -> Result<usize, Status> {
        let mut count: sz_size_t = 0;
        unsafe { sz_count_devices_cuda(&mut count) }.check()?;
        Ok(count)
    }

    /// Capabilities CUDA device `ordinal` supports, as its runtime numbers them, whether or not
    /// their kernels were compiled in; fails with [`Status::MissingGpu`] past the last device.
    pub fn detected_cuda(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// CUDA capabilities whose kernels this binary holds code for that device `ordinal` runs,
    /// whether or not it supports them; fails with [`Status::MissingGpu`] past the last device.
    pub fn compiled_cuda(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// Capabilities kernels run with on CUDA device `ordinal`: [`Capabilities::detected_cuda`] &
    /// [`Capabilities::compiled_cuda`]. The mask names the vendor, and a stream the device.
    pub fn enabled_cuda(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for ROCm.
    pub fn count_devices_rocm() -> Result<usize, Status> {
        let mut count: sz_size_t = 0;
        unsafe { sz_count_devices_rocm(&mut count) }.check()?;
        Ok(count)
    }

    /// [`Capabilities::detected_cuda`], for ROCm.
    pub fn detected_rocm(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for ROCm.
    pub fn compiled_rocm(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for ROCm.
    pub fn enabled_rocm(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for Metal.
    pub fn count_devices_metal() -> Result<usize, Status> {
        let mut count: sz_size_t = 0;
        unsafe { sz_count_devices_metal(&mut count) }.check()?;
        Ok(count)
    }

    /// [`Capabilities::detected_cuda`], for Metal.
    pub fn detected_metal(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for Metal.
    pub fn compiled_metal(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for Metal.
    pub fn enabled_metal(ordinal: usize) -> Result<Self, Status> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }
}

/// A stream of one capability group's device, where engines, [`StringsView`] conversions and
/// allocator blocks queue work: a library record on a GPU, made by [`Stream::new`] or
/// [`Stream::adopt`], and null on the CPU.
///
/// The verbs of an engine on a GPU stream take every input and output, weights and lengths
/// included, in memory its device reaches: a workspace in a [`DeviceBuffer`], and outputs and
/// verdict words in a [`PinnedAllocator`]. A CPU stream also takes any `&mut [u8]` workspace on
/// [`DEFAULT_ALIGNMENT`]. Inputs and outputs in device memory are not expressible in this crate
/// version.
///
/// # Examples
///
/// ```
/// use stringzilla::{Capabilities, Stream};
///
/// let cpu = Stream::default(Capabilities::enabled_cpu())?;
/// assert!(cpu.as_raw().is_null());
///
/// // A vendor with no devices fails with `Status::MissingGpu`.
/// for ordinal in 0..Capabilities::count_devices_cuda().unwrap_or(0) {
///     let stream = Stream::new(Capabilities::enabled_cuda(ordinal)?, ordinal)?;
///     stream.synchronize()?;
/// }
/// # Ok::<(), stringzilla::Status>(())
/// ```
#[derive(Debug)]
pub struct Stream {
    capabilities: Capabilities,
    handle: sz_stream_t,
    owned: bool,
}

// C calls enter the device the record names (`sz_device_enter_cuda_`).
unsafe impl Send for Stream {}

impl Stream {
    /// The null stream, which is the CPU's. GPU capabilities fail with [`Status::MissingGpu`] and
    /// take a stream from [`Stream::new`] or [`Stream::adopt`].
    pub fn default(capabilities: Capabilities) -> Result<Self, Status> {
        if capabilities.0 & Capabilities::GPUS.0 != 0 {
            return Err(Status::MissingGpu);
        }
        Ok(Stream { capabilities, handle: core::ptr::null_mut(), owned: false })
    }

    /// A new stream on device `ordinal` of the vendor `capabilities` name, a library record over a
    /// `cudaStream_t`, a `hipStream_t` or an `id<MTLCommandQueue>`, freed on drop. The CPU gets
    /// [`Stream::default`].
    ///
    /// Fails with [`Status::MissingGpu`] past the last device or where this build lacks the vendor.
    pub fn new(capabilities: Capabilities, ordinal: usize) -> Result<Self, Status> {
        let Some((init, _, _)) = stream_producers(capabilities) else {
            return Self::default(capabilities);
        };
        let mut handle = core::ptr::null_mut();
        unsafe { init(ordinal, &mut handle) }.check()?;
        Ok(Stream { capabilities, handle, owned: true })
    }

    /// Wraps `vendor_stream`, a `cudaStream_t`, a `hipStream_t` or an `id<MTLCommandQueue>` the
    /// caller made and keeps owning; the drop frees the wrapping record and leaves the vendor
    /// stream alone. The CPU gets [`Stream::default`] for a null `vendor_stream` and refuses any
    /// other with [`Status::DeviceMemoryMismatch`].
    ///
    /// A null `vendor_stream` on a GPU goes to the vendor as is, which decides its meaning.
    ///
    /// # Safety
    ///
    /// `vendor_stream` must be a live stream of the vendor `capabilities` name and outlive the
    /// result.
    pub unsafe fn adopt(capabilities: Capabilities, vendor_stream: *mut c_void) -> Result<Self, Status> {
        let Some((_, adopt, _)) = stream_producers(capabilities) else {
            if !vendor_stream.is_null() {
                return Err(Status::DeviceMemoryMismatch);
            }
            return Self::default(capabilities);
        };
        let mut handle = core::ptr::null_mut();
        unsafe { adopt(vendor_stream, &mut handle) }.check()?;
        Ok(Stream { capabilities, handle, owned: true })
    }

    /// Borrows the stream record of another [`Stream`], or one made outside this crate, which is
    /// never freed here.
    ///
    /// # Safety
    ///
    /// `handle` must be a live record, as [`Stream::new`] or [`Stream::adopt`] make, for the vendor
    /// `capabilities` name, null on the CPU, and outlive the result.
    pub unsafe fn from_raw(capabilities: Capabilities, handle: sz_stream_t) -> Self {
        Stream { capabilities, handle, owned: false }
    }

    /// The capabilities every consumer of this stream dispatches with.
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    /// The library record, null on the CPU.
    pub fn as_raw(&self) -> sz_stream_t {
        self.handle
    }

    /// Waits for everything queued on this stream, including writes to host-visible memory.
    /// The CPU has nothing to wait for.
    pub fn synchronize(&self) -> Result<(), Status> {
        unsafe { sz_stream_synchronize_best(self.capabilities.0, self.handle) }.check()
    }

    /// Runs `body`, whose engine verbs queue on this stream, then joins the stream, even when
    /// `body` fails or unwinds, and reports the body's failure.
    ///
    /// A verb borrows its engine, inputs and outputs for the whole scope, so none of them can be
    /// touched before the join, and an engine runs one verb per scope.
    /// A join that fails aborts the process, as the device may still write what the scope borrowed.
    ///
    /// # Examples
    ///
    /// ```
    /// use stringzilla::{
    ///     Capabilities, DeviceAllocator, DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, Stream,
    ///     StringsView,
    /// };
    ///
    /// let stream = Stream::default(Capabilities::enabled_cpu())?;
    /// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &stream)?;
    /// let workspace_bytes = engine.distances_workspace(1, 7, &stream)?.device.fastest_bytes;
    /// let mut workspace = DeviceBuffer::<u8>::new_in(workspace_bytes, DeviceAllocator::new(&stream)?)?;
    /// let mut storage = [0usize; 1];
    /// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1])?;
    /// let candidates = StringsView::from_slices(&["sitting"]);
    /// stream.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, &mut workspace))?;
    /// assert_eq!(storage[0], 3);
    /// # Ok::<(), stringzilla::Status>(())
    /// ```
    pub fn scope<'env, Output>(
        &'env self,
        body: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> Result<Output, Status>,
    ) -> Result<Output, Status> {
        let join = JoinOnDrop(self);
        let output = body(&Scope { stream: self, scope: PhantomData });
        drop(join);
        output
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Some((_, _, free)) = stream_producers(self.capabilities).filter(|_| self.owned) {
            unsafe { free(self.handle) };
        }
    }
}

/// Joins a stream when dropped, at the end of a [`Stream::scope`] or while its body unwinds.
struct JoinOnDrop<'stream>(&'stream Stream);

impl Drop for JoinOnDrop<'_> {
    fn drop(&mut self) {
        // Only builds with `std` reach a GPU, the one place a join can fail with work in flight.
        if self.0.synchronize().is_err() {
            #[cfg(feature = "std")]
            std::process::abort();
        }
    }
}

/// The span of a [`Stream::scope`] body, which every engine verb takes to queue on that stream.
///
/// A verb borrows what it reads and writes for `'scope`, which ends only once the stream is joined.
pub struct Scope<'scope, 'env: 'scope> {
    stream: &'env Stream,
    scope: PhantomData<&'scope mut &'scope ()>,
}

impl Scope<'_, '_> {
    /// The stream an engine of `capability` queues on, refusing one of another group, whose handle
    /// that engine's runtime cannot read, with [`Status::DeviceCodeMismatch`].
    pub(crate) fn stream_for(&self, capability: Capabilities) -> Result<&Stream, Status> {
        if capability.vendor() != self.stream.capabilities.vendor() {
            return Err(Status::DeviceCodeMismatch);
        }
        Ok(self.stream)
    }
}

/// A mutable block of `RANK` axes over a borrowed slice, strided in bytes, its last axis dense.
///
/// Its constructors are the only proof that the layout fits the slice, so an engine verb compares
/// the [`TensorSpan::shape`] alone before handing C the pointer and the strides.
///
/// The span borrows its slice, so it cannot outlive it:
///
/// ```rust,compile_fail,E0597
/// use stringzilla::MatrixSpan;
///
/// let span = {
///     let mut storage = [0usize; 6];
///     MatrixSpan::from_slice(&mut storage, [2, 3]).unwrap()
/// };
/// assert_eq!(span.shape(), [2, 3]);
/// ```
pub struct TensorSpan<'a, Scalar, const RANK: usize> {
    data: &'a mut [Scalar],
    shape: [usize; RANK],
    strides: [isize; RANK],
}

/// A [`TensorSpan`] of rows and columns.
pub type MatrixSpan<'a, Scalar> = TensorSpan<'a, Scalar, 2>;

impl<'a, Scalar, const RANK: usize> TensorSpan<'a, Scalar, RANK> {
    /// A dense row-major block borrowing `data`, which must hold exactly the entries `shape` spans.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use stringzilla::{MatrixSpan, Status};
    ///
    /// let mut storage = [0usize; 6];
    /// let span = MatrixSpan::from_slice(&mut storage, [2, 3])?;
    /// assert_eq!(span.shape(), [2, 3]);
    /// assert_eq!(span.stride_bytes(0), 24);
    /// assert_eq!(MatrixSpan::from_slice(&mut storage, [2, 2]).err(), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), Status>(())
    /// ```
    pub fn from_slice(data: &'a mut [Scalar], shape: [usize; RANK]) -> Result<Self, Status> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        let mut strides_bytes = [0isize; RANK];
        let mut inner_entries: usize = 1;
        for axis in (0..RANK).rev() {
            strides_bytes[axis] = inner_entries
                .checked_mul(entry_bytes)
                .and_then(|bytes| isize::try_from(bytes).ok())
                .ok_or(Status::OverflowRisk)?;
            inner_entries = inner_entries.checked_mul(shape[axis]).ok_or(Status::OverflowRisk)?;
        }
        let length = data.len();
        let span = Self::from_slice_strided(data, shape, strides_bytes)?;
        if length != inner_entries {
            return Err(Status::UnexpectedDimensions);
        }
        Ok(span)
    }

    /// A strided block borrowing `data`, for any layout whose byte strides are non-negative
    /// multiples of the entry size, whose last axis steps exactly one entry, whose axes nest
    /// without overlap, and whose last entry lies inside `data`.
    ///
    /// A layout that breaks one of those is refused with [`Status::UnexpectedDimensions`], and one
    /// whose extent overflows `usize` with [`Status::OverflowRisk`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use stringzilla::{MatrixSpan, Status};
    ///
    /// // A 2×3 window into the left of a 2×4 row-major buffer.
    /// let mut storage = [0.0f32; 8];
    /// let span = MatrixSpan::from_slice_strided(&mut storage, [2, 3], [16, 4])?;
    /// assert_eq!(span.shape(), [2, 3]);
    /// let overlapping = MatrixSpan::from_slice_strided(&mut storage, [2, 3], [8, 4]);
    /// assert_eq!(overlapping.err(), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), Status>(())
    /// ```
    pub fn from_slice_strided(
        data: &'a mut [Scalar],
        shape: [usize; RANK],
        strides_bytes: [isize; RANK],
    ) -> Result<Self, Status> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        if strides_bytes.iter().any(|&stride| stride < 0 || !(stride as usize).is_multiple_of(entry_bytes)) {
            return Err(Status::UnexpectedDimensions);
        }
        if let Some(last) = RANK.checked_sub(1)
            && strides_bytes[last] != entry_bytes as isize
        {
            return Err(Status::UnexpectedDimensions);
        }
        let mut extent_bytes = entry_bytes;
        if shape.contains(&0) {
            extent_bytes = 0;
        } else if let Some(last) = RANK.checked_sub(1) {
            extent_bytes = shape[last].checked_mul(entry_bytes).ok_or(Status::OverflowRisk)?;
            for axis in (0..last).rev().filter(|&axis| shape[axis] > 1) {
                let stride_bytes = strides_bytes[axis] as usize;
                if stride_bytes < extent_bytes {
                    return Err(Status::UnexpectedDimensions);
                }
                extent_bytes = stride_bytes
                    .checked_mul(shape[axis] - 1)
                    .and_then(|outer| outer.checked_add(extent_bytes))
                    .ok_or(Status::OverflowRisk)?;
            }
        }
        if extent_bytes > core::mem::size_of_val(data) {
            return Err(Status::UnexpectedDimensions);
        }
        Ok(TensorSpan { data, shape, strides: strides_bytes })
    }

    /// The extent of every axis.
    pub fn shape(&self) -> [usize; RANK] {
        self.shape
    }

    /// Bytes from one entry to the next along axis `dim`, never negative.
    pub fn stride_bytes(&self, dim: usize) -> isize {
        self.strides[dim]
    }

    /// The first entry, where C starts writing.
    pub fn as_mut_ptr(&mut self) -> *mut Scalar {
        self.data.as_mut_ptr()
    }
}

/// A mutable column over a borrowed slice, its entries a fixed number of bytes apart.
pub struct VectorSpan<'a, Scalar> {
    data: &'a mut [Scalar],
    dims: usize,
    stride: isize,
}

impl<'a, Scalar> VectorSpan<'a, Scalar> {
    /// A contiguous column over the whole of `data`, refusing a zero-sized `Scalar`, which has no
    /// stride to step by.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use stringzilla::VectorSpan;
    ///
    /// let mut storage = [0usize; 3];
    /// let span = VectorSpan::from_slice(&mut storage)?;
    /// assert_eq!((span.dims(), span.stride_bytes()), (3, 8));
    /// # Ok::<(), stringzilla::Status>(())
    /// ```
    pub fn from_slice(data: &'a mut [Scalar]) -> Result<Self, Status> {
        let dims = data.len();
        Self::from_slice_strided(data, dims, core::mem::size_of::<Scalar>() as isize)
    }

    /// A column of `dims` entries `stride_bytes` apart, a positive multiple of the entry size, the
    /// last of them inside `data`.
    ///
    /// A layout that breaks one of those is refused with [`Status::UnexpectedDimensions`], and one
    /// whose extent overflows `usize` with [`Status::OverflowRisk`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use stringzilla::{Status, VectorSpan};
    ///
    /// // Every other entry of a six-entry buffer, one column of a `[3, 2]` matrix.
    /// let mut storage = [0.0f32; 6];
    /// let span = VectorSpan::from_slice_strided(&mut storage, 3, 8)?;
    /// assert_eq!(span.dims(), 3);
    /// assert_eq!(VectorSpan::from_slice_strided(&mut storage, 4, 8).err(), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), Status>(())
    /// ```
    pub fn from_slice_strided(data: &'a mut [Scalar], dims: usize, stride_bytes: isize) -> Result<Self, Status> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        if stride_bytes <= 0 || !(stride_bytes as usize).is_multiple_of(entry_bytes) {
            return Err(Status::UnexpectedDimensions);
        }
        let extent_bytes = match dims {
            0 => 0,
            dims => (stride_bytes as usize)
                .checked_mul(dims - 1)
                .and_then(|outer| outer.checked_add(entry_bytes))
                .ok_or(Status::OverflowRisk)?,
        };
        if extent_bytes > core::mem::size_of_val(data) {
            return Err(Status::UnexpectedDimensions);
        }
        Ok(VectorSpan { data, dims, stride: stride_bytes })
    }

    /// Entries the column holds.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// Bytes from one entry to the next, always positive.
    pub fn stride_bytes(&self) -> isize {
        self.stride
    }

    /// The first entry, where C starts writing.
    pub fn as_mut_ptr(&mut self) -> *mut Scalar {
        self.data.as_mut_ptr()
    }
}

/// Byte boundary every workspace starts on for this target; a verb refuses a workspace off it with
/// [`Status::Misaligned`].
#[cfg(target_arch = "s390x")]
pub const DEFAULT_ALIGNMENT: usize = 256;
/// Byte boundary every workspace starts on for this target; a verb refuses a workspace off it with
/// [`Status::Misaligned`].
#[cfg(target_family = "wasm")]
pub const DEFAULT_ALIGNMENT: usize = 64;
/// Byte boundary every workspace starts on for this target; a verb refuses a workspace off it with
/// [`Status::Misaligned`].
#[cfg(not(any(target_arch = "s390x", target_family = "wasm")))]
pub const DEFAULT_ALIGNMENT: usize = 128;

/// The sizes one block of scratch accepts: `smallest_bytes`, any size from `fastest_bytes` up, and,
/// when `bytes_per_slot` is not 0, every size between them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceShape {
    /// The default to allocate; 0 when the call never takes this block.
    pub fastest_bytes: usize,
    /// The least accepted; 0 when a slower path runs without it.
    pub smallest_bytes: usize,
    /// Bytes per additional unit of concurrent work, or 0 for fixed sizes.
    pub bytes_per_slot: usize,
}

/// The scratch a verb can use, one shape per side of its stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workspace {
    /// Pages the calling thread reads and writes without waiting for the stream.
    pub host: WorkspaceShape,
    /// Memory where the stream computes: host pages on the CPU, a [`DeviceBuffer`] on a GPU.
    pub device: WorkspaceShape,
}

/// Memory the host and the devices of one capability group both address, which the library
/// allocates only when a caller names this allocator.
///
/// It implements the standard [`Allocator`](core::alloc::Allocator), so `Vec::new_in`, a
/// [`Strings`] and every other allocator-aware collection places its contents there. Every block
/// lands on the device of the stream it borrows, the host heap for a CPU stream, and a layout
/// aligned more strictly than the library's blocks is refused. Workspaces belong in a
/// [`DeviceBuffer`], and outputs and verdict words the host reads in a [`PinnedAllocator`].
#[derive(Clone, Copy, Debug)]
pub struct UnifiedAllocator<'stream> {
    pub(crate) stream: &'stream Stream,
    pub(crate) policy: sz_allocator_t,
}

impl<'stream> UnifiedAllocator<'stream> {
    /// Unified memory on the device of `stream`, the host heap for a CPU stream; fails with
    /// [`Status::MissingGpu`] where this build lacks the vendor.
    pub fn new(stream: &'stream Stream) -> Result<Self, Status> {
        Ok(UnifiedAllocator { stream, policy: c_allocator_of(sz_allocator_init_unified_best, stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.stream.capabilities
    }
}

unsafe impl Allocator for UnifiedAllocator<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        allocate_through(&self.policy, self.stream, layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { deallocate_through(&self.policy, self.stream, block, layout) }
    }
}

/// Page-locked host memory the GPU of one capability group reads over the bus, for outputs and
/// verdict words the host reads and tapes it rewrites between rounds, as such a page never
/// migrates back and forth.
///
/// It implements the standard [`Allocator`](core::alloc::Allocator): page-locked host memory on
/// CUDA and ROCm, a shared buffer on Metal, whose memory is already the host's, and the heap on a
/// CPU stream. A layout aligned more strictly than the library's blocks is refused.
#[derive(Clone, Copy, Debug)]
pub struct PinnedAllocator<'stream> {
    pub(crate) stream: &'stream Stream,
    pub(crate) policy: sz_allocator_t,
}

impl<'stream> PinnedAllocator<'stream> {
    /// Page-locked host memory the device of `stream` reads, the host heap for a CPU stream; fails
    /// with [`Status::MissingGpu`] where this build lacks the vendor.
    pub fn new(stream: &'stream Stream) -> Result<Self, Status> {
        Ok(PinnedAllocator { stream, policy: c_allocator_of(sz_allocator_init_pinned_best, stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.stream.capabilities
    }
}

unsafe impl Allocator for PinnedAllocator<'_> {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        allocate_through(&self.policy, self.stream, layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { deallocate_through(&self.policy, self.stream, block, layout) }
    }
}

/// Memory where the stream computes, held by a [`DeviceBuffer`], which the host never
/// dereferences: device memory on CUDA and ROCm, a shared buffer on Metal, and the heap on a CPU
/// stream.
///
/// It implements no standard [`Allocator`](core::alloc::Allocator), whose blocks the host may
/// read and write.
#[derive(Clone, Copy, Debug)]
pub struct DeviceAllocator<'stream> {
    pub(crate) stream: &'stream Stream,
    pub(crate) policy: sz_allocator_t,
}

impl<'stream> DeviceAllocator<'stream> {
    /// Memory of the device of `stream`, the host heap for a CPU stream; fails with
    /// [`Status::MissingGpu`] where this build lacks the vendor.
    pub fn new(stream: &'stream Stream) -> Result<Self, Status> {
        Ok(DeviceAllocator { stream, policy: c_allocator_of(sz_allocator_init_device_best, stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.stream.capabilities
    }
}

/// A block of device memory for scratch and uploaded inputs: no `Deref`, no indexing, no
/// iteration, as only the verbs of its stream read and write it.
///
/// It starts uninitialized and lands on [`DEFAULT_ALIGNMENT`], which every workspace needs.
///
/// # Examples
///
/// ```no_run
/// use stringzilla::{
///     Capabilities, DeviceAllocator, DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, PinnedAllocator,
///     Stream, Strings, StringsView,
/// };
///
/// let cpu = Stream::default(Capabilities::enabled_cpu())?;
/// let stream = Stream::new(Capabilities::enabled_cuda(0)?, 0)?;
/// let pinned = PinnedAllocator::new(&stream)?;
/// // The host gathers the slices, which a GPU cannot read, into memory the GPU reaches.
/// let candidates = Strings::copy_in(StringsView::from_slices(&["sitting", "kitten"]), pinned, &cpu)?;
/// let mut storage = Vec::new_in(pinned);
/// storage.resize(2, 0usize);
///
/// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &stream)?;
/// let bytes = engine.distances_workspace(2, 13, &stream)?.device.fastest_bytes;
/// let mut workspace = DeviceBuffer::<u8>::new_in(bytes, DeviceAllocator::new(&stream)?)?;
/// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 2])?;
/// stream.scope(|scope| engine.distances(scope, candidates.view(), None, None, None, &mut distances, &mut workspace))?;
/// assert_eq!(storage[..], [3, 0]);
/// # Ok::<(), stringzilla::Status>(())
/// ```
#[derive(Debug)]
pub struct DeviceBuffer<'stream, Scalar: Copy> {
    start: NonNull<Scalar>,
    count: usize,
    layout: Layout,
    allocator: DeviceAllocator<'stream>,
}

impl<'stream, Scalar: Copy> DeviceBuffer<'stream, Scalar> {
    /// `count` scalars from `allocator`; fails with [`Status::OverflowRisk`] past the address
    /// space and with [`Status::BadAlloc`] when the device has no room.
    pub fn new_in(count: usize, allocator: DeviceAllocator<'stream>) -> Result<Self, Status> {
        let layout = Layout::array::<Scalar>(count)
            .and_then(|layout| layout.align_to(DEFAULT_ALIGNMENT))
            .map_err(|_| Status::OverflowRisk)?;
        let block = allocate_through(&allocator.policy, allocator.stream, layout).map_err(|_| Status::BadAlloc)?;
        Ok(DeviceBuffer { start: block.cast(), count, layout, allocator })
    }

    /// The scalars it holds.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether it holds no scalars.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut Scalar {
        self.start.as_ptr()
    }
}

impl<Scalar: Copy> Drop for DeviceBuffer<'_, Scalar> {
    fn drop(&mut self) {
        unsafe { deallocate_through(&self.allocator.policy, self.allocator.stream, self.start.cast(), self.layout) }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Memory a verb on a stream writes until the scope joins: a [`DeviceBuffer`] of that same stream,
/// refused on another with [`Status::DeviceMemoryMismatch`], or a host slice a CPU stream writes.
pub trait StreamWrite<'scope, Scalar: Copy>: sealed::Sealed {
    #[doc(hidden)]
    fn as_raw_mut(self, stream: &Stream) -> Result<(*mut Scalar, usize), Status>;
}

impl<Scalar: Copy> sealed::Sealed for &mut [Scalar] {}
impl<'scope, Scalar: Copy> StreamWrite<'scope, Scalar> for &'scope mut [Scalar] {
    fn as_raw_mut(self, _: &Stream) -> Result<(*mut Scalar, usize), Status> {
        Ok((self.as_mut_ptr(), self.len()))
    }
}

impl<Scalar: Copy> sealed::Sealed for &mut DeviceBuffer<'_, Scalar> {}
impl<'scope, Scalar: Copy> StreamWrite<'scope, Scalar> for &'scope mut DeviceBuffer<'_, Scalar> {
    fn as_raw_mut(self, stream: &Stream) -> Result<(*mut Scalar, usize), Status> {
        if !core::ptr::eq(self.allocator.stream, stream) {
            return Err(Status::DeviceMemoryMismatch);
        }
        Ok((self.as_mut_ptr(), self.count))
    }
}

/// Signature of the `sz_allocator_init_*_best` initializers the allocators above wrap.
type AllocatorInit = unsafe extern "C" fn(*mut sz_allocator_t, sz_capability_t) -> sz_status_t;

fn c_allocator_of(init: AllocatorInit, stream: &Stream) -> Result<sz_allocator_t, Status> {
    let mut allocator = sz_allocator_t { allocate: None, reallocate: None, free: None, handle: core::ptr::null_mut() };
    unsafe { init(&mut allocator, stream.capabilities.0) }.check()?;
    Ok(allocator)
}

fn allocate_through(policy: &sz_allocator_t, stream: &Stream, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
    if layout.size() == 0 {
        let dangling = NonNull::new(core::ptr::without_provenance_mut::<u8>(layout.align())).ok_or(AllocError)?;
        return Ok(NonNull::slice_from_raw_parts(dangling, 0));
    }
    let (allocate, free) = policy.allocate.zip(policy.free).ok_or(AllocError)?;
    let block = unsafe { allocate(layout.size(), policy.handle, stream.handle) } as *mut u8;
    let block = NonNull::new(block).ok_or(AllocError)?;
    if block.as_ptr().addr() % layout.align() != 0 {
        unsafe { free(block.as_ptr().cast(), layout.size(), policy.handle, stream.handle) };
        return Err(AllocError);
    }
    Ok(NonNull::slice_from_raw_parts(block, layout.size()))
}

unsafe fn deallocate_through(policy: &sz_allocator_t, stream: &Stream, block: NonNull<u8>, layout: Layout) {
    if layout.size() == 0 {
        return;
    }
    if let Some(free) = policy.free {
        unsafe { free(block.as_ptr().cast(), layout.size(), policy.handle, stream.handle) };
    }
}

impl From<Capability> for Capabilities {
    fn from(capability: Capability) -> Self {
        Capabilities(capability as sz_capability_t)
    }
}

impl BitOr for Capability {
    type Output = Capabilities;
    fn bitor(self, other: Self) -> Capabilities {
        Capabilities(self as sz_capability_t | other as sz_capability_t)
    }
}

impl BitOr<Capability> for Capabilities {
    type Output = Self;
    fn bitor(self, capability: Capability) -> Self {
        Capabilities(self.0 | capability as sz_capability_t)
    }
}

impl BitOr for Capabilities {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Capabilities(self.0 | other.0)
    }
}

impl fmt::Display for Capabilities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buffer = [0u8; 256]; // STRINGZILLA_CAPABILITIES_NAME_CAPACITY
        let length = unsafe { sz_capabilities_name(self.0, buffer.as_mut_ptr().cast(), buffer.len()) };
        f.pad(core::str::from_utf8(&buffer[..length]).map_err(|_| fmt::Error)?)
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&Capabilities::from(*self), f)
    }
}

/// Compile-time policy for whether a split keeps or drops empty, zero-length segments.
///
/// A named marker type rather than a raw `bool`, so the choice is branchless and readable
/// at call sites.
pub trait EmptySegments {
    /// Whether zero-length segments are skipped.
    const SKIP: bool;
}
/// Keep empty segments, the default.
pub struct KeepEmpty;
impl EmptySegments for KeepEmpty {
    const SKIP: bool = false;
}
/// Drop empty segments, via `.skip_empty()`.
pub struct SkipEmpty;
impl EmptySegments for SkipEmpty {
    const SKIP: bool = true;
}

/// Compile-time policy for whether overlapping matches are reported - a named marker, not
/// a raw `bool`.
pub trait Overlaps {
    /// Whether overlapping matches are included.
    const OVERLAP: bool;
}
/// Report only non-overlapping matches, the default, like `str::matches`.
pub struct NonOverlapping;
impl Overlaps for NonOverlapping {
    const OVERLAP: bool = false;
}
/// Report overlapping matches too, via `.overlapping()`.
pub struct Overlapping;
impl Overlaps for Overlapping {
    const OVERLAP: bool = true;
}

/// Default number of boundaries the UTF-8 segmentation iterators buffer per call.
///
/// Buffering this many amortizes the per-item dispatch overhead without an unbounded buffer; a full
/// buffer simply resumes where it left off on the next call.
pub const ITERATORS_DEFAULT_STEPS: usize = 64;

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::string::ToString;

    use super::*;
    use crate as sz;

    #[test]
    fn enabled_cpu_capabilities_name_serial() {
        let names = Capabilities::enabled_cpu().to_string();
        assert!(names.split(',').any(|name| name == "serial"), "{names}");
    }

    #[test]
    fn capability_names_match_the_c_table() {
        let names = [
            "serial",
            "westmere",
            "goldmont",
            "haswell",
            "skylake",
            "icelake",
            "neon",
            "neonaes",
            "neonsha",
            "sve",
            "sve2",
            "sve2aes",
            "rvv",
            "rvvcrypto",
            "v128",
            "v128relaxed",
            "loongsonasx",
            "powervsx",
            "cuda",
            "ampere",
            "hopper",
            "blackwell",
            "rocm",
            "cdna3",
            "cdna4",
            "cdna5",
            "metal",
        ];
        assert_eq!(Capabilities::ANY.iter().count(), names.len());
        let mut previous = 0;
        for (capability, name) in Capabilities::ANY.iter().zip(names) {
            assert!(capability as u64 > previous && (capability as u64).is_power_of_two());
            assert_eq!(capability.to_string(), name);
            previous = capability as u64;
        }
        let gpus = Capabilities::GPUS.iter().fold(Capabilities::default(), |set, gpu| set | gpu);
        assert_eq!(gpus, Capabilities::GPUS);
        assert_eq!(Capabilities::CPUS.bits() & Capabilities::GPUS.bits(), 0);
    }

    #[test]
    fn producers_report_clamped_capabilities() {
        let enabled = Capabilities::enabled_cpu();
        assert!(enabled.contains(Capability::Serial));
        let detected = Capabilities::detected_cpu();
        assert_eq!(enabled.bits() & !(detected.bits() | Capability::Serial as u64), 0);
        assert_eq!(enabled.bits() & !Capabilities::compiled_cpu().bits(), 0);
        assert_eq!(enabled.configure_thread_cpu(), Ok(()));
        assert!(Stream::new(enabled, 1).unwrap().as_raw().is_null());

        type Producers = (
            fn() -> Result<usize, Status>,
            fn(usize) -> Result<Capabilities, Status>,
            fn(usize) -> Result<Capabilities, Status>,
            fn(usize) -> Result<Capabilities, Status>,
            Capability,
        );
        let vendors: [Producers; 3] = [
            (
                Capabilities::count_devices_cuda,
                Capabilities::detected_cuda,
                Capabilities::compiled_cuda,
                Capabilities::enabled_cuda,
                Capability::Cuda,
            ),
            (
                Capabilities::count_devices_rocm,
                Capabilities::detected_rocm,
                Capabilities::compiled_rocm,
                Capabilities::enabled_rocm,
                Capability::Rocm,
            ),
            (
                Capabilities::count_devices_metal,
                Capabilities::detected_metal,
                Capabilities::compiled_metal,
                Capabilities::enabled_metal,
                Capability::Metal,
            ),
        ];
        for (count_devices, detected, compiled, enabled, vendor) in vendors {
            let count = match count_devices() {
                Ok(count) => count,
                Err(status) => {
                    assert_eq!(status, Status::MissingGpu);
                    assert_eq!(enabled(0), Err(Status::MissingGpu));
                    assert!(Stream::new(vendor.into(), 0).is_err());
                    continue;
                }
            };
            assert!(count > 0);
            assert_eq!(enabled(count), Err(Status::MissingGpu));
            assert!(Stream::new(vendor.into(), count).is_err());
            for ordinal in 0..count {
                let supported = detected(ordinal).unwrap();
                assert_eq!(supported.bits() & Capabilities::CPUS.bits(), 0);
                assert_eq!(enabled(ordinal).unwrap().bits(), supported.bits() & compiled(ordinal).unwrap().bits());
                let stream = Stream::new(vendor.into(), ordinal).unwrap();
                assert!(!stream.as_raw().is_null());
                assert_eq!(stream.synchronize(), Ok(()));
            }
        }
    }

    #[test]
    fn enabled_is_what_the_library_widened_at_load() {
        let available = Capabilities::detected_cpu().bits() & Capabilities::compiled_cpu().bits();
        assert_eq!(Capabilities::enabled_cpu().bits(), available);
    }

    #[test]
    fn statuses_read_their_c_codes() {
        let (success, missing_kernel): (sz_status_t, sz_status_t) = (0, -19);
        assert_eq!(success.check(), Ok(()));
        assert_eq!(missing_kernel.check(), Err(Status::MissingKernel));
        assert_eq!(Status::MissingKernel.to_string(), "no kernel for these capabilities");
        assert_eq!((-23 as sz_status_t).check(), Err(Status::Unsupported));
        // A code the header does not list, like a positive caveat, is a failure named as such.
        let unlisted: [sz_status_t; 2] = [1, -11];
        for code in unlisted {
            assert_eq!(code.check(), Err(Status::Unrecognized));
        }
        assert_eq!(Status::Unrecognized.to_string(), "an unrecognized status");
    }

    #[test]
    fn const_constructors_build_at_compile_time() {
        // Each constant is built at compile time, so dropping a `const fn` breaks the build,
        // not this run.
        const SPAN: sz::IndexSpan = sz::IndexSpan::new(6, 5);
        const WHITESPACE: sz::Byteset = sz::Byteset::from_bytes(b" \t\r\n");
        const TOP_TWO_DESCENDING: sz::ArgsortOptions =
            sz::ArgsortOptions { reverse: false, uncased: false, top: None }.reversed().top(2);

        assert_eq!(SPAN.extract(b"Hello World"), Some(&b"World"[..]));
        assert_eq!(sz::IndexSpan::new(usize::MAX, 2).extract(b"Hello World"), None);
        assert_eq!(sz::find_byteset("ab cd", WHITESPACE), Some(2));

        let fruits = ["banana", "apple", "cherry"];
        let mut order = [0; 3];
        sz::argsort(&fruits, &mut order, TOP_TWO_DESCENDING).expect("argsort failed");
        assert_eq!(fruits[order[0]], "cherry");
    }

    /// A dense block needs exactly its entries, and a shape whose extent overflows says so.
    #[test]
    fn dense_tensor_spans_need_exactly_their_entries() {
        let mut storage = [0u8; 6];
        let strides =
            TensorSpan::from_slice(&mut storage, [1, 2, 3]).map(|span| [0, 1, 2].map(|dim| span.stride_bytes(dim)));
        assert_eq!(strides, Ok([6, 3, 1]));
        assert_eq!(TensorSpan::from_slice(&mut storage[..5], [1, 2, 3]).err(), Some(Status::UnexpectedDimensions));
        assert_eq!(MatrixSpan::from_slice(&mut storage, [2, usize::MAX]).err(), Some(Status::OverflowRisk));
    }

    /// A strided block is refused for a negative stride, one splitting an entry, a last axis
    /// stepping other than one entry, overlapping axes, or a last entry past the slice, and fits
    /// exactly.
    #[test]
    fn strided_tensor_spans_refuse_layouts_that_do_not_fit() {
        let mut storage = [0.0f32; 7];
        let mut fits = |length: usize, shape: [usize; 2], strides: [isize; 2]| {
            MatrixSpan::from_slice_strided(&mut storage[..length], shape, strides).map(|span| span.shape())
        };
        assert_eq!(fits(7, [2, 3], [16, 4]), Ok([2, 3]));
        assert_eq!(fits(6, [2, 3], [16, 4]), Err(Status::UnexpectedDimensions));
        for strides in [[-16, 4], [18, 4], [16, 8], [8, 4]] {
            assert_eq!(fits(7, [2, 3], strides), Err(Status::UnexpectedDimensions));
        }
        assert_eq!(fits(0, [0, 3], [16, 4]), Ok([0, 3]));
        assert_eq!(fits(7, [1, usize::MAX], [0, 4]), Err(Status::OverflowRisk));
    }

    /// A column is refused for a zero, negative or entry-splitting stride and a last entry past its
    /// slice, and fits exactly.
    #[test]
    fn vector_spans_refuse_strides_that_do_not_fit() {
        let mut storage = [0usize; 5];
        let mut fits = |length: usize, dims: usize, stride: isize| {
            VectorSpan::from_slice_strided(&mut storage[..length], dims, stride).map(|span| span.dims())
        };
        assert_eq!(fits(5, 3, 16), Ok(3));
        assert_eq!(fits(4, 3, 16), Err(Status::UnexpectedDimensions));
        for stride in [0, -8, 12] {
            assert_eq!(fits(5, 1, stride), Err(Status::UnexpectedDimensions));
        }
        assert_eq!(fits(0, 0, 8), Ok(0));
        assert_eq!(fits(5, usize::MAX, 16), Err(Status::OverflowRisk));
    }

    /// A zero-sized allocation still satisfies the requested alignment.
    #[test]
    fn unified_allocator_aligns_an_empty_layout() {
        use core::alloc::{Allocator, Layout};

        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let unified = UnifiedAllocator::new(&cpu).unwrap();
        let empty = unified.allocate(Layout::from_size_align(0, 256).unwrap()).unwrap();
        assert_eq!(empty.as_ptr().cast::<u8>().addr() % 256, 0);
    }

    /// A pinned block comes zeroed when asked, the host reads what it writes, and a vector in it
    /// keeps its bytes as it grows and shrinks.
    #[test]
    fn pinned_allocator_blocks_are_host_readable_and_zeroable() {
        extern crate alloc;
        use core::alloc::{Allocator, Layout};

        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let pinned = PinnedAllocator::new(&cpu).unwrap();
        let layout = Layout::from_size_align(64, 8).unwrap();
        let block = pinned.allocate_zeroed(layout).unwrap();
        let bytes = unsafe { core::slice::from_raw_parts_mut(block.cast::<u8>().as_ptr(), 64) };
        assert!(bytes.iter().all(|&byte| byte == 0));
        bytes[63] = 0x5A;
        assert_eq!(bytes[63], 0x5A);
        unsafe { pinned.deallocate(block.cast(), layout) };

        let mut grown = alloc::vec::Vec::new_in(pinned);
        grown.extend_from_slice(b"kitten");
        grown.reserve_exact(4096);
        grown.extend_from_slice(b"sitting");
        grown.shrink_to_fit();
        assert_eq!(grown[..], *b"kittensitting");
    }

    /// On a CPU stream a device buffer is heap memory on the default alignment, an empty one
    /// included, freed on drop.
    #[test]
    fn device_allocator_buffers_allocate_and_free_on_a_cpu_stream() {
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let device = DeviceAllocator::new(&cpu).unwrap();
        let mut words = DeviceBuffer::<u64>::new_in(100, device).unwrap();
        let mut empty = DeviceBuffer::<u8>::new_in(0, device).unwrap();
        assert!(words.len() == 100 && !words.is_empty() && empty.is_empty());
        assert_eq!(words.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
        assert_eq!(empty.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
    }

    /// The null stream holds no GPU, a device buffer refuses a size past the address space, and a
    /// device allocator refuses a vendor this build lacks.
    #[test]
    fn default_streams_and_device_allocators_refuse_what_they_cannot_hold() {
        for gpu in Capabilities::GPUS.iter() {
            assert_eq!(Stream::default(gpu.into()).err(), Some(Status::MissingGpu));
        }
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let device = DeviceAllocator::new(&cpu).unwrap();
        assert_eq!(DeviceBuffer::<u64>::new_in(usize::MAX, device).err(), Some(Status::OverflowRisk));
        if !cfg!(feature = "cuda") {
            let cuda = unsafe { Stream::from_raw(Capability::Cuda.into(), core::ptr::null_mut()) };
            assert_eq!(DeviceAllocator::new(&cuda).err(), Some(Status::MissingGpu));
        }
    }

    /// A CUDA engine reads a column in pinned host memory and writes its distances there, and a
    /// device buffer lands on the default alignment.
    #[cfg(feature = "cuda")]
    #[test]
    fn pinned_columns_reach_a_cuda_engine() {
        extern crate alloc;
        use alloc::vec::Vec;

        let Ok(capabilities) = Capabilities::enabled_cuda(0) else {
            return crate::testing::skipped("no CUDA device");
        };
        let gpu = Stream::new(capabilities, 0).unwrap();
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let pinned = PinnedAllocator::new(&gpu).unwrap();
        let words = sz::StringsView::from_slices(&["sitting", "sunday", "", "kitten"]);
        let candidates = sz::Strings::copy_in(words, pinned, &cpu).unwrap();
        let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &gpu).unwrap();
        let bytes = engine.distances_workspace(words.len(), 19, &gpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new_in(bytes, DeviceAllocator::new(&gpu).unwrap()).unwrap();
        assert_eq!(workspace.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
        let mut storage = Vec::new_in(pinned);
        storage.resize(words.len(), usize::MAX);
        let mut distances = MatrixSpan::from_slice(&mut storage, [1, words.len()]).unwrap();
        gpu.scope(|scope| engine.distances(scope, candidates.view(), None, None, None, &mut distances, &mut workspace))
            .unwrap();
        assert_eq!(storage[..], [3, 6, 6, 0]);
    }

    /// A column in the CPU's unified memory and a borrowed Arrow tape read like their slices.
    #[test]
    fn cpu_columns_read_like_their_slices() {
        extern crate alloc;
        use alloc::vec::Vec;

        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let unified = UnifiedAllocator::new(&cpu).unwrap();
        let words = ["sitting", "sunday", "", "kitten"];
        let slices = sz::StringsView::from_slices(&words);
        let column = sz::Strings::copy_in(slices, unified, &cpu).unwrap();
        let arrow = sz::StringsView::from_u64_tape(b"sittingsundaykitten", &[0, 7, 13, 13, 19]).unwrap();
        assert!(column.view().iter().eq(slices.iter()) && arrow.iter().eq(slices.iter()));

        let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &cpu).unwrap();
        let workspace_bytes = engine.distances_workspace(words.len(), 19, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new_in(workspace_bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
        let mut from_slices = [0usize; 4];
        let mut from_arrow = [0usize; 4];
        let mut from_column = Vec::new_in(unified);
        from_column.resize(words.len(), usize::MAX);
        for (candidates, distances) in
            [(slices, &mut from_slices[..]), (arrow, &mut from_arrow[..]), (column.view(), &mut from_column[..])]
        {
            let mut distances = MatrixSpan::from_slice(distances, [1, words.len()]).unwrap();
            cpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, &mut workspace))
                .unwrap();
        }
        assert_eq!(from_arrow, from_slices);
        assert_eq!(from_column[..], from_slices);
    }

    /// A verb refuses a stream of another group, or a device buffer of another stream, before
    /// queuing anything, and its scope reports that ahead of its own join.
    #[test]
    fn scopes_refuse_engines_of_another_group() {
        let gpus = [Capabilities::enabled_cuda, Capabilities::enabled_rocm, Capabilities::enabled_metal];
        let Some(gpu) = gpus.into_iter().find_map(|enabled| Stream::new(enabled(0).ok()?, 0).ok()) else {
            return crate::testing::skipped("no GPU device");
        };
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &cpu).unwrap();
        let workspace_bytes = engine.distances_workspace(1, 7, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new_in(workspace_bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
        let mut storage = [0usize; 1];
        let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1]).unwrap();
        let candidates = sz::StringsView::from_slices(&["sitting"]);
        let refused =
            gpu.scope(|scope| engine.distances(scope, candidates, None, None, None, &mut distances, &mut workspace));
        assert_eq!(refused, Err(Status::DeviceCodeMismatch));
        let mut device_workspace =
            DeviceBuffer::<u8>::new_in(workspace_bytes, DeviceAllocator::new(&gpu).unwrap()).unwrap();
        let refused = cpu.scope(|scope| {
            engine.distances(scope, candidates, None, None, None, &mut distances, &mut device_workspace)
        });
        assert_eq!(refused, Err(Status::DeviceMemoryMismatch));
    }

    /// A stream moved into a spawned thread runs a verb there and is freed there.
    #[test]
    fn streams_run_verbs_on_the_thread_they_move_to() {
        extern crate std;
        use alloc::vec::Vec;

        let capabilities = Capabilities::enabled_cuda(0).unwrap_or(Capabilities::enabled_cpu());
        let stream = Stream::new(capabilities, 0).unwrap();
        let worker = std::thread::spawn(move || {
            let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
            let pinned = PinnedAllocator::new(&stream)?;
            let words = sz::StringsView::from_slices(&["sitting", "kitten"]);
            let candidates = sz::Strings::copy_in(words, pinned, &cpu)?;
            let mut storage = Vec::new_in(pinned);
            storage.resize(2, usize::MAX);
            let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &stream)?;
            let bytes = engine.distances_workspace(2, 13, &stream)?.device.fastest_bytes;
            let mut workspace = DeviceBuffer::<u8>::new_in(bytes, DeviceAllocator::new(&stream)?)?;
            let mut distances = MatrixSpan::from_slice(&mut storage, [1, 2])?;
            stream.scope(|scope| {
                engine.distances(scope, candidates.view(), None, None, None, &mut distances, &mut workspace)
            })?;
            Ok::<[usize; 2], Status>([storage[0], storage[1]])
        });
        assert_eq!(worker.join().unwrap(), Ok([3, 0]));
    }

    /// A CUDA engine reads a column in unified memory and agrees with the host engine, which reads
    /// the same column, while host-resident strings are refused rather than read.
    #[cfg(feature = "cuda")]
    #[test]
    fn unified_batches_reach_a_cuda_engine() {
        extern crate alloc;
        use alloc::vec::Vec;

        let Ok(capabilities) = Capabilities::enabled_cuda(0) else {
            return crate::testing::skipped("no CUDA device");
        };
        let gpu = Stream::new(capabilities, 0).unwrap();
        let cpu = Stream::default(Capabilities::enabled_cpu()).unwrap();
        let unified = UnifiedAllocator::new(&gpu).unwrap();
        let queries = ["kitten", "saturday", "Straße"];
        let words = sz::StringsView::from_slices(&["sitting", "sunday", "strasse", "", "kitten"]);
        let candidates = sz::Strings::copy_in(words, unified, &cpu).unwrap();
        let mut device_distances = Vec::new_in(unified);
        device_distances.resize(queries.len() * words.len(), usize::MAX);

        let shape = [queries.len(), words.len()];
        let host = sz::LevenshteinEngine::new(&queries, sz::LevenshteinSymbol::Bytes, &cpu).unwrap();
        let host_workspace_bytes = host.distances_workspace(words.len(), 26, &cpu).unwrap().device.fastest_bytes;
        let mut host_workspace =
            DeviceBuffer::<u8>::new_in(host_workspace_bytes, DeviceAllocator::new(&cpu).unwrap()).unwrap();
        let mut host_distances = [0usize; 15];
        let mut column_distances = [0usize; 15];
        for (candidates, distances) in [(words, &mut host_distances), (candidates.view(), &mut column_distances)] {
            let mut distances = MatrixSpan::from_slice(distances, shape).unwrap();
            cpu.scope(|scope| host.distances(scope, candidates, None, None, None, &mut distances, &mut host_workspace))
                .unwrap();
        }
        assert_eq!(column_distances, host_distances);

        let device = sz::LevenshteinEngine::new(&queries, sz::LevenshteinSymbol::Bytes, &gpu).unwrap();
        let device_bytes = device.distances_workspace(words.len(), 26, &gpu).unwrap().device.fastest_bytes;
        let mut device_workspace =
            DeviceBuffer::<u8>::new_in(device_bytes, DeviceAllocator::new(&gpu).unwrap()).unwrap();
        let mut distances = MatrixSpan::from_slice(&mut device_distances, shape).unwrap();
        gpu.scope(|scope| {
            device.distances(scope, candidates.view(), None, None, None, &mut distances, &mut device_workspace)
        })
        .unwrap();
        assert_eq!(device_distances[..], host_distances[..]);
        let mut distances = MatrixSpan::from_slice(&mut device_distances, shape).unwrap();
        assert_eq!(
            gpu.scope(|scope| device.distances(scope, words, None, None, None, &mut distances, &mut device_workspace)),
            Err(Status::DeviceMemoryMismatch)
        );

        let mut states = Vec::new_in(unified);
        states.resize(words.len(), sz::Sha256::new());
        let mut digests = Vec::new_in(unified);
        digests.resize(words.len(), [0u8; 32]);
        sz::sha256_multistate_update_in(&mut states, candidates.view(), &gpu).unwrap();
        sz::sha256_multistate_digest_in(&states, &mut digests, &gpu).unwrap();
        assert!(words.iter().zip(digests.iter()).all(|(word, digest)| *digest == sz::Sha256::hash(word)));
    }
}
