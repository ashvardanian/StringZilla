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
//! a [`Stream`] of its [`Vendor`], which names the device it queues work on: the default
//! [`CPUStream`], and on a GPU [`Stream::new`] on any device by its ordinal or [`Stream::adopt`]
//! over a vendor stream.
//!
//! File: rust/stringzilla/types.rs
//! Author: Ash Vardanian
//! Date: August 7, 2026

use core::alloc::{AllocError, Allocator, Layout, LayoutError};
use core::ffi::{CStr, c_void};
use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::ops::BitOr;
use core::ptr::NonNull;

use alloc::alloc::Global;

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

/// What an [`Error`] reports: C's `sz_status_t`, each variant holding the header's value.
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
    InvalidUTF8 = -12,
    /// `sz_contains_duplicates_k`: a collection of unique elements holds duplicates.
    ContainsDuplicates = -13,
    /// `sz_overflow_risk_k`: an input is too large for the integer types the algorithm counts in.
    OverflowRisk = -14,
    /// `sz_unexpected_dimensions_k`: input and output sizes contradict each other.
    UnexpectedDimensions = -15,
    /// `sz_missing_gpu_k`: no GPU device answers, so nothing can be prepared or scheduled on one.
    MissingGPU = -16,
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
        Status::InvalidUTF8,
        Status::ContainsDuplicates,
        Status::OverflowRisk,
        Status::UnexpectedDimensions,
        Status::MissingGPU,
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

/// A failure, whether the library reported it or this crate refused the call itself.
///
/// Messages are static, so nothing allocates on the failure path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Error {
    /// The failure's identity, shared by every binding of the library.
    pub status: Status,
    /// This crate's detail when it refused the call itself, else empty.
    pub message: &'static str,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.message {
            "" => fmt::Display::fmt(&self.status, f),
            message => write!(f, "{}: {message}", self.status),
        }
    }
}

impl core::error::Error for Error {}

/// The result of every fallible call in this crate.
pub type Result<Value> = core::result::Result<Value, Error>;

/// Reports a call this crate refused before it reached the library.
pub(crate) fn fail(status: Status, message: &'static str) -> Error {
    Error { status, message }
}

/// Reads the `sz_status_t` a C call returns, matching it against [`Status`] rather than
/// transmuting, so a code the header does not list never lands in an enum it isn't a variant of.
///
/// Every status is either checked or goes through [`StatusCode::infallible`], used only where the
/// call returns `sz_success_k` on every path of a library with its kernels: a capability query
/// that only reads CPUID, HWCAP or the build's probes, or a CPU dispatch point called with
/// [`Capabilities::CPUS`], which the library clamps to a set always holding [`Capability::Serial`]
/// and so always picks a kernel, where every kernel of that dispatch point returns nothing but
/// `sz_success_k`.
pub(crate) trait StatusCode {
    /// `Ok(())` on success, so a method returning `Result` returns the status through `?`.
    fn check(self) -> Result<()>;

    /// Aborts on a failure the rule above excludes, like that of a kernel left out of the build.
    fn infallible(self);
}

impl StatusCode for sz_status_t {
    fn check(self) -> Result<()> {
        match self {
            0 => Ok(()),
            code => Err(fail(Status::from_code(code), "")),
        }
    }

    #[inline]
    fn infallible(self) {
        if self != 0 {
            abort(&fail(Status::from_code(self), "a call that cannot fail did"))
        }
    }
}

/// Unicode normalization forms for UTF-8 normalization operations.
///
/// Corresponds to `sz_normal_form_t` in the C API.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalForm {
    /// Canonical Decomposition. Decomposes precomposed characters into base + combining marks.
    NFD = 0,
    /// Canonical Decomposition followed by Canonical Composition. The most common Unicode form.
    NFC = 1,
    /// Compatibility Decomposition. Decomposes ligatures and compatibility characters.
    NFKD = 2,
    /// Compatibility Decomposition followed by Canonical Composition.
    NFKC = 3,
    /// NFKC with full case folding and without default-ignorable codepoints, the Unicode
    /// `toNFKC_Casefold` that caseless identifiers and search keys are matched on.
    NFKCCasefold = 4,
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
    NEON = 1 << 6,
    /// Arm NEON + AES.
    NEONAES = 1 << 7,
    /// Arm NEON + SHA-256.
    NEONSHA = 1 << 8,
    /// Arm SVE.
    SVE = 1 << 9,
    /// Arm SVE2.
    SVE2 = 1 << 10,
    /// Arm SVE2 + AES.
    SVE2AES = 1 << 11,
    /// RISC-V Vector.
    RVV = 1 << 12,
    /// RISC-V Vector Crypto.
    RVVCrypto = 1 << 13,
    /// WASM SIMD128.
    V128 = 1 << 14,
    /// WASM Relaxed SIMD.
    V128Relaxed = 1 << 15,
    /// LoongArch LASX 256-bit SIMD.
    LoongsonASX = 1 << 16,
    /// Power VSX 128-bit SIMD.
    PowerVSX = 1 << 17,
    /// NVIDIA: every CUDA device.
    CUDA = 1 << 48,
    /// NVIDIA: warp reductions and asynchronous shared-memory copies, from compute capability 8.0.
    Ampere = 1 << 49,
    /// NVIDIA: clusters, from compute capability 9.0.
    Hopper = 1 << 51,
    /// NVIDIA: cluster launch control, from compute capability 10.0.
    Blackwell = 1 << 52,
    /// AMD: every ROCm device.
    ROCm = 1 << 56,
    /// AMD: DPP wavefront shifts, on gfx942.
    CDNA3 = 1 << 57,
    /// AMD: the DPP wavefront shifts of `CDNA3`, on gfx950.
    CDNA4 = 1 << 58,
    /// AMD: DPP row shifts bridged by `v_permlanex16`, on gfx1250 and gfx1251.
    CDNA5 = 1 << 59,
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
    Capability::NEON,
    Capability::NEONAES,
    Capability::NEONSHA,
    Capability::SVE,
    Capability::SVE2,
    Capability::SVE2AES,
    Capability::RVV,
    Capability::RVVCrypto,
    Capability::V128,
    Capability::V128Relaxed,
    Capability::LoongsonASX,
    Capability::PowerVSX,
    Capability::CUDA,
    Capability::Ampere,
    Capability::Hopper,
    Capability::Blackwell,
    Capability::ROCm,
    Capability::CDNA3,
    Capability::CDNA4,
    Capability::CDNA5,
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
/// for ordinal in 0..Capabilities::count_devices_cuda()? {
///     println!("CUDA device {ordinal} runs {}", Capabilities::enabled_cuda(ordinal)?);
/// }
/// # Ok::<(), stringzilla::Error>(())
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Capabilities(sz_capability_t);

impl Capabilities {
    /// Every capability, C's `sz_cap_any_k`.
    pub const ANY: Self = Capabilities(sz_capability_t::MAX);

    /// Every CPU capability, the bits below the first GPU vendor's, C's `sz_cap_cpus_k`.
    pub const CPUS: Self = Capabilities(Capability::CUDA as sz_capability_t - 1);

    /// Every GPU capability, which the CPU never detects or enables, C's `sz_cap_gpus_k`.
    pub const GPUS: Self = Capabilities(
        Capability::CUDA as sz_capability_t
            | Capability::Ampere as sz_capability_t
            | Capability::Hopper as sz_capability_t
            | Capability::Blackwell as sz_capability_t
            | Capability::ROCm as sz_capability_t
            | Capability::CDNA3 as sz_capability_t
            | Capability::CDNA4 as sz_capability_t
            | Capability::CDNA5 as sz_capability_t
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
}

/// Offset of a non-null match `result` inside the haystack starting at `haystack_pointer`.
#[allow(clippy::cast_sign_loss)] // A match never precedes its haystack, so the offset is non-negative.
pub(crate) fn match_offset<T>(result: *const T, haystack_pointer: *const T) -> usize {
    (unsafe { result.offset_from(haystack_pointer) }) as usize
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
    pub fn configure_thread_cpu(self) -> Result<()> {
        unsafe { sz_configure_thread_cpu(self.0) }.check()
    }

    /// How many CUDA devices this process sees, zero without the runtime or without its kernels.
    pub fn count_devices_cuda() -> Result<usize> {
        let mut count: sz_size_t = 0;
        // C reports an empty runtime as `sz_missing_gpu_k`, which for a count means zero.
        match unsafe { sz_count_devices_cuda(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// Capabilities CUDA device `ordinal` supports, as its runtime numbers them, whether or not
    /// their kernels were compiled in; fails with [`Status::MissingGPU`] past the last device.
    pub fn detected_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// CUDA capabilities whose kernels this binary holds code for that device `ordinal` runs,
    /// whether or not it supports them; fails with [`Status::MissingGPU`] past the last device.
    pub fn compiled_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// Capabilities kernels run with on CUDA device `ordinal`: [`Capabilities::detected_cuda`] &
    /// [`Capabilities::compiled_cuda`]. The mask names the vendor, and a stream the device.
    pub fn enabled_cuda(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_cuda(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for ROCm.
    pub fn count_devices_rocm() -> Result<usize> {
        let mut count: sz_size_t = 0;
        match unsafe { sz_count_devices_rocm(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// [`Capabilities::detected_cuda`], for ROCm.
    pub fn detected_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for ROCm.
    pub fn compiled_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for ROCm.
    pub fn enabled_rocm(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_rocm(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::count_devices_cuda`], for Metal.
    pub fn count_devices_metal() -> Result<usize> {
        let mut count: sz_size_t = 0;
        match unsafe { sz_count_devices_metal(&mut count) }.check() {
            Err(Error { status: Status::MissingGPU, .. }) => Ok(0),
            result => result.map(|()| count),
        }
    }

    /// [`Capabilities::detected_cuda`], for Metal.
    pub fn detected_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_detected_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::compiled_cuda`], for Metal.
    pub fn compiled_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_compiled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }

    /// [`Capabilities::enabled_cuda`], for Metal.
    pub fn enabled_metal(ordinal: usize) -> Result<Self> {
        let mut capabilities: sz_capability_t = 0;
        unsafe { sz_capabilities_enabled_metal(ordinal, &mut capabilities) }.check()?;
        Ok(Capabilities(capabilities))
    }
}

mod sealed {
    use super::{Capabilities, Result, c_void, sz_size_t, sz_status_t, sz_stream_t};

    pub trait Sealed {}

    /// What releases a vendor's streams, nothing on the CPU.
    pub trait Vendor {
        const FREE: Option<unsafe extern "C" fn(sz_stream_t)>;
    }

    /// What makes a stream on a vendor's device or adopts one, and reports the mask it dispatches
    /// with.
    pub trait Device {
        const ENABLED: fn(usize) -> Result<Capabilities>;
        const INIT: unsafe extern "C" fn(sz_size_t, *mut sz_stream_t) -> sz_status_t;
        const ADOPT: unsafe extern "C" fn(usize, *mut c_void, *mut sz_stream_t) -> sz_status_t;
    }
}

/// Whose device a [`Stream`] queues on: [`CPU`], or one of the [`GPU`] vendors.
pub trait Vendor: Copy + sealed::Vendor {
    /// The baseline every stream of the vendor carries.
    const CAPABILITY: Capability;
}

/// A [`Vendor`] whose devices have streams and memory of their own.
pub trait GPU: Vendor + sealed::Device {}

/// The host's [`Vendor`], which runs every verb at once.
#[derive(Clone, Copy, Debug)]
pub struct CPU;

impl Vendor for CPU {
    const CAPABILITY: Capability = Capability::Serial;
}

impl sealed::Vendor for CPU {
    const FREE: Option<unsafe extern "C" fn(sz_stream_t)> = None;
}

#[cfg(any(test, feature = "std"))]
pub use vendors::*;

/// The GPU vendors, whose runtimes need `std`.
#[cfg(any(test, feature = "std"))]
mod vendors {
    use super::*;

    unsafe extern "C" {
        fn sz_stream_init_cuda(ordinal: sz_size_t, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_adopt_cuda(ordinal: usize, vendor_stream: *mut c_void, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_free_cuda(stream: sz_stream_t);
        fn sz_stream_init_rocm(ordinal: sz_size_t, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_adopt_rocm(ordinal: usize, vendor_stream: *mut c_void, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_free_rocm(stream: sz_stream_t);
        fn sz_stream_init_metal(ordinal: sz_size_t, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_adopt_metal(ordinal: usize, vendor_stream: *mut c_void, stream: *mut sz_stream_t) -> sz_status_t;
        fn sz_stream_free_metal(stream: sz_stream_t);
    }

    /// NVIDIA's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct CUDA;
    /// AMD's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct HIP;
    /// Apple's [`Vendor`].
    #[derive(Clone, Copy, Debug)]
    pub struct Metal;

    /// [`Stream`] on CUDA.
    ///
    /// # Examples
    ///
    /// ```
    /// use stringzilla::{Capabilities, CUDAStream};
    ///
    /// for ordinal in 0..Capabilities::count_devices_cuda()? {
    ///     let stream = CUDAStream::new(ordinal)?;
    ///     stream.synchronize()?;
    /// }
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub type CUDAStream = Stream<CUDA>;
    /// [`Stream`] on ROCm.
    pub type HIPStream = Stream<HIP>;
    /// [`Stream`] on Metal.
    pub type MetalStream = Stream<Metal>;

    /// [`DeviceAllocator`] on CUDA.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use stringzilla::{
    ///     CPUStream, CUDADeviceAllocator, CUDAPinnedAllocator, CUDAStream, DeviceBuffer, LevenshteinEngine,
    ///     LevenshteinSymbol, MatrixSpan, Strings, StringsView,
    /// };
    ///
    /// let (cpu, stream) = (CPUStream::default(), CUDAStream::new(0)?);
    /// let pinned = CUDAPinnedAllocator::new(&stream)?;
    /// // The host gathers the slices, which a GPU cannot read, into memory the GPU reaches.
    /// let candidates = Strings::to_tape_in(StringsView::from_slices(&["sitting", "kitten"]), pinned, &cpu)?;
    /// let mut storage = Vec::new_in(pinned);
    /// storage.resize(2, 0usize);
    ///
    /// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &stream)?;
    /// let bytes = engine.distances_workspace(2, 13, &stream)?.device.fastest_bytes;
    /// let mut workspace = DeviceBuffer::<u8, _>::new_in(bytes, CUDADeviceAllocator::new(&stream)?)?;
    /// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 2])?;
    /// stream.scope(|scope| engine.distances(candidates.view(), None, None, None, &mut distances, &mut workspace, scope))?;
    /// assert_eq!(storage[..], [3, 0]);
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub type CUDADeviceAllocator<'stream> = DeviceAllocator<'stream, CUDA>;
    /// [`PinnedAllocator`] on CUDA.
    pub type CUDAPinnedAllocator<'stream> = PinnedAllocator<'stream, CUDA>;
    /// [`UnifiedAllocator`] on CUDA.
    pub type CUDAUnifiedAllocator<'stream> = UnifiedAllocator<'stream, CUDA>;
    /// [`DeviceAllocator`] on ROCm.
    pub type HIPDeviceAllocator<'stream> = DeviceAllocator<'stream, HIP>;
    /// [`PinnedAllocator`] on ROCm.
    pub type HIPPinnedAllocator<'stream> = PinnedAllocator<'stream, HIP>;
    /// [`UnifiedAllocator`] on ROCm.
    pub type HIPUnifiedAllocator<'stream> = UnifiedAllocator<'stream, HIP>;
    /// [`DeviceAllocator`] on Metal.
    pub type MetalDeviceAllocator<'stream> = DeviceAllocator<'stream, Metal>;
    /// [`PinnedAllocator`] on Metal.
    pub type MetalPinnedAllocator<'stream> = PinnedAllocator<'stream, Metal>;
    /// [`UnifiedAllocator`] on Metal.
    pub type MetalUnifiedAllocator<'stream> = UnifiedAllocator<'stream, Metal>;

    impl Vendor for CUDA {
        const CAPABILITY: Capability = Capability::CUDA;
    }

    impl Vendor for HIP {
        const CAPABILITY: Capability = Capability::ROCm;
    }

    impl Vendor for Metal {
        const CAPABILITY: Capability = Capability::Metal;
    }

    impl GPU for CUDA {}
    impl GPU for HIP {}
    impl GPU for Metal {}

    impl sealed::Vendor for CUDA {
        const FREE: Option<unsafe extern "C" fn(sz_stream_t)> = Some(sz_stream_free_cuda);
    }

    impl sealed::Vendor for HIP {
        const FREE: Option<unsafe extern "C" fn(sz_stream_t)> = Some(sz_stream_free_rocm);
    }

    impl sealed::Vendor for Metal {
        const FREE: Option<unsafe extern "C" fn(sz_stream_t)> = Some(sz_stream_free_metal);
    }

    impl sealed::Device for CUDA {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_cuda;
        const INIT: unsafe extern "C" fn(sz_size_t, *mut sz_stream_t) -> sz_status_t = sz_stream_init_cuda;
        const ADOPT: unsafe extern "C" fn(usize, *mut c_void, *mut sz_stream_t) -> sz_status_t = sz_stream_adopt_cuda;
    }

    impl sealed::Device for HIP {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_rocm;
        const INIT: unsafe extern "C" fn(sz_size_t, *mut sz_stream_t) -> sz_status_t = sz_stream_init_rocm;
        const ADOPT: unsafe extern "C" fn(usize, *mut c_void, *mut sz_stream_t) -> sz_status_t = sz_stream_adopt_rocm;
    }

    impl sealed::Device for Metal {
        const ENABLED: fn(usize) -> Result<Capabilities> = Capabilities::enabled_metal;
        const INIT: unsafe extern "C" fn(sz_size_t, *mut sz_stream_t) -> sz_status_t = sz_stream_init_metal;
        const ADOPT: unsafe extern "C" fn(usize, *mut c_void, *mut sz_stream_t) -> sz_status_t = sz_stream_adopt_metal;
    }
}

/// A stream of one vendor's device, where engines, [`StringsView`] conversions and allocators queue
/// work: a library record made by [`Stream::new`] or [`Stream::adopt`], and always null on the CPU.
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
/// use stringzilla::CPUStream;
///
/// let cpu = CPUStream::default();
/// assert!(cpu.as_raw().is_null());
/// cpu.synchronize()?;
/// # Ok::<(), stringzilla::Error>(())
/// ```
#[derive(Debug)]
pub struct Stream<V: Vendor = CPU> {
    capabilities: Capabilities,
    handle: sz_stream_t,
    vendor: PhantomData<V>,
}

/// [`Stream`] on the CPU.
pub type CPUStream = Stream<CPU>;

// C calls enter the device the record names (`sz_device_enter_cuda_`).
unsafe impl<V: Vendor> Send for Stream<V> {}
// A CPU stream's record is null, so threads share nothing through it.
unsafe impl Sync for Stream<CPU> {}

impl Default for Stream<CPU> {
    /// The CPU's stream, dispatching with whatever [`Capabilities::enabled_cpu`] holds.
    fn default() -> Self {
        Stream { capabilities: Capabilities::CPUS, handle: core::ptr::null_mut(), vendor: PhantomData }
    }
}

impl<V: GPU> Stream<V> {
    /// A new stream on device `ordinal` of the vendor, dispatching with the mask enabled there, and
    /// freed on drop.
    ///
    /// Fails with [`Status::MissingGPU`] past the last device or where this build lacks the vendor.
    pub fn new(ordinal: usize) -> Result<Self> {
        let capabilities = V::ENABLED(ordinal)?;
        let mut handle = core::ptr::null_mut();
        unsafe { V::INIT(ordinal, &mut handle) }.check()?;
        Ok(Stream { capabilities, handle, vendor: PhantomData })
    }

    /// Wraps `vendor_stream`, a `cudaStream_t`, a `hipStream_t` or an `id<MTLCommandQueue>` the
    /// caller made on device `ordinal` and keeps owning, dispatching with the mask enabled there;
    /// the drop frees the wrapping record and leaves the vendor stream alone.
    ///
    /// Fails like [`Stream::new`]. A null `vendor_stream` is that device's default queue, or on
    /// Metal, which has none, a new one of the library's own.
    ///
    /// # Safety
    ///
    /// `vendor_stream` must be null or a live stream of the vendor on device `ordinal`, and outlive
    /// the result.
    pub unsafe fn adopt(ordinal: usize, vendor_stream: *mut c_void) -> Result<Self> {
        let capabilities = V::ENABLED(ordinal)?;
        let mut handle = core::ptr::null_mut();
        unsafe { V::ADOPT(ordinal, vendor_stream, &mut handle) }.check()?;
        Ok(Stream { capabilities, handle, vendor: PhantomData })
    }
}

impl<V: Vendor> Stream<V> {
    /// Borrows a stream record the caller made and keeps owning, wrapped so that dropping it never
    /// frees the handle.
    ///
    /// # Safety
    ///
    /// `capabilities` must be of the vendor, `handle` must be null or a live record of its device,
    /// as [`Stream::new`] or [`Stream::adopt`] make, null on the CPU, and outlive the result.
    pub unsafe fn from_raw(capabilities: Capabilities, handle: sz_stream_t) -> ManuallyDrop<Self> {
        ManuallyDrop::new(Stream { capabilities, handle, vendor: PhantomData })
    }

    /// The capabilities every consumer of this stream dispatches with.
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    /// The library record, null on the CPU.
    pub fn as_raw(&self) -> sz_stream_t {
        self.handle
    }

    /// Waits for everything queued on this stream, after which whatever its verbs wrote is readable
    /// from the host. The CPU has nothing to wait for.
    pub fn synchronize(&self) -> Result<()> {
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
    ///     DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, Stream, StringsView,
    /// };
    ///
    /// let stream = Stream::default();
    /// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &stream)?;
    /// let workspace_bytes = engine.distances_workspace(1, 7, &stream)?.device.fastest_bytes;
    /// let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes)?;
    /// let mut storage = [0usize; 1];
    /// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1])?;
    /// let candidates = StringsView::from_slices(&["sitting"]);
    /// stream.scope(|scope| engine.distances(candidates, None, None, None, &mut distances, &mut workspace, scope))?;
    /// assert_eq!(storage[0], 3);
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub fn scope<'env, Output>(
        &'env self,
        body: impl for<'scope> FnOnce(&'scope Scope<'scope, 'env, V>) -> Result<Output>,
    ) -> Result<Output> {
        let join = JoinOnDrop(self);
        let output = body(&Scope { stream: self, scope: PhantomData });
        drop(join);
        output
    }
}

impl<V: Vendor> Drop for Stream<V> {
    fn drop(&mut self) {
        if let Some(free) = V::FREE {
            unsafe { free(self.handle) };
        }
    }
}

/// Joins a stream when dropped, at the end of a [`Stream::scope`] or while its body unwinds.
struct JoinOnDrop<'stream, V: Vendor>(&'stream Stream<V>);

impl<V: Vendor> Drop for JoinOnDrop<'_, V> {
    fn drop(&mut self) {
        if let Err(error) = self.0.synchronize() {
            abort(&fail(error.status, "the device may still write what the scope borrowed"))
        }
    }
}

/// Aborts even without `std`, as no panic unwinds out of an `extern "C"` function.
#[cold]
extern "C" fn abort(error: &Error) -> ! {
    panic!("{error}")
}

/// The span of a [`Stream::scope`] body, which every engine verb takes to queue on that stream.
///
/// A verb borrows what it reads and writes for `'scope`, which ends only once the stream is joined.
///
/// Only an engine of the stream's own vendor queues on it:
///
/// ```compile_fail,E0308
/// use stringzilla::{
///     CPUStream, CUDAStream, DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, StringsView,
/// };
///
/// let (cpu, gpu) = (CPUStream::default(), CUDAStream::new(0).unwrap());
/// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &gpu).unwrap();
/// let (words, mut storage) = (StringsView::from_slices(&["sitting"]), [0usize; 1]);
/// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1]).unwrap();
/// let mut workspace = DeviceBuffer::<u8>::new(1024).unwrap();
/// cpu.scope(|scope| engine.distances(words, None, None, None, &mut distances, &mut workspace, scope));
/// ```
pub struct Scope<'scope, 'env: 'scope, V: Vendor = CPU> {
    stream: &'env Stream<V>,
    scope: PhantomData<&'scope mut &'scope ()>,
}

impl<V: Vendor> Scope<'_, '_, V> {
    /// The stream every verb of this scope queues on, whose capabilities it dispatches with.
    pub fn stream(&self) -> &Stream<V> {
        self.stream
    }

    /// Queues a copy of `bytes` from `source` to `target` behind the stream's work, while the CPU
    /// copies at once. Fails with [`Status::DeviceMemoryMismatch`] for a range the device refuses.
    ///
    /// # Safety
    /// Both ranges must be valid for `bytes` and disjoint. Keep both alive and the source
    /// unchanged, and leave the target alone on the host, until the stream is joined.
    pub unsafe fn memory_copy(&self, target: *mut u8, source: *const u8, bytes: usize) -> Result<()> {
        let (capabilities, stream) = (self.stream.capabilities.0, self.stream.handle);
        unsafe { sz_memory_copy_best(target.cast(), source.cast(), bytes, capabilities, stream) }.check()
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
    /// assert_eq!(MatrixSpan::from_slice(&mut storage, [2, 2]).err().map(|error| error.status), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub fn from_slice(data: &'a mut [Scalar], shape: [usize; RANK]) -> Result<Self> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        let mut strides_bytes = [0isize; RANK];
        let mut inner_entries: usize = 1;
        for axis in (0..RANK).rev() {
            strides_bytes[axis] = inner_entries
                .checked_mul(entry_bytes)
                .and_then(|bytes| isize::try_from(bytes).ok())
                .ok_or(fail(Status::OverflowRisk, "the strides overflow"))?;
            inner_entries =
                inner_entries.checked_mul(shape[axis]).ok_or(fail(Status::OverflowRisk, "the shape overflows"))?;
        }
        let length = data.len();
        let span = Self::from_slice_strided(data, shape, strides_bytes)?;
        if length != inner_entries {
            return Err(fail(Status::UnexpectedDimensions, "the data must hold exactly the entries of the shape"));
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
    /// assert_eq!(overlapping.err().map(|error| error.status), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub fn from_slice_strided(
        data: &'a mut [Scalar],
        shape: [usize; RANK],
        strides_bytes: [isize; RANK],
    ) -> Result<Self> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        if strides_bytes.iter().any(|&stride| stride < 0 || !(stride as usize).is_multiple_of(entry_bytes)) {
            return Err(fail(Status::UnexpectedDimensions, "a stride must be a non-negative multiple of the entry"));
        }
        if let Some(last) = RANK.checked_sub(1)
            && strides_bytes[last] != entry_bytes as isize
        {
            return Err(fail(Status::UnexpectedDimensions, "the last axis must be dense"));
        }
        let mut extent_bytes = entry_bytes;
        if shape.contains(&0) {
            extent_bytes = 0;
        } else if let Some(last) = RANK.checked_sub(1) {
            extent_bytes =
                shape[last].checked_mul(entry_bytes).ok_or(fail(Status::OverflowRisk, "the extent overflows"))?;
            for axis in (0..last).rev().filter(|&axis| shape[axis] > 1) {
                let stride_bytes = strides_bytes[axis] as usize;
                if stride_bytes < extent_bytes {
                    return Err(fail(Status::UnexpectedDimensions, "the axes must not overlap"));
                }
                extent_bytes = stride_bytes
                    .checked_mul(shape[axis] - 1)
                    .and_then(|outer| outer.checked_add(extent_bytes))
                    .ok_or(fail(Status::OverflowRisk, "the extent overflows"))?;
            }
        }
        if extent_bytes > core::mem::size_of_val(data) {
            return Err(fail(Status::UnexpectedDimensions, "the data is shorter than the layout"));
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
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub fn from_slice(data: &'a mut [Scalar]) -> Result<Self> {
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
    /// assert_eq!(VectorSpan::from_slice_strided(&mut storage, 4, 8).err().map(|error| error.status), Some(Status::UnexpectedDimensions));
    /// # Ok::<(), stringzilla::Error>(())
    /// ```
    pub fn from_slice_strided(data: &'a mut [Scalar], dims: usize, stride_bytes: isize) -> Result<Self> {
        let entry_bytes = core::mem::size_of::<Scalar>();
        if stride_bytes <= 0 || !(stride_bytes as usize).is_multiple_of(entry_bytes) {
            return Err(fail(Status::UnexpectedDimensions, "the stride must be a positive multiple of the entry"));
        }
        let extent_bytes = match dims {
            0 => 0,
            dims => (stride_bytes as usize)
                .checked_mul(dims - 1)
                .and_then(|outer| outer.checked_add(entry_bytes))
                .ok_or(fail(Status::OverflowRisk, "the extent overflows"))?,
        };
        if extent_bytes > core::mem::size_of_val(data) {
            return Err(fail(Status::UnexpectedDimensions, "the data is shorter than the layout"));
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

/// Memory the host and the device of one stream both address, which the library allocates only when
/// a caller names this allocator: managed memory on CUDA and ROCm, and a shared buffer on Metal.
///
/// It implements the standard [`Allocator`](core::alloc::Allocator), so `Vec::new_in`, a
/// [`Strings`] and every other allocator-aware collection places its contents there. A layout
/// aligned more strictly than the library's blocks is refused. Workspaces belong in a
/// [`DeviceBuffer`], and outputs and verdict words the host reads in a [`PinnedAllocator`].
///
/// A stream of another vendor does not compile:
///
/// ```compile_fail,E0308
/// use stringzilla::{CUDAUnifiedAllocator, HIPStream};
///
/// let stream = HIPStream::new(0).unwrap();
/// let unified = CUDAUnifiedAllocator::new(&stream);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct UnifiedAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> UnifiedAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        Ok(UnifiedAllocator { memory: StreamMemory::unified(stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.memory.stream.capabilities
    }
}

unsafe impl<V: GPU> Allocator for UnifiedAllocator<'_, V> {
    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }
}

/// Host memory the device of one stream reads and writes without staging, for outputs and verdict
/// words the host reads and tapes it rewrites between rounds, as its pages never migrate:
/// page-locked blocks on CUDA and ROCm, and a shared buffer on Metal.
///
/// It implements the standard [`Allocator`](core::alloc::Allocator). A layout aligned more strictly
/// than the library's blocks is refused.
#[derive(Clone, Copy, Debug)]
pub struct PinnedAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> PinnedAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        Ok(PinnedAllocator { memory: StreamMemory::pinned(stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.memory.stream.capabilities
    }
}

unsafe impl<V: GPU> Allocator for PinnedAllocator<'_, V> {
    fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }
}

/// Memory only the device of one stream addresses, held by a [`DeviceBuffer`]: device-local blocks
/// on CUDA and ROCm, and a shared buffer on Metal.
///
/// It implements no standard [`Allocator`](core::alloc::Allocator), whose blocks the host may read
/// and write, so no collection takes it:
///
/// ```compile_fail,E0277
/// use stringzilla::{CUDADeviceAllocator, CUDAStream};
///
/// let stream = CUDAStream::new(0).unwrap();
/// let bytes: Vec<u8, _> = Vec::new_in(CUDADeviceAllocator::new(&stream).unwrap());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct DeviceAllocator<'stream, V: GPU> {
    memory: StreamMemory<'stream, V>,
}

impl<'stream, V: GPU> DeviceAllocator<'stream, V> {
    /// Allocates on `stream`, or fails with [`Status::MissingGPU`] where this build lacks the
    /// vendor, or for a null stream, which names no device.
    pub fn new(stream: &'stream Stream<V>) -> Result<Self> {
        if stream.handle.is_null() {
            return Err(fail(Status::MissingGPU, "a null stream names no device"));
        }
        Ok(DeviceAllocator { memory: StreamMemory::device(stream)? })
    }

    /// The capabilities whose memory every block comes from.
    pub fn capabilities(&self) -> Capabilities {
        self.memory.stream.capabilities
    }
}

/// A block where a stream computes, for scratch and uploaded inputs: no `Deref`, no indexing, no
/// iteration, as only the verbs read and write it. One in a [`DeviceAllocator`] serves the stream
/// that allocator borrows, and one on the heap serves every CPU stream and compiles on no other:
///
/// ```compile_fail,E0271
/// use stringzilla::{CUDAStream, DeviceBuffer, LevenshteinEngine, LevenshteinSymbol, MatrixSpan, StringsView};
///
/// let gpu = CUDAStream::new(0).unwrap();
/// let engine = LevenshteinEngine::new(&["kitten"], LevenshteinSymbol::Bytes, &gpu).unwrap();
/// let (words, mut storage) = (StringsView::from_slices(&["sitting"]), [0usize; 1]);
/// let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1]).unwrap();
/// let mut workspace = DeviceBuffer::<u8>::new(1024).unwrap();
/// gpu.scope(|scope| engine.distances(words, None, None, None, &mut distances, &mut workspace, scope));
/// ```
///
/// It starts uninitialized and lands on [`DEFAULT_ALIGNMENT`], which every workspace needs.
#[derive(Debug)]
pub struct DeviceBuffer<Scalar: Copy, Alloc: StreamAllocator = Global> {
    start: NonNull<Scalar>,
    count: usize,
    allocator: Alloc,
}

impl<Scalar: Copy> DeviceBuffer<Scalar> {
    /// `count` scalars on the heap, for the verbs of a CPU stream; fails like
    /// [`DeviceBuffer::new_in`].
    pub fn new(count: usize) -> Result<Self> {
        Self::new_in(count, Global)
    }
}

impl<Scalar: Copy, Alloc: StreamAllocator> DeviceBuffer<Scalar, Alloc> {
    /// `count` scalars from `allocator`; fails with [`Status::OverflowRisk`] past the address
    /// space and with [`Status::BadAlloc`] when the device has no room.
    pub fn new_in(count: usize, allocator: Alloc) -> Result<Self> {
        let layout = Self::layout(count).map_err(|_| fail(Status::OverflowRisk, "the buffer overflows"))?;
        let block = allocator.allocate_block(layout).map_err(|_| fail(Status::BadAlloc, "no memory for the buffer"))?;
        Ok(DeviceBuffer { start: block.cast(), count, allocator })
    }

    fn layout(count: usize) -> core::result::Result<Layout, LayoutError> {
        Layout::array::<Scalar>(count)?.align_to(DEFAULT_ALIGNMENT)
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

impl<Scalar: Copy, Alloc: StreamAllocator> Drop for DeviceBuffer<Scalar, Alloc> {
    fn drop(&mut self) {
        if let Ok(layout) = Self::layout(self.count) {
            unsafe { self.allocator.deallocate_block(self.start.cast(), layout) }
        }
    }
}

/// Memory a [`DeviceBuffer`] lives in: that of a [`DeviceAllocator`], or the heap of
/// [`Global`](alloc::alloc::Global) for CPU streams.
pub trait StreamAllocator: sealed::Sealed {
    /// Whose streams the memory serves.
    type Vendor: Vendor;
    #[doc(hidden)]
    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError>;
    /// # Safety
    /// `block` must come from this allocator with the same `layout`.
    #[doc(hidden)]
    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout);
    #[doc(hidden)]
    fn serves(&self, stream: &Stream<Self::Vendor>) -> bool;
}

impl sealed::Sealed for Global {}
impl StreamAllocator for Global {
    type Vendor = CPU;

    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.allocate(layout)
    }

    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.deallocate(block, layout) }
    }

    fn serves(&self, _: &Stream) -> bool {
        true
    }
}

impl<V: Vendor> sealed::Sealed for StreamMemory<'_, V> {}
impl<V: Vendor> StreamAllocator for StreamMemory<'_, V> {
    type Vendor = V;

    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.allocate(layout)
    }

    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.deallocate(block, layout) }
    }

    fn serves(&self, stream: &Stream<V>) -> bool {
        core::ptr::eq(self.stream, stream)
    }
}

impl<V: GPU> sealed::Sealed for DeviceAllocator<'_, V> {}
impl<V: GPU> StreamAllocator for DeviceAllocator<'_, V> {
    type Vendor = V;

    fn allocate_block(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        self.memory.allocate(layout)
    }

    unsafe fn deallocate_block(&self, block: NonNull<u8>, layout: Layout) {
        unsafe { self.memory.deallocate(block, layout) }
    }

    fn serves(&self, stream: &Stream<V>) -> bool {
        self.memory.serves(stream)
    }
}

/// Memory a verb on a stream of `V` writes until the scope joins: a [`DeviceBuffer`] whose
/// allocator serves that stream, refused on another with [`Status::DeviceMemoryMismatch`], or a
/// host slice a CPU stream writes.
pub trait StreamWrite<'scope, Scalar: Copy, V: Vendor = CPU>: sealed::Sealed {
    #[doc(hidden)]
    fn as_raw_mut(self, stream: &Stream<V>) -> Result<(*mut Scalar, usize)>;
}

impl<Scalar: Copy> sealed::Sealed for &mut [Scalar] {}
impl<'scope, Scalar: Copy> StreamWrite<'scope, Scalar> for &'scope mut [Scalar] {
    fn as_raw_mut(self, _: &Stream) -> Result<(*mut Scalar, usize)> {
        Ok((self.as_mut_ptr(), self.len()))
    }
}

impl<Scalar: Copy, Alloc: StreamAllocator> sealed::Sealed for &mut DeviceBuffer<Scalar, Alloc> {}
impl<'scope, Scalar: Copy, V: Vendor, Alloc: StreamAllocator<Vendor = V>> StreamWrite<'scope, Scalar, V>
    for &'scope mut DeviceBuffer<Scalar, Alloc>
{
    fn as_raw_mut(self, stream: &Stream<V>) -> Result<(*mut Scalar, usize)> {
        if !self.allocator.serves(stream) {
            return Err(fail(Status::DeviceMemoryMismatch, "the buffer serves another stream"));
        }
        Ok((self.as_mut_ptr(), self.count))
    }
}

/// Signature of the `sz_allocator_init_*_best` initializers [`StreamMemory`] wraps.
type AllocatorInit = unsafe extern "C" fn(*mut sz_allocator_t, sz_capability_t) -> sz_status_t;

/// One kind of memory of the device of a stream, the host heap for a CPU stream: what the
/// allocators above hand out, and scratch of the verbs taking a stream of any vendor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamMemory<'stream, V: Vendor> {
    stream: &'stream Stream<V>,
    policy: sz_allocator_t,
}

impl<'stream, V: Vendor> StreamMemory<'stream, V> {
    fn unified(stream: &'stream Stream<V>) -> Result<Self> {
        Self::new(sz_allocator_init_unified_best, stream)
    }

    pub(crate) fn pinned(stream: &'stream Stream<V>) -> Result<Self> {
        Self::new(sz_allocator_init_pinned_best, stream)
    }

    pub(crate) fn device(stream: &'stream Stream<V>) -> Result<Self> {
        Self::new(sz_allocator_init_device_best, stream)
    }

    fn new(init: AllocatorInit, stream: &'stream Stream<V>) -> Result<Self> {
        let mut policy = sz_allocator_t { allocate: None, reallocate: None, free: None, handle: core::ptr::null_mut() };
        unsafe { init(&mut policy, stream.capabilities.0) }.check()?;
        Ok(StreamMemory { stream, policy })
    }

    pub(crate) fn allocate(&self, layout: Layout) -> core::result::Result<NonNull<[u8]>, AllocError> {
        if layout.size() == 0 {
            let dangling = NonNull::new(core::ptr::without_provenance_mut::<u8>(layout.align())).ok_or(AllocError)?;
            return Ok(NonNull::slice_from_raw_parts(dangling, 0));
        }
        let (allocate, free) = self.policy.allocate.zip(self.policy.free).ok_or(AllocError)?;
        let block = unsafe { allocate(layout.size(), self.policy.handle, self.stream.handle) } as *mut u8;
        let block = NonNull::new(block).ok_or(AllocError)?;
        if block.as_ptr().addr() % layout.align() != 0 {
            unsafe { free(block.as_ptr().cast(), layout.size(), self.policy.handle, self.stream.handle) };
            return Err(AllocError);
        }
        Ok(NonNull::slice_from_raw_parts(block, layout.size()))
    }

    /// # Safety
    /// `block` must come from [`StreamMemory::allocate`] with the same `layout`.
    pub(crate) unsafe fn deallocate(&self, block: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        if let Some(free) = self.policy.free {
            unsafe { free(block.as_ptr().cast(), layout.size(), self.policy.handle, self.stream.handle) };
        }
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
    use crate::testing::{on_first_gpu, status_of};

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

        fn check<V: GPU>(ordinal: usize) -> Result<()> {
            let stream = Stream::<V>::new(ordinal)?;
            assert!(!stream.as_raw().is_null());
            assert_eq!(Ok(stream.capabilities()), V::ENABLED(ordinal));
            stream.synchronize()
        }
        fn adopt_null<V: GPU>(ordinal: usize) -> Result<()> {
            unsafe { Stream::<V>::adopt(ordinal, core::ptr::null_mut()) }?.synchronize()
        }
        type Producers = (
            fn() -> Result<usize>,
            fn(usize) -> Result<Capabilities>,
            fn(usize) -> Result<Capabilities>,
            fn(usize) -> Result<Capabilities>,
            fn(usize) -> Result<()>,
            fn(usize) -> Result<()>,
        );
        let vendors: [Producers; 3] = [
            (
                Capabilities::count_devices_cuda,
                Capabilities::detected_cuda,
                Capabilities::compiled_cuda,
                Capabilities::enabled_cuda,
                check::<CUDA>,
                adopt_null::<CUDA>,
            ),
            (
                Capabilities::count_devices_rocm,
                Capabilities::detected_rocm,
                Capabilities::compiled_rocm,
                Capabilities::enabled_rocm,
                check::<HIP>,
                adopt_null::<HIP>,
            ),
            (
                Capabilities::count_devices_metal,
                Capabilities::detected_metal,
                Capabilities::compiled_metal,
                Capabilities::enabled_metal,
                check::<Metal>,
                adopt_null::<Metal>,
            ),
        ];
        for (count_devices, detected, compiled, enabled, check, adopt) in vendors {
            let count = count_devices().unwrap();
            assert_eq!(status_of(enabled(count)), Some(Status::MissingGPU));
            assert_eq!(status_of(check(count)), Some(Status::MissingGPU));
            assert_eq!(status_of(adopt(count)), Some(Status::MissingGPU));
            for ordinal in 0..count {
                let supported = detected(ordinal).unwrap();
                assert_eq!(supported.bits() & Capabilities::CPUS.bits(), 0);
                assert_eq!(enabled(ordinal).unwrap().bits(), supported.bits() & compiled(ordinal).unwrap().bits());
                assert_eq!(check(ordinal), Ok(()));
                assert_eq!(adopt(ordinal), Ok(()));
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
        assert_eq!(status_of(missing_kernel.check()), Some(Status::MissingKernel));
        assert_eq!(Status::MissingKernel.to_string(), "no kernel for these capabilities");
        assert_eq!(status_of((-23 as sz_status_t).check()), Some(Status::Unsupported));
        // A code the header does not list, like a positive caveat, is a failure named as such.
        let unlisted: [sz_status_t; 2] = [1, -11];
        for code in unlisted {
            assert_eq!(status_of(code.check()), Some(Status::Unrecognized));
        }
        assert_eq!(Status::Unrecognized.to_string(), "an unrecognized status");
    }

    #[test]
    fn const_constructors_build_at_compile_time() {
        // Each constant is built at compile time, so dropping a `const fn` breaks the build,
        // not this run.
        const SPAN: sz::IndexSpan = sz::IndexSpan::new(6, 5);
        const WHITESPACE: sz::Byteset = sz::Byteset::from_bytes(b" \t\r\n");
        const TOP_TWO_DESCENDING: sz::SortOrderOptions =
            sz::SortOrderOptions { reverse: false, uncased: false, top: None }.reversed().top(2);

        assert_eq!(SPAN.extract(b"Hello World"), Some(&b"World"[..]));
        assert_eq!(sz::IndexSpan::new(usize::MAX, 2).extract(b"Hello World"), None);
        assert_eq!(sz::find_byteset("ab cd", WHITESPACE), Some(2));

        let fruits = ["banana", "apple", "cherry"];
        let mut order = [0; 3];
        sz::sort_order(&fruits, &mut order, TOP_TWO_DESCENDING).expect("sort_order failed");
        assert_eq!(fruits[order[0]], "cherry");
    }

    /// A dense block needs exactly its entries, and a shape whose extent overflows says so.
    #[test]
    fn dense_tensor_spans_need_exactly_their_entries() {
        let mut storage = [0u8; 6];
        let strides =
            TensorSpan::from_slice(&mut storage, [1, 2, 3]).map(|span| [0, 1, 2].map(|dim| span.stride_bytes(dim)));
        assert_eq!(strides, Ok([6, 3, 1]));
        assert_eq!(status_of(TensorSpan::from_slice(&mut storage[..5], [1, 2, 3])), Some(Status::UnexpectedDimensions));
        assert_eq!(status_of(MatrixSpan::from_slice(&mut storage, [2, usize::MAX])), Some(Status::OverflowRisk));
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
        assert_eq!(status_of(fits(6, [2, 3], [16, 4])), Some(Status::UnexpectedDimensions));
        for strides in [[-16, 4], [18, 4], [16, 8], [8, 4]] {
            assert_eq!(status_of(fits(7, [2, 3], strides)), Some(Status::UnexpectedDimensions));
        }
        assert_eq!(fits(0, [0, 3], [16, 4]), Ok([0, 3]));
        assert_eq!(status_of(fits(7, [1, usize::MAX], [0, 4])), Some(Status::OverflowRisk));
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
        assert_eq!(status_of(fits(4, 3, 16)), Some(Status::UnexpectedDimensions));
        for stride in [0, -8, 12] {
            assert_eq!(status_of(fits(5, 1, stride)), Some(Status::UnexpectedDimensions));
        }
        assert_eq!(fits(0, 0, 8), Ok(0));
        assert_eq!(status_of(fits(5, usize::MAX, 16)), Some(Status::OverflowRisk));
    }

    /// A pinned block comes zeroed when asked, the host reads what it writes, an empty one keeps
    /// its alignment, and a vector in it keeps its bytes as it grows and shrinks.
    #[test]
    fn pinned_allocator_blocks_are_host_readable_and_zeroable() {
        use core::alloc::{Allocator, Layout};

        fn check<V: GPU>(gpu: &Stream<V>) {
            let pinned = PinnedAllocator::new(gpu).unwrap();
            let layout = Layout::from_size_align(64, 8).unwrap();
            let block = pinned.allocate_zeroed(layout).unwrap();
            let bytes = unsafe { core::slice::from_raw_parts_mut(block.cast::<u8>().as_ptr(), 64) };
            assert!(bytes.iter().all(|&byte| byte == 0));
            bytes[63] = 0x5A;
            assert_eq!(bytes[63], 0x5A);
            unsafe { pinned.deallocate(block.cast(), layout) };
            let empty = pinned.allocate(Layout::from_size_align(0, 256).unwrap()).unwrap();
            assert_eq!(empty.as_ptr().cast::<u8>().addr() % 256, 0);

            let mut grown = alloc::vec::Vec::new_in(pinned);
            grown.extend_from_slice(b"kitten");
            grown.reserve_exact(4096);
            grown.extend_from_slice(b"sitting");
            grown.shrink_to_fit();
            assert_eq!(grown[..], *b"kittensitting");
        }
        on_first_gpu(check, check, check);
    }

    /// A device buffer on the heap lands on the default alignment, an empty one included, and is
    /// freed on drop.
    #[test]
    fn device_buffers_on_the_heap_are_aligned() {
        let mut words = DeviceBuffer::<u64>::new(100).unwrap();
        let mut empty = DeviceBuffer::<u8>::new(0).unwrap();
        assert!(words.len() == 100 && !words.is_empty() && empty.is_empty());
        assert_eq!(words.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
        assert_eq!(empty.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
    }

    /// A device buffer refuses a size past the address space, and the device memory of any vendor a
    /// null stream.
    #[test]
    fn device_memory_refuses_what_it_cannot_hold() {
        fn check<V: GPU>() {
            let null = unsafe { Stream::<V>::from_raw(V::CAPABILITY.into(), core::ptr::null_mut()) };
            assert_eq!(status_of(DeviceAllocator::new(&null)), Some(Status::MissingGPU));
        }
        check::<CUDA>();
        check::<HIP>();
        check::<Metal>();
        assert_eq!(status_of(DeviceBuffer::<u64>::new(usize::MAX)), Some(Status::OverflowRisk));
    }

    /// A CUDA engine reads a column in pinned host memory and writes its distances there, and a
    /// device buffer lands on the default alignment.
    #[cfg(feature = "cuda")]
    #[test]
    fn pinned_columns_reach_a_cuda_engine() {
        extern crate alloc;
        use alloc::vec::Vec;

        let Ok(gpu) = CUDAStream::new(0) else {
            return crate::testing::skipped("no CUDA device");
        };
        let cpu = Stream::default();
        let pinned = CUDAPinnedAllocator::new(&gpu).unwrap();
        let words = sz::StringsView::from_slices(&["sitting", "sunday", "", "kitten"]);
        let candidates = sz::Strings::to_tape_in(words, pinned, &cpu).unwrap();
        let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &gpu).unwrap();
        let bytes = engine.distances_workspace(words.len(), 19, &gpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8, _>::new_in(bytes, CUDADeviceAllocator::new(&gpu).unwrap()).unwrap();
        assert_eq!(workspace.as_mut_ptr().addr() % DEFAULT_ALIGNMENT, 0);
        let mut storage = Vec::new_in(pinned);
        storage.resize(words.len(), usize::MAX);
        let mut distances = MatrixSpan::from_slice(&mut storage, [1, words.len()]).unwrap();
        gpu.scope(|scope| engine.distances(candidates.view(), None, None, None, &mut distances, &mut workspace, scope))
            .unwrap();
        assert_eq!(storage[..], [3, 6, 6, 0]);
    }

    /// A column on the heap and a borrowed Arrow tape read like their slices.
    #[test]
    fn cpu_columns_read_like_their_slices() {
        extern crate alloc;
        use alloc::vec::Vec;

        let cpu = Stream::default();
        let words = ["sitting", "sunday", "", "kitten"];
        let slices = sz::StringsView::from_slices(&words);
        let column = sz::Strings::to_tape_in(slices, Global, &cpu).unwrap();
        let arrow = sz::StringsView::from_u64_tape(b"sittingsundaykitten", &[0, 7, 13, 13, 19]).unwrap();
        assert!(column.view().iter().eq(slices.iter()) && arrow.iter().eq(slices.iter()));

        let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, &cpu).unwrap();
        let workspace_bytes = engine.distances_workspace(words.len(), 19, &cpu).unwrap().device.fastest_bytes;
        let mut workspace = DeviceBuffer::<u8>::new(workspace_bytes).unwrap();
        let mut from_slices = [0usize; 4];
        let mut from_arrow = [0usize; 4];
        let mut from_column = Vec::new();
        from_column.resize(words.len(), usize::MAX);
        for (candidates, distances) in
            [(slices, &mut from_slices[..]), (arrow, &mut from_arrow[..]), (column.view(), &mut from_column[..])]
        {
            let mut distances = MatrixSpan::from_slice(distances, [1, words.len()]).unwrap();
            cpu.scope(|scope| engine.distances(candidates, None, None, None, &mut distances, &mut workspace, scope))
                .unwrap();
        }
        assert_eq!(from_arrow, from_slices);
        assert_eq!(from_column[..], from_slices);
    }

    /// A verb refuses a device buffer of another stream of its vendor before queuing anything, and
    /// its scope reports that ahead of its own join.
    #[test]
    fn scopes_refuse_buffers_of_another_stream() {
        fn check<V: GPU>(gpu: &Stream<V>) {
            let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, gpu).unwrap();
            let bytes = engine.distances_workspace(1, 7, gpu).unwrap().device.fastest_bytes;
            let mut workspace = DeviceBuffer::<u8, _>::new_in(bytes, DeviceAllocator::new(gpu).unwrap()).unwrap();
            let mut storage = [0usize; 1];
            let mut distances = MatrixSpan::from_slice(&mut storage, [1, 1]).unwrap();
            let words = sz::StringsView::from_slices(&["sitting"]);
            let other = Stream::<V>::new(0).unwrap();
            let refused =
                other.scope(|scope| engine.distances(words, None, None, None, &mut distances, &mut workspace, scope));
            assert_eq!(status_of(refused), Some(Status::DeviceMemoryMismatch));
        }
        on_first_gpu(check, check, check);
    }

    /// A stream moved into a spawned thread runs a verb there and is freed there.
    #[test]
    fn streams_run_verbs_on_the_thread_they_move_to() {
        extern crate std;
        use alloc::vec::Vec;
        use core::alloc::Allocator;

        fn distances<V: Vendor>(
            stream: &Stream<V>,
            host: impl Allocator + Copy,
            device: impl StreamAllocator<Vendor = V>,
        ) -> Result<[usize; 2]> {
            let cpu = Stream::default();
            let candidates = sz::Strings::to_tape_in(sz::StringsView::from_slices(&["sitting", "kitten"]), host, &cpu)?;
            let mut storage = Vec::new_in(host);
            storage.resize(2, usize::MAX);
            let engine = sz::LevenshteinEngine::new(&["kitten"], sz::LevenshteinSymbol::Bytes, stream)?;
            let bytes = engine.distances_workspace(2, 13, stream)?.device.fastest_bytes;
            let mut workspace = DeviceBuffer::<u8, _>::new_in(bytes, device)?;
            let mut distances = MatrixSpan::from_slice(&mut storage, [1, 2])?;
            stream.scope(|scope| {
                engine.distances(candidates.view(), None, None, None, &mut distances, &mut workspace, scope)
            })?;
            Ok([storage[0], storage[1]])
        }
        let cpu = CPUStream::default();
        let worker = std::thread::spawn(move || distances(&cpu, Global, Global));
        assert_eq!(worker.join().unwrap(), Ok([3, 0]));
        let Ok(gpu) = CUDAStream::new(0) else {
            return crate::testing::skipped("no CUDA device");
        };
        let worker = std::thread::spawn(move || {
            distances(&gpu, CUDAPinnedAllocator::new(&gpu)?, CUDADeviceAllocator::new(&gpu)?)
        });
        assert_eq!(worker.join().unwrap(), Ok([3, 0]));
    }

    /// One CPU stream and one engine of each kind serve many threads.
    #[test]
    fn cpu_streams_and_engines_are_shared_by_threads() {
        extern crate std;
        fn shared<Value: Send + Sync>() {}
        shared::<sz::LevenshteinEngine>();
        shared::<sz::NgramsEngine>();
        shared::<sz::SubstringsEngine>();
        shared::<sz::SubdocumentsEngine>();

        let cpu = CPUStream::default();
        let engine = sz::RegexEngine::new(&["[0-9]+"], sz::CaseSensitivity::Cased, 0, &mut 0, &cpu).unwrap();
        std::thread::scope(|threads| {
            for text in [["1"], ["2 3"], ["4 5 6"]] {
                let (cpu, engine) = (&cpu, &engine);
                threads.spawn(move || {
                    let bytes = engine.workspace(1, text[0].len(), cpu).unwrap().device.fastest_bytes;
                    let mut workspace = DeviceBuffer::<u8>::new(bytes).unwrap();
                    let (mut storage, mut overflow) = ([0usize], 0);
                    let mut counts = VectorSpan::from_slice(&mut storage).unwrap();
                    let texts = sz::StringsView::from_slices(&text);
                    cpu.scope(|scope| engine.counts(texts, &mut counts, &mut overflow, &mut workspace, scope)).unwrap();
                    assert_eq!(storage[0], text[0].split(' ').count());
                });
            }
        });
    }

    #[test]
    fn scopes_copy_on_their_own_stream() {
        let cpu = CPUStream::default();
        let mut target = *b"stale";
        cpu.scope(|scope| {
            assert!(core::ptr::eq(scope.stream(), &cpu));
            unsafe { scope.memory_copy(target.as_mut_ptr(), b"fresh".as_ptr(), 5) }
        })
        .unwrap();
        assert_eq!(&target, b"fresh");
    }

    /// A CUDA engine reads a column in unified memory and agrees with the host engine, which reads
    /// the same column, while host-resident strings are refused rather than read.
    #[cfg(feature = "cuda")]
    #[test]
    fn unified_batches_reach_a_cuda_engine() {
        extern crate alloc;
        use alloc::vec::Vec;

        let Ok(gpu) = CUDAStream::new(0) else {
            return crate::testing::skipped("no CUDA device");
        };
        let cpu = Stream::default();
        let unified = CUDAUnifiedAllocator::new(&gpu).unwrap();
        let queries = ["kitten", "saturday", "Straße"];
        let words = sz::StringsView::from_slices(&["sitting", "sunday", "strasse", "", "kitten"]);
        let candidates = sz::Strings::to_tape_in(words, unified, &cpu).unwrap();
        let mut device_distances = Vec::new_in(unified);
        device_distances.resize(queries.len() * words.len(), usize::MAX);

        let shape = [queries.len(), words.len()];
        let host = sz::LevenshteinEngine::new(&queries, sz::LevenshteinSymbol::Bytes, &cpu).unwrap();
        let host_workspace_bytes = host.distances_workspace(words.len(), 26, &cpu).unwrap().device.fastest_bytes;
        let mut host_workspace = DeviceBuffer::<u8>::new(host_workspace_bytes).unwrap();
        let mut host_distances = [0usize; 15];
        let mut column_distances = [0usize; 15];
        for (candidates, distances) in [(words, &mut host_distances), (candidates.view(), &mut column_distances)] {
            let mut distances = MatrixSpan::from_slice(distances, shape).unwrap();
            cpu.scope(|scope| host.distances(candidates, None, None, None, &mut distances, &mut host_workspace, scope))
                .unwrap();
        }
        assert_eq!(column_distances, host_distances);

        let device = sz::LevenshteinEngine::new(&queries, sz::LevenshteinSymbol::Bytes, &gpu).unwrap();
        let device_bytes = device.distances_workspace(words.len(), 26, &gpu).unwrap().device.fastest_bytes;
        let mut device_workspace =
            DeviceBuffer::<u8, _>::new_in(device_bytes, CUDADeviceAllocator::new(&gpu).unwrap()).unwrap();
        let mut distances = MatrixSpan::from_slice(&mut device_distances, shape).unwrap();
        gpu.scope(|scope| {
            device.distances(candidates.view(), None, None, None, &mut distances, &mut device_workspace, scope)
        })
        .unwrap();
        assert_eq!(device_distances[..], host_distances[..]);
        let mut distances = MatrixSpan::from_slice(&mut device_distances, shape).unwrap();
        assert_eq!(
            status_of(gpu.scope(|scope| device.distances(
                words,
                None,
                None,
                None,
                &mut distances,
                &mut device_workspace,
                scope
            ))),
            Some(Status::DeviceMemoryMismatch)
        );

        let mut states = Vec::new_in(unified);
        states.resize(words.len(), sz::SHA256::new());
        let mut digests = Vec::new_in(unified);
        digests.resize(words.len(), [0u8; 32]);
        sz::sha256_multistate_update_on(&mut states, candidates.view(), &gpu).unwrap();
        sz::sha256_multistate_digest_on(&states, &mut digests, &gpu).unwrap();
        assert!(words.iter().zip(digests.iter()).all(|(word, digest)| *digest == sz::SHA256::hash(word)));
    }
}
