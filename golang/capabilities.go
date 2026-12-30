// Devices, their capability bits, the mask every call passes, and the statuses calls return.
//
// File: golang/capabilities.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz

// #include <stringzilla/stringzilla.h>
//
// typedef sz_status_t (*cpu_query_t)(sz_capability_t *);
// typedef sz_status_t (*gpu_query_t)(sz_size_t, sz_capability_t *);
// static sz_status_t query_cpu(cpu_query_t query, sz_capability_t *mask) { return query(mask); }
// static sz_status_t query_gpu(gpu_query_t query, sz_size_t ordinal, sz_capability_t *mask) {
//     return query(ordinal, mask);
// }
import "C"
import "runtime"

// Capability is one capability of a CPU or a GPU, or a set of them.
type Capability uint64

// Capability bit masks, each architecture's ascending by dispatch preference
const (
	CapSerial      Capability = C.sz_cap_serial_k      // Always: Fallback
	CapWestmere    Capability = C.sz_cap_westmere_k    // 2010: Intel SSE4.2, AES-NI
	CapGoldmont    Capability = C.sz_cap_goldmont_k    // 2016: Intel SHA-NI
	CapHaswell     Capability = C.sz_cap_haswell_k     // 2013: Intel AVX2
	CapSkylake     Capability = C.sz_cap_skylake_k     // 2017: Intel AVX-512
	CapIceLake     Capability = C.sz_cap_icelake_k     // 2019: Intel AVX-512 VBMI2, VAES
	CapNEON        Capability = C.sz_cap_neon_k        // 2013: ARM NEON
	CapNEONAES     Capability = C.sz_cap_neonaes_k     // 2013: ARM NEON AES
	CapNEONSHA     Capability = C.sz_cap_neonsha_k     // 2013: ARM NEON SHA
	CapSVE         Capability = C.sz_cap_sve_k         // 2020: ARM SVE
	CapSVE2        Capability = C.sz_cap_sve2_k        // 2022: ARM SVE2
	CapSVE2AES     Capability = C.sz_cap_sve2aes_k     // 2022: ARM SVE2 AES
	CapRVV         Capability = C.sz_cap_rvv_k         // 2023: RISC-V Vector
	CapRVVCrypto   Capability = C.sz_cap_rvvcrypto_k   // RISC-V Vector Crypto
	CapV128        Capability = C.sz_cap_v128_k        // 2021: WASM SIMD128
	CapV128Relaxed Capability = C.sz_cap_v128relaxed_k // 2022: WASM Relaxed SIMD
	CapLoongsonASX Capability = C.sz_cap_loongsonasx_k // LoongArch LASX 256-bit SIMD
	CapPowerVSX    Capability = C.sz_cap_powervsx_k    // Power VSX 128-bit SIMD

	CapCUDA      Capability = C.sz_cap_cuda_k      // Any CUDA device
	CapAmpere    Capability = C.sz_cap_ampere_k    // CUDA warp reductions and async copies, from compute capability 8.0
	CapHopper    Capability = C.sz_cap_hopper_k    // CUDA clusters, from compute capability 9.0
	CapBlackwell Capability = C.sz_cap_blackwell_k // CUDA cluster launch control, from compute capability 10.0
	CapROCm      Capability = C.sz_cap_rocm_k      // Any ROCm device
	CapCDNA3     Capability = C.sz_cap_cdna3_k     // ROCm DPP wavefront shifts, on gfx942
	CapCDNA4     Capability = C.sz_cap_cdna4_k     // ROCm DPP wavefront shifts, on gfx950
	CapCDNA5     Capability = C.sz_cap_cdna5_k     // ROCm DPP row shifts over permlanex16, on gfx1250 and gfx1251
	CapMetal     Capability = C.sz_cap_metal_k     // Any Metal device

	CapCPUs Capability = C.sz_cap_cpus_k // Every CPU capability
	CapGPUs Capability = C.sz_cap_gpus_k // Every GPU capability
	CapAny  Capability = ^Capability(0)  // Every capability
)

// DeviceKind is the runtime a device belongs to, as the `sz_<kind>_*` C functions name it.
type DeviceKind int

// Device kinds, one per family of `sz_<kind>_*` C functions.
const (
	DeviceCPU DeviceKind = iota
	DeviceCUDA
	DeviceROCm
	DeviceMetal
)

// Device is one device StringZilla knows: the host CPU, or a GPU by its runtime's own ordinal, the
// one `cudaSetDevice` or `hipSetDevice` takes, or the position in Metal's device list. Every call
// of this package runs on the CPU, so a GPU device only reports its capabilities here.
type Device struct {
	Kind    DeviceKind
	Ordinal int
}

// CPU returns the host CPU, which every build has.
func CPU() Device { return Device{Kind: DeviceCPU} }

// CountDevices returns how many devices of kind the process sees: one CPU, or the GPUs its runtime
// counts, zero without one.
func CountDevices(kind DeviceKind) (int, error) {
	count := C.sz_size_t(1)
	var status C.sz_status_t = C.sz_success_k
	switch kind {
	case DeviceCPU:
	case DeviceCUDA:
		status = C.sz_count_devices_cuda(&count)
	case DeviceROCm:
		status = C.sz_count_devices_rocm(&count)
	case DeviceMetal:
		status = C.sz_count_devices_metal(&count)
	default:
		return 0, statusError(C.sz_missing_gpu_k)
	}
	if status == C.sz_missing_gpu_k {
		return 0, nil
	}
	return int(count), statusError(status)
}

// NewDevice returns device ordinal of kind, failing past the last one.
func NewDevice(kind DeviceKind, ordinal int) (Device, error) {
	count, err := CountDevices(kind)
	if err == nil && (ordinal < 0 || ordinal >= count) {
		err = statusError(C.sz_missing_gpu_k)
	}
	return Device{Kind: kind, Ordinal: ordinal}, err
}

// query returns the mask that the query of d's kind writes.
func (d Device) query(cpu C.cpu_query_t, cuda, rocm, metal C.gpu_query_t) (Capability, error) {
	var mask C.sz_capability_t
	ordinal := C.sz_size_t(d.Ordinal)
	var status C.sz_status_t = C.sz_missing_gpu_k
	switch d.Kind {
	case DeviceCPU:
		status = C.query_cpu(cpu, &mask)
	case DeviceCUDA:
		status = C.query_gpu(cuda, ordinal, &mask)
	case DeviceROCm:
		status = C.query_gpu(rocm, ordinal, &mask)
	case DeviceMetal:
		status = C.query_gpu(metal, ordinal, &mask)
	}
	return Capability(mask), statusError(status)
}

// CapabilitiesDetected returns the capabilities d runs, whether or not they were compiled in.
func (d Device) CapabilitiesDetected() (Capability, error) {
	return d.query(C.cpu_query_t(C.sz_capabilities_detected_cpu), C.gpu_query_t(C.sz_capabilities_detected_cuda),
		C.gpu_query_t(C.sz_capabilities_detected_rocm), C.gpu_query_t(C.sz_capabilities_detected_metal))
}

// CapabilitiesCompiled returns the capabilities whose kernels this binary holds code for that d
// runs, whether or not d offers them.
func (d Device) CapabilitiesCompiled() (Capability, error) {
	return d.query(C.cpu_query_t(C.sz_capabilities_compiled_cpu), C.gpu_query_t(C.sz_capabilities_compiled_cuda),
		C.gpu_query_t(C.sz_capabilities_compiled_rocm), C.gpu_query_t(C.sz_capabilities_compiled_metal))
}

// CapabilitiesEnabled returns the mask for d's calls: [Device.CapabilitiesDetected] and
// [Device.CapabilitiesCompiled] at once. On the CPU it always has [CapSerial].
func (d Device) CapabilitiesEnabled() (Capability, error) {
	return d.query(C.cpu_query_t(C.sz_capabilities_enabled_cpu), C.gpu_query_t(C.sz_capabilities_enabled_cuda),
		C.gpu_query_t(C.sz_capabilities_enabled_rocm), C.gpu_query_t(C.sz_capabilities_enabled_metal))
}

// ConfigureThread pins the goroutine to an OS thread, configures it for capabilities, usually the
// CPU's [Device.CapabilitiesEnabled], and returns the unlock function. Call it, typically via
// defer, once the work is done. An error leaves the thread unlocked, and GPUs have no thread state
// to configure.
func (d Device) ConfigureThread(capabilities Capability) (func(), error) {
	if d.Kind != DeviceCPU {
		return func() {}, statusError(C.sz_missing_kernel_k)
	}
	runtime.LockOSThread()
	if err := statusError(C.sz_configure_thread_cpu(C.sz_capability_t(capabilities))); err != nil {
		runtime.UnlockOSThread()
		return func() {}, err
	}
	return runtime.UnlockOSThread, nil
}

// Status is the failed sz_status_t of a call. Match it with [errors.Is] and the constants below.
type Status int32

// The statuses a failed call returns.
const (
	StatusBadAlloc             Status = C.sz_bad_alloc_k              // memory ran out
	StatusInvalidUTF8          Status = C.sz_invalid_utf8_k           // the input is not valid UTF-8
	StatusContainsDuplicates   Status = C.sz_contains_duplicates_k    // a collection of unique elements repeats one
	StatusOverflowRisk         Status = C.sz_overflow_risk_k          // the input is too large for the integers that index it
	StatusUnexpectedDimensions Status = C.sz_unexpected_dimensions_k  // lengths, counts or shapes contradict each other
	StatusMissingGPU           Status = C.sz_missing_gpu_k            // no such GPU of this vendor answers
	StatusDeviceCodeMismatch   Status = C.sz_device_code_mismatch_k   // device code lacks the kernel or failed to run it
	StatusDeviceMemoryMismatch Status = C.sz_device_memory_mismatch_k // the device cannot address an operand
	StatusMissingKernel        Status = C.sz_missing_kernel_k         // no capability in the mask has the kernel
	StatusMisaligned           Status = C.sz_misaligned_k             // an operand breaks the alignment contract
	StatusMissingLibrary       Status = C.sz_missing_library_k        // the build links no library
	StatusUnsupported          Status = C.sz_unsupported_k            // the build leaves out the kernel
	StatusAuthenticationFailed Status = C.sz_authentication_failed_k  // a tag does not match its ciphertext
	StatusInvalidSyntax        Status = C.sz_invalid_syntax_k         // a pattern, path or document breaks its grammar
	StatusUnknown              Status = C.sz_status_unknown_k         // no other status describes the failure
)

// Error describes the status, implementing the error interface.
func (s Status) Error() string { return C.GoString(C.sz_status_name(C.sz_status_t(s))) }

// statusError returns a failed status as an error, or nil on success.
func statusError(status C.sz_status_t) error {
	if status == C.sz_success_k {
		return nil
	}
	return Status(status)
}

// check panics when a call without an error result reports a failure, as the package does on
// invalid inputs.
func check(status C.sz_status_t) {
	if err := statusError(status); err != nil {
		panic(err)
	}
}

// Contains reports whether every bit of capability is in c.
func (c Capability) Contains(capability Capability) bool { return c&capability == capability }

// String names the capabilities in c, comma-separated, like "serial,haswell".
func (c Capability) String() string {
	var names [C.STRINGZILLA_CAPABILITIES_NAME_CAPACITY]C.char
	length := C.sz_capabilities_name(C.sz_capability_t(c), &names[0], C.STRINGZILLA_CAPABILITIES_NAME_CAPACITY)
	return C.GoStringN(&names[0], C.int(length))
}
