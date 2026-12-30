// Capability names, checked against the C name table, the mask every call passes, and the devices.
//
// File: golang/capabilities_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz_test

import (
	"errors"
	"testing"

	sz "github.com/ashvardanian/stringzilla/golang"
)

func TestCapabilityNames(t *testing.T) {
	for capability, expected := range map[sz.Capability]string{
		sz.CapSerial:      "serial",
		sz.CapWestmere:    "westmere",
		sz.CapGoldmont:    "goldmont",
		sz.CapHaswell:     "haswell",
		sz.CapSkylake:     "skylake",
		sz.CapIceLake:     "icelake",
		sz.CapNEON:        "neon",
		sz.CapNEONAES:     "neonaes",
		sz.CapNEONSHA:     "neonsha",
		sz.CapSVE:         "sve",
		sz.CapSVE2:        "sve2",
		sz.CapSVE2AES:     "sve2aes",
		sz.CapRVV:         "rvv",
		sz.CapRVVCrypto:   "rvvcrypto",
		sz.CapV128:        "v128",
		sz.CapV128Relaxed: "v128relaxed",
		sz.CapLoongsonASX: "loongsonasx",
		sz.CapPowerVSX:    "powervsx",
		sz.CapCUDA:        "cuda",
		sz.CapAmpere:      "ampere",
		sz.CapHopper:      "hopper",
		sz.CapBlackwell:   "blackwell",
		sz.CapROCm:        "rocm",
		sz.CapCDNA3:       "cdna3",
		sz.CapCDNA4:       "cdna4",
		sz.CapCDNA5:       "cdna5",
		sz.CapMetal:       "metal",
	} {
		if got := capability.String(); got != expected {
			t.Errorf("Capability(%#x).String(): expected %q, got %q", uint64(capability), expected, got)
		}
	}
}

func TestCapabilitiesEnabled(t *testing.T) {
	cpu := sz.CPU()
	enabled, err := cpu.CapabilitiesEnabled()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("StringZilla enabled capabilities: %v", enabled)
	detected, _ := cpu.CapabilitiesDetected()
	compiled, _ := cpu.CapabilitiesCompiled()
	if enabled != detected&compiled || !enabled.Contains(sz.CapSerial) {
		t.Fatalf("CapabilitiesEnabled() = %v, expected serial plus detected and compiled capabilities", enabled)
	}
	if sz.CapSerial.Contains(sz.CapSerial | sz.CapHaswell) {
		t.Error("Contains matched a mask with a bit the receiver lacks")
	}
}

func TestDevices(t *testing.T) {
	if sz.CapCPUs&sz.CapGPUs != 0 || sz.CapCPUs|sz.CapGPUs|sz.CapAny != sz.CapAny {
		t.Errorf("CapCPUs %v and CapGPUs %v overlap or escape CapAny", sz.CapCPUs, sz.CapGPUs)
	}
	if count, err := sz.CountDevices(sz.DeviceCPU); count != 1 || err != nil {
		t.Errorf("CountDevices(DeviceCPU) = %d, %v, expected one CPU", count, err)
	}
	if count, err := sz.CountDevices(sz.DeviceMetal + 1); err == nil {
		t.Errorf("CountDevices of an unknown kind = %d, expected an error", count)
	}
	enabled, _ := sz.CPU().CapabilitiesEnabled()
	unlock, err := sz.CPU().ConfigureThread(enabled)
	unlock()
	if err != nil {
		t.Errorf("the CPU refused to configure a thread for its own %v: %v", enabled, err)
	}
	if _, err := (sz.Device{Kind: sz.DeviceCUDA}).ConfigureThread(sz.CapAny); !errors.Is(err, sz.StatusMissingKernel) {
		t.Errorf("a CUDA device configured a CPU thread: %v, expected StatusMissingKernel", err)
	}
	for _, kind := range []sz.DeviceKind{sz.DeviceCPU, sz.DeviceCUDA, sz.DeviceROCm, sz.DeviceMetal} {
		count, err := sz.CountDevices(kind)
		if err != nil {
			t.Errorf("CountDevices(%d) = %v, expected zero without a device", kind, err)
		}
		if _, err := sz.NewDevice(kind, count); err == nil {
			t.Errorf("NewDevice(%d, %d) made a device past the last one", kind, count)
		}
		if count == 0 || kind == sz.DeviceCPU {
			continue
		}
		gpu, err := sz.NewDevice(kind, 0)
		if err != nil {
			t.Errorf("NewDevice(%d, 0) = %v", kind, err)
			continue
		}
		compiled, err := gpu.CapabilitiesCompiled()
		if err != nil || compiled&sz.CapCPUs != 0 {
			t.Errorf("NewDevice(%d, 0).CapabilitiesCompiled() = %v, %v", kind, compiled, err)
		}
	}
}
