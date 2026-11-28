package host

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// useMetaXFixture points the MetaX paths at testdata/mxcd-c500-pod (dev/mxcd,
// sys/mxcd/layout/nodes, dev/dri) and NVML at a missing library, so the
// topology session reads the fixture's four C500 GPUs.
func useMetaXFixture(t *testing.T) {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("testdata", "mxcd-c500-pod"))
	if err != nil {
		t.Fatal(err)
	}
	old := []string{MXCDDevice, MXCDNodes, DRIDir, NVIDIADevice}
	oldRead, oldOpen := readFile, Open
	MXCDDevice, MXCDNodes = filepath.Join(root, "dev", "mxcd"), filepath.Join(root, "sys", "mxcd", "layout", "nodes")
	DRIDir, NVIDIADevice = filepath.Join(root, "dev", "dri"), filepath.Join(root, "dev", "nvidiactl")
	readFile = os.ReadFile
	Open = openSession
	t.Cleanup(func() {
		MXCDDevice, MXCDNodes, DRIDir, NVIDIADevice = old[0], old[1], old[2], old[3]
		readFile, Open = oldRead, oldOpen
	})
}

func TestMetaXPresent(t *testing.T) {
	useMetaXFixture(t)
	if !MetaXPresent() {
		t.Fatal("the fixture's /dev/mxcd is not present")
	}
}

func TestMetaXInventoryOfAHost(t *testing.T) {
	useMetaXFixture(t)
	gpus, err := Inventory(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	want := []GPU{
		{Index: 0, UUID: "GPU-5a3a5284-855e-b27f-be1e-e6ac6792c639", Name: "MXC500", PCIBusID: "0000:06:00.0",
			MemoryMiB: 65536, Vendor: VendorMetaX, Arch: "mx10", KFDGPUID: 40514, RenderNode: "/dev/dri/renderD129"},
		{Index: 1, UUID: "GPU-54e91d04-1525-2c7d-5cb3-0f2c578714af", Name: "MXC500", PCIBusID: "0000:07:00.0",
			MemoryMiB: 65536, Vendor: VendorMetaX, Arch: "mx10", KFDGPUID: 3715, RenderNode: "/dev/dri/renderD130"},
		{Index: 2, UUID: "GPU-22276b7a-bb9c-6ca9-f611-a5de5544d473", Name: "MXC500", PCIBusID: "0000:08:00.0",
			MemoryMiB: 65536, Vendor: VendorMetaX, Arch: "mx10", KFDGPUID: 64198, RenderNode: "/dev/dri/renderD131"},
		{Index: 3, UUID: "GPU-4f554a2c-998a-4da2-e997-0e14a34e7f76", Name: "MXC500", PCIBusID: "0000:09:00.0",
			MemoryMiB: 65536, Vendor: VendorMetaX, Arch: "mx10", KFDGPUID: 27143, RenderNode: "/dev/dri/renderD132"},
	}
	for i, g := range gpus {
		if g.Driver == "" {
			t.Fatalf("GPU %d has no driver", i)
		}
		g.Driver = "" // metaXDriver's fallback names this host's kernel
		if g != want[i] {
			t.Errorf("got  %+v\nwant %+v", g, want[i])
		}
	}
	if VendorOf(gpus) != VendorMetaX {
		t.Fatal("VendorOf")
	}
	// A full MetaXLink mesh: every pair is a link.
	topo, sum, err := Topology(context.Background(), gpus)
	if err != nil || topo != "nvlink" || sum == "" {
		t.Fatalf("topology %q %q %v", topo, sum, err)
	}
	// One GPU is "single", as on every vendor.
	topo, _, err = Topology(context.Background(), gpus[:1])
	if err != nil || topo != "single" {
		t.Fatalf("single GPU topology %q %v", topo, err)
	}
}

// A host with an NVIDIA device keeps NVML's answer even with /dev/mxcd:
// warmctl on NVIDIA hosts behaves as before.
func TestNVIDIADeviceWinsOverMetaX(t *testing.T) {
	useMetaXFixture(t)
	NVIDIADevice = filepath.Join(t.TempDir(), "nvidiactl")
	if err := os.WriteFile(NVIDIADevice, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Inventory(context.Background()); err == nil || !strings.Contains(err.Error(), "nvml") {
		t.Fatalf("an NVIDIA host must get NVML's error, got %v", err)
	}
}

// The topology is dynamic: the GPUs can be absent from it while /dev/mxcd
// still exists, and a CPU-only layout answers "no GPU" instead of failing
// on a node's identity.
func TestMetaXTopologyWithoutGPU(t *testing.T) {
	useMetaXFixture(t)
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "0"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "0", "type"), []byte("cpu"), 0o644); err != nil {
		t.Fatal(err)
	}
	MXCDNodes = filepath.Join(root, "0")
	if _, err := Inventory(context.Background()); err == nil || !strings.Contains(err.Error(), "no GPU") {
		t.Fatalf("a CPU-only topology must say so: %v", err)
	}
}

// Neither vendor: NVML's error, as before.
func TestNoMetaXHostKeepsNVMLError(t *testing.T) {
	useMetaXFixture(t)
	MXCDDevice = filepath.Join(t.TempDir(), "mxcd")
	if _, err := Inventory(context.Background()); err == nil || !strings.Contains(err.Error(), "nvml") {
		t.Fatalf("no MetaX device, no KFD: NVML's error, got %v", err)
	}
}
