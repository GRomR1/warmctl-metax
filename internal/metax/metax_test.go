package metax

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TensorRails/warmctl/v2"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/profile"
)

var c500 = host.GPU{Index: 0, UUID: "GPU-5a3a5284-855e-b27f-be1e-e6ac6792c639", Name: "MXC500",
	PCIBusID: "0000:06:00.0", MemoryMiB: 65536, Driver: "3.10.33", Vendor: host.VendorMetaX,
	Arch: "mx10", KFDGPUID: 40514, RenderNode: "/dev/dri/renderD129"}

func TestSupportedEmptyMatrix(t *testing.T) {
	// No MetaX platform has been verified yet: the bake refuses until the
	// GPU-state mechanism lands.
	_, err := Supported([]host.GPU{c500})
	if err == nil || !strings.Contains(err.Error(), "TODO-METAX") {
		t.Fatalf("an unverified platform refuses: %v", err)
	}
	if _, err := Supported(nil); err == nil {
		t.Fatal("no GPU")
	}
}

func metaXLaunch(t *testing.T, id string, set ...string) (profile.Launch, error) {
	t.Helper()
	l := profile.Loader{Assets: warmctl.Assets, Vendor: "metax"}
	defaults, err := l.Defaults()
	if err != nil {
		t.Fatal(err)
	}
	p, err := l.Load(id)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range set {
		if s == "tp=2" {
			p.Parallel.TP = 2
			continue
		}
		if err := p.Set(s); err != nil {
			t.Fatal(err)
		}
	}
	return profile.Resolve(defaults, p)
}

// The MetaX layer: the image's runtime paths, ipc native, and the pinned
// vLLM image.
func TestMetaXLayer(t *testing.T) {
	l, err := metaXLaunch(t, "qwen38-27b-metax-tp1")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"MACA_PATH=/opt/maca", "CUCC_PATH=/opt/maca/tools/cu-bridge",
		"CUDA_PATH=/opt/maca/tools/cu-bridge"} {
		k, v, _ := strings.Cut(want, "=")
		if l.Env[k] != v {
			t.Errorf("%s %q, want %q", k, l.Env[k], v)
		}
	}
	if l.Profile.IPC != "native" {
		t.Errorf("ipc %q, want native", l.Profile.IPC)
	}
	if l.Profile.Image != "cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-"+
		"torch2.10-py310-ubuntu22.04-amd64@sha256:77724f0ec42657f292c0c82be1ac277060a820607d56211e660460a731a8f811" {
		t.Errorf("image %q", l.Profile.Image)
	}
	if err := CheckLaunch(l); err != nil {
		t.Fatal(err)
	}
}

func TestCheckLaunch(t *testing.T) {
	// The shipped NVIDIA profiles, laid over the MetaX defaults, also run.
	for _, id := range []string{"qwen38-27b-metax-tp1", "qwen3-8b-tp1"} {
		l, err := metaXLaunch(t, id)
		if err != nil {
			t.Fatal(err)
		}
		if err := CheckLaunch(l); err != nil {
			t.Errorf("%s: %v", id, err)
		}
	}
	for set, want := range map[string]string{
		"tp=2":                 "one GPU per engine",
		"ipc=interpose":        "ipc interpose is CUDA's",
		"env.MACA_PATH=/other": "MACA_PATH",
		"env.CUDA_PATH=/other": "CUDA_PATH",
	} {
		l, err := metaXLaunch(t, "qwen38-27b-metax-tp1", set)
		if err == nil {
			err = CheckLaunch(l)
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v, want %q", set, err, want)
		}
	}
}

func TestCompatible(t *testing.T) {
	h := manifest.Hardware{Vendor: manifest.VendorMetaX}
	h.GPUs = []manifest.GPU{{Name: c500.Name, MemoryMiB: c500.MemoryMiB, Arch: c500.Arch}}
	if err := Compatible(h, []host.GPU{c500}); err != nil {
		t.Fatal(err)
	}
	if err := Compatible(manifest.Hardware{}, []host.GPU{c500}); err == nil ||
		!strings.Contains(err.Error(), "GPUs") {
		t.Fatalf("a non-MetaX snapshot accepted: %v", err)
	}
	other := c500
	other.MemoryMiB = 32768
	if err := Compatible(h, []host.GPU{other}); err == nil || !strings.Contains(err.Error(), "MiB") {
		t.Fatalf("a smaller GPU accepted: %v", err)
	}
	nvidia := c500
	nvidia.Vendor = host.VendorNVIDIA
	if err := Compatible(h, []host.GPU{nvidia}); err == nil || !strings.Contains(err.Error(), "not a MetaX GPU") {
		t.Fatalf("a non-MetaX GPU accepted: %v", err)
	}
}

func TestRenderNodes(t *testing.T) {
	h := manifest.Hardware{}
	h.GPUs = []manifest.GPU{{KFDGPUID: c500.KFDGPUID}}
	if err := RenderNodes(h, []host.GPU{c500}, 1); err != nil {
		t.Fatal(err)
	}
	other := c500
	other.KFDGPUID = 7
	if err := RenderNodes(h, []host.GPU{other}, 1); err != nil {
		t.Fatal("another GPU alone is fine")
	}
	if err := RenderNodes(h, []host.GPU{other}, 4); err == nil {
		t.Fatal("another GPU among four visible accepted")
	}
}

func TestSameFiles(t *testing.T) {
	dir := t.TempDir()
	f := filepath.Join(dir, "f")
	if err := os.WriteFile(f, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(f)
	if err != nil {
		t.Fatal(err)
	}
	want := manifest.MappedFile{Path: f, Size: info.Size(), MtimeNS: info.ModTime().UnixNano()}
	if err := SameFiles([]manifest.MappedFile{want}); err != nil {
		t.Fatal(err)
	}
	want.Size++
	if err := SameFiles([]manifest.MappedFile{want}); err == nil {
		t.Fatal("a changed file accepted")
	}
}

func TestLocatePending(t *testing.T) {
	if _, err := Locate(); err == nil {
		t.Fatal("a MetaX bake must refuse until the mechanism is pinned")
	}
}

// TestLocateEnvOverride: with $WARMCTL_METAX_REPLAY naming a replay binary,
// a bake locates it as a research build: its own digest recorded, no
// release version, and a restore needs the very same file (Same).
func TestLocateEnvOverride(t *testing.T) {
	dir := t.TempDir()
	bin := filepath.Join(dir, "replay")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\nprintf '{\"state\":\"checkpointed_cold\"}\\n'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv(Env, bin)
	lib, err := Locate()
	if err != nil {
		t.Fatal(err)
	}
	if lib.Path != bin || lib.Version != "" || lib.Size == 0 || len(lib.SHA256) != 64 {
		t.Fatalf("located %+v", lib)
	}
	if err := Same(lib); err != nil {
		t.Fatal(err)
	}
	// A restore without the very file is refused: size, digest, then an
	// absent path.
	changed := lib
	changed.Size++
	if err := Same(changed); err == nil || !strings.Contains(err.Error(), "size") {
		t.Fatalf("a changed binary accepted: %v", err)
	}
	changed = lib
	changed.SHA256 = strings.Repeat("0", 64)
	if err := Same(changed); err == nil || !strings.Contains(err.Error(), "sha256") {
		t.Fatalf("a different digest accepted: %v", err)
	}
	t.Setenv(Env, filepath.Join(dir, "missing"))
	if _, err := Locate(); err == nil {
		t.Fatal("a missing binary accepted")
	}
}
