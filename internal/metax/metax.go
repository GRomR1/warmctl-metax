// Package metax is warmctl on MetaX GPUs (the MACA stack): what a MetaX
// host must offer, how a profile runs there, when a snapshot restores on
// it, and the GPU state a MetaX engine moves itself.
//
// There is no cuda-checkpoint for MetaX, and no official MACA process
// checkpoint either: the mechanism is the replay binary the environment
// session builds, run per process over /dev/mxcd (docs/metax.md). This
// file is the port's seam: it mirrors internal/rocm exactly, so that when
// the mechanism is known the concrete code drops into lib.go (the pinned
// release), the State bodies below (the checkpoint/restore protocol) and
// the worker side (python/warmctl_vllm) without restructuring the port.
// Every TODO-METAX marks what the environment session fills.
package metax

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/profile"
	"github.com/TensorRails/warmctl/v2/internal/vllm"
)

// Support is one platform a MetaX snapshot is known to restore on: the GPU
// ISA, the driver releases and the replay library release it was verified
// with. TODO-METAX: the environment session reports the platform and fills
// a row here, as internal/rocm does for AMD.
type Support struct {
	Arch   string
	Driver string // a prefix of the driver's version
	Replay string
}

// Matrix is what has been verified; a GPU of another ISA is refused. Empty
// until the environment session reports the platform.
var Matrix = []Support{}

// Supported refuses GPUs no row of Matrix covers and warns (the returned
// note) when the driver is not one a row names.
func Supported(gpus []host.GPU) (note string, err error) {
	if len(gpus) == 0 {
		return "", errors.New("metax: no GPU")
	}
	if len(Matrix) == 0 {
		return "", fmt.Errorf("%s (%s) is not supported yet: no MetaX platform has been verified (TODO-METAX)",
			gpus[0].Name, gpus[0].Arch)
	}
	var archs []string
	for _, s := range Matrix {
		archs = append(archs, s.Arch)
		if s.Arch != gpus[0].Arch {
			continue
		}
		if strings.HasPrefix(gpus[0].Driver, s.Driver) {
			return "", nil
		}
		return fmt.Sprintf("driver %s: MetaX snapshots were verified on %s; the replay mechanism refuses "+
			"what it does not know", gpus[0].Driver, s.Driver), nil
	}
	return "", fmt.Errorf("%s (%s) is not supported yet: MetaX snapshots run on %s", gpus[0].Name, gpus[0].Arch,
		strings.Join(archs, ", "))
}

// RequiredEnv is what every MetaX engine runs with
// (profiles/_defaults-metax.yaml); a profile that changes one of them
// cannot be checkpointed. TODO-METAX: the MX_* cache variables a cold
// checkpoint needs are pending verification on the C500; the image's own
// runtime paths below are already enforced.
var RequiredEnv = map[string]string{
	"MACA_PATH": "/opt/maca",
	"CUCC_PATH": "/opt/maca/tools/cu-bridge",
	"CUDA_PATH": "/opt/maca/tools/cu-bridge",
}

// CheckLaunch refuses what a MetaX engine cannot checkpoint: more than one
// GPU (no cross-process GPU memory restores yet), cuInterpose, and an
// environment without RequiredEnv.
func CheckLaunch(l profile.Launch) error {
	p := l.Profile
	if r := p.Parallel.Ranks(); r != 1 {
		return fmt.Errorf("profile %s: %d GPUs per engine; MetaX snapshots run one GPU per engine (tp: 1)", p.ID, r)
	}
	if mode := p.IPCMode(); mode == "interpose" {
		return fmt.Errorf("profile %s: ipc %s is CUDA's; MetaX engines run with ipc: native", p.ID, mode)
	}
	var bad []string
	for k, v := range RequiredEnv {
		if l.Env[k] != v {
			bad = append(bad, fmt.Sprintf("%s=%s (has %q)", k, v, l.Env[k]))
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("profile %s: a MetaX engine needs %s", p.ID, strings.Join(bad, ", "))
	}
	return nil
}

// Hardware records what a MetaX snapshot keeps of the donor's GPUs beyond
// the common fields: the ISA and device node per GPU, and the MACA runtime
// the workers reported. TODO-METAX: GPUCheckpoint names the mechanism.
func Hardware(h *manifest.Hardware, gpus []host.GPU, w vllm.Worker, lib manifest.MappedFile) {
	h.Vendor = manifest.VendorMetaX
	h.MetaX = &manifest.MetaX{Runtime: w.MetaX}
	h.GPUCheckpoint = "metax " + lib.Version + " sha256:" + lib.SHA256
	for i := range h.GPUs {
		if i < len(gpus) {
			h.GPUs[i].Arch, h.GPUs[i].Device = gpus[i].Arch, gpus[i].RenderNode
		}
	}
}

// Compatible checks this host's GPUs against a MetaX snapshot's: the same
// model, memory and ISA. TODO-METAX: the driver release a restore must
// match (the mxdriver release), and how the replay mechanism finds the GPU.
func Compatible(h manifest.Hardware, gpus []host.GPU) error {
	if h.VendorName() != manifest.VendorMetaX {
		return fmt.Errorf("the snapshot was taken on %s GPUs", h.VendorName())
	}
	if len(gpus) != len(h.GPUs) {
		return fmt.Errorf("the snapshot has %d ranks, %d GPUs selected", len(h.GPUs), len(gpus))
	}
	for i, g := range gpus {
		want := h.GPUs[i]
		if g.Vendor != host.VendorMetaX {
			return fmt.Errorf("GPU %d is not a MetaX GPU", g.Index)
		}
		if g.Name != want.Name || g.MemoryMiB != want.MemoryMiB || g.Arch != want.Arch {
			return fmt.Errorf("GPU %d is %s (%s) with %d MiB, the snapshot needs %s (%s) with %d MiB",
				g.Index, g.Name, g.Arch, g.MemoryMiB, want.Name, want.Arch, want.MemoryMiB)
		}
	}
	return nil
}

// RenderNodes is the MetaX analog of rocm.RenderNodes: the rule for a
// restore on another GPU than the donor's, which the replay mechanism
// decides. TODO-METAX: the environment session reports the mechanism's rule
// (and the field it keys on; until then the KFD gpu_id field stands in).
func RenderNodes(h manifest.Hardware, gpus []host.GPU, visible int) error {
	for i, g := range gpus {
		if i >= len(h.GPUs) {
			break
		}
		if g.KFDGPUID != h.GPUs[i].KFDGPUID && visible != 1 {
			return fmt.Errorf("GPU %d is another GPU than the donor's (gpu_id %d, the snapshot's %d) and this "+
				"container sees %d GPUs; TODO-METAX: the MetaX replay mechanism's rule for another GPU is "+
				"pending; restore in a container with that GPU alone", g.Index, g.KFDGPUID, h.GPUs[i].KFDGPUID, visible)
		}
	}
	return nil
}

// State moves a MetaX engine's GPU state through the engine: every worker
// calls the replay mechanism itself (warmctl_gpu_checkpoint and
// warmctl_gpu_restore over /collective_rpc, as on AMD). Version is the
// replay library's release the workers must run, "" for a research build.
type State struct {
	Version string
	Logf    func(string, ...any)
}

// Checkpoint runs after sleep and checkpoint_prepare, before the agent's
// steps: every worker dumps its GPU state through the replay binary and
// releases the devices, so afterwards no worker holds a GPU device and
// DMTCP may dump. Until a release is pinned, a bake reaches it only when
// $WARMCTL_METAX_REPLAY names a replay binary (metax.Locate).
func (s State) Checkpoint(ctx context.Context, e *vllm.Engine) (vllm.GPUResult, error) {
	start := time.Now()
	rows, err := e.GPUCheckpoint(ctx, s.Version)
	if err != nil {
		return vllm.GPUResult{}, fmt.Errorf("GPU checkpoint: %w", err)
	}
	return s.check(rows, "checkpointed_cold", start)
}

// Restore runs after the process restore, before the engine wakes.
func (s State) Restore(ctx context.Context, e *vllm.Engine) (vllm.GPUResult, error) {
	start := time.Now()
	rows, err := e.GPURestore(ctx, s.Version)
	if err != nil {
		return vllm.GPUResult{}, fmt.Errorf("GPU restore: %w", err)
	}
	return s.check(rows, "restored", start)
}

func (s State) check(rows []vllm.GPUState, want string, start time.Time) (vllm.GPUResult, error) {
	for _, r := range rows {
		if r.State != want {
			return vllm.GPUResult{}, fmt.Errorf("rank %d: GPU state %q, want %q", r.Rank, r.State, want)
		}
		if s.Version != "" && r.Version != s.Version {
			return vllm.GPUResult{}, fmt.Errorf("rank %d runs the replay library %s, want %s", r.Rank, r.Version, s.Version)
		}
	}
	return vllm.GPUResult{Ranks: rows, Seconds: time.Since(start).Seconds()}, nil
}

// MaxWptrWarn is how many queue packets make a restore's replay take
// seconds (~1 µs each): the snapshot should be of a freshly warmed engine.
const MaxWptrWarn = 10_000_000
