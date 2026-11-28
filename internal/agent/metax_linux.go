//go:build linux

package agent

import (
	"context"
	"fmt"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/criu"
	"github.com/TensorRails/warmctl/v2/internal/metax"
)

// MetaXCoverageEnv set to "warn" reports files a MetaX tree maps outside
// the snapshot instead of failing the freeze (research builds only).
const MetaXCoverageEnv = "WARMCTL_METAX_COVERAGE"

// metaxReleased is the cuda step of a MetaX snapshot: the workers dumped
// their GPU state themselves through the replay binary (the host asked
// them through the engine); the other processes that still hold a MetaX
// device and run warmctl's vLLM plugin dump theirs on a signal
// (metax.CheckpointSignal); then no process of the tree may hold one.
func (a *agent) metaxReleased(ctx context.Context, pids []int, start time.Time) (any, error) {
	dir, err := metax.PluginStatusDir()
	if err != nil {
		return nil, err
	}
	holders, err := metax.Holders(pids)
	if err != nil {
		return nil, err
	}
	if err := a.signalGPUIn(ctx, holders, metax.CheckpointSignal, dir, "checkpointed", false); err != nil {
		return nil, fmt.Errorf("GPU checkpoint of the engine's other processes: %w", err)
	}
	owners, err := metax.VerifyReleased(pids, a.cfg.GPULib)
	if err != nil {
		return nil, err
	}
	if owners, err = a.tree.snapshotPIDs(ctx, owners); err != nil {
		return nil, err
	}
	return CUDAResult{Owners: owners, Seconds: time.Since(start).Seconds(), Backend: "metax"}, nil
}

// metaxPreloaded is the cuda step of a MetaX restore: the workers replay
// their GPU state themselves once the host asks; every restored process
// that runs the MetaX runtime answers the agent's signals by running the
// snapshot's replay binary (metax.VerifyPreloaded).
func (a *agent) metaxPreloaded(ctx context.Context, args CUDARestoreArgs, start time.Time) (any, error) {
	tree, err := criu.VisibleTree(a.enginePID())
	if err != nil {
		return nil, err
	}
	if err := metax.VerifyPreloaded(tree.PIDs(), a.cfg.GPULib); err != nil {
		return nil, err
	}
	dir, err := metax.PluginStatusDir()
	if err != nil {
		return nil, err
	}
	// The processes a signal checkpointed restore the same way; workers
	// answer "skipped" and restore when the host asks them.
	hosts, err := a.tree.hostPIDs(ctx, args.Owners)
	if err != nil {
		return nil, err
	}
	if err := a.signalGPUIn(ctx, hosts, metax.RestoreSignal, dir, "restored", true); err != nil {
		return nil, fmt.Errorf("GPU restore of the engine's other processes: %w", err)
	}
	return CUDAResult{Owners: args.Owners, Seconds: time.Since(start).Seconds(), Backend: "metax"}, nil
}
