package metax

// The processes of a MetaX engine and their GPU state, as the agent's cuda
// steps and the snapshot's coverage step see them: the AMD analog is
// internal/rocm/proc.go and internal/rocm/signal.go, and everything here
// reuses the AMD mechanism (rocm.Cover, rocm.Catches, rocm.Signal, the
// real-time signals) with the MetaX device and runtime names.
//
// A MACA process opens /dev/mxcd once for all GPUs and maps the MACA
// runtime (libmcruntime.so, the KMD user-mode API libmxkw.so) from
// /opt/maca/lib. The replay binary moves a process's GPU state: each
// worker runs it itself when the host asks through the engine
// (python/warmctl_vllm/metax.py); the other processes of the tree that
// hold the accelerator (vLLM's API server and engine core) run it on a
// signal from warmctl's agent, through the same vLLM plugin
// (python/warmctl_vllm/plugin.py) AMD's use, reporting the outcome in
// StatusDir.
//
// The signal numbers and the plugin's reply words are AMD's (internal/rocm
// and internal/agent/amd_linux.go): a MetaX engine and an AMD one never
// run together, so the same real-time signals and "checkpointed" /
// "restored" / "skipped" / "error: <reason>" files serve both.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/rocm"
)

// Proc is where processes are read; tests point it at a fixture.
var Proc = "/proc"

// runtimeLibraries mark a process that runs the MetaX runtime: it holds
// GPU state. The MXMACA runtime and the mxkw KMD user-mode API of
// /opt/maca/lib. TODO-METAX: confirm the exact library names on the C500.
var runtimeLibraries = []string{"libmcruntime.so", "libmxkw.so"}

// device reports a path of a MetaX GPU device: the accelerator or a DRM
// node. A MACA process opens /dev/mxcd once for all GPUs and maps a
// render node.
func device(p string) bool {
	return p == host.MXCDDevice || strings.HasPrefix(p, "/dev/dri/")
}

// The signals and directories of the plugin's signal protocol; the
// constants match python/warmctl_vllm/plugin.py.
const (
	// CheckpointSignal and RestoreSignal are SIGRTMIN+6 and SIGRTMIN+7 of
	// glibc, AMD's (rocm.CheckpointSignal, rocm.RestoreSignal).
	CheckpointSignal = syscall.Signal(40)
	RestoreSignal    = syscall.Signal(41)
	// StatusEnv names the plugin's status directory in the engine's
	// environment; the plugin does nothing without it, so engines other
	// than MetaX ones never install the handlers.
	StatusEnv = "WARMCTL_METAX_STATUS"
	// StatusDir is where the plugin writes "checkpointed", "restored",
	// "skipped" (a process the signal did not checkpoint, as a worker), or
	// "error: <reason>", under the /workspace tree the snapshot carries.
	StatusDir = "/workspace/.warmctl-metax/status"
	// StateEnv names where the replay binary keeps a checkpointed
	// process's dump; the contract of the binary (see lib.go). Under
	// /workspace, so the snapshot's fs trees carry it.
	StateEnv = "WARMCTL_METAX_STATE"
	// StateDir is the default state location when the binary has none of
	// its own.
	StateDir = "/workspace/.warmctl-metax/state"
)

// PluginStatusDir selects the status directory saved in the engine's
// launch environment.
func PluginStatusDir() (string, error) {
	switch dir := os.Getenv(StatusEnv); dir {
	case "", StatusDir:
		return StatusDir, nil
	default:
		return "", fmt.Errorf("unsupported %s directory %q", StatusEnv, dir)
	}
}

// procFiles are the files a process maps (first) and holds open.
type procFiles struct {
	maps []string
	fds  []string
}

func readProc(pid int) (procFiles, error) {
	var out procFiles
	raw, err := os.ReadFile(filepath.Join(Proc, strconv.Itoa(pid), "maps"))
	if err != nil {
		return out, err
	}
	for _, line := range strings.Split(string(raw), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 {
			// /proc/maps preserves spaces in the pathname: strip the five
			// header columns, keep the file name as it is.
			path := line
			for range 5 {
				end := strings.IndexAny(path, " \t")
				path = strings.TrimLeft(path[end:], " \t")
			}
			out.maps = append(out.maps, path)
		}
	}
	dir := filepath.Join(Proc, strconv.Itoa(pid), "fd")
	fds, err := os.ReadDir(dir)
	if err != nil {
		return out, err
	}
	for _, fd := range fds {
		if target, err := os.Readlink(filepath.Join(dir, fd.Name())); err == nil {
			out.fds = append(out.fds, target)
		}
	}
	return out, nil
}

func (f procFiles) mapsAny(names ...string) bool {
	for _, m := range f.maps {
		for _, n := range names {
			if strings.Contains(filepath.Base(m), n) || m == n {
				return true
			}
		}
	}
	return false
}

// Holders are the processes among pids that hold or map a MetaX GPU device.
func Holders(pids []int) ([]int, error) {
	var out []int
	for _, pid := range pids {
		f, err := readProc(pid)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		for _, p := range append(append([]string(nil), f.maps...), f.fds...) {
			if device(p) {
				out = append(out, pid)
				break
			}
		}
	}
	sort.Ints(out)
	return out, nil
}

// VerifyReleased checks a tree after every worker's GPU checkpoint, before
// DMTCP dumps it, and returns the processes that run the MetaX runtime. A
// process that still holds or maps a MetaX device kept GPU state no
// checkpoint took (one warmctl did not ask, as an API server that
// initialized the MACA runtime): the dump is refused rather than taken
// without it. lib is the replay binary's path: a process that runs the
// runtime must be able to replay through it at restore.
func VerifyReleased(pids []int, lib string) ([]int, error) {
	if lib != "" {
		if _, err := os.Stat(lib); err != nil {
			return nil, fmt.Errorf("the MetaX replay binary %s: %w", lib, err)
		}
	}
	var owners []int
	for _, pid := range pids {
		f, err := readProc(pid)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		for _, p := range append(append([]string(nil), f.maps...), f.fds...) {
			if device(p) {
				return nil, fmt.Errorf("process %d still holds %s after the GPU checkpoint: GPU state no worker "+
					"checkpointed (a process other than vLLM's workers that initialized the MetaX runtime?)", pid, p)
			}
		}
		if f.mapsAny(runtimeLibraries...) {
			owners = append(owners, pid)
		}
	}
	sort.Ints(owners)
	return owners, nil
}

// VerifyPreloaded checks, before the engine's own restore, that the
// restored tree can replay its GPU state: every process that runs the
// MetaX runtime answers the agent's signals through the plugin by running
// lib, so lib must be the very replay binary at its path. (There is no
// preloaded library to find in the processes: the binary is run, not
// mapped.)
func VerifyPreloaded(pids []int, lib string) error {
	if lib == "" {
		return errors.New("the MetaX replay binary's path is empty: the snapshot did not record one")
	}
	if _, err := os.Stat(lib); err != nil {
		return fmt.Errorf("the MetaX replay binary %s, which the restored processes run: %w", lib, err)
	}
	return nil
}

// Catches reports whether pid has a handler for sig: only those are sent
// it, as the default action of a real-time signal ends the process.
func Catches(pid int, sig syscall.Signal) bool {
	return rocm.Catches(pid, sig)
}

// Signal sends sig to each process and waits for its status: one of want,
// or "skipped" when skip is true, in the plugin's status directory.
func Signal(ctx context.Context, procs []rocm.Process, sig syscall.Signal, want string, skip bool) error {
	return rocm.Signal(ctx, procs, sig, StatusDir, want, skip)
}

// Coverage describes the dependencies outside the archived trees, as
// rocm.Cover does; the MetaX mechanism adds nothing to the file set (the
// replay binary is run, not mapped, and the status and state directories
// are under the carried /workspace tree).
type Coverage = rocm.Coverage

// Cover checks the files of pids against the archived trees, the model
// directory and the mounts visible to each process, reusing the AMD
// mechanism: MetaX processes map the same kinds of files, and DMTCP
// restarts them the same way.
func Cover(pids []int, trees []string, modelDir, lib string, started time.Time) (rocm.Coverage, error) {
	return rocm.Cover(pids, trees, modelDir, lib, started)
}
