package metax

// Package metax is warmctl on MetaX GPUs (the MACA stack): what a MetaX
// host must offer, how a profile runs there, when a snapshot restores on
// it, and the GPU state a MetaX engine moves itself.
//
// The AMD path's libkfdreplay has no MetaX analog yet: there is no official
// MetaX process-level GPU checkpoint, so the mechanism is the replay binary
// the environment session builds (an ioctl/mmap dump over /dev/mxcd, see
// docs/metax.md). This file is the seam that concrete code drops into: the
// pinned release, its checksums and the release layout are filled here, and
// nothing else of the port restructures. Until a release is pinned, the
// replay binary is named by $WARMCTL_METAX_REPLAY and taken as it is (the
// research-build shape of kfdreplay.Locate): a snapshot records its path
// and digest, and a restore needs the same file.
//
// The replay binary's contract (what the workers, the plugin and the agent
// run, see internal/metax/proc.go and python/warmctl_vllm/metax.py):
//
//	<binary> checkpoint <pid>   move process <pid>'s GPU state to host
//	                            memory; print one JSON line to stdout and
//	                            exit 0, or exit non-zero with the reason on
//	                            stderr.
//	<binary> restore <pid>      replay it the same way.
//
// The checkpoint's JSON row answers {"state":"checkpointed_cold",
// "version":..., "seconds":..., "max_wptr":...}; the restore's
// {"state":"restored","version":...,"seconds":...}. The dumped state must
// live under a tree the snapshot carries (the process's own host memory,
// or $WARMCTL_METAX_STATE under /workspace), so DMTCP or the fs trees keep
// it.

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// Env names the replay binary, the analog of $WARMCTL_KFDREPLAY: a
// snapshot records the path and digest it ran with, and a restore needs
// the same. Set by the donor from the snapshot's recorded path; a research
// build overrides it.
const Env = "WARMCTL_METAX_REPLAY"

// Root holds one directory per release, the analog of
// /opt/warmctl/kfdreplay. TODO-METAX: the environment session reports the
// release layout (and a scripts/fetch-metax-replay.sh pins it); until
// then only $WARMCTL_METAX_REPLAY names a replay binary.
const Root = "/opt/warmctl/metax"

// ErrUnimplemented is what a MetaX bake or restore reports until a release
// is pinned and installed at Root (or $WARMCTL_METAX_REPLAY names a
// replay binary).
var ErrUnimplemented = errors.New("metax: no MetaX replay binary is pinned yet (TODO-METAX): set " + Env +
	" to the mechanism's binary, or install the pinned release at " + Root)

// Path is where the replay binary is: $WARMCTL_METAX_REPLAY, else the
// pinned release's, when one is pinned. TODO-METAX: fill Root/<release>/
// with the environment session's release layout.
func Path() string {
	if p := os.Getenv(Env); p != "" {
		return p
	}
	return ""
}

// Locate finds the replay binary and describes it for the manifest, the
// analog of kfdreplay.Locate. A binary named by $WARMCTL_METAX_REPLAY is
// taken as it is (research builds), with its own digest recorded and no
// release version. TODO-METAX: fill the pinned release (embedded VERSION
// and SHA256SUMS, a release archive fetched at image build), mirroring
// internal/kfdreplay.
func Locate() (manifest.MappedFile, error) {
	p := Path()
	if p == "" {
		return manifest.MappedFile{}, ErrUnimplemented
	}
	f, err := Describe(p)
	if err != nil {
		return f, fmt.Errorf("metax replay binary: %w (set %s)", err, Env)
	}
	return f, nil
}

// Describe is the path, size, modification time and digest of a file.
func Describe(path string) (manifest.MappedFile, error) {
	out := manifest.MappedFile{Path: path}
	f, err := os.Open(path)
	if err != nil {
		return out, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return out, err
	}
	if !info.Mode().IsRegular() {
		return out, fmt.Errorf("%s is not a regular file", path)
	}
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return out, err
	}
	out.Size, out.MtimeNS, out.SHA256 = info.Size(), info.ModTime().UnixNano(), hex.EncodeToString(h.Sum(nil))
	return out, nil
}

// Same checks that the file a snapshot recorded is at its path unchanged:
// the replay binary must be the very file a restore's processes run, so a
// snapshot and its restore use the same mechanism.
func Same(want manifest.MappedFile) error {
	got, err := Describe(want.Path)
	if err != nil {
		return err
	}
	var diff []string
	if got.Size != want.Size {
		diff = append(diff, fmt.Sprintf("size %d, the snapshot's %d", got.Size, want.Size))
	}
	if got.MtimeNS != want.MtimeNS {
		diff = append(diff, fmt.Sprintf("mtime %d ns, the snapshot's %d", got.MtimeNS, want.MtimeNS))
	}
	if want.SHA256 != "" && got.SHA256 != want.SHA256 {
		diff = append(diff, fmt.Sprintf("sha256 %s, the snapshot's %s", got.SHA256, want.SHA256))
	}
	if len(diff) > 0 {
		return errors.New(want.Path + ": " + strings.Join(diff, "; "))
	}
	return nil
}

// SameFiles checks recorded files before a restart: same size and mtime.
// DMTCP restarts MetaX engines as it does AMD's, so the mapped-file check
// applies unchanged; the files a MetaX snapshot records come from the
// agent's coverage step (the AMD analog, internal/rocm.Cover).
func SameFiles(files []manifest.MappedFile) error {
	for _, want := range files {
		info, err := os.Stat(want.Path)
		if err != nil {
			return fmt.Errorf("%s, which the snapshot's processes mapped: %w", want.Path, err)
		}
		got := manifest.MappedFile{Size: info.Size(), MtimeNS: info.ModTime().UnixNano()}
		if got.Size != want.Size || got.MtimeNS != want.MtimeNS {
			return fmt.Errorf("%s changed since the snapshot (size %d, mtime %d ns; the snapshot's %d, %d): a "+
				"restart maps it again", want.Path, got.Size, got.MtimeNS, want.Size, want.MtimeNS)
		}
	}
	return nil
}
