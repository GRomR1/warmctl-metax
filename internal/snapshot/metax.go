package snapshot

import (
	"github.com/TensorRails/warmctl/v2/internal/metax"
)

// metaxPreflight checks the GPUs against what MetaX snapshots are verified
// on and finds the replay binary. Until a release is pinned, it must be
// named by $WARMCTL_METAX_REPLAY (metax.Locate): no engine starts without
// a way to checkpoint it.
func (b *bake) metaxPreflight() error {
	note, err := metax.Supported(b.gpus)
	if err != nil {
		return err
	}
	if note != "" {
		b.p.Printf("warning: %s", note)
	}
	if b.gpuLib, err = metax.Locate(); err != nil {
		return err
	}
	b.p.Printf("MetaX replay binary at %s (sha256 %.12s)", b.gpuLib.Path, b.gpuLib.SHA256)
	return nil
}
