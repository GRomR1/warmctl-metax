package restore

import (
	"errors"
	"fmt"

	"github.com/TensorRails/warmctl/v2/internal/accel"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/kfdreplay"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/metax"
	"github.com/TensorRails/warmctl/v2/internal/rocm"
)

// canRestoreVendor checks that a snapshot's GPUs are of this host's vendor,
// before anything is pulled. Every snapshot before AMD support is NVIDIA's,
// and on an NVIDIA host (or one without GPUs) this passes as before. An AMD
// snapshot restores in place under DMTCP, with its very libkfdreplay; a
// MetaX one the same, with its replay binary.
func canRestoreVendor(m manifest.Manifest, inPlace bool, here string) error {
	want := accel.Of(m.Hardware)
	if want != here {
		return fmt.Errorf("the snapshot was taken on %s GPUs, this host's are %s", want, here)
	}
	if want != accel.AMD && want != accel.METAX {
		return nil
	}
	if m.Process.BackendName() != manifest.BackendDMTCP || m.Process.GPULib == nil {
		return fmt.Errorf("a %s snapshot needs the dmtcp backend and its replay mechanism; this one names neither", want)
	}
	if !inPlace {
		return fmt.Errorf("a %s snapshot restores in place (--mode in-place), in the vendor's runtime image", want)
	}
	if want == accel.AMD {
		if m.Process.GPUState != manifest.GPUStateKFDReplay {
			return errors.New("an AMD snapshot's GPU state is not libkfdreplay's")
		}
		if err := kfdreplay.Same(*m.Process.GPULib); err != nil {
			return fmt.Errorf("the snapshot's processes mapped libkfdreplay %s, which this container lacks: %w "+
				"(restore in the runtime image the snapshot was taken in)", m.Process.GPULib.Version, err)
		}
		return nil
	}
	if m.Process.GPUState != manifest.GPUStateMetaX {
		return errors.New("a MetaX snapshot's GPU state is not the MetaX replay mechanism's")
	}
	if err := metax.Same(*m.Process.GPULib); err != nil {
		return fmt.Errorf("the snapshot's processes run the MetaX replay binary, which this container lacks: %w "+
			"(restore in the runtime image the snapshot was taken in)", err)
	}
	return nil
}

// compatible is Compatible for the snapshot's vendor: AMD checks its GPUs
// with rocm.Compatible, MetaX with metax.Compatible, then the topology and
// CPU as NVIDIA's do; visible is how many GPUs this container sees.
func compatible(h manifest.Hardware, gpus []host.GPU, topology string, visible int) error {
	switch accel.Of(h) {
	case accel.AMD:
		if err := rocm.Compatible(h, gpus); err != nil {
			return err
		}
		if err := rocm.RenderNodes(h, gpus, visible); err != nil {
			return err
		}
	case accel.METAX:
		if err := metax.Compatible(h, gpus); err != nil {
			return err
		}
		if err := metax.RenderNodes(h, gpus, visible); err != nil {
			return err
		}
	default:
		return Compatible(h, gpus, topology, host.CPUFlags())
	}
	if h.Topology != "" && topology != h.Topology {
		return fmt.Errorf("GPU topology %s, the snapshot was taken on %s", topology, h.Topology)
	}
	if missing := host.MissingFlags(h.CPUFlags, host.CPUFlags()); len(missing) > 0 {
		return fmt.Errorf("this CPU lacks %v that the donor's had", missing)
	}
	return nil
}

// amdFiles checks, before the restart, the files outside the snapshot the
// donor's processes mapped. A restart maps them again.
func (r *restore) amdFiles() error {
	if !r.amd() {
		return nil
	}
	return rocm.SameFiles(r.m.Process.Mapped)
}

// metaxFiles is amdFiles for a MetaX snapshot: the same DMTCP mapped-file
// check, on the files a MetaX bake's coverage step records (metax.Cover,
// the AMD mechanism).
func (r *restore) metaxFiles() error {
	if !r.metax() {
		return nil
	}
	return metax.SameFiles(r.m.Process.Mapped)
}
