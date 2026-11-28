package host

// MetaX (the MACA stack) is the third GPU vendor the port targets: a MetaX
// host's kernel driver describes its GPUs under /sys/class/mxcd, and a MACA
// process opens the accelerator device /dev/mxcd. There is no NVML for
// MetaX: warmctl reads the same sysfs topology the driver maintains, as it
// reads AMD's KFD. The device-node and sysfs paths are variables, as the KFD
// paths are, so tests point them at a fixture (TestKFDRootEnv).

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"sort"
	"strconv"
	"strings"
)

// MXCD is where a MetaX host's kernel driver describes its GPUs, and the
// device a MACA process opens. Tests point them at a fixture laid out as
// testdata/mxcd-c500-pod (dev/mxcd, sys/mxcd/layout/nodes): the CPU
// end-to-end test of the MetaX path runs warmctl in a container that has no
// MetaX GPU. Never set in production.
var (
	MXCDDevice = "/dev/mxcd"
	// MXCDNodes lists the GPU nodes of the topology; the CPU nodes have no
	// name filecars, and inactive GPUs read active 0.
	MXCDNodes = "/sys/class/mxcd/mxcd/layout/nodes"
)

func init() {
	if root := os.Getenv(TestKFDRootEnv); root != "" {
		MXCDDevice = path.Join(root, "dev", "mxcd")
		MXCDNodes = path.Join(root, "sys", "mxcd", "layout", "nodes")
	}
}

// MetaXPresent reports whether this is a MetaX compute host warmctl can
// read: the accelerator device node /dev/mxcd exists.
func MetaXPresent() bool {
	_, err := os.Stat(MXCDDevice)
	return err == nil
}

// metaXNode is one GPU node of the topology.
type metaXNode struct {
	node   int
	uuid   string
	name   string
	gpuID  uint64
	bus    string
	memMiB int64
	arch   string
	render string
}

// metaXNodes reads the GPU nodes of the topology in node order. The CPU
// nodes have type cpu and no identity; a GPU node can be mid-enumeration or
// unreadable by this process (the topology is dynamic: nodes appear and
// disappear with the GPUs), and such a node is skipped, as kfd skips nodes
// it may not read.
func metaXNodes() ([]metaXNode, error) {
	entries, err := os.ReadDir(MXCDNodes)
	if err != nil {
		return nil, fmt.Errorf("mxcd: %w", err)
	}
	var out []metaXNode
	for _, e := range entries {
		n, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		node, ok, err := readMetaXNode(path.Join(MXCDNodes, e.Name()), n)
		if err != nil {
			return nil, err
		}
		if ok {
			out = append(out, node)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].node < out[j].node })
	return out, nil
}

// readMetaXNode reads one node of the topology; ok is false when the node
// is a CPU node, inactive, mid-enumeration or unreadable (ErrNotExist or
// ErrPermission, as kfd treats a pod's other GPUs).
func readMetaXNode(dir string, n int) (metaXNode, bool, error) {
	typ, err := readFile(path.Join(dir, "type"))
	if err != nil {
		return metaXNode{}, false, nil
	}
	if strings.TrimSpace(string(typ)) == "cpu" {
		return metaXNode{}, false, nil
	}
	active, err := readFile(path.Join(dir, "active"))
	if err != nil || strings.TrimSpace(string(active)) != "1" {
		return metaXNode{}, false, nil
	}
	node := metaXNode{node: n}
	for _, field := range []string{"name", "unique_id", "gpu_id", "location"} {
		raw, err := readFile(path.Join(dir, field))
		if errors.Is(err, fs.ErrNotExist) || errors.Is(err, fs.ErrPermission) {
			return metaXNode{}, false, nil
		}
		if err != nil {
			return metaXNode{}, false, fmt.Errorf("mxcd: node %d %s: %w", n, field, err)
		}
		value := strings.TrimSpace(string(raw))
		switch field {
		case "name":
			node.name = value
		case "unique_id":
			node.uuid = value
		case "gpu_id":
			if node.gpuID, err = strconv.ParseUint(value, 10, 64); err != nil || node.gpuID == 0 {
				return metaXNode{}, false, nil
			}
		case "location":
			node.bus = value
		}
	}
	props, err := readMetaXProperties(dir, n)
	if err != nil || props["drm_render_minor"] == 0 {
		return metaXNode{}, false, err
	}
	node.memMiB = mxMemoryMiB(dir)
	// TODO-METAX: the sysfs isa_major/isa_minor (10.0) name the ISA
	// generation; the vendor's ISA name is pending.
	node.arch = fmt.Sprintf("mx%d", props["isa_major"])
	// The canonical /dev/dri path, as the kfd session reports its
	// render nodes: DRIDir only checks presence.
	node.render = fmt.Sprintf("/dev/dri/renderD%d", props["drm_render_minor"])
	return node, true, nil
}

func readMetaXProperties(dir string, n int) (map[string]uint64, error) {
	raw, err := readFile(path.Join(dir, "properties"))
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, fs.ErrPermission) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("mxcd: node %d properties: %w", n, err)
	}
	return parseProperties(string(raw)), nil
}

// mxMemoryMiB is the node's visible VRAM: mem_vis_vram_total in kB.
func mxMemoryMiB(dir string) int64 {
	raw, err := readFile(path.Join(dir, "mem_vis_vram_total"))
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return 0
	}
	kb, err := strconv.ParseInt(fields[0], 10, 64)
	if err != nil {
		return 0
	}
	return kb >> 10
}

// metaXSession answers the Session queries from the MetaX topology. Process
// counts come from /proc: a container sees only its own processes, and a
// GPU is busy for warmctl when another of them holds /dev/mxcd open.
type metaXSession struct{ nodes []metaXNode }

func openMetaX() (Session, error) {
	nodes, err := metaXNodes()
	if err != nil {
		return nil, err
	}
	if len(nodes) == 0 {
		return nil, errors.New("mxcd: no GPU this process may read")
	}
	return &metaXSession{nodes: nodes}, nil
}

// metaXDriver is the kernel driver's version: the mxcd module's, or the
// kernel's release for a driver without a module version file.
// TODO-METAX: the environment session's KMD 3.10.33 has no stable sysfs
// path here; if it finds one, read it before the fallback.
func metaXDriver() string {
	for _, module := range []string{"mxcd", "mxgpu", "mxdriver"} {
		if raw, err := readFile(path.Join("/sys/module", module, "version")); err == nil {
			if v := strings.TrimSpace(string(raw)); v != "" {
				return v
			}
		}
	}
	return "inbox-" + Kernel()
}

func (s *metaXSession) Driver() (string, error) { return metaXDriver(), nil }
func (s *metaXSession) Count() (int, error)     { return len(s.nodes), nil }

func (s *metaXSession) GPU(i int) (GPU, error) {
	if i < 0 || i >= len(s.nodes) {
		return GPU{}, fmt.Errorf("mxcd: no GPU %d", i)
	}
	n := s.nodes[i]
	return GPU{
		Vendor: VendorMetaX, Name: n.name, PCIBusID: n.bus,
		MemoryMiB: n.memMiB, Arch: n.arch, KFDGPUID: n.gpuID,
		UUID: "GPU-" + n.uuid, RenderNode: n.render,
	}, nil
}

// Processes counts the other processes visible here that hold /dev/mxcd: a
// MACA process opens it once for all GPUs, so each one counts against
// every GPU.
func (s *metaXSession) Processes(int) (int, error) { return mxcdHolders(os.Getpid()), nil }

// NVLink is the MetaXLink mesh: every pair of MetaX GPUs is directly linked.
func (s *metaXSession) NVLink(i, j int) (bool, error) { return i != j, nil }

// Path between two MetaX GPUs is not used: every pair is NVLink.
func (s *metaXSession) Path(int, int) (string, error) { return "SYS", nil }
func (s *metaXSession) Close() error                  { return nil }

// mxcdHolders counts the processes other than self that hold MXCDDevice open.
func mxcdHolders(self int) int {
	procs, err := os.ReadDir("/proc")
	if err != nil {
		return 0
	}
	n := 0
	for _, p := range procs {
		pid, err := strconv.Atoi(p.Name())
		if err != nil || pid == self {
			continue
		}
		fds, err := os.ReadDir(fmt.Sprintf("/proc/%d/fd", pid))
		if err != nil {
			continue
		}
		for _, fd := range fds {
			if target, err := os.Readlink(fmt.Sprintf("/proc/%d/fd/%s", pid, fd.Name())); err == nil &&
				target == MXCDDevice {
				n++
				break
			}
		}
	}
	return n
}
