A MetaX C500 host as internal/host/metax.go reads it, anonymised from the
donor's /sys/class/mxcd/mxcd and /dev on 2026-11-25: four active GPU nodes
(2..5) with name MXC500, gpu_id, unique_id, location (PCI bus), visible VRAM
(67108864 kB) and properties (drm_render_minor 129..132, isa_major 10);
nodes 0 and 1 are the CPU nodes, which have no name file. /dev/mxcd is the
accelerator node; the four render nodes are the GPUs'. The gpu_ids and
unique_ids are anonymised; properties warmctl does not read are left out.