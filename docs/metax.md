# MetaX C500 GPUs (MACA stack, port in progress)

warmctl's MetaX port targets the MetaX C500 (MXC500) accelerator on the
MACA stack: 4× C500 GPUs on the donor host, each 64 GiB of visible VRAM,
joined by a full MetaXLink mesh. The vendor seam, host detection and the
Qwen3.8-27B profile are landed; the GPU-state mechanism itself is pending
(the environment verified there is no official MetaX process-level GPU
checkpoint, so the mechanism has to be built — see below). A MetaX bake
currently refuses at preflight with `metax: the MetaX GPU-state mechanism is
not implemented yet (TODO-METAX)` until that lands.

## The host

Verified on the donor (the environment session, 2026-11-25):

| | |
|---|---|
| GPU | 4× MetaX C500 (MXC500), 64 GiB VRAM each (`mem_vis_vram_total` 67108864 kB) |
| Driver | KMD 3.10.33 (no stable sysfs version file found; warmctl records `inbox-<kernel>` until a source is found) |
| Userspace | MACA 3.9.1.6, SDK 3.8.2.6; vLLM image driver label 3.8.2.25 |
| torch | 2.10.0+metax, backend plain `cuda` through the cu-bridge shim (`/opt/maca/tools/cu-bridge`) |
| vLLM | 0.28.0 (`vllm-metax` image) |
| Devices | `/dev/mxcd` (char 240:0, the accelerator), `/dev/dri/card0..`, `/dev/dri/renderD128..`; no `/dev/kfd` |
| Topology | `/sys/class/mxcd/mxcd/layout/nodes` lists the GPU nodes (2..5); a node has `name` (MXC500), `gpu_id`, `unique_id`, `location` (PCI), `mem_vis_vram_total`, `properties` (drm_render_minor, isa_major) |
| mx-smi | `/opt/mxdriver/bin/mx-smi` v2.3.4; `-L` lists the GPU-<unique_id> UUIDs |
| PCI id | 9999:4001 (vendor 0x9999, device 0x4001), Display controller class |

warmctl's host half reads the sysfs topology directly (`internal/host/metax.go`),
as it reads AMD's KFD; it does not call mx-smi)Skip.

## Choosing the vendor

| | Decided by |
|---|---|
| `build` | the host: MetaX where the accelerator node `/dev/mxcd` exists and neither an NVIDIA device nor `/dev/kfd` does; NVIDIA everywhere else, as before. `profiles/_defaults-metax.yaml` is laid over the defaults (the MACA runtime paths, `ipc: native`). Any profile works if it runs on one GPU. |
| manifest | `hardware.vendor: metax` and the schema `warmctl.snapshot/v2-metax`. Snapshots without the field are NVIDIA's. |
| `up` | the snapshot: a MetaX snapshot restores only on MetaX GPUs, in place, and an NVIDIA one only on NVIDIA GPUs. |

## The GPU-state mechanism

There is no MetaX equivalent of NVIDIA's `cuda-checkpoint`, and the official
documentation mirror (`/home/rgainanov/metax-documentation/`, grepped for
mxkw/MACA/checkpoint/restore/ioctl) names no process-level GPU checkpoint
either: every "checkpoint" hit is DLRover training fault-tolerance, model
format conversion or `torch.utils.checkpoint`. The mechanism is the replay
binary the environment session builds, over the building blocks found on
the host:

- `/dev/mxcd` mmap: the engine's VRAM is host-mappable `rw-s` at device
  address offsets, so a process's VRAM can be dumped to host memory.
- `MXCD_IOC_DUMP_VRAM` and `GET_PROCESS_VMRANGES`: kernel ioctls for
  dumping a process's VRAM ranges.
- `mxkw` queue control: `QueueSuspend`/`QueueResume` and
  `mxkwGetQueueSnapshot` suspend a queue and snapshot its packets, which a
  restore replays (the shape libkfdreplay's queue journal has). `mxkw` is
  the user-mode API library of the KMD (`mxkw_x.x.x.x.amd64.deb`), and the
  runtime's user-mode libraries live under `/opt/maca/lib`
  (`libmcruntime.so`, `libmxkw.so`).

Every seam of the port calls the mechanism through one replay binary,
whose path is env-overridable (`$WARMCTL_METAX_REPLAY`, set by the donor
from the snapshot's recorded `process.gpu_lib`; `internal/metax/lib.go`).
Until a release is pinned, the binary is taken as it is (research builds)
and a bake still refuses at preflight until the verified-platform matrix
row lands (the POC's report). The binary's contract:

```
<binary> checkpoint <pid>   move process <pid>'s GPU state to host memory;
                            print one JSON line to stdout and exit 0, or
                            exit non-zero with the reason on stderr.
<binary> restore <pid>      replay it, the same shape.
checkpoint answers {"state":"checkpointed_cold","version":...,"seconds":...,
"max_wptr":...}; restore {"state":"restored","version":...,"seconds":...}.
```

The dumped state must live under a tree the snapshot carries (the
process's own host memory, or the state directory `$WARMCTL_METAX_STATE`,
which the donor sets to `/workspace/.warmctl-metax/state`).
`$WARMCTL_METAX_STATUS` turns on the plugin's signal protocol
(`python/warmctl_vllm/plugin.py`), as `$WARMCTL_KFDR_STATUS` does on AMD.
A missing or failing binary fails the checkpoint loudly (the worker's
`warmctl_gpu_checkpoint` raises through the RPC; `internal/metax/proc.go`
refuses the dump while a process still holds `/dev/mxcd`).

The flow, mirroring AMD exactly:

- **Bake** (in place, DMTCP): warm up → the host asks every worker through
  the engine (`metax.State.Checkpoint` → `warmctl_gpu_checkpoint`), each
  worker runs the replay binary and releases its device → the agent's cuda
  step (`metaxReleased`) signals the engine's other processes (API server,
  engine core) through the plugin, verifies no process holds a MetaX
  device, records the owners → the freeze step carries every file the tree
  maps (`metax.Cover`, the AMD mechanism) → DMTCP dumps.
- **Restore**: DMTCP restarts → the agent's cuda step (`metaxPreloaded`)
  verifies the replay binary and signals the other processes to replay →
  the host asks every worker through the engine (`metax.State.Restore` →
  `warmctl_gpu_restore`) → the engine wakes.

What a restore replays must also decide the `RenderNodes` rule for another
GPU of the same model, and the `matrix` of verified platforms in
`internal/metax/metax.go` is still empty for that reason.

## Limits

- **One visible GPU for a bake.** The port enforces the AMD rule: pass only
  the target GPU's render node into the donor container. Tensor parallelism
  needs cross-process GPU memory (mxReduce's), which no MetaX mechanism
  replays yet.
- **One GPU per engine.** A profile with more ranks is refused
  (`metax.CheckLaunch`).
- **Snapshot a freshly warmed engine.** As on AMD, a restore replays each
  queue's packets; a long-running server's queues would take minutes.
- **The same GPU model and driver.** `metax.Compatible` checks the model,
  memory and ISA; the driver-release check is pending with the mechanism.

## The model

The port's profile is `qwen38-27b-metax-tp1` on the row
`metax-c500-64gb` (hardware/hardware.yaml): Qwen3.8-27B W8A8 from the local
directory `/home/rgainanov/metax-vllm/models/metax-tech/Qwen3.8-27B-W8A8`
(33.67 GiB of weights, 66 shards). The profile keeps the HF model id of the
vLLM recipe (`Qwen/Qwen3.8-27B-FP8`); a bake passes `--model-dir` for the
local W8A8 copy. Weights plus the CUDA-graph pool leave about 23 GiB, so
`kv-cache-memory-bytes` is 20 GiB (21474836480).

## Status

Landed: vendor constant and schema (`metax`, `warmctl.snapshot/v2-metax`),
host detection (`/dev/mxcd`), the sysfs topology session, the hardware row,
the defaults layer and the profile; the worker-side accessor
(`python/warmctl_vllm/metax.py`, `warmctl_gpu_checkpoint`/`restore` running
the replay binary per rank), the plugin's MetaX signal protocol, the
agent's cuda steps for MetaX (`internal/agent/metax_linux.go`:
`metaxReleased`, `metaxPreloaded`), the coverage step (`internal/metax.Cover`,
the AMD mechanism, wired into the agent's freeze), and the env-overridable
replay-binary seam (`$WARMCTL_METAX_REPLAY`, `internal/metax/lib.go`). The
defaults layer carries the official MACA runtime env: `MACA_PATH`,
`CUCC_PATH`/`CUDA_PATH` at `/opt/maca/tools/cu-bridge` (confirmed by the
cu-bridge and mcPyTorch guides) and `MACA_CACHE_PATH` under /workspace
(the MACA shader cache, default `<home>/.metax/shadercache/`).

Pending: the replay binary itself and its pinned release
(`internal/metax/lib.go` `Locate`/`Same`), the verified-platform matrix
(`metax.Matrix`; a bake refuses at preflight until the POC reports the
platform), the `RenderNodes` rule for another GPU, and the runtime image
(`deploy/metax/Dockerfile`). The official documentation names no
process-level GPU checkpoint API: the mechanism has to be the replay
binary.