# MetaX driver bugs found during warmctl-on-MetaX porting

Vendor-facing bug report. All facts below are from experiments performed on a live
warmctl-on-MetaX port (Qwen3.8-27B-W8A8 warm engine). Additional experiment detail and
probe sources are preserved under `/home/rgainanov/warmctl-metax/docs/experiments-metax-qwen38-27b.md`
and `/home/rgainanov/warmctl-metax/logs/`.

## 1. System config

- Hardware: 4× MetaX C500 (MXC500), 64 GiB VRAM each.
- Kernel: KMD 3.10.33 (`/lib/modules/$(uname -r)/extra/metax.ko`).
- MACA: 3.9.1.6.
- SDK: 3.8.2.6.
- Container image: `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py310-ubuntu22.04-amd64`.
- torch: 2.10+metax (device backend = plain `"cuda"` via `/opt/maca/tools/cu-bridge`).
- vLLM: 0.28.0.
- Device nodes: `/dev/mxcd` (char 240:0) and `/dev/dri/renderDN`.
- Experiments run on a live Qwen3.8-27B-W8A8 engine on one GPU.

## 2. Bug A — KMD NULL-deref oops in mxcd_ioctl_dump_vram on a naive fd

- ioctl: `MXCD_IOC_DUMP_VRAM = 0xc0204b3c` (type `'K'`, `_IOWR`, 32 B).
- Args: `{ u64 rsvd; u64 dst; u64 gpu_va; u64 size }` — self-scoped, dump-only, no PID.
- Issued on a plain `open("/dev/mxcd")` fd (no UMD context init). Result: kernel
  **Oops #2: page fault at `mxcd_ioctl_dump_vram+0xb2`, CR2=0x30**, dereferencing
  `f_private` (struct `file` field at offset 0xb8), which is NULL. The handler lacks a
  NULL check on `f_private`.
- Host survived (oops, not panic); all 4 GPUs kept serving.
- A userspace program can oops the kernel with one ioctl.
- Severity: KMD robustness / DoS.
- The sanctioned fd comes from the mxkw UMD init path (`libmxkw` issues the same ioctl
  via `kmtIoctl`).

## 3. Bug B — libmxkw.so segfaults on its error path after a failed foreign dump

- `mxkwDumpVramArgs` (vendor UMD; validated to issue ioctl `0xc0204b3c` via `kmtIoctl`)
  is self-scoped — it dumps by GPU-VA from the calling process's context
  (`MxVramArg` has no `Pid` field).
- When asked to dump a foreign process's `gpu_va`, the KMD rejects it
  (`"fail to dump vram"`), and `libmxkw.so` then **SIGSEGVs (rc=139)** on its error path
  instead of returning a clean status.
- Severity: UMD error-path crash that masks the real rejection reason.

## 4. Card detach — observed symptom, cause UNCONFIRMED

> Cause is explicitly UNCONFIRMED. Do not overclaim.

Multiple times after the harness/environment restarted, the host reported
`METAX.PCI.INFO found 0 metax pcie devices`, `/sys/class/mxcd/mxcd/layout/nodes`
dropped to CPU-only nodes, and `/dev/mxcd` disappeared (GPUs no longer visible).

The confirmed kernel oops (Bug A) is the strongest self-inflicted candidate, but
whether it caused the detach is **UNCONFIRMED** — the hosts also restarted
independently (the sessions were interrupted several times, and each time the GPUs
were gone).

Present Bug A as the leading hypothesis only. A controlled reproduction on a dedicated
host is needed to confirm causation.

## 5. Debugging steps done

- Recovered the ioctl ABI via `readelf`/`objdump` on
  `/lib/modules/$(uname -r)/extra/metax.ko`:
  `mxcd_ioctls` dispatch table in `.rodata`, stride 32 `{ u32 cmd; handler@+8; name@+16 }`.
- Validated the recovered command number against `libmxkw.so`
  (`kmtIoctl(mxcd_fd, 0xc0204b3c, args)`).
- Minimal C probes built and preserved at `/home/rgainanov/warmctl-metax/logs/`:
  - `mxcd_probe.c` (naive-fd oops repro);
  - in-process mmap-only agent `dump_agent_mmap.c` / `libdump_agent_mmap.so`.
- Full detail: `/home/rgainanov/warmctl-metax/docs/experiments-metax-qwen38-27b.md`.

## 6. Classification

- **Bug A = KMD driver bug** (missing `f_private` NULL check in
  `mxcd_ioctl_dump_vram`).
- **Bug B = UMD driver bug** (`libmxkw.so` error-path segfault).

Evidence for both is given above.

## 7. Ask

Please:

1. Confirm whether `DUMP_VRAM` requires a UMD-initialized context, and that a naive
   `open` should be rejected gracefully rather than oopsing.
2. Fix the missing `f_private` NULL check in `mxcd_ioctl_dump_vram`.
3. Fix `libmxkw`'s error path to return a clean status instead of segfaulting.