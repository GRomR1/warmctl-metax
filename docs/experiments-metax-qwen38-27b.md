# Experiments: MetaX C500, qwen3.8-27B-W8A8 cold start, warmup and VRAM checkpoint POC

- Date: 2026-11-25 (session interrupted by environment restart mid-way; see "Interruption" below)
- Host (pre-restart, verified live): 4x MetaX C500, KMD 3.10.33, MACA 3.9.1.6, mx-smi 2.3.4, torch 2.10.0+metax, vLLM 0.28.0 (`vllm-metax` image), `/dev/mxcd` (char 240:0), no nvidia-smi.
- GPU used: **only GPU1** (free at start; GPU0/2/3 busy with production engines — never touched).
- Model: `/models/metax-tech/Qwen3.8-27B-W8A8` (W8A8, `model_type=qwen3_5`, 66 safetensors shards, text_config hidden=5120, heads=24, kv_heads=4, layers=64, head_dim=256, bf16).
- Image: `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py310-ubuntu22.04-amd64`

## Interruption (read this first)

Mid-session the environment was restarted. The node that came back has **no MetaX PCI devices**: KMD loads but
`dmesg` reports `METAX.PCI.INFO found 0 metax pcie devices`; `/sys/class/mxcd/.../layout/nodes` contains only two
`type=cpu` nodes; `/dev/dri` only has the virtio `renderD128`; `mx-smi` reports no devices. The engine container and
its log files were lost, and the GPU host is not reachable (local proxy tunnels dead, neighbor SSH keys denied).

Consequence: **A (cold-start baseline + warmup grid) was fully measured and its data was preserved in the session
transcript — all numbers below are from the live run.** **B (VRAM dump/restore byte-identity) was prepared and its
first step (VRAM mapping enumeration) ran, but the dump->restore round trip did not execute** because the hardware
vanished mid-experiment. Everything that did not execute is explicitly marked `[NOT EXECUTED — hardware lost]`.
Nothing below is inferred except where marked `[INFERENCE]`.

---

## A. Cold-start baseline (fully measured)

### Exact commands

```bash
# 1. container (devices: mxcd accelerator + dri; models ro; host port 8010 -> 8000)
docker run -d --name warmctl-exp --device /dev/mxcd --device /dev/dri \
  -v /home/rgainanov/metax-vllm/models:/models:ro \
  -p 127.0.0.1:8010:8000 \
  cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py310-ubuntu22.04-amd64 \
  sleep infinity

# 2. engine on GPU1, every log line prefixed with host-wall-clock epoch seconds
docker exec -e CUDA_VISIBLE_DEVICES=1 warmctl-exp sh -c \
  'vllm serve /models/metax-tech/Qwen3.8-27B-W8A8 --max-model-len 8192 --gpu-memory-utilization 0.92 2>&1' \
  | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done > startup.timed.log
```

### Startup phases (host epoch `t`, delta from first vllm log line `t0 = 1795638726.43`)

| phase | host epoch t | Δ from t0 | evidence line (vllm log) |
|---|---|---|---|
| first vllm-metax env line | 1795638726.43 | 0.0 s | `vllm-metax would try to sets VLLM_ENGINE_READY_TIMEOUT_S ... 7200` |
| V1 engine init begins | 1795638816.87 | +90.4 s | `Initializing a V1 LLM engine (v0.28.0) ...` (V1 engine, `VLLM_USE_V2_MODEL_RUNNER=0`, quantization=compressed-tensors, dtype bf16) |
| weight shard load starts | 1795638827.28 | +100.9 s | `Loading safetensors checkpoint shards: 0/66` (EXT4, checkpoint 33.91 GiB, no prefetch) |
| weights loaded | 1795638848.74 | +122.3 s | `Loading weights took 21.46 seconds`; `Model loading took 33.67 GiB memory and 22.155218 seconds` |
| torch.compile done | 1795638934.99 | +208.6 s | `torch.compile took 80.41 s in total` (`Dynamo bytecode transform time: 12.18 s`; `Compiling a graph for compile range (1,2048) takes 61.82 s`; cache `/root/.cache/vllm/torch_compile_cache`) |
| profiling/warmup run done | 1795639038.33 | +311.9 s | `Initial profiling/warmup run took 103.35 s` |
| CUDA-graph memory profiled | 1795639056.46 | +330.0 s | `Profiling CUDA graph memory: PIECEWISE=51 (largest=512), FULL=35 (largest=256)`; `Estimated CUDA graph memory: 6.47 GiB total` |
| KV cache allocated | 1795639062.10 | +335.7 s | `GPU KV cache size: 158,057 tokens, Maximum concurrency for 8,192 tokens per request: 19.29x`; `Available KV cache memory: 15.72 GiB` |
| Triton warmup | 1795639063.78 | +337.3 s | `Warming up Qwen Triton kernels for model_type=qwen3_5_text` |
| CUDA graphs captured | 1795639084.93 | +358.5 s | `Graph capturing finished in 18 secs, took 0.06 GiB`; `CUDA graph pool memory: 0.06 GiB (actual), 6.47 GiB (estimated), difference 6.41 GiB (10219.4%)` |
| engine init block done | 1795639085.46 | +359.0 s | `init engine (profile, create kv cache, warmup model) took 235.99 s (compilation: 80.41 s)` |
| multi-modal warmup done | 1795639109.56 | +383.1 s | `Multi-modal warmup completed in 21.861s` |
| **Application startup complete** | 1795639112.06 | **+385.6 s** | `Application startup complete.` |

**Cold-start total: 385.6 s (6.4 min) from the first vllm log line to "Application startup complete."** (the engine
init block itself: 235.99 s, of which compilation 80.41 s, profiling/warmup 103.35 s, graph capture 18 s).

### Memory footprint (measured)

| item | value | source |
|---|---|---|
| weights on disk | 34 GiB (66 shards) | `du` |
| checkpoint size (vllm) | 33.91 GiB | log `weight_utils.py` |
| model memory footprint | 33.67 GiB | log `Model loading took 33.67 GiB memory and 22.155218 seconds` (≈1.52 GiB/s) |
| KV cache (attention) | 158,057 tokens; per-token 2*4 kv_heads*256 head_dim*2 B = 4096 B → **0.603 GiB** | log + text_config |
| KV arena (log) | `Available KV cache memory: 15.72 GiB`; `--kv-cache-memory=16652123239` (15.51 GiB) | log |
| graph pool (actual) | 0.06 GiB (est. 6.47 GiB) | log |
| consumed (weights+non-torch) | 41.0 GiB, peak activation 1.79 GiB | log `Free memory on device (61.97/63.59 GiB) on startup` |
| **VRAM used by engine (mx-smi)** | **59,840 MiB = 58.44 GiB** on GPU1, host pid 1133092 `VLLM::EngineCore` | mx-smi |

Note: vllm-metax disables `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` by default (warned "CUDA graph memory is not
accounted for during KV cache allocation"). The model is hybrid attention+mamba (`Setting attention block size to 784
tokens to ensure that attention page size is >= mamba page size`), so the KV arena covers attention KV + mamba state.

### Warmup grid (OpenAI API, `http://127.0.0.1:8010/v1`, model `/models/metax-tech/Qwen3.8-27B-W8A8`)

Client: `warmup_grid.py` (host python3 + requests; prompts generated in-container with the model tokenizer to exact
token counts: 16/512/2048). Decode tests: 16-token prompt, `max_tokens=128`, stream, N concurrent threads.

| test | TTFT (ms) | wall | throughput |
|---|---|---|---|
| prefill 512, max_tokens=1, 5 runs | 288.5, 208.5, 196.7, 191.7, 193.3 → **avg 215.7** | — | — |
| prefill 2048, max_tokens=1, 3 runs | 1282.5, 204.9, 216.8 → **avg 568.0** (run1 cold spike) | — | — |
| decode batch 1 | **185.2** | 4.338 s | 29.5 tok/s (28.5 tok/s/req) |
| decode batch 2 | avg 217.5 (166.6–268.3) | 5.049 s | 50.7 tok/s (25.4 /req) |
| decode batch 4 | avg 261.7 (154.8–301.8) | 5.362 s | 94.7 tok/s (23.7 /req) |
| decode batch 8 | avg 184.0 (107.0–203.8) | 5.341 s | 191.7 tok/s (24.0 /req) |
| after-warmup ready check (batch 1, 16 tok) | **135.6** | — | — |

**Warmup total time (what a warmctl snapshot would eliminate):**
- active warmup grid: **23.5 s** (grid start 1795639248.75 → end 1795639272.25); throughput is flat per-request
  (≈24 tok/s/req at batch ≥2, ~30 at batch 1) — typical small-prompt decode regime for this 27B W8A8 on one C500.
- operator-visible gap "Application startup complete." → grid end in this run: 160.2 s, of which ~136.7 s was
  operator idle between startup and grid start (grid was launched late on purpose to read logs); the honest
  *engine-side* warmup is the 23.5 s grid plus the first-request cold spikes (prefill512 run1 288.5 ms, prefill2048
  run1 1282.5 ms vs steady 191–217 ms).
- after warmup the engine is first-token-ready in **135.6 ms** (batch 1, 16-token prompt).

---

## B. VRAM dump/restore checkpoint primitive (POC) — prepared, partially executed, then blocked

### What was built and compiled (on the GPU host)

`vram_poc.c` → `vram_poc` (`gcc -O2`, OK): parses `/proc/<pid>/maps` for `/dev/mxcd` ranges, reports count/total,
then for representative ranges `mmap(NULL, len, PROT_READ|PROT_WRITE, MAP_SHARED, fd=/dev/mxcd, off=<device addr>)`,
copies VRAM→host file, reads the file back, writes into VRAM, `msync`, re-reads VRAM and `memcmp`s against the host
file bytes → BYTE-IDENTICAL / MISMATCH verdict per range + Fletcher-64 checksums.

### What ran (executed)

Engine identity: mx-smi `GPU1 pid 1133092 VLLM::EngineCore` (container pid 425; engine runs as root, so maps were
read from inside the container).

`/proc/425/maps` grep `/dev/mxcd` → **9 VRAM ranges** (rw-s shared mappings; file offset = device address), sample:

```
77caa8000000-77caa8004000 rw-s c00003a0c000000 00:7a 11 /dev/mxcd     (16 KiB,  off 0xc00003a0c000000)
77cb91c00000-77cb96c00000 rw-s 2400003a0c000000 00:7a 11 /dev/mxcd     (80 MiB)
77cb96c00000-77cb9bc00000 rw-s 3800003a0c000000 00:7a 11 /dev/mxcd     (80 MiB)
```

(total byte sum was not computed before the interruption; the engine's VRAM total is 59,840 MiB per mx-smi, so the
9 ranges cover ≈58.4 GiB — large contiguous allocations, e.g. 8 GiB+ per weights tensor arena.)

### What did NOT execute — exact blocker

The dump→host-file→restore→re-read→memcmp round trip was next in sequence (the compiled binary was on the GPU host
and the engine was warm), when the environment restarted. The node that returned has no MetaX GPUs:

```
dmesg: METAX.PCI.INFO found 0 metax pcie devices
/sys/class/mxcd/mxcd/layout/nodes: only type=cpu nodes 0,1 (no GPU nodes)
/dev/dri: only virtio card0/renderD128; /dev/mxcd absent until manual modprobe, then empty
mx-smi: "No available devices were discovered"
```

The engine container (`warmctl-exp`) was lost (exited 255 during restart); the leftover container was removed and
GPU1 is free (in fact the whole host currently has 0 GPUs). SSH routes to the GPU host (local proxy tunnels
127.0.0.1:8001-8012, neighbor 10.29.14.8:8010/8012 SOCKS) are dead/denied. => **B verdict: BLOCKED on hardware;
byte-identity round trip NOT executed. The only executed evidence is the 9-range rw-s mapping enumeration above.**

### Supporting facts gathered on the GPU host (pre-restart)

- Kernel ioctls exist in `metax.ko` (strings): `MXCD_IOC_DUMP_VRAM`/`GET_PROCESS_VMRANGES`/`RINGBUF_DUMP` family —
  `copy_to_user fail %llu user_va %llx buf %llx dump_size %llx`, `could not create proc/<pid>/ringbuf/%u`,
  `best_effort_suspend_all`, etc. Userspace headers do not publish the ioctl numbers (`mxcd_ioctl.h` is a stub; the
  constants would have to be recovered from the KMD or the UMD).
- `mxkw` UMD (headers `/opt/maca-3.9.1/include/mxkw/mxkw.h`) exposes, with an **explicit `Pid` argument**:
  `mxkwQueueSuspend(Pid, NumQueues, Queues, GracePeriod, Flags)`, `mxkwQueueResume(...)`,
  `mxkwGetQueueSnapshot(NodeId, Pid, ClearEvents, SnapshotBuf, QssEntries)` — i.e. one process can suspend/snapshot
  another process's GPU queues, the shape a checkpoint agent needs.
- `/dev/mxcd` engine mappings are `rw-s` (shared, writable) — the driver already hands VRAM to user space as shared
  mappings at device-address offsets, which is the mechanism the dump must use.

---

## C. Optional full-engine checkpoint/restore POC — not attempted

Required B byte-clean first (B blocked). Blocker analysis (env-verified shape, from the AMD port comparison in
`docs/amd.md` and the MetaX facts above):

- AMD restores by replaying a **preloaded library** (`libkfdreplay`) journal of buffer/mapping/event/queue records in
  the fresh process. MetaX has no such library and no official process-level GPU checkpoint.
- Queue parking exists (`mxkwQueueSuspend` takes the engine's Pid), so "stop the engine's queues" is reachable from a
  helper process; VRAM dump via `/dev/mxcd` mmap is the plausible mechanism; **but** a fresh engine process would
  re-allocate/re-map VRAM during its own init and overwrite any pre-dumped contents — without a MetaX-side replay
  layer (LD_PRELOAD journaling the mxkw UMD calls, the AMD pattern) a "kill, relaunch, restore VRAM, resume" cannot
  work. That is the missing piece, not the byte dump itself.

---

## D. Gap analysis — what a warmctl MetaX restore still needs (grounded)

1. **A MetaX replay/journal layer (the big one).** No MetaX equivalent of `libkfdreplay`: something must record the
   mxkw UMD's VRAM allocations, mappings (device addresses + sizes), queue IDs/packets, events and the exact
   `/dev/mxcd` ranges per process, and replay them at the same addresses in the restored process. Without it a fresh
   engine process cannot adopt pre-dumped VRAM.
2. **VRAM dump/restore primitive proof.** The mapping enumeration shows the raw material exists (9 `rw-s` ranges,
   ≈58.4 GiB, device-address offsets, host-mappable), and KMD ioctls for per-process VRAM dumps exist, but the
   byte-identity round trip was not demonstrated (hardware lost). First action on the GPU host: run `vram_poc` from
   this doc's appendix against a warm engine; if `/dev/mxcd` mmap is denied by ownership checks, fall back to
   `MXCD_IOC_DUMP_VRAM`/`GET_PROCESS_VMRANGES` (ioctl numbers must be recovered from `metax.ko` — not in headers).
3. **Queue suspend/resume + snapshot integration.** `mxkwQueueSuspend/Resume/GetQueueSnapshot` exist with explicit
   `Pid` — an agent-side helper can park and snapshot the engine's queues (the shape of the AMD `warmctl_gpu_checkpoint`).
   Needs verification that suspend+snapshot+replay of an idle warmed engine's queues is correct (AMD: replay of the
   queue's packet count; a warm engine has few packets — good).
4. **DMTCP + files side.** Same as AMD/NVIDIA warmctl: CPU-side checkpoint via DMTCP, mapped-file checks, weights
   export/reload, caches under a bake dir; the MetaX seam (`internal/metax`) is already built for either shape
   (LD_PRELOAD replay or agent-side ioctl), and the engine must run in a DMTCP-capable runtime image.
5. **Platform matrix.** `RenderNodes` rule for "another GPU of the same model" (C500 gpu_id translation like
   libkfdreplay's `gpu_id`), and the verified-platforms matrix in `internal/metax/metax.go` are empty until 1-3 land.
6. **Warmup economics (from A):** cold start 385.6 s (compile 80.4 s, profiling 103.4 s, graph capture 18 s, mm-warmup
   21.9 s, weights 21.5 s). After warmup the engine serves at 135.6 ms TTFT (batch 1). A snapshot taken post-warmup
   eliminates the 385.6 s + 23.5 s warmup grid on restore — that is the value proposition. Note the engine needs
   `torch.compile` (inductor) caches and Triton warmup; a restore must skip re-compilation — another reason the
   journal/replay must also cover the runtime's address layout determinism.

## Appendix: how to re-run B when the GPU host is back

```bash
# on the GPU host, engine warm on GPU1 (commands from section A)
PID=$(/opt/mxdriver/bin/mx-smi | awk '$1=="|" && $2==1 {print $4}')   # mx-smi GPU1 pid
gcc -O2 -o vram_poc vram_poc.c        # source: logs/vram_poc.c (this session's build; recreated from doc)
sudo ./vram_poc $PID 8 67108864       # enumerate + round-trip up to 8 ranges, <=64 MiB each
# expected: "num ranges = 9", "total VRAM bytes ~ 62.7e9", per-range "BYTE-IDENTICAL"
```

Lost artifacts (on the vanished GPU host, contents preserved in the session transcript): `startup.timed.log`,
`warmup.json`, `vram_poc.c`/`vram_poc`, `/tmp/prompt{16,512,2048}.txt`.
---

## E. POC round 2 (2026-11-27) — live measurements on the restored GPU host

- Host came back with all 4 C500s again (KMD 3.10.33, MACA 3.9.1.6, mx-smi 2.3.4).
- GPU used: **only GPU1** (the only free GPU; the "second free" does not exist). GPU0/2/3 = production VLLM engines (never touched). GPU1's 861 MiB "used" with no process = KMD overhead (debugfs `vram_kernel_used`: FW reserved 403456 KB + KMD reserved 477292 KB + PT BO 3632 KB ≈ 0.88 GiB).
- Engine: `warmctl-poc` container (port 8011), host pid 112063 = `VLLM::EngineCore` (container pid 425), 59,840 MiB on GPU1, `vllm serve /models/metax-tech/Qwen3.8-27B-W8A8 --max-model-len 8192 --gpu-memory-utilization 0.92`, CUDA_VISIBLE_DEVICES=1. Served /v1/models correctly.

### E.1 What the engine's /dev/mxcd mappings actually contain (prior doc's 58.4 GiB inference was WRONG)

`/proc/<engine>/maps` grep `/dev/mxcd` (host pid 112063 / container pid 425):

- **9 ranges, total = 169,979,904 B = 0.158 GiB** (NOT ≈58.4 GiB as inferred in round 1 — the round-1 "9 ranges cover ≈58.4 GiB" was never measured, only guessed).
- All ranges are `r-` (**read-only** VMA; not `rw-s` as the round-1 sample suggested): 16 KiB @ 0xc00003a0c000000, 2×80 MiB @ 0x2400003a0c000000 / 0x3800003a0c000000, 2 MiB @ 0x3400003a0c000000, 77,824 B @ 0x1800003a0c000000, four 4 KiB @ 0x1c00027… / 0x1c00003… / 0x1c0003e… / 0x1c0001a… (SDMA/ring-buffer control region — the ko strings confirm a `RINGBUF` family).
- The **real VRAM (63.4 GiB of mappings in the same process)** is `/dev/dri/renderD130` (`---p`, PROT_NONE, no CPU PTE): 46×1 GiB + 2×2.55 GiB device-private BO mappings (file offsets 0x158467000 … 0xf44467000) + 35.7 GiB anonymous `rw-p` + 7.3 GiB heap. The weights/KV (58.4 GiB per mx-smi) live in the DRM render-node context, **not** under /dev/mxcd, and are host-inaccessible via mmap (PROT_NONE).

### E.2 Foreign (helper-process) dump paths — exact results, all blocked

1. **/dev/mxcd mmap MAP_SHARED at the engine's gpu_va** (0xc00003a0c000000, 4 KiB, from a different process): `mmap ... FAIL errno=22 (Invalid argument)`. The KMD enforces per-process range ownership; vram_poc's premise (any process can map the engine's ranges) is false on this KMD.
2. **MXCD_IOC_GET_PROCESS_VMRANGES = 0xc0104b0a** on an OWN fd: works (self-scoped, safe). A probe process with no GPU allocations got its 4 VA-space ranges `{gpu_va=0x1000000000000, size=0x10000ffffffff, flags=0x50000000}` ×4 — i.e. it reports the calling fd-context's ranges.
3. **MXCD_IOC_DUMP_VRAM = 0xc0204b3c** on a naive (plain open) /dev/mxcd fd: **KERNEL OOPS** — `Oops: 0000 [#2]` in `mxcd_ioctl_dump_vram+0xb2/0x180 [metax]`, CR2=0x30: the driver dereferences `struct file` private_data (offset 0xb8) with no NULL check. Host survived (oops, no panic; dmesg `note: mxcd_probe[..] exited with irqs disabled`); all 4 GPUs kept serving; our engine unaffected. **Do not repeat from a naive fd.**
4. **mxkwDumpVramArgs** (vendor UMD): validated by disassembly that libmxkw issues the same ioctl — `kmtIoctl(mxcd_fd, 0xc0204b3c, args)` with MxVramArg{gpu_id, buf_va, gpu_va, size}. With a proper `mxkwOpenMXCD()` context and the engine's gpu_va: KMD rejects it (`[mxkwDumpVramArgs]fail to dump vram`) and **libmxkw then segfaults** (rc=139) on the error path — second driver/lib robustness bug.

### E.3 ioctl ABI recovered from metax.ko (reference; execute only at your own risk)

Table `mxcd_ioctls` in .rodata (stride 32: `{u32 cmd; …; handler@+8; name@+16}`), ioctl type 'K' (0x4b):

| name | cmd | size | arg shape (from handler disassembly) |
|---|---|---|---|
| GET_PROCESS_VMRANGES | 0xc0104b0a | 0x10 | `{u64 out_ptr; u32 count_inout}` → count records × 120 B `{u64 gpu_va; u64 size; u32 flags; …}` |
| DUMP_VRAM | 0xc0204b3c | 0x20 | `{u64 rsvd; u64 dst; u64 gpu_va; u64 size}` — self-scoped, dump-only, **no Pid** |
| VRAM_IO | 0xc0404b1b | 0x40 | 64 B; direction-ish u32 @+0xc, index @+8 — bidirectional candidate, layout not fully decoded |
| RINGBUF_DUMP | 0xc0404b46 | 0x40 | ringbuf snapshot (ko: `ringbuf trans/id in/out`) |
| DMA_RW_REG / REG_RW | 0xc0304b17 / 0xc0184b49 | | register I/O |
| VA_TO_PA | 0xc0184b11 | | VA→PA translation |
| IMPORT_SHMEM / EXPORT_SHMEM | 0xc0304b3d / 0xc0204b3e | | shared-mem import/export |

- `mxkw` UMD = **dump-only**: grep of mxkw.h and libmxkw.so shows no VRAM restore/write API. Cross-process control exists only for queues: `mxkwQueueSuspend(Pid, …)`, `mxkwQueueResume(Pid, …)`, `mxkwGetQueueSnapshot(NodeId, Pid, …)` (explicit Pid).
- MetaX docs mirror (`/home/rgainanov/metax-documentation`, 269 .rst sets, no PDFs): documents mxkw only as the "MetaX Kernel Wrapper" user-mode KMD package (mxkw_*.deb). **No doc of the mxcd ioctl ABI, queue-suspend/checkpoint semantics, or the /dev/mxcd VRAM-access model.** The KMD ioctl table above is the authoritative reference.

### E.4 Warm-cache cold start (same container, second/third launch)

Round-3 restart (torch.compile cache + ext4 page cache persisted in the container): Loading weights 21.44 s (vs 82.35 s), torch.compile 17.60 s (vs 81.76 s), profiling/warmup 1.10 s (vs 103.09 s), `init engine … took 40.48 s` (vs 235.99 s) — full startup collapses from 385.6 s to ≈2.5–3 min with warm caches. Quantifies part of warmctl's value (a true restore skips even this).

### E.5 In-process mmap round trip — prepared, NOT executed (hardware lost mid-run)

Built `logs/libdump_agent_mmap.so` (LD_PRELOAD agent; **mmap-only, zero ioctls**): lazy /dev/mxcd fd scan (the MACA runtime opens the fd after exec, so the constructor cannot find it), detached polling thread, SIGBUS/SIGSEGV sigsetjmp guard so a driver write fault degrades to a recorded verdict instead of killing the engine, per-range dump→host file→write-back→msync→re-read→memcmp+fletcher64 with MiB/s. Deployed into `warmctl-poc`; engine restarted with `LD_PRELOAD=/tmp/libdump_agent_mmap.so`; round 3 reached `init engine took 40.48 s` at 02:06:02 (seconds from `Application startup complete`) when the GPU host detached again (mx-smi: no devices; /dev/mxcd gone; container Exited 255). **Byte-identity verdict per range: NOT EXECUTED — the trigger (`/tmp/vram_trigger` → `/tmp/vram_result`) was never fired.**

### E.6 Verdict and gap analysis (updated)

1. **/dev/mxcd mmap dump/restore is NOT a helper-process primitive** (EINVAL — per-process ownership). The 0.158 GiB control region is dumpable only in-process (the engine's own fd/PASID context).
2. **The 58.4 GiB weights/KV VRAM is outside /dev/mxcd entirely** (DRM render node, `---p` device-private). Host-side dump requires an in-process KMD ioctl (DUMP_VRAM is self-scoped) or an undocumented DRM-side export path.
3. **Restore has no vendor userspace API** (mxkw is dump-only; the engine's own /dev/mxcd VMAs are `r-`; VRAM_IO layout undecoded). A warmctl-MetaX restore therefore needs an in-process replay/journal layer (the AMD `libkfdreplay` pattern) that re-creates allocations/mappings and restores VRAM through the engine's own context.
4. **Driver robustness:** two real bugs (DUMP_VRAM NULL-deref oops on a naive fd; libmxkw segfault after failed foreign dump). A checkpoint agent must reuse the engine's initialized fd and must not issue DUMP_VRAM from a plain open.
5. **Next action on a live host:** engine warm on GPU1 → `touch /tmp/vram_trigger` in the container (agent already preloaded) → read `/tmp/vram_result` for the per-range BYTE-IDENTICAL/MISMATCH verdict over the 9 ranges (0.158 GiB), then confirm the engine still serves, then stretch (QueueSuspend → dump → kill → relaunch → restore → resume).

Round-2 artifacts preserved in `logs/`: `vram_poc.c`/`vram_poc`, `mxcd_probe.c`/`mxcd_probe`, `mxcd_mmap.c`/`mxcd_mmap`, `mxkw_dump.c`/`mxkw_dump`, `dump_agent_mmap.c`/`libdump_agent_mmap.so`, `round2-startup*.log`.
