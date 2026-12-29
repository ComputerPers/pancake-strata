# Engine methods pass (2026-12-29)

Follows the gain map and the four engine/fork surveys of 2026-12-24 and 2026-12-29. Only methods not in those reports are listed; where `LEADS.md` already touches one, the row says so. Target: RX 7900 XT (gfx1100), ROCm 10.2, Ryzen 9 5950X, 64 GB; Qwen4-35B-A3B and Qwen3.8-Flash-Next. Code was read at `origin/main` 233fe3b3d (0.2.45).

Limits: nothing was built, run or benchmarked, so no gain below is confirmed on our hardware. Outside sources were read through a summarising web fetch, not line by line against raw diffs. Work already being coded was left out (launch fusions, small HIP decode kernels, FP16 QSA attention, DFlash2/DMTP, AVX2 multi-token GEMM, predictive expert prefetch, expert deferral, MTP drop-tail, Q4_K fused down, conversation checkpoints, EXPERT_GFX11, two-query prompt attention, matrix-core prompt experts).

## Methods that held

Ranked by judgement (size of the bound against effort), not by measurement. Most are diagnostics or screens: no large new speed gain was found.

### 1. Log what triggers each GPU pause (KFD SMI events)

- Source: [kfd_ioctl.h](https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h). The kernel emits queue eviction/restore events tagged SVM, userptr, TTM or suspend, plus migration events.
- Ours: `core/gpu_pause_time.hpp` reads only the `evicted_ms` total; `LEADS.md` O3 and its tool also count only milliseconds. The trigger tag is the new part.
- Bound: gain map M1 (up to 22% of engine time on build 229, episodic, possibly near 0). No speed gain by itself. Lost-wakeup stalls raise no event.
- Constraint: an unprivileged process sees only its own events, so this needs an in-engine thread or a root tool (read on kernel master, not on the installed 7.0 source). KFD here is 1.22.
- First measurement: one day of normal serving; count and ms per trigger, joined with the request log, beside `/proc/vmstat` compaction counters.

### 2. A/B `vm.compaction_proactiveness` 0 against our 50

- Source: [LMCache issue 5361](https://github.com/LMCache/LMCache/issues/5361); reports that proactive compaction moves GPU-mapped pages and evicts the queues. No RX 7900 XT number.
- Ours: `tools/pancake/os_tune.sh` sets 50 (live value 50; kernel default 20) to avoid oomd kills during the Flash-Next load. `LEADS.md` suggests 0 for benchmark runs; no A/B of it was found in the ledger.
- Bound: only pauses caused by kcompactd; inside M1.
- First measurement: same agent replay at 50 and 0, 2 repeats; `evicted_ms`, `compact_daemon_wake`, `pgmigrate_success`, wall time. Check that a Flash-Next start on a fragmented machine still loads. Needs sudo.

### 3. Branch-point checkpoint

- Sources: [SGLang prefill_checkpoint.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/prefill_checkpoint.py), [vLLM scheduler junction stop](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) (both Apache-2.0).
- Idea: when a prompt shares a prefix of length D with a cached conversation but can only resume from C < D, also save state at D while re-reading, so a repeated fork resumes there. Covers history edits, client compaction, retries, sibling subagents.
- Ours: `program/generate.cpp` cuts are `reread_to, root_at, message_at, turn_at, n-1` plus pins and a batch-only cut; no divergence cut.
- Bound: only the C..D tokens of repeated forks (prompt time, no decode gain). Share unmeasured.
- Care: minimum D-C threshold (clients that strip reasoning diverge almost every turn); keep the prompt-end checkpoint; with partly resident experts floor D to the prefill chunk and check against a cold read.
- First measurement: log D, C and n per request for a day of agent use; sum D-C and count recurring D. No cache change needed.

### 4. Probe `hipExtAnyOrderLaunch` for independent kernels

- Sources: [llama.cpp issue 35127](https://github.com/ggml-org/llama.cpp/issues/35127) (gfx1151, eager decode +3.0% on Qwen4-35B Q4_0; no change with graphs), [rocm-systems 10834](https://github.com/ROCm/rocm-systems/issues/10834).
- Idea: the flag clears the AQL barrier bit, so two kernels on one stream with disjoint buffers can overlap. Reading of the CLR 10.2 source says a captured graph keeps the flag, which disagrees with the llama.cpp report.
- Ours: no use of the flag. `LEADS.md` S3 is about dependent chains and states that HIP has no barrier-bit control, which this contradicts for independent kernels.
- Bound: independent neighbours only; likely small. Gaps under 5 us were 8.7% of decode wall (T-1987), far above what this can reach.
- First measurement: two independent kernels as stream, AnyOrder, captured AnyOrder and graph fork/join. Stop if captured AnyOrder does not overlap. The probe has to be written; each real pair needs a no-overlap proof.

### 5. Lock host memory before registering it; smaller registrations

- Source: [LMCache PR 5710](https://github.com/LMCache/LMCache/pull/5710) (adds mlock; the eviction-time-against-size figures are from issue 5361, MI355X).
- Ours: registered ranges are never mlocked (`core/pinned.cu` calls `lock_resident` only for unregistered parts). On the running Qwen4 engine the locked memory is the PLE GGUF mapping, not the arena. A capped arena (Flash-Next) is already registered in slices; only a whole-range registration would change.
- Bound: restores after compaction or swap moves; inside M1.
- First measurement: a test switch for lock-then-register and for 256 MiB slices, one forced compaction, compare the `evicted_ms` step. No single copy may span two registrations.

### 6. Widen the CPU prompt share's per-expert token limit on gfx11

- Source: [Ostinato, arXiv 2611.11533](https://arxiv.org/pdf/2611.11533) (idea only; its speedups do not transfer).
- Ours: `STRATA_PREFILL_CPU_SHARE_NT` falls back to 8 (`prefill/prefill.cpp`, `cpu_share_nt`); gfx11 defaults set only the chunk limit. The switch and sweeps on NVIDIA cards are already in `docs/DETAILS.md`; no row for our card was found.
- Bound: short and follow-up prompts on Flash-Next (follow-up turn 2.79 s on 0.1.92). A negative result is likely: AVX2 pool, DRAM shared with DMA, link about 25 GB/s. Qwen4 has the share off.
- First measurement: replay about 250 and 1,000 token follow-ups with NT default/16/32/64, 2 repeats; a 4K cold read also needs `STRATA_PREFILL_CPU_SHARE_MAX` raised. Output changes in the last bits, so KL gate the winner.

### 7. Ledger of HIP null-stream calls in the decode step

- Source: [hipfire null_stream.rs](https://github.com/Kaden-Schutt/hipfire/blob/v0.4.8/crates/hip-bridge/src/null_stream.rs) (Apache-2.0). Their large gains are on gfx1201 only.
- Bound: diagnostic only; T-1028 saw no difference from 1 or 2 hardware queues. The queue-sharing effect is already in `LEADS.md` S1/S2; only the ledger is new.
- First measurement: `AMD_LOG_LEVEL=3` or a rocprofv3 trace over about 200 windows, list stream-0 calls per window. Zero closes it; no shim needed first.

## Already a lead, not new

- Retained PM4 replay (hipfire Redline, gfx1100 1.15x to 1.17x, plain one-token decode only): `LEADS.md` Part P L13; the probe (T-881) was never run and is noted as not in the current tree. Gate it on gain map M2 plus an inter-kernel gap sum; drop if under about 5% of window time.

## Rejected (one line each)

- ROCm 10.2 graph collapse to one stream / MIN_OVERLAP: collapse needs segment scheduling 0 and depth <= 4; our graph is deeper, and SH_STREAM measured +5 to +8% (T-2357).
- Segment scheduling off on gfx1100: it is limited to multi-chat because single-chat starts lost 8-9% with it on gfx103x.
- Per-start graph queue placement: the source says placement is stable between processes; queue counts showed no difference.
- CLR dispatch env knobs: the useful ones are on by default or reported without effect.
- Patched CLR without per-packet acquire: never built or run by its author, stale-read hazard on gfx1100.
- Foreign `hsa_init` during start: the reporter did not see it on gfx1100.
- Shared expert folded into routed launches: already in the launch-fusion work.
- `STRATA_FUSE_HITS=1` on gfx1100: no-op when the shared gate is computed in the router launch; `STRATA_RDNA23=1` already sets it.
- VGPR cap on fused prefill kernels with clang 24: the served h11p kernels are already under the cap, no spills.
- half16 WMMA bloat / permlanex16 `fi`: the bloat is absent in our code object; the rest is outside the inner loops.
- Composable Kernel compiler flags: no real function calls left in our gfx1100 code objects to inline.
- Non-temporal stores for GDN state: state is read back; about 1% of a window at most.
- XOR-swizzled LDS staging: already in LEADS AC13; the dense form screened at -6% (T-2430).
- Wave64 verify attention / gate-up: about 2% decode at best for separate kernel variants.
- Occupancy cap on decode attention: screened through `STRATA_QSA_SPLIT_GRID` (-6 to -11% at low occupancy).
- Block-union prompt attention: a 2-query WMMA union kernel exists (gfx1201 opt-in) and little is left after pairs.
- Deeper staged ring for short reads: `STRATA_PREFILL_STAGE_GRP` already exists with measured results.
- Cost-based eviction of checkpoints/parked conversations: present as `STRATA_CONV_CACHE_GDSF=1` and `--prompt-cache-spread`; A/B those.
- Drop superseded turn checkpoints: LRU already evicts them first among turn points.
- State capture inside a prefill chunk: SGLang only captures on a fixed grid; large HIP kernel change.
- GTT-backed paged memory (`HSA_USERPTR_FOR_PAGED_MEM=0` pair): already documented as opt-in in `docs/AMD_HIP.md`.
- Staged copies via `GPU_PINNED_MIN_XFER_SIZE`: already set by the engine on AMD/Linux.
- `HSA_SVM_HOST_UNREGISTER_DEBUG`: gated on KFD 1.24, ours is 1.22.
- Queue remap on stall: not a speed method, stall class not seen on gfx1100.
- Own SDMA engine per expert stream: the card has 2 SDMA engines, so streams share anyway; the trace belongs to M2.
- CPU experts slower inside a window (uncore clock): Intel mechanism, pool spins across the gaps; add a back-to-back reference to the cpu-role E1 run.
- Async penalty-history upload: the daily client sends no penalties.

## Unread

- TensorRT-LLM, MLC and (beyond cache code) SGLang sources; KTransformers, ik_llama.cpp, Krasis and Mantiq sources in this pass.
- ExLlamaV3 kernel sources and commit list; rocWMMA and hipBLASLt sources; FlashInfer ROCm; llama.cpp's HIP kernels.
- `ggml-cuda.cu` fusion matcher and `ggml-vulkan.cpp` barrier code; most of hipfire's CHANGELOG.
- arXiv 2611.10219; the Marconi paper beyond its abstract (its figures are not used here).
- Disassembly and ledger checks were targeted searches, not full audits.

## Failed angles

None.
