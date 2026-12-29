# MoE kernels and MoE offload in other engines (2026-12-29)

Question: how do other engines run experts on the GPU, handle missed experts and decide what stays resident, and which of that is new for us?

Target: RX 7900 XT (gfx1100, 20 GB), ROCm 10.2, Ryzen 9 5950X (AVX2), 64 GB DDR4. Qwen4-35B-A3B (about 98% of routed experts served from VRAM) and Qwen3.8-Flash-Next (about 92.5%).

Follows `engines-survey-2026-12-29*.md`, `engine-methods`, `gain-map`, `code-audit`, `amd-forks` and `expert-cache-design` of the same date; their items are not repeated.

## How to read this

- **Read only.** Nothing was built or run. Every gain is the source author's, on the author's hardware. No item is closed by reading.
- Our code: `origin/main` 233fe3b3d (0.2.45). "Compared" means I read both their code or diff and ours. "Description only" means I read their PR text, not the diff.
- Effort: S = flags or hours, M = days, L = a kernel port or more.
- Clean room: take ideas, not code, and credit the source on adoption. Licences: llama.cpp, ik_llama.cpp, ExLlamaV3, mlx-lm, Gufo, Caldera: MIT. vLLM, SGLang, KTransformers, Radiance: Apache-2.0. hipfire: Apache-2.0 with some MIT files.

## Conclusion

Most of what the other engines do is already in our tree. Two findings are worth acting on first:

1. **The switch that lets the GPU plan resident experts itself exists, is on by default on large NVIDIA cards, and is off on our card.** I found no ledger row for it. It is a flag to test on Qwen4.
2. **Our next-layer expert predictor uses an input that SGLang has just disabled for Qwen4-type models.** This also applies to the prefetch branch in progress.

## Ranked candidates

The order is a judgement from expected value and effort, not a measurement.

| # | Idea | Source | Helps | Ours | Effort |
|---|---|---|---|---|---|
| 1 | GPU plans the resident experts, no host round trip per layer | llama.cpp | both, Qwen4 first | HAVE, off on AMD, no test found | S |
| 2 | Predict the next layer's experts from its own hyper-connection read | SGLang | Flash-Next | NEW; ours uses the weaker input | M |
| 3 | Carry the fraction of the PCIe share from layer to layer | llama.cpp | Flash-Next | NEW; ours rounds down | S |
| 4 | Row crossover for small prompt groups on RDNA3 | llama.cpp, vLLM | Qwen4 short prompts | switch exists, no test found | S |
| 5 | Decode experts per token, down projection sums the top-k itself | vLLM, mlx-lm | both | PARTLY (lead AD11, not tested) | M-L |
| 6 | Hold tier copies back while the CPU computes experts | ik_llama.cpp | Flash-Next | lead AC23, not tested | M |
| 7 | Usage counted once per window; half-life of 16 windows | SGLang, hipfire | Flash-Next | replay arms only | S |
| 8 | Compute from host memory and fill the slot in the same kernel | SGLang | Flash-Next | PARTLY | L |

### 1. Let the GPU plan the resident experts

- **Sources:** llama.cpp [#33963](https://github.com/ggml-org/llama.cpp/pull/33963) and [#34267](https://github.com/ggml-org/llama.cpp/pull/34267) (merged, CUDA), [#34968](https://github.com/ggml-org/llama.cpp/pull/34968) (open, Vulkan), [#36153](https://github.com/ggml-org/llama.cpp/pull/36153) (open, ROCm). Code read for the CUDA ops.
- **What:** the expert lookup runs inside the GPU graph. Resident experts start at once; the host is only asked for the misses.
- **Theirs:** with part of the misses on the CPU, 2-9% less time per token on an RTX PRO 6000 (CUDA) and 11-20% less (Vulkan). RX 9070 XT, ROCm: Qwen4 Q4_K_M +2.2% at one request, Qwen3.6 about +11%. Their baseline splits the graph at every layer, ours does not, so the size does not transfer.
- **Ours (compared):**
  - `STRATA_VERIFY_DEVICE_HITS=1` does this (`resident_hits_plan`, the `dev_hits` branch in `verify.cpp`). `nv_defaults.cpp` turns it on for NVIDIA cards above 16 GiB. `STRATA_RDNA23=1` sets it to 0 unless the user set it (`generate.cpp:5971`), so setting it by hand works.
  - By reading, it removes about 7 launches per layer: two flag waits, the plan copy, `fetch_blobs`, `rebase_ptrs` and three empty expert launches, against one plan kernel. That is about 280 per Qwen4 window. It also covers item 2 of the code audit without a code change.
  - A fork author measured an empty `fetch_blobs` launch at 14-16 us on RX 7900 XTX cards (`LEADS.md` FK-26). At 40 layers that alone would be about 0.6 ms of a 17 ms window (3-4%). The audit had assumed 1-4 us.
- **Two traps:**
  - Adaptive overlap, which Qwen4 uses, is refused with this switch (`set_adapt_gate`). The tier then falls back to its other mode, so a control arm with overlap off is needed.
  - The host clears every GPU-computed row when the switch is set (`expert_source.cpp:6266-6274`), up to about 10 MB per 4-token Qwen4 window. The GPU copy kernel of this path already clears those rows, so the work looks redundant. A flat result could come from this; the fix is to exempt this switch from the test.
- **Limits:** needs `--pcie-frac 0`, and does not run together with the foresight swap or ring. On Flash-Next it therefore competes with the prefetch branch.
- **First measurement:** Qwen4, 2 repeats: served, `STRATA_ADAPT_OVERLAP=0`, and `STRATA_VERIFY_DEVICE_HITS=1`. Check the start line "planning VRAM expert hits on-device" and count launches per window. If flat or slower, repeat without the host clearing before judging.
- The older `STRATA_VERIFY_DEVICE_PLAN` test (T-066, slower) is a different path: it only skips layers whose routed experts are all resident.

### 2. Predict from the next layer's own hyper-connection read

- **Sources:** SGLang [#55514](https://github.com/sgl-project/sglang/pull/55514) (merged 12-29) and [#59402](https://github.com/sgl-project/sglang/pull/59402) (open, diff read).
- **What:** the usual predictor applies the next layer's router to this layer's MoE input. In hyper-connection models each layer reads its own mix of several streams, so that input is a poor stand-in. SGLang now disables the usual predictor on such models. The open PR first applies the next layer's own mix to the current streams.
- **Theirs (Qwen4 NVFP4):**
  - Usual predictor: 5-9% slower than none on an L4; switching it off gave +6.5% on an RTX PRO 6000.
  - Better input, RTX 5080, 32 of 256 experts resident: copies that were used rose from 43% to 63%. In a replay, misses on the critical path went 87.5 (none), 62.0 (usual), 47.2 (better input) per token. Decode +6.1% against no prediction, one token per step.
  - **With 4-row verification there was no gain:** predicting from the first row only did not pay.
- **Ours (compared):** both `RouterLookahead` ("the next layer's router on this layer's MoE input") and the `STRATA_FS_RING` branch (router applied to `mixed_`) use the usual input. Both our models have hyper-connections. Our own record is 19-21% of misses covered at 13-16% precision (T-401), which this may partly explain.
- **Applies to:** Flash-Next. Qwen4 has too few misses. Our cache is much fuller than SGLang's, so expect lower precision than theirs.
- **Build notes:** predict for all rows of the window. The mix cost them 13-17 us per layer. Our fused hyper-connection read uses shared counters (`qcnt_`), so a second read running beside it must use the unfused kernel.
- **First measurement:** in the branch, `STRATA_FS_RING_MIN=101` predicts without copying. Compare precision and coverage of the two inputs. Go on only if precision passes the branch's 40% threshold.

### 3. The PCIe share is rounded down per layer

- **Source:** llama.cpp #34267 (merged, code read): each layer carries the unused fraction of its share to its next lookup, and the least-used misses stay on the CPU.
- **Ours (compared):** `m = (nmiss * pcie_num) >> 8` (`expert_source.cpp:6063`). With `--pcie-frac 0.25`, a layer with 1 to 3 misses sends none. With 0.5 or 0.95, a single miss is never sent. Flash-Next averages about 2 misses per layer-window.
- **Why it matters:** the last sweep (0 and 0.25 within noise, 1.0 slower by 5-9%) probably tested something close to 0 in its 0.25 arm. `STRATA_PCIE_MIN1` patches only part of this. The misses sent are also simply the last ones in routing order.
- **Gain:** unknown, guess -3 to +3% on Flash-Next. Older sweeps on this card also favoured 0.
- **First measurement:** no run needed: from the existing logs, divide PCIe experts by all misses and compare with the share asked for. Add the carry only if they differ clearly, then A/B 0, 0.25 and 0.5.

### 4. Row crossover for small prompt groups

- **Sources:** llama.cpp [#35907](https://github.com/ggml-org/llama.cpp/pull/35907) (open, shader partly read), vLLM [#72089](https://github.com/vllm-project/vllm/pull/72089) (merged, kernel read).
- **What:** below some number of rows per expert, a kernel with one lane per weight row and no shared-memory tile beats the tiled one.
- **Theirs:** Radeon 8060S (RDNA3.5, shared memory), Qwen4: prompt +17% at 512-token batches, +6% at 2,048. It is used up to 128 rows per expert for Q4_K, 64 for Q5_K, 32 for Q6_K, against llama.cpp's own tiles. vLLM on RX 7900 XTX: matrix cores win from about 256 tokens, which is 8 rows per expert.
- **Ours (compared):** `STRATA_I8_FEWROWS` sets this crossover on the int8 route, default 7. It was measured on other cards and on Flash-Next's shape, not on gfx1100 or Qwen4's IQ4_XS / Q4_K experts. No ledger row found.
- **Why it matters:** the median prompt read in the served Qwen4 log is 255 ms, so short reads are common.
- **First measurement:** Qwen4, reads of 150, 300, 600 and 1,000 tokens at 4, 7, 12 and 24. First check in the log that the prompt experts take the int8 route; that comes from the code audit, I did not verify it.

### 5. Decode experts per token instead of per expert

- **Sources:** vLLM [#72127](https://github.com/vllm-project/vllm/pull/72127) (open, description only), [#62480](https://github.com/vllm-project/vllm/pull/62480) (merged, kernel read), mlx-lm [#2053](https://github.com/ml-explore/mlx-lm/pull/2053) (open, description only), [Gufo's kernel notes](https://github.com/gufo-org/gufo/blob/main/.agents/skills/optimize-kernel/tricks/moe-and-recurrent.md).
- **What:** for small windows, do not group rows by expert. In vLLM's kernel each block of the down projection owns one token and 32 output columns, loops over that token's experts, applies the routing weights and writes the sum once. No partial rows, no combine launch, no atomics.
- **Theirs:** 4x RX 7900 XTX, Qwen3.5-35B 4-bit: +16% at one request, +10% at 2-4, nothing at 8 (three changes together). M5 Ultra, one token: +9 to +15%. Gufo (gfx1151): grouping at 2-4 rows over 256-512 experts loses, because few rows share an expert.
- **Ours (compared):** always grouped; partial rows go to memory and a second launch combines them. Only the R9700 has a combined form (`native_expert_grouped_atomic_r97`). The question was already lead AD11, never tested. New here: evidence on RDNA3 and a concrete kernel shape.
- **Against it:** a Qwen4 layer-window has 26-30 distinct experts, so at 4 rows (32 routes) per-token reading costs about 7-23% more expert bytes. Our earlier device-plan and SwiGLU-down fusions were slower (T-612). Gufo bounds the launch after the experts at 0.44% of a decode cycle.
- **Fit:** treat this as an input to the launch-fusion work, not a separate project.
- **First measurement:** a kernel bench of one layer at 1, 2, 3 and 4 rows with routes from a real trace: grouped down plus combine against the per-token form. Stop if it is not at least 10% faster.

### 6. Hold tier copies back while the CPU computes

- **Source:** ik_llama.cpp [#3095](https://github.com/ikawrakow/ik_llama.cpp/pull/3095) (closed, not merged; description only).
- **What:** cache uploads go out in 2 MiB pieces and pause while CPU experts run, because both read the same RAM.
- **Theirs:** RTX 6000D and Threadripper PRO, DeepSeek-V4.1-Flash: decode +3.4% averaged over 0-64K context. Unpaced uploads gave nothing.
- **Ours:** the same contention is measured here (T-1986: CPU reads drop by about a third beside a copy). Pausing is lead AC23, not tested.
- **Bound:** small. Flash-Next copies about 20 MB per window, under 1 ms at link speed. Likely 0-1%.
- **First measurement:** `--adapt-swaps 32` against 96, already planned in the cache design. Build pacing only if fewer swaps clearly shortens the CPU phase.

### 7. Two arms for the planned eviction replay

- **Sources:** SGLang [#59364](https://github.com/sgl-project/sglang/pull/59364) (open, description only), [hipfire changelog](https://github.com/warpfront/hipfire/blob/master/CHANGELOG.md).
- **Half-life:** in SGLang's replay of 3,900 DeepSeek-V4-Flash requests, 8 to 32 steps was safe, 16 was best (5% fewer copies than LRU), and 64 or more could be much worse. Ours is about 8 windows at decay 0.70 and about 33 at 0.92. Add 0.84 (about 16).
- **Counting:** SGLang counts an expert once per step. We add 1 per routed row, so several rows of one window, rejected drafts included, can pass the admission floor of 2. hipfire admits an expert that must evict another only when it misses again; admitting every light miss cost it 0.45 ms per step.
- **Bound:** the cache design already limits any policy change to a few percent on Flash-Next and near 0 on Qwen4. Replay only, no engine code.

### 8. Compute from host memory and fill the slot at the same time

- **Sources:** SGLang [#51471](https://github.com/sgl-project/sglang/pull/51471) (merged) and [#61314](https://github.com/sgl-project/sglang/pull/61314) (open, code partly read).
- **What:** the expert kernel reads a missed expert from host memory, computes with it and writes it into its cache slot. Host-reading blocks are spread evenly among the others, so they do not all end up at the tail of the launch.
- **Theirs:** one layer with 16 missing experts 482 to 322 us (GH200). On PCIe GPUs at one request the median gain is only +1.4% (4-bit) and +3.1% (8-bit).
- **Ours (compared):** `--pcie-mode direct` computes from host memory but keeps nothing; `STRATA_ADAPT_FETCH` keeps the expert but copies first, and excludes direct mode.
- **Order:** only after item 3 shows that a PCIe share pays on this card. Today 0 is as good or better.

## New evidence for work already in progress

| Work | Evidence |
|---|---|
| Predictive prefetch | Gufo: next-layer decode prefetch with about 21% hits delayed demand reads; turning it off gave +22.5% on a streamed model (SSD tier). [Radiance](https://github.com/neilzhao-piee/radiance/blob/main/core/runtime/xprefetch.h) lets copies cross the link only after the layer's down projection, at most 2 per layer, and never waits for a late one. The branch already copies after the CPU phase with a limit of 2 |
| CPU or PCIe for misses | Two more results for the CPU. [Radiance](https://github.com/neilzhao-piee/radiance/blob/main/docs/CPU-TAIL.md), 2x R9700 on PCIe 5.0 x8, Flash-Next: 99.9 to 125.1 tok/s with misses on the CPU instead of read over the link. [Basalt 0.7.2](https://github.com/yassinsolim/caldera/blob/main/docs/changelog/0.7.2.md): a staged PCIe share had cost Flash-Next 8-18%; the CPU now takes every miss |
| Launch fusions | [Gufo](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/qwen4-35b-a3b/EXPERIMENTS.md), gfx1151, Qwen4: an added empty launch costs 0-2.8 us depending on its place, 0.11-0.44% of a cycle over 40 layers. Fusions that raise register use lost speed |
| Matrix-core prompt experts | Gufo keeps the weighted sum out of the prompt's down kernel: a token's experts sit in tiles spread over the launch, so an exact sum needs all of them first |
| AVX2 multi-token kernels | KTransformers [#2343](https://github.com/kvcache-ai/ktransformers/pull/2343) (open), AVX2 build on a Ryzen 9 8945HX, 4-bit: 3.0-3.4x from 16 rows, 1.6x at one row. [#2253](https://github.com/kvcache-ai/ktransformers/pull/2253) (merged), Zen 2: decoding once for 2 or 3 rows saves 19% and 30% |

## Already in our tree

| Idea elsewhere | Ours |
|---|---|
| Skip empty columns of partly filled prompt tiles ([llama.cpp #35995](https://github.com/ggml-org/llama.cpp/pull/35995), median +24.6% on RX 9060 XT) | `STRATA_NH_COLSKIP` is on by default at compile time; the int8 kernel skips empty 16-row slices. Compared |
| One launch for all experts, blocks claim (expert, tile) pairs | the same loop in `native_h11p_kernel` and the grouped decode kernels. Compared |
| Stop surplus workgroups for empty groups ([rocm-libraries #16689](https://github.com/ROCm/rocm-libraries/pull/16689), [#14788](https://github.com/ROCm/rocm-libraries/pull/14788)) | our plan lists only experts that have rows; the empty PCIe launches are item 1. Compared |
| Gate, up, SwiGLU and requantise in one decode launch (vLLM, [ExLlamaV3 #755](https://github.com/turboderp-org/exllamav3/pull/755)) | `STRATA_EXP_MODE=8`; whether the served Qwen4 setup uses it is gap M8 of the gain map |
| Shared expert beside the copies ([llama.cpp #35512](https://github.com/ggml-org/llama.cpp/pull/35512), +1.3-1.4%) | forked shared-expert stream. Compared |
| 128-row prompt tiles ([ExLlamaV3 #816](https://github.com/turboderp-org/exllamav3/pull/816)) | paired 64-row tiles. Its double buffer does not fit our 64 KB of shared memory (T-2019) |
| Narrow copy kernel beside compute (SGLang: 32 blocks cost 1.6% of copy bandwidth, 256 blocks slow compute 1.7-2x) | `STRATA_PCIE_FETCH_OVERLAP`, 32 blocks, off by default. Compared |

## Checks of our code prompted by others' bugs

- **Stream memory operations on ROCm.** ExLlamaV3 [#720](https://github.com/turboderp-org/exllamav3/pull/720) found that `hipStreamWriteValue64` / `hipStreamWaitValue64` do not reliably order copies against flags, giving wrong results. Our main engine uses the write form on CUDA only (`flag_order.hpp`). No action.
- **Re-recording one HIP event.** llama.cpp #36153 uses a new event for each record during graph capture and says re-recording a pending one is undefined on HIP. We reuse `ev_fork_` / `ev_join_` for every layer in a captured window. No fault of ours is known; worth a look in the HIP documentation before more side streams are added.

## Looked at, nothing to take

- **FlashInfer, TensorRT-LLM:** NVIDIA kernels or multi-GPU expert placement (PR titles only).
- **Composable Kernel:** grouped GEMM with a tile loop, the same structure as ours (file list and PR titles only).
- **MLX core:** choice of tile by rows per expert, covered by item 4.
- **PowerInfer:** no commit since May 2026.
- **Krasis:** a keyword search of part of its changelog showed nothing on kernels or offload that the earlier surveys had missed. SSPL, ideas only.
- **Mantiq:** a keyword search of its port notes showed nothing new since part 2 of the survey; much of its expert work comes from Strata relatives.
- **Magnitude, Weaver:** their design is about hiding SSD reads; our experts are in RAM.
- **Kinetic:** a live host-slowdown factor for the CPU/GPU split, already in the extended survey.
- **llama.cpp host RAM tiers (#35485, #35306), prompt read-ahead (#35007):** for models larger than RAM.
- **vLLM #65754 and #68201:** gfx115x only, for formats we do not serve.

## Suggested order

1. Item 1 on Qwen4 (flag only), then the host-clearing fix if needed.
2. Item 3's log check and item 4's flag sweep.
3. Item 2 inside the prefetch branch, before any timing of that branch.
4. Items 5 and 7 as inputs to the launch-fusion and replay work. Items 6 and 8 wait.

## What was not checked

- Nothing was run; the launch counts and the redundant clearing in item 1 come from reading only.
- Whether the served configurations have changed since the logs behind the gain map.
- Diffs marked "description only", and most benchmark conditions in the quoted PRs. Open PRs may change.
- The ledger was searched by switch name and keyword, not read in full, so an older test under another name is possible.
- Kernel sources of Caldera, hipfire and Radiance (documents and headers only), and of FlashInfer, TensorRT-LLM and Composable Kernel.
- Two web searches for newer papers or gfx1100-specific expert kernels gave nothing beyond the earlier reports.
