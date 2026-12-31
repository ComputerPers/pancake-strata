# Survey of other LLM inference engines: what is new and worth trying in pancake (2026-12-24)

Read-only survey. Nothing was built, run or benchmarked, no GPU was used, no repository was changed, nothing was posted. Strata forks were skipped (separate collector).

## How to read this

- Status: ADOPTED (in our tree), PARTLY (equivalent exists or is on another branch only), TRIED (measured here, no gain), OPEN (listed or coded, never measured), NEW (not found in LEADS.md or MOD_PLAN.md).
- "Gain (theirs)" is always on their hardware. Nothing in this report is a measurement of ours unless it carries a T-id from TEST_LEDGER.md.
- Sources were mostly read as PR descriptions, release notes, model cards and abstracts, not as full diffs or full papers. "Code" means I read our tree.
- Our code was read in `<repo>/` (branch `main-0241`, head c7fdbe387). The dev-v0227 / v0.2.23 lines were not re-read.
- Effort: S = a flag or a spec, M = days, L = a kernel port or more.

## Ranked candidates

### 1. Qwen4: drop the low-confidence tail of the MTP chain on the 0.2.40+ engine (`--mtp-conf`)

- Source: our own earlier win; related outside work is llama.cpp adaptive MTP depth, PR 27210 (not merged), https://github.com/ggml-org/llama.cpp/pull/27210
- What: keep drafted tokens only while the product of the head's top-1 probabilities stays above a threshold.
- Gain measured here on the old v0.2.29 line: with STRATA_MTP_DROP_TAIL + MIN_CUM_P=0.3 and lookup 16, edit +33.9 % (recipe env, T-2439), +28.0 % and +17.2 % (launcher env, T-2441, T-2443), short about -1 %. DROP_TAIL without the lookup windows gave nothing.
- Status: PARTLY. `[code]` The STRATA_MTP_DROP_TAIL name is not in `wt-main`. `q4_main.cpp` has `--mtp-conf TAU` with a similar rule, default 0. `baseline/upstream-q4-final.json` passes lookup 16 but no `--mtp-conf`. I found no `--mtp-conf` arm in `baseline/` or `research/`. It is a close analogue, not the same code: the old gain does not carry over without a new screen. `--mtp-conf` also raises lookup max_t to at least spec_k+1.
- Effort: S.
- Measure: `baseline/upstream-q4-final.json` against the same plus `--mtp-conf 0.3` (then 0.5), 2 runs, `baseline/dec.sh` (code / explain / rewrite / list) and the edit case. Greedy output must be identical to base.
- Note: a gfx1100 user reports `ngram-simple` + MTP at 440 against 257 tok/s on code edits in llama.cpp (1 x 7900 XTX), which supports the copy-drafting family: https://github.com/qze1ov/rdna3-local-llm-notes . We already have lookup windows.

### 2. Qwen4: parked conversations / state checkpoints (TTFT in agent use)

- Sources: llama.cpp context checkpoints; ik_llama.cpp "lcp" eviction for branching agent prompts, https://github.com/ikawrakow/ik_llama.cpp/pull/3215 (no number read); vLLM mid-block resume for hybrid models, https://github.com/vllm-project/vllm/pull/66938 (NVIDIA datacenter).
- What: save the recurrent (GDN and conv) state at chosen positions, so a prompt that branches from an earlier point is not read again from zero.
- Gain: no decode or prefill tok/s. It removes whole re-reads. At our recorded Qwen4 prompt rate of about 3,900 to 4,000 tok/s, a 32K re-read is about 8 s (derived, not measured).
- Status: PARTLY. Adopted on the main engine (Flash-Next conversation cache). `[code]` The q4_lite serve loop (`engine/src/q4lite/q4_serve.hpp`, "prefix reuse", about lines 424 to 443) reuses only when the resident state is a strict prefix of the new prompt, otherwise it resets; `--conversation-cache-mib` is in its ignored-flag list. A main agent alternating with subagents therefore re-reads every time. I did not check how often our real client traffic breaks the prefix.
- Effort: M (snapshot GDN and conv state plus the KV range to host RAM; bounded by RAM).
- Measure: first count resets from the engine log (`RESUME` lines against requests) over a real agent session. If frequent, replay that session before and after and compare total prompt time.

### 3. Qwen4: a block drafter on gfx1100 (DFlash2, DMTP, DSpine2)

- Sources and numbers, none on gfx1100:
  - Strix Halo gfx1151 (Gufo engine), single user: DFlash2 134.6 against built-in MTP 124.6 tok/s (+8 %); with 8K to 56K of pasted context, code +2 to +7 %, summaries 5 to 15 % slower. https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF
  - RTX PRO 6000, llama.cpp: code 434 tok/s with DFlash2 against 210 with no drafting (not compared with MTP). The drafters must be fed `attn_mix`, not the hyper-connection mean. https://github.com/ggml-org/llama.cpp/pull/33695
  - Tencent's own acceptance benchmark at T=0.6, mean accepted length: native MTP (block 4) 2.50, DFlash2 3.07 to 3.22, DMTP 3.55, DSpine2 4.02 (block 8); code editing 2.66 / 3.41-3.67 / 4.30 / 4.82. Acceptance, not speed, and unequal block sizes. https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8
  - DMTP (native MTP gives token 1, a DFlash2 draft the rest): https://arxiv.org/abs/2611.37561 , https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp , SGLang PR https://github.com/sgl-project/sglang/pull/55468
- Status: PARTLY for DFlash2 (we use it on Flash-Next). NEW for DMTP and DSpine2. `[code]` Upstream has a q4_lite DFlash2 path, but on HIP it refuses every card except the R9700 (gfx1201): `q4_dflash2_bw.cu:961-964`.
- Effort: L (gfx11 paths for the drafter kernels, pack conversion). DSpine2 would be a further architecture.
- Caveats: the drafter takes VRAM from our expert cache (about 8,040 of 10,240 slots resident today), and a block of 8 touches more experts per verify, so CPU misses grow. Datacenter gains will not transfer in size.
- Measure: before any port, an offline acceptance replay on our own recorded prompts (accepted tokens per round, MTP against each drafter). Port only if the drafter gives at least about 1.3 times the MTP length. Note a reported WMMA flash-attention garbage-output regression on gfx1100 in current llama.cpp HIP (same notes page as in item 1; upstream issue https://github.com/ggml-org/llama.cpp/issues/30884 is titled for gfx1201), so use Vulkan or an older commit as the reference.

### 4. Flash-Next: the trained DMTP drafter in place of plain DFlash2

- Source: https://huggingface.co/Piggy12/Qwen3.8-next-120b-dmtp (Apache-2.0; continued from incoai's Flash-Next DFlash2, hidden 2560, target layers 5/15/25/35/45, which matches our geometry).
- Gain (theirs, acceptance only, block 8): per-round accepted length against DFlash2: General 2.53 to 2.79, Reason 2.79 to 3.26, Agent 3.90 to 4.28, Long-horizon 3.53 to 4.02, SWE 4.10 to 4.46 (+8 to +17 %). No speed number for our setup.
- Status: NEW as a trained checkpoint. PARTLY as a mechanism: our `--dflash-mtp-prefix` hybrid with the untrained drafter measured no gain (T-1763, T-1938). That code is not in `wt-main`. DMTP adds a trained residual from the MTP hidden state, which our hybrid does not have.
- Effort: M (the forced-prefix selector exists on the old line; add the residual projection, convert the weights, run MTP before DFlash2 each round).
- Caveats: we draft 3 tokens (`--spec 4`), not 7, so the per-round gain will be smaller; the extra serial MTP step costs time; the card was trained at context lengths I did not check.
- Measure: offline per-position acceptance with `tools/pancake/spec_trace_report.py` first; then an A/B on short, edit, 32K and 64K decode.

### 5. ROCm kernel threshold: f16 MUL_MAT with 9 to 14 columns against hipBLASLt

- Source: llama.cpp PR 34229, measured on gfx1100 (7900 XTX, ROCm 7.2.1): 46 to 70 % faster per op than hipBLAS at 9 to 14 columns; pp9 to pp14 about +45 to +50 % end to end on a small dense model; 15 and 16 columns stay on hipBLAS. https://github.com/ggml-org/llama.cpp/pull/34229
- Related: few-row int8 WMMA for RDNA3.5, gated off for RDNA3.0 and untested there, https://github.com/ggml-org/llama.cpp/pull/32224 ; avoiding register spills in J=32 int8 kernels on a W7800 (gfx1100), +36 % at 17 to 32 columns, https://github.com/ggml-org/llama.cpp/pull/31751
- Status: PARTLY. We have a tuned hipBLASLt table; few-column matrix-core GEMV lost here (T-083, T-084); a rolled J=32 was no gain (T-609). Which of our paths serves 9 to 14 columns on Qwen4 and on ROCm 10.2: NOT checked.
- Effort: S to check, M if a path is slow.
- Gain for us: likely small. It touches only tiny batches (verify of long drafts, short prompt tails). The llama.cpp percentages are against their fallback, not ours. More relevant if item 3 lands (8-column verify).
- Measure: a per-shape microbenchmark of our dense GEMM at 1 to 24 columns, looking for a step in time per op.

### 6. Verify kernels: deduplicated against per-slot expert reads

- Source: https://arxiv.org/abs/2610.34440 (MLX on Metal and llama.cpp on CUDA, both modified by the author). Per-slot kernels had higher effective bandwidth, so deduplication won only from 5 to 8 tokens per pass, or never.
- Status: NEW as a question (we group by expert and have STRATA_VERIFY_QDEDUP).
- Effort: M. Gain: unknown; our verify passes are 2 to 4 tokens, where the paper finds per-slot competitive. Their engines and ratios do not transfer.
- Measure: time one layer's expert operation both ways at 2, 4 and 8 tokens with the routing of a real trace.

### 7. Borrow idle prefill buffers for the expert cache during decode

- Source: llama.cpp PR 33473: +12 % decode on an RTX 5090 with an 18.5 GB cache and `-ub 8192`; -2.9 % when only 64 tokens are generated (cold borrowed slots). https://github.com/ggml-org/llama.cpp/pull/33473
- Status: PARTLY. The main engine lends the other way (PREFILL_LEND_PCT: decode cache lent to the prompt, then TIER_REWARM). On Qwen4 a VRAM-reserve sweep gave no gain (port notes of 2026-12-23).
- Effort: M. Gain for us: probably near zero on Qwen4 unless the prefill buffers are a large fixed block; I did not measure or add them up.
- Measure: print the bytes held only by the prompt path and convert to expert slots. Below a few hundred slots, close it.

### 8. Smaller items, mostly for the record

| item | source | gain (theirs) | our status | verdict |
|---|---|---|---|---|
| Pre-copy the next layer's predicted experts beside compute | SGLang https://github.com/sgl-project/sglang/pull/51279 | +12 % Qwen3-Next, +2.8 to +13 % Qwen3-30B (RTX 5070 Ti / 4070 laptop) | ADOPTED for Flash-Next (router look-ahead, T-192). Qwen4 computes misses on the CPU, so it does not apply as is | nothing to do |
| MoE cache policy with 8 recency/frequency classes | llama.cpp https://github.com/ggml-org/llama.cpp/pull/31233 | +6 to +7 % decode against SLRU | ADOPTED: decayed-frequency tier beats LRU classes (T-669) | nothing |
| Overlap the shared expert with PCIe cache fills | https://github.com/ggml-org/llama.cpp/pull/35512 | +1.3 to +1.4 % (RTX PRO 6000) | not checked | under our 2 % bar |
| Fuse the weighted expert reduction | https://github.com/ggml-org/llama.cpp/pull/25952 | +3.6 to +7 % prefill (RTX 5090, GB10) | combine fusion no gain on the main engine; q4_lite not checked | low |
| Sparse flash-attention decode for q8 K/V | https://github.com/ggml-org/llama.cpp/pull/33682 | 68 to 122 tok/s at 128K (RTX 5090 laptop) | ADOPTED in kind (own QSA kernels) | does not transfer |
| Read recurrent state in place | https://github.com/ggml-org/llama.cpp/pull/30139 | about 53 to 209 us per token saved | not checked | likely already ours |
| Direct I/O and disk tiers for experts | https://github.com/ggml-org/llama.cpp/pull/33698 , https://github.com/sgl-project/sglang/pull/49195 , https://github.com/ikawrakow/ik_llama.cpp/pull/2101 | large, only when experts do not fit RAM | ADOPTED (O_DIRECT miss reads, SSD tier) | nothing |
| Draft-guided expert prefetch, cache-only drafting | CCAMoE https://arxiv.org/abs/2611.28550 (up to 2.33x, RTX 4090; no code seen) | cache-only drafting alone gave no latency gain in their ablation | OPEN/closed in part (SP-MoE style: recall 19-29 %) | watch |
| Trained one-expert drafter for offloaded MoE | DraftExpert https://arxiv.org/abs/2607.24434 (1.45x) | needs training per model | OPEN | watch |
| Rejection sampling for drafts at T>0 | https://github.com/ggml-org/llama.cpp/pull/27694 | acceptance at temperature above 0 | OPEN (DF2_PROB, AD16) | lossless in distribution; our test runs are near greedy |
| Faster Qwen4 with CUDA Graphs | KTransformers 0.7.3 https://github.com/kvcache-ai/ktransformers/releases/tag/v0.7.3 | 15.7 to 37.6 tok/s (RTX 5090 + EPYC) | NVIDIA only; far below our rates | no |

## Engines with nothing actionable for us

- ExLlamaV3 1.7.0 to 1.7.5: Qwen4, system-memory QSA cache, SoloSpec drafters, ROCm fixes. Release notes give no speed numbers. https://github.com/turboderp-org/exllamav3/releases
- vLLM 0.32 to 0.35: DSpine, adaptive verification, Blackwell QSA kernels. All numbers are datacenter. https://github.com/vllm-project/vllm/releases/tag/v0.35.0
- TensorRT-LLM and FlashInfer: NVIDIA-only kernels. https://github.com/NVIDIA/TensorRT-LLM/releases , https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8
- SGLang Paged Experts: the closest design to ours on a 16 GB consumer card (NVIDIA); against tuned llama.cpp its author reports near parity when most of the model fits. https://github.com/sgl-project/sglang/pull/42557
- KoboldCpp: follows llama.cpp. https://github.com/LostRuins/koboldcpp/releases
- MLX-LM: model support and fixes. https://github.com/ml-explore/mlx-lm/releases
- PowerInfer: no commit after 2026-05-11. https://github.com/SJTU-IPADS/PowerInfer
- Lemonade: packaging, parallel requests, backend channels. https://github.com/lemonade-sdk/lemonade/releases/tag/v2026.52.0
- AMD: no gfx11 LLM kernel work with numbers turned up in my searches of ROCm/rocm-libraries and Triton; the useful gfx11 work was in llama.cpp PRs.

## Already tried here, do not re-queue on the strength of outside numbers

- HSA_ENABLE_INTERRUPT=0: no gain (T-2183).
- HIP fast-math (llama.cpp turned it on, then made it opt-in because MTP output diverged, https://github.com/ggml-org/llama.cpp/pull/26696): screened here, no gain and different text (T-815). The CMake option was not found in `wt-main`'s engine/CMakeLists.txt.
- Traversal or block verification (LEADS S12) is still OPEN, not tried; no new evidence found.

## Not verified

- No outside number was reproduced, and none is from an RX 7900 XT running our kind of expert streaming.
- `--mtp-conf` being equivalent in effect to our old DROP_TAIL + MIN_CUM_P: read from the flag's comment and call site only.
- The Flash-Next DMTP checkpoint matching our exact target revision: inferred from its card (geometry and parent drafter), not tested.
- The DMTP paper's full tables, and the DSpine2 comparison protocol, were not read in full. The CCAMoE page was read in part (first 100,000 characters).
- Which dense path serves 9 to 14 columns in our engine; how often q4_lite resets in real agent traffic; prefill buffer size on Qwen4.
- PowerInfer, TensorRT-LLM and MLX were checked only at release or commit level.
