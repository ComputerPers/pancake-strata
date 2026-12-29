# Survey of the main LLM engines: what changed since 2026-12-24 (2026-12-29)

Follow-up to `engines-survey-2026-12-24.md` and `proposals-2026-12-25.md`; their items are not repeated. The smaller engines are in `engines-survey-2026-12-29-extended.md`, which did not re-survey the engines below. Covered here: llama.cpp, ik_llama.cpp, KTransformers, vLLM, SGLang, TensorRT-LLM, ExLlamaV3, MLX, FlashInfer, ROCm libraries, and papers, mostly dated 2026-12-20 or later.

Target: RX 7900 XT (gfx1100, 20 GB), ROCm 10.2, Ryzen 9 5950X (AVX2 only), 64 GB DDR4; Qwen4-35B-A3B and Qwen3.8-Flash-Next with part of the experts in RAM.

## How to read this

- Read only. Nothing was built, run or benchmarked. Every "gain" is the source author's number on the author's hardware. No item is closed on reading alone; it stays open until measured on our card.
- Sources were read as PR descriptions and paper HTML pages (through a summarizing reader), not as diffs. Our side was read as code: `origin/main` 233fe3b3d (release 0.2.45), and the fork's `main` (0.2.44 plus ports) where said.
- "Compared" = I read the matching code of ours. "Not compared" = I did not.
- Status: HAVE, PARTLY, OPEN, NEW. Effort: S = flags or hours, M = days, L = a kernel port or more.
- Licences: llama.cpp, ik_llama.cpp, ExLlamaV3, MLX: MIT. vLLM, SGLang, KTransformers, FlashInfer: Apache-2.0. rocm-libraries and PyTorch: not checked. Our clean-room rule still applies: reimplement ideas, do not copy code; credit the source when adopted.

## Ranked candidates

The order is a judgement from expected value and effort, not a measurement.

| # | Idea | Status | Effort |
|---|---|---|---|
| 1 | Do not run the MTP draft chain when a prompt-lookup window will be used | PARTLY (DFlash2 only) | S-M |
| 2 | CPU expert pool that yields when the PC is busy | OPEN | S to screen, M to build |
| 3 | Per-shape check of our dense GEMMs against hipBLASLt's slow spots | PARTLY | S |
| 4 | Verify windows of 5, 6 and 16 rows: look for a cost step | OPEN | S to check, L to fix |
| 5 | Denser conversation checkpoints near the end of the prompt | PARTLY (flags exist) | S |
| 6 | Longer memory for the VRAM expert tier | PARTLY | S |
| 7 | AVX2 expert GEMM ideas, as input to E6 | PARTLY | S to bench, M-L |
| 8 | The 16-expert limit on PCIe copies per layer | NEW | S to screen |

### 1. Skip the MTP draft when the lookup window wins

- Source: ExLlamaV3 PR 856 (merged 12-28), https://github.com/turboderp-org/exllamav3/pull/856
- What: a long suffix match skips the neural drafter before it runs. After a match ends, a much shorter match (4 tokens) within 64 tokens of its end is enough to lock on again ("local resync").
- Gain (theirs): 2x RTX 3090, Muse-Glimmer, temperature 1.0: long class edit 421.5 to 627.5 tok/s, short edits 367 to 387. Needs up to 31 drafted tokens; we use at most 16.
- Ours (compared): the skip rule exists for DFlash2 only. `skip_draft_for_lookup` (`spec/window_rule.hpp`) needs `df2_active`, and the serve loop's `defer_df2` returns early without DFlash2. With the MTP, the chain runs after each window and is thrown away when the lookup is chosen. The resync threshold itself adds little: our minimum match is already 3 and the policy learns acceptance per match length. A separate statistics bucket for "just after a match" would be the useful part.
- Ceiling here: the clearest draft cost in our ledger is 2.05 ms of a 22 ms window (T-2008, older line; the row names neither the model nor the drafter). If the MTP costs about the same, that is at most about 9 % on windows won by the lookup, and less in practice because the drafter's K/V catch-up must still run.
- Measure: first read the MTP draft time per window and count the share of lookup rounds in the edit case. If it is above about a third, add the MTP skip behind a switch; A/B on edit and short, 2 runs, identical greedy text.

### 2. CPU expert pool on a busy desktop

- Source: ExLlamaV3 PR 849 (merged 12-25), https://github.com/turboderp-org/exllamav3/pull/849
- What: spinning pool threads use up their CPU share and are then made to wait by the scheduler. The fix shortens the spin from 4 ms to 300 us when the median pool thread sees 32 or more involuntary context switches per second, and asks for 100 us scheduler slices (`sched_setattr`, kernel 6.12+, no privileges).
- Gain (theirs): i5-14600K + RTX 4060 Ti, Qwen4: with 20 compiler processes 279/268 to 58 ms per step; with 8, 59 to 38.8; idle unchanged at 23.1. A fixed 300 us spin cost about 4 % when idle.
- Ours (compared): `kernels/cpu/pool.hpp` spins a fixed 20 ms before sleeping. I found no load detection and no scheduler-slice call in either tree. `STRATA_POOL_SPIN_US` exists. The old `STRATA_POOL_ADAPTIVE_SPIN` (park after 100 us) was measured idle only: short +6.8 %, edit -6.9 % (T-1739, 1 rep). I found no test of ours under CPU load.
- Applies: only when something else uses the CPU. No gain expected on an idle box.
- Measure: Flash-Next decode with an 8- and a 20-process compile running, `STRATA_POOL_SPIN_US` default against 300. Build the detector only if the loaded case is clearly bad.

### 3. Dense GEMMs against hipBLASLt's slow spots

- Sources:
  - PyTorch PR 211094 (open), on an RX 7900 XT, HIP 7.17: fp32 GEMM at N=1024 gives 2.7 TFLOPS in hipBLASLt against 16.4 in rocBLAS; at 2 to 64 columns on large layers hipBLASLt is the faster one. https://github.com/pytorch/pytorch/pull/211094
  - rocm-libraries PR 18097 (open): 97 bf16 TN entries for a W7900 (gfx1100); default selection is 5-15 % slower than the best, up to 1.3-1.4x just above 256 columns. Loadable through `HIPBLASLT_TENSILE_LIBPATH`. https://github.com/ROCm/rocm-libraries/pull/18097
  - rocm-libraries PR 17956 (open): 18,650 gfx1100 entries for FP32, FP16 and BF16; fp16 NN spot check 1.014-1.069x. https://github.com/ROCm/rocm-libraries/pull/17956
  - ExLlamaV3 PR 794 (open): transposing so that hipBLASLt uses its tuned TN layout: 35.7 to 125.5 TFLOPS at N=1024 on gfx1201. https://github.com/turboderp-org/exllamav3/pull/794
- Ours (partly compared): we ship a tuned table for gfx1100 (73 rows on ROCm 10.2). Which of our calls use fp32, the NN layout, or a width just above 256 columns was not traced.
- Measure: log every hipBLASLt shape, type and layout in one 4K and one 32K prompt; time the ones without a table row against rocBLAS and the TN form.

### 4. Verify windows of 5, 6 and 16 rows

- Source: ExLlamaV3 PR 834 (open), RX 7900 XTX, ROCm 7.2.4, Muse-Glimmer-1.5-30B: tight 5- and 6-row paths and a 16-row path instead of padding to 8. 5-row verify 30.89 to 26.70 ms, 6-row 31.17 to 28.36, DFlash-2 draft step 11.48 to 4.98 ms, greedy with 4 drafts +26-33 %. https://github.com/turboderp-org/exllamav3/pull/834
- Counter-evidence: llama.cpp PR 33745 (merged 12-19), RX 7600 XT, Vulkan, Qwen4 IQ3: a fused MoE path was slower than a tuned per-type kernel at 4-token batches (159.5 against 166.9 tok/s). https://github.com/ggml-org/llama.cpp/pull/33745
- Ours (partly compared): `native_mmvq.cu` uses other paths above 4 and above 8 columns, so steps are plausible. Not timed.
- Related upstream fact: 0.2.45 turns the 12-row lookup window on by default but excludes gfx11 (`exclude_wide_lookup`: "greedy text diverges past 5 rows"). Our lookup-16 setting must therefore be passed explicitly after a port. Our token-forcing check passed for it (T-2440).
- Measure: milliseconds per window for 1 to 16 rows from the engine's decode timing, no code. Work on it only if 5, 6 or 9 rows show a clear step.

### 5. Checkpoints near the end of the prompt (extends proposal 4)

- Sources: SGLang PR 62677 (open 12-29), Qwen4: one checkpoint per 16,384 tokens plus one per 4,096 in the last 16K; first fork at 100K 7,502 to 623 ms on 8x H20; -10.5 % throughput on append-only rounds. https://github.com/sgl-project/sglang/pull/62677 . ik_llama.cpp PR 3294 (merged 12-24): checkpoint 8 tokens before the last chat message; 14.9 % fewer prompt tokens at 32 checkpoints, 28.6 % at 4. https://github.com/ikawrakow/ik_llama.cpp/pull/3294 . SGLang PR 60986 (open): the client names the message to checkpoint before. https://github.com/sgl-project/sglang/pull/60986
- Ours (compared, flags and help text only): the main engine already checkpoints every 16,384 tokens (`--prompt-cache-every`) and has `--prompt-cache-tail` and `--prompt-cache-spread` (dense near the end), both off by default.
- **Correction to the 2026-12-24 report, item 2:** it describes `q4_serve.hpp`. Upstream's documentation says every AMD Qwen4 case runs on the main engine since 0.2.34, and 0.2.45 deleted the old q4_lite engine (153ab922e). The "Qwen4 re-reads on every switch" finding must be re-checked on the main engine before any code is written.
- Measure: replay one real agent session with subagents, default against `--prompt-cache-tail --prompt-cache-spread`; compare the tokens read again and the total prompt time.

### 6. Longer memory for the VRAM expert tier

- Source: ExLlamaV3 PR 847 (merged 12-25), https://github.com/turboderp-org/exllamav3/pull/847 : a second routing count that decays 1 % per sweep, mixed 70 % long-run and 30 % recent. RTX 4060 Ti, Qwen4 with 100 of 256 experts per layer on the CPU: 81.6 to 90 tok/s on the 36 prompts it was tuned on; **held-out prompts within noise**, and two other testers saw no difference.
- Related: PR 788 (open), per-layer slot counts by frequency at equal VRAM: GLM-5.3-Flash on an RTX PRO 6000 +6.9 %. https://github.com/turboderp-org/exllamav3/pull/788
- Ours (compared): the tier is already global (a hot expert can take a slot from another layer), has a hysteresis margin, a cooldown, prompt seeding and `--expert-profile-save`. What is missing is the slow second count: usage is multiplied by 0.70 after each round, and the 0.92 setting (`STRATA_ADAPT_MID`) is off on HIP.
- Measure: flags only: `STRATA_ADAPT_MID=1`, then `--adapt-decay 0.92` alone, on Flash-Next edit, code and a topic switch. Expect little.

### 7. AVX2 expert GEMM: input for E6

- Sources:
  - ik_llama.cpp PR 3397 (open 12-29): broadcast loads for the right operand in the non-VNNI AVX2 GEMM, about +13 % prompt speed for IQ3_S. https://github.com/ikawrakow/ik_llama.cpp/pull/3397
  - ik_llama.cpp PR 3324 (open), 2x EPYC 7763 (Zen 3): 4+4 column tiling avoids register spills, pp2048 +15.5 %; it warns that 4-byte broadcasts cause 2.1-2.9x more L2/L3 misses across CCDs, which argues against 3397 on a two-CCD 5950X. https://github.com/ikawrakow/ik_llama.cpp/pull/3324
  - llama.cpp PR 35890 (open), Q4_K 8x4 for AVX2, Ryzen 7 5800X (Zen 3, 4 threads): pp512 142.9 to 163.7, tg128 28.8 to 30.0 tok/s. https://github.com/ggml-org/llama.cpp/pull/35890
  - ik_llama.cpp PR 3376 (merged 12-28): threads split by each expert's token count; +9 % prompt speed with only the experts on the CPU (Xeon 6248R). https://github.com/ikawrakow/ik_llama.cpp/pull/3376
- Ours (compared): **E6 is not a blank page.** `iq_avx2.cpp` and `iq_avx2_rows.inl` already decode each weight chunk once for all tokens of the window, for IQ2_XS, IQ3_S, IQ4_XS and others, with a wide path tiled 16 tokens by 8 rows. The activations are loaded directly, not broadcast, so 3397 does not map one to one. The pool cuts work by rows only (`phase_tasks`), without looking at tokens per expert.
- Expected value: low for decode. E1 measured the CPU at 2-3.5 ms of a 30-35 ms Flash-Next window and under 1 ms of 17 ms on Qwen4. It can only matter for prompts read partly on the CPU.
- Measure: time the wide path at 1, 4, 8, 16 and 32 tokens for IQ3_S and IQ4_XS on the 5950X, on one CCD and on two. Start new kernels only if the per-token time stops falling.

### 8. The 16-expert limit on PCIe copies

- Source: arXiv 2612.15161, "Expert Tiering on Unified Memory" (a modified Strata 0.1.27 on a DGX Spark), https://arxiv.org/abs/2612.15161 ; patches (MIT) https://github.com/dsc-chiba-u/uma-moe
- What: misses the GPU may read were capped at the 16 staging slots per layer, 8 per half when a window is split. Drafted windows route about 21-36 experts per layer, so the rest went to the CPU whatever the share said. Lifting the cap: 35.8 to 62.3 tok/s with MTP (Q2_0, unified memory, no PCIe link).
- Ours (compared): the cap is still there: `kStagingBlobs = 16`, halved for split windows; it is 64 only with `STRATA_KQP_SPILL=1` and `STRATA_KQP_SPILL_EXACT=1`. What else those two change was not checked.
- Why it matters: in E2, `--pcie-frac` 0.5 and 1.0 could not send more than 16 misses per layer over the link, so E2 did not test a true "all misses on the GPU" setup. On a discrete card the link may still lose; E2's 1.0 was 5-9 % slower.
- Measure: count misses per layer and window on Flash-Next first. If it is rarely above 8 to 16, close it. Otherwise repeat E2's 0.5 and 1.0 with the larger cap.

## Checks of our own code prompted by others' bugs

| Bug elsewhere | Ours | Verdict |
|---|---|---|
| ik_llama.cpp PR 3334 (merged 12-26): a stop inside an accepted draft leaves tokens in the recurrent state that the server's cache does not know; 38 of 70 Qwen4 MTP replies affected. https://github.com/ikawrakow/ik_llama.cpp/pull/3334 | `serve_stop_bound` limits committed rows to the emitted ones, on by default | HAVE (compared) |
| llama.cpp PR 35807 (open): `hipGraphExecUpdate` leaks VRAM on every update; 7900 XTX, ROCm 10.0, about 20 MB per minute. Runtime issue rocm-systems 10713. https://github.com/ggml-org/llama.cpp/pull/35807 | Called in `verify.cpp` only for `--batch` windows with a single active slot | Not on the default one-request path. With `--batch 2` or more, watch VRAM over a long run (compared) |
| llama.cpp PR 35183 (open): MTP layer experts on the CPU cost 1.9-2.0 ms per draft pass. https://github.com/ggml-org/llama.cpp/pull/35183 | `mtp.cpp` refuses to start if they do not fit in VRAM | HAVE (compared) |

## Already in our tree

- Replay of accepted tokens instead of a full state copy (ik_llama.cpp PR 3389, SGLang PR 42388): the verify commit already replays the kept tokens from stored inputs. Compared.
- Expert cache filled at load (llama.cpp PR 35301): the profile fill does this. Compared.
- Saving the outgoing conversation when another one takes the slot (llama.cpp PR 35898, merged 12-28): the conversation cache parks conversations; the exact trigger was not compared.
- Early routing so that expert fetches overlap attention (llama.cpp PR 36153, open; RX 9070 XT, 5900X, NemoChonk, +22-24 % for the whole set): Flash-Next has the router look-ahead (T-192, measured on an RTX 3060). Not compared for NemoChonk.

## Smaller items and references

| Item | Numbers (theirs) | Use for us |
|---|---|---|
| vLLM PR 72127 (open), RDNA3 MoE decode with fewer launches. https://github.com/vllm-project/vllm/pull/72127 | 4x 7900 XTX: +16 % at 1 request | Reference for launches per layer; not compared |
| vLLM PR 72089 (merged 12-05), RDNA3 WMMA MoE prefill above 256 tokens. https://github.com/vllm-project/vllm/pull/72089 | 4x 7900 XTX: +19-24 % prefill | Reference; not compared |
| ExLlamaV3 PR 836 (open), gfx11 WMMA decode attention on quantized K/V. https://github.com/turboderp-org/exllamav3/pull/836 | 7900 XTX, 122K context: +5.5 % (1 row), +17.8 % (5 rows) | Full-attention models at long context; our two targets use sparse attention |
| ExLlamaV3 PR 868 and 869 (open 12-29), the same family for RDNA4. https://github.com/turboderp-org/exllamav3/pull/868 | R9700, 300K: 27.7 to 56.5 tok/s with drafts, prefill 1.67x | Same limit; gfx12 only |
| ExLlamaV3 PR 799 (open), hyper-connection decode with matrix cores. https://github.com/turboderp-org/exllamav3/pull/799 | The step is 19-22 % of GPU decode time on RDNA4 | Opt-in on gfx11 there; we have several `STRATA_GR_*` variants; not compared |
| llama.cpp PR 36116 (open), smaller WMMA tiles to raise occupancy. https://github.com/ggml-org/llama.cpp/pull/36116 | 7900 XTX, Vulkan: prompt +1.9 to +4.9 % | Check occupancy of our prompt kernels |
| llama.cpp PR 36189 (open), counting sort instead of a host scan of expert ids. https://github.com/ggml-org/llama.cpp/pull/36189 | 7900 XTX: 9.1 to 4.4 ms per op | No such host scan found by a name search only |
| SGLang PR 61314 (open), missing experts read inside the MoE kernel. https://github.com/sgl-project/sglang/pull/61314 | PCIe GPUs: median +1.4 % (INT4) | `--pcie-mode direct` is our form |

## Drafting: negative or not transferable

- llama.cpp PR 35200 (open): n-gram trees about 0 %, suffix automaton 12-13 % slower than the simple n-gram drafter. Evidence against more work on lookup data structures. https://github.com/ggml-org/llama.cpp/pull/35200
- 16-node draft trees for DFlash2 (vLLM PR 78331 +13-16 %, llama.cpp PR 36131 +17-35 %) are NVIDIA numbers; the llama.cpp version falls back to a plain chain on recurrent hybrids like ours. See the gfx1100 tree blocker in the extended report.
- TurboDecode, arXiv 2612.43779: windows of 64 to 1,664 tokens on Qwen4, one B200. Needs at least 40 % reused output; no result for 2 to 16 rows. https://arxiv.org/abs/2612.43779
- SoloSpec, arXiv 2612.23239: the model drafts for itself through a LoRA; 1.15-1.37x over the best released drafter on an RTX PRO 6000. The part I read names no Qwen4 or Flash-Next adapter. Watch for one. https://arxiv.org/abs/2612.23239

## Papers on expert offload (bearing on E7, predictive prefetch)

- **Against E7:** arXiv 2611.04794 (Apple M6, Jetson Thor): with a cache holding 30 % of experts, 54.1 % of the next layer's needs were already resident, and prefetch precision fell as the cache grew; 39-46 % of prefetches were wasted at low concurrency. https://arxiv.org/abs/2611.04794
- **For E7, on SSD misses only:** arXiv 2612.15161: next-layer prediction caught about half of the misses at 45 % residency and gave 27.9 to 30.0 tok/s, because it hid NVMe latency. Our misses are in RAM and the CPU computes them, so there is less to hide.
- Together these argue for counting how many misses a prediction could save before spending 1-2 weeks on E7.
- arXiv 2612.15161 also finds that LRU misses 8.7 % where a perfect policy misses 4.0 % on Flash-Next (8,192 of 24,576 experts), and that ARC and LRU-2 do not close the gap.
- arXiv 2612.16084 (APRO-MoE): a low-precision copy of every expert stays in RAM and hot experts are upgraded. 2.12-2.45x llama.cpp decode on a 122B model with an SSD tier; MMLU 87.43 % against 87.72 % for uniform Q4. Lossy, no code found. https://arxiv.org/abs/2612.16084
- arXiv 2611.01859 (Apto): CPU and GPU take experts from the two ends of one queue, so a busy CPU simply takes fewer; 3.45x decode under CPU load (RTX 5080). A larger alternative to item 2. https://arxiv.org/abs/2611.01859
- arXiv 2611.27604 (IsoMoE): GPU kernels that repeat the CPU arithmetic bit for bit, so output does not depend on expert placement. AVX-512 only. Relevant to our unequal temperature-0 runs, as an idea. https://arxiv.org/abs/2611.27604

## Releases seen

llama.cpp b13804 (12-29), vLLM 0.36.0 (12-25), SGLang 1.0.1 (12-22), KTransformers 0.7.3 (12-22, already covered), ExLlamaV3 1.7.6 (12-25), TensorRT-LLM 1.4.0rc8 (12-21), MLX 0.33.0 (12-18). TensorRT-LLM, MLX, mlx-lm and FlashInfer were judged from release notes or PR titles only; nothing there looked usable on gfx1100.

## What was not checked

- Nothing was run on our hardware. No claim above is confirmed here.
- Diffs of the quoted PRs were not read, so hidden conditions in their benchmarks are possible. Most PRs are open and may change.
- SoloSpec and arXiv 2610.34721 were read only in part.
- Two GitHub searches did not complete (llama.cpp merged PRs with "HIP" or "checkpoint" in the title); the SGLang PR list reaches back only to 12-26 and the vLLM and FlashInfer lists to 12-23. Something may be missing there.
- Whether our installed Qwen4 setup really runs on the main engine was taken from the documentation, not checked on the box.
