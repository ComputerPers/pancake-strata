# K/V cache and weight quantisation in other engines (2026-12-29)

Question: how do other engines store and read (1) the conversation state and (2) quantised weights, and which of that is new for us?

Target: RX 7900 XT (gfx1100, 20 GB), ROCm 10.2, Ryzen 9 5950X (AVX2), 64 GB. Models: Qwen4-35B-A3B UD-IQ4_XS (experts IQ4_XS gate/up and Q4_K down, int8 K/V, Q6_K head) and Qwen3.8-Flash-Next.

Items from `engines-survey-2026-12-24.md`, `engines-survey-2026-12-29*.md`, `engine-methods`, `gain-map`, `code-audit`, `amd-forks`, `moe-kernels-offload-engines` and `invention` are not repeated. Where one of them gets new evidence, the row says so.

## How to read this

- **Read only.** Nothing was built or run, except one small CPU calculation on random numbers (marked). Every gain is the source author's, on the author's hardware. No item is closed by reading.
- Our code: `origin/main` 233fe3b3d (0.2.45). "Compared" = I read their code or diff and ours. "Description only" = I read their PR text.
- Effort: S = flags or hours, M = days, L = a kernel port or more.
- Clean room: take ideas, not code, and credit the source on adoption. Licences: llama.cpp, ik_llama.cpp, ExLlamaV3, MLX, BitNet, T-MAC: MIT. vLLM, SGLang, KTransformers, MLC, LMCache, OpenVINO: Apache-2.0. TensorRT-LLM: GitHub does not name one, check before reuse.

## Conclusion

No large speed gain was found. The K/V cache is small in our models (10 of 40 layers in Qwen4, 12 of 48 in Flash-Next), and our kernels already do most of what others do. Three findings matter:

1. **Qwen4 was trained for a 4-bit K/V cache.** Our earlier reports set 4-bit K/V aside partly because of quality risk. For Qwen4 that reason is now weak. It is a flag to test, with one known obstacle: our prompt path is slow on 4-bit K/V.
2. **In a parked 60K-token Qwen4 conversation, about a third of the RAM is recurrent-state checkpoints in FP32.** SGLang stores them in int8, 3.4 to 3.6 times smaller, with good evidence on the same state shape. This pays once we keep more conversations or more checkpoints.
3. **gfx11 loses read speed when weight rows are a multiple of 2 KiB apart.** vLLM and SGLang pad such rows and llama.cpp has an open PR. Some of our decode and prompt buffers have exactly that spacing.

## What the state costs us

Computed from the code (`kv_q8.hpp`, `kv_q4.hpp`, `conversation_state_sizes`), not measured.

| Qwen4 | size |
|---|---|
| int8 K/V, per token | 10,560 B (1,320 MiB at 131,072 tokens) |
| `k8v4` / `q4_0` K/V, per token | 8,160 B / 5,760 B (300 / 600 MiB less) |
| Indexer keys, FP32, per token | 1,280 B (160 MiB at 131,072 tokens) |
| One checkpoint (30 recurrent layers, FP32) | 62.8 MiB |
| One expert | 1.625 MiB |
| Parked 60K conversation: K/V + keys + 6 checkpoints | 604 + 73 + 377 = 1,054 MiB |

So 600 MiB of VRAM is about 370 experts, or 3.6% of all Qwen4 experts. Ledger warning: freeing VRAM has not bought decode speed on this box so far (T-1740; `LEADS.md` notes on q4_0 K/V).

## Ranked candidates

The order is a judgement from expected value and effort, not a measurement.

| # | Idea | Source | Helps | Ours | Effort |
|---|---|---|---|---|---|
| 1 | Stored checkpoints in int8, live state stays FP32 | SGLang | RAM, SSD; both models | NEW (an FP16 form was half built) | M |
| 2 | 4-bit K/V on Qwen4, with a prompt path that reads it fast | vLLM, ExLlamaV3 | VRAM, RAM; Qwen4 | flags HAVE, fast prompt read PARTLY | S to test, M-L |
| 3 | Break the 2 KiB row spacing on gfx11 | vLLM, SGLang, llama.cpp | speed, same bits; Qwen4 | PARTLY (dense prompt GEMMs only) | S |
| 4 | Indexer keys at 16 or 8 bits | vLLM, llama.cpp | VRAM, RAM; both | CUDA only | S to check, M |
| 5 | Output head screened by a 1-bit copy | llama.cpp | decode; both | known lead, new evidence | M |
| 6 | A pack small enough to keep every Qwen4 expert on the card | ExLlamaV3 | decode; Qwen4 | NEW for Qwen4 | L, needs a download |
| 7 | 3/4-bit K/V kernels written for gfx1100 | vLLM | context length | PARTLY | L |

### 1. Int8 checkpoints

- **Sources:** SGLang [#28185](https://github.com/sgl-project/sglang/pull/28185) (merged) and [#55896](https://github.com/sgl-project/sglang/pull/55896) (merged 12-29); the [codec](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/mamba_checkpoint_pool.py) was read. llama.cpp [#35257](https://github.com/ggml-org/llama.cpp/pull/35257) (open, description only) quantises the live state instead.
- **What:** a checkpoint is rounded once when stored and widened once when used. It never goes back into the recurrence as int8. One scale per head and key channel, taken over the value dimension. The small convolution part keeps its type.
- **Size (theirs):** 61.4 to 16.9 MiB per checkpoint on Qwen3.6-35B-A3B, whose recurrent state has the same shape as Qwen4's.
- **Speed (theirs, NVIDIA GB10):** pack 0.73 ms, unpack 0.43 ms. With 16 documents of 32K tokens in a fixed 16 GiB, prefix hits rose from 87.5% to 100%, because more fits.
- **Quality (theirs):** same first 32 greedy tokens in 3 of 3 tests at 8K-32K; KL 8.5e-5 to 4.6e-4 over the top 5 tokens. The llama.cpp form rounds at every step and is worse: KL 0.032, same top token 94%. Do not copy that one.
- **Ours (compared):** `ConversationCheckpoint::gdn` holds FP32 bytes in RAM and on SSD. The old fork line had `STRATA_SNAP_STATE_F16`. It was judged "flat" for speed (T-1706), but it only rounded on restore. The part that saves RAM was planned (T-1624) and never built, so the benefit was never tested.
- **Bound:** the 60K example falls from 1,054 to about 787 MiB (-25%). No decode gain. It has no value while the limit is 4 conversation slots. It pays with more slots (gain map C1), the fork checkpoint or denser tail checkpoints.
- **Build notes:** check which axis of our state is the key channel. A restored checkpoint that is parked again must reuse the stored bytes. TensorRT-LLM saw error grow at 2.5 and 3.5 bits because each re-encode chose a new channel split ([#22622](https://github.com/NVIDIA/TensorRT-LLM/pull/22622)); integer widths did not drift.
- **First measurement:** CPU only. Round the checkpoints in a saved session file and report the error per layer. Then restore through int8 rounding in the engine and compare KL with an FP32 restore and with a cold read. Resumed and cold logits already differ, so that difference is the yardstick.

### 2. 4-bit K/V on Qwen4

- **Sources:** the vLLM [Qwen4 post](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) and [recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) say the model was trained with quantisation-aware training for an NVFP4 K/V cache, with FP8 indexer keys. The Qwen model card does not mention it. I found no such statement for Flash-Next.
- **Does it carry over to our formats?** The ExLlamaV3 author expects so: such training makes the model tolerate K/V noise in general, and his rotated 4-bit format beat NVFP4 in a teacher-forced test at the same size ([#738](https://github.com/turboderp-org/exllamav3/pull/738), discussion).
- **Ours (compared):** `--kv q4_0` (K and V rotated, 4-bit) and `--kv k8v4` (int8 K, rotated 4-bit V) exist. `docs/QWEN4_35B.md` gives KL against FP16: int8 0.0070, k8v4 0.0101, q4_0 0.0113 (RTX A6000, 36 probes, context length not stated).
- **VRAM and RAM:** see the table above. The K/V part of a parked conversation shrinks by 23% or 45%.
- **Speed risk, measured here on Flash-Next:** k8v4 cost 26% of prompt speed at 64K (T-1740), and int8 beat q4_0 by 25% at 32K and 37% at 64K (T-768). I found no Qwen4 row.
- **How others fixed the prompt read:** ExLlamaV3 [#731](https://github.com/turboderp-org/exllamav3/pull/731) (merged, diff read) splits each 256-wide head into two halves and takes a 16-token K/V tile, because the wide tile runs out of registers. At exactly Qwen4's shape, 8,192 rows at 57K context on an R9700 (gfx1201): 4-bit 57.2 to 15.0 ms per layer, 8-bit 78.2 to 15.1, FP16 13.2. vLLM [#74175](https://github.com/vllm-project/vllm/pull/74175) expands the needed pages to BF16 once per step instead. Our branch `perf-kernels-0245` already holds a packed-FP16 `q4_0` prompt attention (`STRATA_ATTN_PRE75_F16`), not yet measured.
- **Trap:** `q4_0` also switches the MTP drafter's own K/V to 4 bits (`mtp.cpp:814-817`); `k8v4` keeps the drafter at int8. A vLLM author saw about 15% fewer accepted tokens when the draft layer had too few exact keys ([#57925](https://github.com/vllm-project/vllm/pull/57925)). So a slow `q4_0` decode may come from the drafter.
- **First measurement:** flags only, Qwen4, 2 repeats: fp16, int8, k8v4, q4_0. Teacher-forced KL at 32K and 60K, exact key lookups (see "How to test"), prompt speed at 32K and 60K, decode, acceptance, expert slots from the start log. Work on the prompt kernel only if quality holds and the extra slots show a gain.
- **Expected decode gain:** about 0-1%. The stronger reasons are longer contexts and smaller parked conversations.

### 3. Rows 2 KiB apart on gfx11

- **Sources:** vLLM [#55090](https://github.com/vllm-project/vllm/pull/55090) and [#56301](https://github.com/vllm-project/vllm/pull/56301) (merged, code read), SGLang [#46327](https://github.com/sgl-project/sglang/pull/46327) (merged), llama.cpp [#26621](https://github.com/ggml-org/llama.cpp/pull/26621) (open).
- **What:** when the row spacing is a multiple of 2,048 bytes, rows that are read together land on the same cache and memory channel. Adding 128 bytes per row avoids it. vLLM uses 1,024 bytes as the limit for 4-bit weights and also pads the activations.
- **Theirs, gfx1100:** BF16 matrix-vector reads 6% to 48% faster by shape on a W7900-class card; Qwen3-8B BF16 decode +20.9% at one request, +18.0% at 8 (user test in #46327). A second tester measured +17.5% and +15.4%. A hidden size of 5,120 lost about 1.5% on gfx1151. Same output bits. vLLM pads on all gfx11 cards; SGLang's merged version only on gfx115x.
- **Ours (compared).** `STRATA_PF_PAD` pads the dense prompt GEMMs only, and turning it off was neutral (T-2331). Not padded:

| buffer | row spacing on Qwen4 | on Flash-Next | read by |
|---|---|---|---|
| Hyper-connection down weights, BF16 | 16,384 B: affected | 20,480 B: affected | `rdna_gr_down`, 320 / 600 MiB per window |
| The same as raw Q8_0 blocks | 8,704 B: not affected | 10,880 B: not affected | `rdna_gr_down_q8_raw` |
| Router, BF16 | 4,096 B: affected | 5,120 B: every second row | `bf16_f32_mmvf_*`, 40 / 120 MiB per window |
| FP16 activations of the prompt experts | 4,096 B: affected | 5,120 B: every second row | `native_h11p_kernel` |

- **Bound:** the first row matters only when BF16 is read. That is the 0.2.45 default for both our packs, unless `STRATA_HC_Q8_REQUANT=1` is set (code audit, section 2). At an assumed 500 GB/s it is 0.7 / 1.3 ms per window, so the published range gives 0.2-1.3% decode. The prompt side is unknown; expert GEMMs are 48% of Qwen4 prompt time but mostly compute-bound.
- **First measurement:** a microbenchmark of `rdna_gr_down` and `native_h11p_kernel` with the normal spacing and with 128 extra bytes. Rotate through well over 80 MB of weights. vLLM notes that a repeated single matrix stays in the last-level cache and hides the effect; some of our older kernel benches may have that flaw.

### 4. Indexer keys at 16 or 8 bits

- **Sources:** vLLM serves Qwen4 with FP8 indexer keys (recipe above). llama.cpp [#36107](https://github.com/ggml-org/llama.cpp/pull/36107) (open, description only), RX 7900 XTX: scoring 131,072 keys takes the same time from 8-bit and FP16 keys (3,256 and 3,241 us at 512 queries).
- **Ours (compared):** the pooled keys are FP32. `STRATA_E12_DECODE` adds an INT8 or FP16 copy with a proof that the same cells are selected, but `e12_decode_mode()` returns "off" on HIP at compile time.
- **Size:** FP16 frees 80 MiB and INT8 about 119 MiB at 131,072 tokens on Qwen4 (49 or 73 experts), and 7-9% of the parked token data. Flash-Next holds 192 MiB of these keys at that length, all in VRAM even when its K/V streams from RAM.
- **Speed:** small. One scoring pass over all layers reads 160 MiB at 131,072 tokens, about 0.2 ms at 800 GB/s.
- **Quality:** a changed key can change which cells are read, so this is lossy without a rescoring step.
- **First measurement:** `STRATA_IDX_FP16_CHECK=1` already exists (`prefill.cpp`). It selects again with FP16 keys and prints the agreement. Run one 60K prompt per model. If agreement is near 100%, store FP16 directly and skip the harder INT8 path.

### 5. Screened output head: new evidence

- **Source:** llama.cpp [#34304](https://github.com/ggml-org/llama.cpp/pull/34304) (closed, not merged, description only). The idea is item 5 of the extended survey (Gufo).
- **What:** score all 248,320 rows with a 1-bit copy (71.5 MiB for Qwen4), then score the best 1,024 rows exactly.
- **Theirs:** Qwen4 about 10-25% faster at one token per step without drafting (Apple M6, RTX 5090). The true top token is among the 1,024 in 99.91% of cases.
- **Against Gufo's form:** less VRAM (71.5 against about 180 MB) and simpler, but not exact. About 1 token in 1,100 could differ.
- **Ours:** the head is 11-12% of Qwen4 decode time (T-2445), so that is the ceiling; a verify window must screen 3-4 rows.
- **First measurement:** offline on the CPU, with the real head and a few thousand saved hidden states: how often the true top token, and the tokens a `min_p` sampler would keep, are inside the shortlist at 512, 1,024 and 2,048. Compare this form with Gufo's before choosing.

### 6. All Qwen4 experts on the card

- **Sources:** [EXL3 quants of Qwen4-35B-A3B](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) at 2.17 to 6.08 bits (Apache-2.0). ExLlamaV3 [#547](https://github.com/turboderp-org/exllamav3/pull/547) (open, description only) adds gfx11 kernels.
- **Size:** today's cache holds about 8,040 of 10,240 experts in 12.76 GiB. At 3.17 bits per weight all of them need 11.9 GiB, if the experts use the average rate. An IQ3_S pack (3.44 bits) needs 12.9 GiB, just over.
- **Theirs, RX 7900 XTX:** one 5,120 x 17,408 matrix at 4 bits: 5-8 rows 100 to 81-87 us, 9-16 rows about 300 to 107-125 us. By my arithmetic that is about 530 GB/s at 8 rows, which is good scaling.
- **Ours:** no EXL3 path for Qwen models (`LEADS.md` Part R covers Flash-Next only). IQ3_S kernels exist.
- **Bound:** CPU experts are 2-4% of a Qwen4 window, plus fewer bytes per expert. The trellis decode costs compute. Lossy; the card shows quality only as charts, so no number is quoted here.
- **First measurement:** not EXL3. A 3-bit GGUF pack uses kernels we have and answers the same question. It needs a download of at least 17 GB, which is the owner's decision.

### 7. Octave K/V

- **Source:** vLLM [#59774](https://github.com/vllm-project/vllm/pull/59774) (merged), [design](https://docs.vllm.ai/en/latest/design/rocm_octave/); reference quantiser and part of the gfx11 decode kernel read.
- **What:** 3-bit K with a 4-bit rotary part, and 3- or 4-bit V. 216 or 248 bytes per token and head, against our 528 (int8) and 288 (`q4_0`). Native gfx1100 matrix-core kernels, including a form that reads only selected cells, as our sparse attention does.
- **Theirs:** 4x RX 7900 XTX, Qwen3.8-27B: 4.6 times the tokens of FP16; at 380K tokens, log-likelihood 0.0009-0.0015 worse than FP16. Qwen4 on an MI355X: GSM8K 0.881 and 0.895 against 0.894 and 0.884 for BF16 in two runs.
- **Ours (compared):** `STRATA_ATTN_WMMA` covers int8, `q4_0` and `k8v4` decode on matrix cores (T-322). Decode attention is 2.0-2.4% of Qwen4 decode, so speed gains are capped there.
- **Verdict:** 100 MiB better than `q4_0` at 131,072 tokens. Only worth a port if much longer contexts become a goal. Use it as a reference for item 2.

## Small items

| Item | Source | Note |
|---|---|---|
| Better scale for `q4_0` K/V, same bytes and readers | ik_llama.cpp [#1547](https://github.com/ikawrakow/ik_llama.cpp/pull/1547) (merged, diff read), Octave | Ours is ggml's max / -8 (`kv_q4.cu`). ik: perplexity loss on Qwen3.5-35B-A3B 0.42 to 0.37%. My calculation on random Gaussian rows: error 2% lower, and the average 0.24% shrink of each vector goes away. Only useful if item 2 is adopted. S |
| IQ2/IQ3 signs in registers | llama.cpp [#33207](https://github.com/ggml-org/llama.cpp/pull/33207) (open, diff read) | First isolated RDNA3 number for lead W12: RX 7800 XT, dense 27B IQ3_XXS, decode +21.2%, prompt +2.0%. Our IQ2 kernels already do this (`iq2_swar_neg`). On HIP our IQ3 kernels use shared-memory tables, which that PR found about equally fast, or the slow form where nothing is staged. Matters only for an IQ3 pack |
| Mixed precision per layer for K/V | ik_llama.cpp [#1599](https://github.com/ikawrakow/ik_llama.cpp/pull/1599) (merged) | 6-bit for the first and last 4 layers closed about a quarter of the 4-bit loss on Gemma 4 31B. A fallback if item 2 fails on quality |

## How to test K/V formats

- **Teacher-forced only.** In ExLlamaV3 #738, free-running text gave a KL of 6.94 for 4-bit K/V. The method was rejected: after the first different token the two runs no longer see the same input.
- **Many exact lookups at long context.** SGLang [#56387](https://github.com/sgl-project/sglang/pull/56387) asks for 32 keys. Unrotated FP4 answers 32 of 32 at 8K but 10 of 32 at 32K, where BF16 gets all. Our needle test uses single needles and could miss this. Median served prompts are about 60K tokens, so test there, including int8.
- **Check that the prompt reads the stored format.** Some engines attend to the raw values inside a chunk, which hides the loss (vLLM [#65815](https://github.com/vllm-project/vllm/pull/65815): KL 0.05% in one chunk, 3.3% in small chunks). By reading, our prompt path writes K/V to the pool before the attention step. I did not trace every attention variant.

## Checks of our code prompted by others' bugs

| Bug elsewhere | Ours | Verdict |
|---|---|---|
| KTransformers [#2237](https://github.com/kvcache-ai/ktransformers/pull/2237): IQ4_XS on AVX2 overflows 16-bit sums, 3-9% error per expert | `Fmt32<23>` multiplies the absolute weight by the signed activation, at most 32,512 per pair | Safe (compared) |
| The same risk in our wide multi-token kernel, which assumes weights up to 62 | IQ4_XS goes up to 127. `iq256x_supported` leaves it out, and the `perf-avx2-gemm-0245` branch treats it separately | Safe (compared). Keep that exclusion |
| ExLlamaV3 [#673](https://github.com/turboderp-org/exllamav3/pull/673): unpooled indexer rows archived for nothing | we store only the unfinished tail | Safe (compared) |
| TensorRT-LLM: error grows when pages are re-encoded at each offload | parked K/V is copied as stored bytes | Safe (compared). See the note in item 1 |

## Already in our tree

| Idea elsewhere | Ours |
|---|---|
| Rotation before 4-bit K/V (llama.cpp, ik_llama.cpp, MLX, TurboQuant) | `kv_q4.hpp`, a 256-point transform; also `STRATA_KV_ROT` for int8 |
| Int8 K, 4-bit V (vLLM [#70506](https://github.com/vllm-project/vllm/pull/70506), open) | `--kv k8v4`. Their split shows why: 4-bit keys do most of the damage |
| K/V in RAM with a hot part in VRAM (ExLlamaV3 [#661](https://github.com/turboderp-org/exllamav3/pull/661), llama.cpp [#34111](https://github.com/ggml-org/llama.cpp/pull/34111)) | `--kv-resident`, K/V streaming |
| Scales kept apart from the int8 rows (vLLM [#74814](https://github.com/vllm-project/vllm/pull/74814): unaligned inline scales made reads 1.5-4.6 times slower) | separate scale arrays, one per 64 values |
| IQ4 lookup by byte permute (llama.cpp [#34534](https://github.com/ggml-org/llama.cpp/pull/34534), open) | `get_int_from_table_16` and `table16` in the main kernels. The plain dequantiser `dq_iq4_xs` still reads the table per value; I did not check whether a served path uses it |

## Looked at, nothing to take now

- **New weight formats.** ik_llama.cpp IQ4_NT ([#2978](https://github.com/ikawrakow/ik_llama.cpp/pull/2978), merged): KL 8-24% lower than IQ4_XS at about 4.1 bits, but 17-19% slower decode than IQ4_KS on an NVIDIA card, no HIP or AVX2 kernels, and it needs the full BF16 model. llama.cpp JQ types ([#30715](https://github.com/ggml-org/llama.cpp/pull/30715), open): no numbers in the text read.
- **2-3 bit K/V formats** in llama.cpp (E8 lattice, Lloyd-Max types): CPU only, closed or open.
- **Re-quantising IQ2_XS to one scale per 32 values** (llama.cpp [#35243](https://github.com/ggml-org/llama.cpp/pull/35243), merged, prompt +10-20%): our FP16 prompt kernel folds both scales in while decoding.
- **Recent pages in BF16, old ones in 4 bits** (vLLM [#75099](https://github.com/vllm-project/vllm/pull/75099), open): 1 to 4 requests were 8-10% slower on gfx1201; it wins only when memory runs out. TensorRT-LLM's precision tiers ([#23517](https://github.com/NVIDIA/TensorRT-LLM/pull/23517), open) serve many requests at once.
- **K/V row padding** (llama.cpp [#35769](https://github.com/ggml-org/llama.cpp/pull/35769), open): FP16 on RDNA3.5 only. It can be added to the item 3 microbenchmark, since our int8 pages are exactly 2 KiB apart.
- **ExLlamaV3's planar AVX2 expert layout** ([#484](https://github.com/turboderp-org/exllamav3/pull/484), merged, decode +26.7% with experts on a 32-core CPU): for trellis weights only.
- **4-bit n-gram table** (vLLM [#60670](https://github.com/vllm-project/vllm/pull/60670), draft): saves RAM where the table is FP8; ours is already a 4-bit GGUF type.
- **LMCache** codecs and shifted prefix reuse: the recurrent state cannot be shifted.
- **MLC, MLX, BitNet:** nothing on these topics that fits AMD or our formats (titles and a few descriptions). **T-MAC:** no kernel work since mid-2025. **OpenVINO** [#39721](https://github.com/openvinotoolkit/openvino/pull/39721): compressed sparse attention for Intel GPUs.

## Suggested order

1. `STRATA_IDX_FP16_CHECK=1` on one 60K prompt per model (item 4) and the offline checkpoint error (item 1). Both are cheap.
2. The Qwen4 K/V format run (item 2), at night, 2 repeats.
3. The row spacing microbenchmark (item 3).
4. Build item 1 together with more conversation slots, not alone.
5. Items 5 to 7 only after the owner decides on their cost.

## What was not checked

- Nothing was run on our hardware. The sizes are arithmetic from the code; the time bounds assume a read speed.
- Open PRs may change. Diffs marked "description only" may hide benchmark conditions.
- That Qwen4 was trained for 4-bit K/V comes from vLLM, not from Qwen's model card. I did not find a technical report.
- Which hyper-connection format the served configuration reads today was taken from the code audit, not from a log.
- The ledger was searched by keyword, so an older test under another name is possible.
- KTransformers, MLC, MLX, TensorRT-LLM and OpenVINO kernel sources were not read, only PR texts and titles.
