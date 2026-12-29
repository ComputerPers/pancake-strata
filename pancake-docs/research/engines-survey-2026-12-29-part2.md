# Engine survey, part 2 (2026-12-29)

Follows `engines-survey-2026-12-24.md`, `proposals-2026-12-25.md` and `engines-survey-2026-12-29-extended.md`. The engine list is in `engine-watchlist-part2.md`.

Scope: ideas for RX 7900 XT (gfx1100), ROCm 10.2, Ryzen 9 5950X, 64 GB DDR4, Qwen4-35B-A3B and Qwen3.8-Flash-Next. Code claims were checked by reading `origin/main` (release 0.2.45). Nothing was built, run or benchmarked. "Claimed gain" is the source authors' number on their hardware. Work already in progress was not proposed again.

## Ranked ideas that held

The order is a judgement from expected value and effort, not a measurement. Effort: S, M, L.

| # | Idea and source | Claimed gain (theirs) | State in origin/main and caveat | Effort | First step |
|---|---|---|---|---|---|
| 1 | A/B whole-window against split-halves verify, later pick by timing. [Mantiq](https://github.com/dahanco/mantiq/blob/main/docs/UPSTREAM_PORTS.md) (MIT) | RTX 3070, 35B Q4_K_M: decode +13 to +15%, 256/256 tokens identical | `--spec-split` is opt-in with no timing policy. It turns off the PCIe block and fetch paths, so compare against the served defaults. Upstream notes it is about 7% slower and not bit-exact there; an Arc A770 A/B in the repo docs also lost | A/B minutes; policy S-M | Run `--spec-split` on Flash-Next |
| 2 | Expert usage counts ignore rejected draft rows. [MacSeek](https://github.com/arnavprabhu/MacSeek/blob/main/docs/speculative.md) (MIT) | none stated | The window dispatch in `expert_source.cpp` adds usage for all routed rows, drafts included; no later subtraction found. Matters only where the adaptive tier or heat profile is in use | S | Count filter, then compare expert hit rate |
| 3 | Compile out the K loop in single-iteration quantized mat-vec kernels. [llama.cpp PR 36163](https://github.com/ggml-org/llama.cpp/pull/36163) (MIT) | ROCm, card not named: decode +3.6% to +4.7% | No `single_iter` form in `native_mmvq.cu`. One-column Q4_K/Q5_K decode on gfx11 still reaches these kernels; which dense matrices hit them was not measured. Fold into the small HIP decode kernel work | S | Add `if constexpr` break and time |
| 4 | `STRATA_GDN_CHUNKED=1` on gfx1100, then possibly fuse conv and recurrence. [MAX 26.7 notes](https://max.modular.com/releases/v26.7/) | gfx1151 (repo docs): +1.4% to +2.1% whole prompt | Opt-in, checked on gfx1151 only; output bits change, needs a quality check. MAX does not show that a single fused launch wins | A/B S; port M-L | Night A/B on Qwen4 prefill |
| 5 | Row-stable greedy verify on gfx11, to allow wide lookup windows. [MTPLX](https://github.com/youssofal/MTPLX/blob/main/mtplx/row_stable_verify.py) (Apache-2.0) | none; makes greedy output identical | Lookup window defaults to 0 on gfx11 WMMA because greedy text diverges past 5 rows. The op that drifts is unknown | L | Per-op parity test by row count |
| 6 | VRAM expert residency ranked by predicted reuse, not decayed counts. [Magnitude](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/engine/executor/src/experts/reuse.rs) (Apache-2.0) | none found | Decayed counts today; `STRATA_ROUTE_DUMP` allows replay. Earlier learned-admission replays gained about 1 hit point, so expect little | S offline; L engine | Replay a router trace |
| 7 | Skip cold experts under a routed-mass cap or weight threshold (lossy, opt-in). [Krasis](https://github.com/brontoguana/krasis/blob/main/CHANGELOG.md) (SSPL, idea only), [ONNX Runtime PR 33916](https://github.com/microsoft/onnxruntime/pull/33916) (MIT) | Krasis: +9 to +17% decode. ORT: 27.4 to 34.7 tok/s with MMLU-Pro 86 to 84 of 100 | Only the rank-based `STRATA_ROUTE_TAIL_SKIP` exists, off by owner decision. Changes output. Krasis rejects it with speculative decode | S | Shadow counter only |
| 8 | Audit: drafting adds nothing to prefill, a verify step costs about one decode step. [Magnitude](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/docs/kernels/drafting-and-verification.md) | none | Per-width costs are already learned; the paired prefill/TTFT check and host-sync check are new | S | Paired plain/draft runs |
| 9 | Per-kernel-role decode floor table (bytes / stream rate + launch). [Magnitude](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/docs/kernels/decode-floors.md) | method only; their dense cells run at 23% to 68% of floor | No such table; only whole-window timing splits | S-M | Time each gfx1100 decode kernel |
| 10 | Wide one-row mat-vec on RDNA3. [Unsloth PR 1092](https://github.com/unslothai/llama.cpp/pull/1092) (AGPL-3.0, idea only) | gfx1151, dense model: 1.107x per writing step | gfx1100 uses one wave per row, 8 rows per block; the wide form exists for gfx12 only. An earlier lossy wide variant in the fork measured about flat | S | Low value; only with the decode kernel work |
| 11 | Live context tokens in the MTP draft-head shortlist. [MTPLX](https://github.com/youssofal/MTPLX/blob/main/mtplx/draft_shortlist.py) | none; their draft-head read drops from 168 MB to at most 42 MB | Only a static subset for MTP. The DFlash2 live shortlist is compiled out on HIP, so it cannot simply be reused | M | Measure acceptance lost to the static subset |
| 12 | Acceptance-driven draft temperature, sampled decode only. [MTPLX](https://github.com/youssofal/MTPLX/blob/main/mtplx/adaptive_dtemp.py) | Apple: +3.7% to +13%, one cell -11% | Only static settings exist; needs `STRATA_SPEC_PROB=1` and temperature above 0 | S | Low priority |
| 13 | Rest the MTP drafter when it keeps almost nothing, then probe. [llmash](https://github.com/omgitsbase/llama.cpp/blob/llmash/tools/server/server-context.cpp) (MIT) | none | Cooldowns exist for copy proposers only; the first MTP draft runs every round. Drafter K/V must stay consistent | S | Count zero-keep rounds in traces |
| 14 | Ledger of silent fallbacks to slow paths. [MTPLX](https://github.com/youssofal/MTPLX/blob/main/mtplx/demotions.py) | none (diagnostics) | Fallbacks are only stderr lines | S | Counter plus reason in /health |
| 15 | Cold-start expert ranking from router gate norm. [onnxruntime-genai PR 3051](https://github.com/microsoft/onnxruntime-genai/pull/3051) (MIT) | none | Only helps a model shape with no calibrated profile, before the cache adapts | S | Check hit rate offline |
| 16 | Next-layer predictor refinements: EMA bias correction, token-id table for layer 0. [MacSeek](https://github.com/arnavprabhu/MacSeek/blob/main/src/model/ds41.mm) | +9% is for next-layer prefetch as a whole, not for these | Belongs to the predictive prefetch already being coded. With experts in RAM the gain is likely near zero unless it feeds VRAM copies; the local ledger has next-layer prefetch at -3 to -4% | S | Measure predictor hit rate |
| 17 | Hedged CPU compute of the lowest-ranked cold expert. [Krasis](https://github.com/brontoguana/krasis/blob/main/ADVANCED.md) (SSPL, idea only) | none | Split is planned up front today. Approximate and incompatible with speculative decode in Krasis | M | Only if traces show the card waiting on the last copy |
| 18 | Q2_K shadow copy of routed experts (lossy fast mode). [Mantiq](https://github.com/dahanco/mantiq/blob/main/docs/UPSTREAM_PORTS.md) | RTX 3070: decode +33 to +39%; weight relative RMSE 0.32 | No requantise tool; HIP Q2_K expert paths unchecked. High quality risk; through mmap it was 25% slower | M | Only as an explicit opt-in |
| 19 | Weight codes in lane order for the matrix instruction. [Magnitude](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/docs/kernels/lane-order.md) | Metal M6 harness: about 12% on the prefill multiply | No HIP WMMA repack; source probes are timing-only, no AMD data | M-L | One kernel prototype |
| 20 | Per-card kernel choice sweep, hand kernel against hipBLASLt, with parity check. [NeuroBrix](https://github.com/NeuroBrix/neurobrix) (Apache-2.0) | none | hipBLASLt solution tuning and `strata tune auto` already exist; only the cross-kernel sweep is new | M | Only if a threshold is shown wrong |
| 21 | Lossless 4-bit index repack of IQ3 CPU experts. [SR-HPM](https://github.com/Javitax47/sr-hpm/blob/main/patch/moe/srhpm-moe.patch) (MIT) | llama-bench decode +20%; 512-token prompts 20% slower | Weak here: CPU pool is bandwidth-bound, extra RAM about 1.5x the CPU experts, a related repack measured slower (T-2051) | microbench 1 day | Only with an IQ3 pack |
| 22 | Watch HRX, a lower-overhead runtime than HIP. [hrx-system](https://github.com/ROCm/hrx-system) (Apache-2.0 with LLVM exceptions) | AMD projection, unmeasured; one gfx1151 PR shows decode -29% to +13% | Strata needs hipGraph and virtual memory, support unknown. Research watch only | L | None; testing needs an install |

## Rejected or unverified

| Idea | Reason |
|---|---|
| Offline eviction headroom study; expert reuse-distance curve (Weaver, EIE) | Already present: `terminal/tools/bench_eviction.py`, `replay_cache_policy.py`, `STRATA_ROUTE_DUMP` (tools assume 48 layers) |
| Re-warm VRAM experts from the prompt tail (Weaver) | Mostly present: `STRATA_ADAPT_PROMPT_WARM` plus a promotion batch after the prompt |
| 4-bit dense weights to free expert slots (Weaver) | Dense tensors are already served at the file's own quant; changes output |
| Shared-read long-context decode attention (Weaver) | Structure already in `qsa_decode_attn.cu`; effective bandwidth on gfx1100 not measured |
| Layer-major prefill over large groups (Weaver) | Already present; on HIP opt-in (`STRATA_PREFILL_LAYER_MAJOR=1`), worth a settings A/B |
| Expected-value draft width selector (Mantiq) | Cost-aware window already exists (`STRATA_SPEC_COST`); earlier 7900 XT screens were flat or negative |
| Interleaved multi-column MMVQ (Mantiq) | Already present on HIP; `STRATA_HIP_MMVQ_IL` is off by default, env A/B only |
| Promote PCIe-fetched experts into VRAM slots (Basalt) | No such hole: all routed experts are counted; `STRATA_ADAPT_FETCH` exists |
| CPU share on short gfx11 prompt reads (Basalt) | Already armed by default on discrete gfx11; earlier gfx1100 screens showed no gain or loss |
| Decayed-count RAM-tier eviction (Basalt) | Covered by `STRATA_RAM_ADAPT` / `STRATA_RAM_ADAPT2` |
| Warm a prefill before READY (Basalt) | Verify windows and BLAS are already warmed; only a short dummy prompt is absent, gain not isolated |
| Prefill while typing (SR-HPM) | Holds as an idea but is already listed in `engines-survey-2026-12-29-extended.md` (item 11) |
| Long copy rounds with break-rate cap (MTPLX) | Price-based width exists; the claimed cap was not found in the source |
| Draft-head vocabulary from user token counts (llmash) | `draft_vocab.py --corpus` already builds it from own text |
| Read each expert once across sub-chunks (MTPLX) | Already present in layer-major prefill |
| Few-row matmul kernel (llama.cpp PR 36014) | Dedicated RDNA3 kernels already serve these shapes |
| Tiled GDN conv-state along tokens (llama.cpp PR 34386) | Already present |
| Cache-aware routing bias (smolmaxxing) | Already present (`STRATA_ROUTE_PRIOR`) |
| Pick verify width from measured speed (MAX) | Already present as cost-aware window controllers |
| Overlap host token work with next decode launch (xLLM) | Already overlapped through asynchronous commit |
| Reuse block metadata in tiled expert GEMMs (HRX kernels) | Main HIP WMMA paths already load scales once; only non-served sub-block paths reload |
| Share KV load across query heads in verify attention (vLLM blog) | Already done: one tile holds all query heads of a KV head |
| 3/4-bit rotated KV cache (vLLM blog) | Rotated low-bit KV already shipped (`q4_0`, `k8v4`); small extra saving, quality risk |
| Calibrated trim of the DFlash2 window (ONNX Runtime genai) | Present (`--draft-conf`, controller); an earlier calibrated gate measured slower |
| Roll back GDN state from stashed projections (mistral.rs) | Already equivalent: commit advances from stored inputs |
| Constrained decoding with jump-forward (QNN, WebLLM) | The grammar guard is in the fork; forced spans are already item 8 of `grammar-engines-2026-12-24.md` |
| Interleaved AVX2 repack of CPU experts (MNN, ncnn) | No x86 evidence; the multi-token GEMM in progress rejects a stored copy |
| Upload next layer's prompt experts ahead (Unsloth PR 992) | Already done by the streamed ring and issuer; overlap on the 7900 XT not measured |
| Ahead queue for lent cache layers (Unsloth PR 1070) | The gap is specific to llama.cpp; code reading only |
| Page-lock mmapped experts for uploads (Unsloth PR 1071) | Prefill already copies from pinned memory asynchronously |
| One kernel for hyper-connection post, norm and q8 (Unsloth PR 784) | No q8 step in the HIP prefill path to fold in |

## Failed groups

None.

## What was not checked

- Nothing was run; no gain above is confirmed on our hardware, and no effective bandwidth or copy/compute overlap was measured.
- Sources were read as docs, READMEs, release notes, PR descriptions and selected files. CUDA kernel sources of Weaver and llmash and the .cu/.cpp sources of Mantiq were not read.
- binarius has no public source, so its scheduling, cache policy and IO could not be read.
- Partial reads: the Qualcomm QNN revision history, the MNN release page, the xLLM report, parts of Weaver's GOALS.md (its LRU against LFU hit-rate figures were not re-found).
- Lapilli was read at README level only; many other watchlist entries at README or release-note level.
- Licences noted as "not re-checked" or "expected" (ncnn, the HRX llama.cpp fork) need a look before any code is reused.
- The figures of ONNX Runtime PR 34242, and whether the HRX HIP layer covers hipGraph or virtual memory were not checked.
