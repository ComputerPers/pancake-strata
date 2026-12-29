# Code audit for performance defects, 2026-12-29

Code: `origin/main` 233fe3b3d (0.2.45); all line numbers refer to it, paths are under `engine/` unless stated. Target: RX 7900 XT (gfx1100), ROCm 10.2, Ryzen 9 5950X, 64 GB; Qwen4-35B-A3B and Qwen3.8-Flash-Next.

Method: static reading of nine modules, each finding then checked a second time against the code, existing logs and, for some kernels, the disassembly of existing build objects. **Nothing was built or run.** Every gain below is a bound or a guess, not a measurement on 0.2.45; timings come from 0.2.29, 0.2.41 and 0.2.44 logs. "Confirmed" means the code path is reached and the defect is in the code; it does not mean the speed-up is proven. Items marked **[unverified]** did not get that second check, or rest on an assumed cost.

"Exact" means the output is unchanged. "Effort": config, S (hours), M (days).

## 1. Confirmed, exact, ranked by gain bound over effort

### 1. Qwen4 MTP drafts over the full 248,320-token head (installed builds only)

- Where: `src/core/mtp.cpp:1495-1530` (subset gate, 1600 MiB free at bind), `:1269-1285` (bind reserves VRAM for a subset file only); `src/program/generate.cpp:19331` (drafter binds after the expert cache is filled).
- Defect: the drafter folder has no `draft_vocab.bin`; the automatic Navi 31 subset is skipped silently (about 1450 MiB free). Head GEMV is 0.61-0.65 ms of each 1.07-1.32 ms draft graph.
- Status: **0.2.45 already fixes the served path** (`terminal/serve/qwen4_kind.py:507-517` passes the vocabulary). Open on the builds in use now.
- Fix: copy `terminal/data/draft_vocab.bin` into the drafter folder, or set `qwen4_draft_vocab`. Effort: config.
- Bound: about 6% Qwen4 decode with the 106k file (about 8% with the English one), less about 340 MiB of cache (about 2.6% of expert slots). Acceptance can drop outside the subset; verified output does not change.
- Measure: none / `draft_vocab.bin` / `draft_vocab_en.bin`, 2 repeats, `STRATA_MTP_PROFILE=1`: head ms, draft ms per window, accepted/offered, tok/s.

### 2. The PCIe-share expert call is launched on every layer even when the share is empty

- Where: `src/core/verify.cpp:5406-5474` (`pcie_share`, called unconditionally); `src/kernels/cuda/iq_kernels.cu:11384` (a striding call forces `em0 = 0`, so the non-fused CUDA layout, a V100 measurement).
- Defect: with `pcie_frac` 0 (Qwen4 as served: `STRATA_RDNA23=1`, and `STRATA_VERIFY_DEVICE_HITS` is forced to 0) each layer of each window still issues three launches for nothing, about 120 per window.
- Fix: skip the call when the share is structurally empty (`no_pcie_share_` / `pcie_frac` 0; keep the flag ordering). With a non-zero share the host does not know the count at enqueue time, so that case needs its own test; there, keep mode 8 on HIP instead. Effort: S. **[unverified]** this fix came out of the second check and was not itself reviewed.
- Bound: guess 0.5-2% Qwen4 decode, at most about 3% (assumes 1-4 us per empty dispatch, **[unverified]**). Flash-Next similar or lower, and only with `--pcie-frac 0`.
- Measure: kernel trace of launches per window before and after; decode, 2 repeats; same tokens.

### 3. Flash-Next: the gfx11 default `STRATA_GDN_SPLIT=1` turns off the batched GDN commit

- Where: `src/kernels/cuda/verify_kernels.cu:2323-2333` (`gdn_commit_layers` refuses when `atoi == 1`); `include/strata/core/gfx11_extra.hpp:72`.
- Defect: the kernel selector reads `1` like `2`, but the commit graph falls back to two launches for each of 36 GDN layers (72 instead of 2). Qwen4 is served with 8 and is not affected.
- Fix: `STRATA_GDN_SPLIT=2` (config), or drop the `== 1` clause.
- Bound: at most 1.5-2% Flash-Next decode, likely 0.3-1%, possibly 0. Upstream PR 12091 touches the same area (see `amd-forks-2026-12-29.md` row 7, which missed Flash-Next).
- Measure: 2 against unset, 2 repeats, `STRATA_COMMIT_TIMING=1`; greedy ids identical.

### 4. Flash-Next with DFlash2: PLE rows are read ahead for drafts that `--draft-conf` then cuts

- Where: `src/program/generate.cpp:36167-36180` (count bounded by `spec_min_p` only, which is 0), `:36360` (window rule); `src/kernels/ngram.cpp:903-908` (waits for every ticket in flight).
- Defect: 6 x 16 rows are issued, the window keeps 2.6-3.7 tokens on average, and the next window waits for the unused reads too (16 pread threads).
- Fix: apply the same window rule (`choose_window` with `draft_conf`) before prefetching. `Verifier::run` prefetches every window row anyway, so reading too few is safe. Effort: S.
- Bound: at most the verify `stage` time, 0.67-1.26 ms per window (2-4%); realistic 0.5-2%.
- Measure: rows issued against rows used, time in `gather_batch`; A/B 2 repeats.
- Related env test: `STRATA_PLE_BONUS_EARLY=1` (`generate.cpp:35842-35848`, off) issues the bonus token's rows before the draft; 0-1%, same bound, do not add the two.

### 5. gfx1100 expert decode kernels do warp reductions through `ds_bpermute`

- Where: `src/kernels/cuda/iq_kernels.cu:1106-1112` (`STRATA_IQ_W32_DPP` requires `STRATA_IQ_W32`, set for gfx103x only), `:1114-1165` (`warp_sum` and family); `cmake/hip_backend.cmake:145` (option OFF).
- Defect: the DPP forms are compiled out; the disassembly of existing gfx1100 objects has `ds_bpermute` and no DPP in the fused gate/up and LDS down kernels, in dependent chains.
- Fix: enable only the DPP reductions for gfx11 HIP device code. They add in the same order (16, 8, 4, 2, 1). The whole option `STRATA_HIP_WAVE32_KERNELS` is a known lead (`LEADS.md` W12) and is not bit-proven. Effort: S.
- Bound: expert share of decode is 11.5% on Qwen4; guess 0-1% decode, both models.
- Measure: 0 `ds_bpermute` after rebuild, `iq_multi_parity`, per-kernel time, decode 2 repeats.
- Same area, not additive: the Qwen4 Q4_K down (`native_down_lds_kernel<12,512>`) takes the full-warp loop (`:7666` `use_sub16` rejects 32 items; `:8011`), up to 40 shuffles per pass. `s26ts::tsum` over the 8 sums needs 9 moves. 0.2-0.7% alone, about 0.3% at most after the DPP change.

### 6. INT8 decode attention waits for each selected cell's KV load before the next

- Where: `src/kernels/cuda/qsa_decode_attn.cu:858-875` (score loop), `:891-896` (value loop), dispatch `:3351`.
- Defect: disassembly shows a `vmcnt(0)` wait per cell in both loops; time barely moves from 300 to 2048 selected cells (31 to 37 us), so it is latency-bound.
- Fix: load 4-8 cells ahead, keep the fold order (95 VGPRs today). Effort: S-M.
- Bound: the whole kernel is 2.0-2.4% of Qwen4 decode; guess 0.5-1.2%.
- Cheap probe: `STRATA_ATTN_V3=0 STRATA_ATTN_PRE75=1 STRATA_ATTN_PRE75_PIPE=1` (Flash-Next also `STRATA_ATTN_LANECELL=0`). It swaps the kernel family, so a flat result does not refute the idea. The small-kernels branch is editing the pre75 family: coordinate.

### 7. Lookup windows: MTP draft steps after the first are computed and thrown away

- Where: `src/program/generate.cpp:37378-37379` (MTP always drafts), `:36393-36427` (lookup chosen next round); `include/strata/spec/draft_controller.hpp:90-91` (only the first MTP token is compared); `src/core/mtp.cpp:3203-3225` (per-step loop).
- Defect: 26% of windows in the 0.2.29 log were suffix windows.
- Fix: compute the suffix proposal before drafting; stop the MTP chain after step 0 on a long match that agrees. Keep the policy's MTP width baseline from earlier windows. Effort: S-M.
- Bound: about 3% Qwen4 decode with the full head, 2% with the 106k subset, realistically about 1%.
- Measure first: count eligible windows on a recorded agent session.

### 8. Conversation switches: the short same-conversation rewind parks everything

- Where: `src/program/generate.cpp:30139-30144` (gate), `:1650` (`--conversation-cache-rewind-keep` default 0), `:30372-30393`.
- Defect: 202 of 988 parks in the 0.2.29 log were rewinds of at most 16K tokens; 197 of those copies were later dropped unused.
- Fix: `--conversation-cache-rewind-keep 16384` in the Qwen4 config. Effort: config.
- Bound: median 112 ms of first token on about 1 request in 10; at most 1.4% of prompt-reading time. Risk: a sibling session sharing over half the conversation re-reads up to 16K tokens.
- Measure: replay one agent session with and without; count park lines, time to first token, re-reads.

### 9. Streamed int8 prompt chunks: the GPU idles while the host groups routed ids

- Where: `src/prefill/prefill.cpp:8212-8213` (`defer_shared` needs `!stream_all`), `:8571`, `:8639-8643`, `:9283-9287`.
- Fix: defer the shared expert whenever the layer is not fused (`!fused_l && stream_ahead_enabled()`), so it runs while the host groups; check `defer_shared_early`. Effort: S.
- Bound: at most about 1.5% of a long read, likely under 1%.
- Measure: `STRATA_PREFILL_TIMING=1` at 16K, then A/B 2 repeats.

### 10. Prompt layout reserves FP16-path buffers the int8 expert route never touches

- Where: `src/prefill/prefill.cpp:3744-3747` (carve), `:3040-3044`, `:3079-3082`; `include/strata/prefill/fp16_rows_rule.hpp:17-18`.
- Defect: `Xs` and `Hh` are sized for the full chunk; about 280 MiB per 8192-token Qwen4 loan (about 170 expert slots, 11% of it). Flash-Next, computed from code only **[unverified]**: about 1.43 GiB of an 11.97 GiB loan.
- Fix: apply the fp16-rows rule when every layer is int8-eligible or fused-covered, with a clean error for the FP16 path. Effort: S (one rule, three call sites, a unit test).
- Bound: at most about 25 ms of refill per long request, at or under 1% of a long read.
- Measure: the "borrows N slots" and "refilled ... in X ms" lines at 16K and 32K; same greedy output.

### 11. Parking and restoring (all small; time to first token on switch turns)

| item | where | fix | bound | effort |
|---|---|---|---|---|
| HIP copies go through one 2 MiB bounce buffer, DMA and memcpy never overlap, sync per chunk; no single-GPU gate | `src/core/conversation_copy.hpp:187-236` | two pinned buffers, or direct copy on one GPU outside VMM ranges. The fork's two-buffer variant was flat at 9-20K tokens (T-1729) | at most about 50-80 ms per 60K park or restore, **[unverified]** at size; about 2x needs more than two buffers | S |
| New K/V host buffers are zero-filled, then fully overwritten | `src/core/conversation_snapshot.cpp:634` | `resize_for_overwrite`. Seen flat on the fork at small sizes (T-1729) | 20-50 ms per fresh 60K park | one line |
| Checkpoints are deep-copied even when the request drops them next | `src/core/conversation_state.cpp:661-663`, `generate.cpp:30176` | move them without `STRATA_PARK_ASYNC`; try the env first. Flat on the fork line (T-769) | 20-50 ms per switch park | S |
| The outgoing conversation is parked on the next request's path, not while idle | `generate.cpp:30360-30397` | save after DONE when the queue is empty. Can evict another entry; wasted on continuing turns | part of the 107 ms median park | M |
| A superseded parked copy is freed, then the same K/V is copied again | `generate.cpp:20480-20482`, `:20528-20530` | hand its K/V to the new park. Mostly double counts item 8 | under 0.1% | M |

### 12. Very small

- Suffix index is rebuilt over the whole prompt each request on the serving thread (`generate.cpp:34137-34155`, `src/spec/suffix_drafter.cpp:2135-2235`), and the shadow index is built lazily mid-decode. About 5-20 ms of first token at 60K (guess); a helper thread or append-only when the history is a prefix. Time it first. S.
- QSA scorers use 20 `ds_bpermute` per block and query (`src/kernels/cuda/qsa_select.cu:2826-2830`, `:144-149`). At most about 0.35% of decode at 3K, unmeasured at 60-128K. `STRATA_QSA_ROWS=1` already removes them for decode (old screen mixed, T-1011/T-1187).
- Expert groups of 5 or more entries read their rows again per 4-entry chunk (`iq_kernels.cu:7488`, `:7695`, `:8821`). Only the 10-16 token lookup windows can reach it; 0-0.5%. Count entries per group first.
- The drafter catch-up syncs once per group on HIP despite `sync=false` (`src/core/mtp.cpp:2875-2894`, `:2737-2748`, `:3276`). At most 0.3%. `STRATA_MTP_PREFILL_SYNC=0` also changes the prompt catch-up, which hung on gfx1201.
- `getenv` per layer step in the verify wait loop (`src/core/verify.cpp:7162-7171`) and per window (`:7549`). Under 0.1%.

## 2. Confirmed, not exact (or quality-relevant)

| item | where | what | bound | effort |
|---|---|---|---|---|
| **0.2.45 port guard:** HC weights fall back to BF16 on both models (GGUF pairs are not Q8_0 on both sides); the log still says 8-bit is on | `src/core/native_dense.cpp:851`, `:890`, `:81` | set `STRATA_HC_Q8_REQUANT=1` (keeps what is served today; quality call for the owner). The new RDNA Q8 read (`fused_gr.cu:9343`) replaces the old kernels and its self-check covers BF16 only: A/B `STRATA_GR_RDNA=0` in the same run | avoids at most about 3% decode and 0.29 / 0.55 GiB VRAM (arithmetic) | config |
| Flash-Next: decode joins the adaptive tier thread each adapt round (0.65-0.85 ms per window) | `generate.cpp:37145-37148`, `:37402-37408`, `:22343` | copy unpinned sources through a pinned bounce ring. The cause (HIP staging blocks) is **[unverified]**. `--adapt-async 1` is already screened (T-1690, T-2086, T-2089: not promoted) and drops a guard; gain map M4 is a cheap test of the cause | about 2% Flash-Next | M |
| Fused prompt layers never feed prompt routing to the adaptive tier | `src/prefill/prefill.cpp:8573` (only call), fused branch `:8311-8479` | copy ids out without blocking, call after the chunk's sync | under 1% of decode, first windows only | S-M |
| Expert staging depth never tuned on gfx11 for Qwen4 (ring 96 streamed, 32 staged) | `src/prefill/prefill.cpp:1002-1025`, `:439-446` | env screen `STRATA_PREFILL_RING`, `STRATA_PREFILL_STAGE_GRP`; ring 192 already queued for Flash-Next (T-753, T-920, T-2019) | 0 to a few percent of prompt time | config |
| 0.2.45 port check: prompt QSA below 28,672 cells leaves the WMMA scorer | `src/kernels/cuda/qsa_select.cu:4615-4618`; `gfx11_extra.hpp:103` | compare `STRATA_SELECT_ALT_MIN_TOKENS=0` with the default at 16K; KL check | about 1% of a cold prompt under 28K (guess) | config |

## 3. Rejected or not pursued

- Int8 expert groups fragmented by unrouted experts: the engine already sets `STRATA_I8_DEFER=1` under RDNA23.
- QSA decode scorer reading keys through scratch: real code, but already built and screened flat twice as `STRATA_KTUNE_SCORES` (T-1947, T-2449).
- Flash-Next miss split ending at `pcie_frac` 1.00: mostly already in the gain map; explicit 1.0 against default looks like run-order noise and flag 0 is level with the default. Only to do: carry an explicit `--pcie-frac` into the new Flash-Next config and A/B 0 / 0.25 (0.25 showed about +3% on 2 starts).
- Split calibrator deciding on cold windows: re-probes and later updates use warm windows; no lasting effect.
- New RDNA Q8 HC kernels as a speed defect: no evidence they are slower (kept as an A/B in section 2).
- Six-launch top-k past the long-context threshold: an untested knob, no demonstrated loss (`STRATA_TOPK_MULTI=0` is a cheap A/B).
- 66-key register top-k spills: not reachable at `--max-context 131072`.
- Flash-Next streamed K/V park single-threaded: not reached by the current configs (cache off, or a binary without the switch).
- Page-cache drop after load slowing restarts: the drop happens, but restarts read slowly without it too.

## 4. Not read, per module

| module | not read or only skimmed |
|---|---|
| decode loop | multi-GPU and CLI loops, batch paths, prompt-read and checkpoint code, most of startup |
| prompt path | GDN, QSA and expert prompt kernels, most of `Prefill::init`, layer-major/multi/suffix-batch paths, peer paths, conversation matching |
| experts | most of `expert_source.cpp` (file sources, arena load, lookahead), `expert_cache.cpp`, CPU prompt share, most CPU kernels outside AVX2 rows |
| verify and draft | most of `record_window`, tree/batch/slot paths, commit-graph recording, mtp load/slot/chain paths, most of `spec/`, grammar guard (fork only) |
| GR kernels | CUDA-only and R9700 families, tree/coop/deferred-GDN/MTP-pick kernels; no q4_lite 0.2.45 object |
| expert kernels | prefill i8 tiles, dequantisers, nibble/NVFP4/trellis bodies, CUDA-only MMVQ, `rdna_mmvq.cu` |
| attention | CUDA tensor-core, cluster, split, paged and other-arch kernels, merge+gate, `qsa.cu`, `qsa_prompt_attn.cu` |
| serving | batch/parallel slots, pictures, API handlers, MCP, SSD spill, Flash-Next specifics |
| state and startup | most of `conversation_file.cpp`, memory/cache headers, K/V pool, arena pinning, loader, other engines |

Also seen, not assessed: `src/core/native_head.cpp` does not build the bit-plane LM head when Q6_K is packed on this card, and 9-16 row windows are split in two groups there (LM head is 11-12% of Qwen4 GPU time). **[unverified]**

Failed modules: none.
