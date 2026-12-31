# Old switches that were never properly tested: verdicts on 0.2.48

Date: 2026-12-31. Base: upstream 0.2.48 (0ad1f3d24). Written by an AI agent. **Nothing here was compiled, run or measured**; ceilings are estimates from earlier time shares.

## Answer

- Eight switches are ported on branch `old/re-untested-kernels`, one commit each, all off by default.
- The one with a large possible gain is `STRATA_Q36_ATTN_WINDOW` (Qwen3.6 decode at long context). `RDNA_UNR` can give about 1 % at most, in spite of its +61 % in the microbenchmark.
- The 75 switches of the old list: DROP 66, OTHER AGENT 4, PORTED 2, OPEN 2, CONFIG TEST 1.
- The 38 branches of class E: DROP 20, OTHER AGENT 9, PORTED 8, OPEN 1. Several branches hold the same switch.
- The 6 features of class B: DROP 3, OTHER AGENT 1, PORTED 1, CONFIG TEST 1.

DROP: no port. OPEN: could be ported, was not. OTHER AGENT: being worked on elsewhere. Paths are relative to `engine/include/strata`, `engine/src` or `terminal`.

## Ported

| Switch | Commit | Lines | Model, test | Ceiling | Bits | Proof line |
|---|---|---|---|---|---|---|
| `STRATA_Q36_ATTN_WINDOW=1` | c5d91926e | +204/-2 | Qwen3.6, `--kv fp32` (and fp16), decode after a 32K prompt; short prompt as control | up to 1.5-2x at 32K, 0 short | exact by design | `strata-q36: STRATA_Q36_ATTN_WINDOW=1: decode attention reads each K / V chunk once ...` |
| `STRATA_INK_LOOKUP=4` | f5e7ae3d3 | +449/-6 | Inkling with DFlash2, `edit`; 4K and 32K as control | edit up to +17 %, may be noise; 4K / 32K -1 / -3 % | drafts only | `[ink-lookup] ...` at start and exit |
| `STRATA_SUFFIX_KEEP=N` | 5e35ce906 | +328/-8 | Qwen4, replay of a multi-turn agent session | unknown; T-962 saw no reliable gain for the file form | drafts only | `strata decode lookup index: N tokens kept ...` |
| `STRATA_FORK_CKPT=2048` | 8e83418d6 | +169/-7 | Qwen4, agent replay with branches, `--prompt-cache` 3 or more | prompt time only; 0 when no branch comes back | last bits can change | `strata serve: STRATA_FORK_CKPT: a N-token prompt shares ...` |
| `STRATA_L2_PF=1 or 2` | 6280c493a | +137/-24 | Qwen4 with STRATA_SH_STREAM=1, `edit` and `short` | 1-2 % (CUDA: +1.4 %) | exact | `strata: STRATA_L2_PF=N: next-layer dense-weight L2 prefetch ...` |
| `STRATA_RDNA_UNR=1 or 2` | 26bcc2b7d | +326/-19 | Qwen4, `edit` and `short` | about 1 % | exact | `strata: STRATA_RDNA_UNR=N: RDNA dense GEMVs with ...` |
| `STRATA_MMVF_ROWS_EXACT=1` | 7365b4d1e | +90/-6 | Qwen4 with STRATA_MMVF_ROWS=1, `edit` | below 1.5 % | exact | `[strata] STRATA_MMVF_ROWS_EXACT=1: BF16 projections ...` |
| `STRATA_PLE_WINDOW_ONLY=1` | c91a0c3ba | +47/-2 | Flash-Next with DFlash2 and `--draft-conf` above 0; does nothing on served Qwen4 (MTP) | small | exact | `strata serve: STRATA_PLE_WINDOW_ONLY=1: ...` |

## Config-only tests, in order

1. `STRATA_CACHE_MESSAGE_BOUNDARY=1`: Qwen4, agent replay. Our own form cut prompt time by 37 % (T-1747).
2. Qwen3.6 `--max-context 81920`: decode after 32K. +10.2 % confirmed on the old base (T-2309). Then `--kv fp16`, which is lossy.
3. `STRATA_ROUTE_TAIL_SKIP=7`: Flash-Next IQ2_XS, lossy. Edit +11.5 % (T-2206); its gates passed on the old base (T-2157, T-2231). `=4` gave +28.6 %, token forcing inconclusive.
4. `--lookup-max-t 16` against nothing on a fresh install: Qwen4 `edit`, old result +14.5 % (T-2443). Upstream picks 0 on RX 7000 (`program/generate.cpp:6856`) because greedy text changes past 5 rows (`core/lookup_default.hpp`), so a new default also needs a quality argument. The served configuration already passes the flag.
5. `STRATA_GDN_CHUNKED=1` against `=2`: prompt at 32K, repeat.
6. `--mtp-draft-vocab`: one old run (T-1720).

Rules: off / on / on / off, two starts per arm on Qwen4 and three or more on Flash-Next, first run of a start discarded, no proof line means no result.

## All switches of "No usable measurement"

| Switch | Verdict | Upstream 0.2.48 | Code path here | Ceiling | Bits | Port | Reason |
|---|---|---|---|---|---|---|---|
| `NH_TILE` | DROP | no | expert kernels | 0.7-1.6 % of prompt time | exact | large | needs more than 64 KiB LDS, parked |
| `RDNA_UNR` | PORTED | no; kernels in kernels/cuda/rdna_mmvq.cu | Qwen4, Flash-Next, Qwen3.6 dense GEMVs | kernels about 20 % of decode kernel time, only some width/format pairs gain: about +1 % decode | exact | +326 | 26bcc2b7d. Microbenchmark T-2208; old whole run spoiled |
| `RDNA_Q40` | DROP | no Q4_0 case for the RDNA dense kernels | only packs with Q4_0 dense tensors, or HEAD_Q4 | 0 on the served packs | exact for Q4_0 tensors | ~100 est. | only useful with HEAD_Q4, which another agent has |
| `MMVQ_WAVE_ROWS` | DROP | no | none (gfx906 branch only) | 0 | exact | - | other card |
| `ATTN_WINDOW` | PORTED | no; the split kernel is qwen35/q36_engine.cu:532 | Qwen3.6 decode, long context | estimate up to 1.5-2x at 32K, 0 on short prompts; the author claims 48.6 to 68.2 tok/s at 200K on an RTX 5080 | exact by design | +204 | c5d91926e, now STRATA_Q36_ATTN_WINDOW. CPU emulation bitwise PASS (T-332), never run on a GPU |
| `ATTN_WMMA_ROWS` | DROP | STRATA_ATTN_V3, core/gfx11_extra.hpp:65 | Qwen4 attention, about 2-3 % of decode | below 1 % | not bit-exact | medium | superseded; closed list T-962 to T-964 |
| `ATTN_PAGE_PREFETCH` | DROP | STRATA_ATTN_V3, core/gfx11_extra.hpp:65 | none with ATTN_V3 | 0 | exact | small | inert with ATTN_V3=1 |
| `BFLA_SPARSE` | DROP | no; Q36_FA replaced the idea | Qwen3.6 prompt | - | lossy | large | KL gate failed (T-299) |
| `DECODE_FUSE_INJECT_NORM` | DROP | no | one-token graph decode only | about 0: served windows are wider than 1 | exact | small | not reached with drafting; dropped by the queue cut |
| `FUSE_DENSE_MMVQ` | DROP | no | Qwen4 dense K/V pair; its GDN half is off when side projection runs (SIDE_MIXER) | below 1 % (launch overhead of one pair) | exact | medium | same field as the XTX_FUSE fusions, which are not ours to send |
| `GRAPH_LINEAR` | DROP | no | none: layer split over two GPUs | 0 | exact | small | one GPU here (T-736) |
| `GDN_SNAP_IN_CHUNK` | DROP | no | none | 0 | - | - | name reserved, never wired |
| `GDN_WMMA_PREFILL` | DROP | STRATA_GDN_CHUNKED on gfx11 (prefill/kernels.hpp:161) | prompt | negative | other rounding | - | measured -9.5 % on longdec64k |
| `EXP9_GU` | DROP | no | expert mode not used here | 0 | exact | large | no path on the served packs |
| `Q8P_GRID` | DROP | STRATA_Q8_PACKED, core/gfx11_extra.hpp:56 | Qwen4 | 0 on top | exact | - | duplicate of what upstream has |
| `Q2_LEGACY` | DROP | no | fallback to an old kernel | 0 | exact | - | not an improvement |
| `Q4_GU_IQ4XS` | DROP | STRATA_EXPERT_V2K, core/gfx11_extra.hpp:68 | needs Q5_K down tensors, our pack has none | 0 | exact | medium | inert on the served pack (T-2370) |
| `Q4_GU_RPW` | DROP | as above | as above | 0 | exact | medium | as above |
| `Q4_SWIGLU_NOH` | DROP | as above | as above | 0 | exact | medium | as above |
| `PF_COPY_BATCH` | DROP | no | prompt expert streaming | bounded by contiguous picks; unknown | exact | medium | never built; needs neighbouring blobs, neighbour result PF_AHEAD was -15.7 % |
| `PF_AHEAD_DEPTH` | DROP | no | prompt expert streaming | negative | exact | large | its base PF_AHEAD measured -15.7 % |
| `PF_W16_RESERVE_MIB` | DROP | automatic reserve kW16AutoReserve, prefill/gemm.hpp:211 and prefill/gemm.cu:2853 | prompt GEMM weight cache | VRAM trade only | exact | ~10 | upstream sets the reserve by itself (3 GiB; ours 192 MiB). A smaller reserve only risks running out of VRAM |
| `PLE_PIPE` | DROP | parts: STRATA_PLE_COMPACT, PLE_COPY_STREAM, PLE_BATCH (ngram.hpp:208, nv_defaults.cpp:103, gfx11_extra.hpp:74) | Flash-Next cold prompt | small when the table is in RAM; unknown with direct I/O | exact | ~150 est. | mostly covered |
| `CPU_GRID_GPR` | DROP | no | Flash-Next CPU experts | at most 1 % | exact | small | not worth a build |
| `CPU_UNROLL_HINTS` | DROP | no | Flash-Next CPU experts | at most 1 % | exact | build option | not worth a build |
| `CPU_IQ3S_MULTIROW` | DROP | no | Flash-Next IQ3_S CPU experts | 1-2 % | exact | medium | the family gave nothing (T-2045 to T-2055) |
| `POOL_MICRO_Q2FMA2` | DROP | no | Flash-Next CPU experts | negative | exact | - | was measured: -3.0 % (T-913). The input list is wrong here |
| `POOL_MICRO_SWIGLU` | DROP | no | Flash-Next CPU experts | negative | exact | - | was measured: -7.9 % (T-914). The input list is wrong here |
| `DF2_GEMM_WMMA` | OTHER AGENT | no | DFlash2 drafter | - | drafts only | - | belongs to closed PR #9494 |
| `DF2_HEAD_Q6P` | OTHER AGENT | STRATA_DF2_HEAD, core/dflash2.hpp:65 is only near it | DFlash2 drafter | - | drafts only | - | belongs to closed PR #9494 |
| `DF2_SELQ_REUSE` | DROP | no | DFlash2 drafter | about 3 us a window: 0 | drafts only | small | too small to see |
| `DF2_TOPK_REG` | DROP | no | DFlash2 drafter | about 0 | drafts only | small | dropped with the seven exact switches (T-2464) |
| `DRAFT_ROUTE_MTP_MIN` | DROP | no | needs the dual drafter | unknown | drafts only | large (needs its base) | dual drafter parked, not served |
| `DRAFT_UFAC` | DROP | SPEC_COST window rule, core/gfx11_extra.hpp:155 | drafting | small | drafts only | medium | covered; the served configuration sets SPEC_COST=0 |
| `HEAD_SHORTLIST` | DROP | no | output head | unknown | lossy | large | only the reference form exists, no kernel |
| `Q36_SPEC_SAMPLE` | CORRECTED 2027-01-01 | not covered: STRATA_Q36_MTP_SAMPLED took greedy picks after the first token | Qwen3.6 | - | the plain sampler's distribution | - | carried over, branch port-q36-prompt-routes |
| `MTP_ZC_INSTALLS` | DROP | no | Qwen4 MTP | negative | exact | - | BAD (T-1717) |
| `THINK_PROBE` | DROP | no | thinking control | 0 for tok/s | changes behaviour | medium | not a speed switch; needs trained weights |
| `REQUEST_ECAP` | OTHER AGENT | no per-request form | Flash-Next | - | lossy | - | ECAP is with reopen/verify-ecap |
| `HOT_OVERLAY` | DROP | no | none | 0 | lossy | large | serving never wired (T-2223) |
| `LOOKAHEAD_WEIGHTS` | DROP | no | Flash-Next misses | unknown | exact | large | needs a trained weight file that does not exist |
| `SHADOW_MISS` | DROP | no | Flash-Next misses | poor | lossy | large | tested poor (T-251, T-252) |
| `PERSIST_LAYER` | DROP | partly --expert-profile-save (program/generate.cpp:5451) | expert launches | 0 | exact | large | changes nothing |
| `DOMAIN_PROFILES` | DROP | partly --expert-profile-save (core/expert_cache.hpp:57) | Flash-Next tier start | small; the tier adapts by itself | exact | medium | one profile file per start covers most of it |
| `SEED_HOLD` | DROP | no | needs DOMAIN_PROFILES | unknown | exact | small, plus its base | base not ported |
| `SWAP_BUDGET_RESIDENCY` | DROP (corrected 2027-01-01: measured as a loss, T-2465) | no; fixed --adapt-swaps, auto width in core/adapt_coverage_rules.hpp:4 | Flash-Next only (Qwen4 fits) | low: SWAPS_AUTO was flat in the final comparison; the source reports -1.75 % decode with -21 % link bytes | exact placement (CPU/GPU rounding) | ~200 | first in line if more ports are wanted for Flash-Next, but expect little |
| `TIER_MISS_FILE` | CONFIG TEST | STRATA_ROUTE_TAIL_SKIP, core/expert_source.hpp:673 and :751 | Flash-Next IQ2_XS | edit +11.5 % (R=7), +28.6 % (R=4) on the old base | lossy | 0 | the upstream switch does the same job by rank: see config tests |
| `TIER_READ_WEIGHT` | DROP | no | Flash-Next tier | unknown | exact placement | medium | run void, no proof line (T-2455); no reason to expect a gain |
| `IDLE_ADAPT_DRAIN` | DROP | no | diagnostic | 0 | exact | small | diagnostic only (T-1830) |
| `IC_WARM_DEFER` | DROP | no | start-up | 0 for decode | exact | small | on the closed list |
| `WINDOW_POLICY` | DROP | no | drafting | unknown: its own 5 % oracle gate was never evaluated | drafts only | medium | needs a window trace first |
| `PSI_SHED` | DROP | no | RAM pressure | 0 for tok/s | exact | small | safety switch, not speed |
| `HIP_VRAM_ELASTIC` | DROP | --vram-elastic (core/expert_cache.hpp:125), SLOT_KV_ELASTIC, SLOT_GDN_ELASTIC | Flash-Next | 0 on top | exact | - | covered |
| `RESIDENT_COMMIT_THREADS` | DROP | no | start-up | flat | exact | small | flat (T-2046) |
| `FREE_SETTLE_MS` | DROP | no | VRAM accounting after a free | 0 for tok/s | exact | small | robustness; no failure seen that it would fix |
| `ROUTE_PRIOR_AUTO` | DROP | ROUTE_PRIOR, off by default (core/defaults_026.hpp:8, sm120_series.hpp:125) | Flash-Next | - | lossy | small | rejected by token forcing (T-294, T-295) |
| `ROUTE_PRIOR_DEPTH` | DROP | ROUTE_PRIOR, off by default (core/defaults_026.hpp:8, sm120_series.hpp:125) | Flash-Next | - | lossy | small | rejected by token forcing (T-294, T-295) |
| `ROUTE_PRIOR_KEEP` | DROP | ROUTE_PRIOR, off by default (core/defaults_026.hpp:8, sm120_series.hpp:125) | Flash-Next | - | lossy | small | rejected by token forcing (T-294, T-295) |
| `CKPT_STRIDE` | DROP | --prompt-cache-every, STRATA_CKPT_ASYNC and family | agent use | inconclusive (T-925) | last bits | small | covered; FORK_CKPT and CACHE_MESSAGE_BOUNDARY aim better |
| `CLASS_POLICY` | DROP | no | agent use | 0 | exact | medium | did nothing in the replay (T-1729) |
| `CONV_ROUTE` | DROP | no | several conversations | unknown | exact | medium | needs several slots; one user, one GPU here |
| `CONV_BUDGET` | DROP | conversation_cache_budget_args (serve/server.py:5969), STRATA_CONV_CACHE_GDSF (core/conversation_cache.hpp:51) | agent use | 0 on top | exact | - | covered |
| `PARK_TTL_S` | DROP | no | parked conversations | 0 for tok/s | exact | small | frees RAM only |
| `SESSION_KEEP_ROOT` | DROP | root and pinned checkpoints (core/conversation_cache.hpp:567, :1160) | agent use | inconclusive (T-926) | last bits | small | covered in part |
| `SESSION_TWO_PASS` | DROP | no | restore of a saved session | restore time only, unknown | exact | medium | rare path |
| `SNAPSHOT_PIN` | DROP | pin=N (core/conversation_cache.hpp:1160) | agent use | 0 | exact | - | inert (T-1733, T-1954) |
| `SNAP_STATE_F16_DISK` | DROP | no | session files on disk | disk size only | lossy | medium | not speed |
| `GRAMMAR_EXT` | OTHER AGENT | - | tool calls | - | - | - | grammar agent |
| `EXTERNALIZE_TOKENS` | DROP | no | server behaviour | 0 for tok/s | changes the prompt | medium | needs a behaviour review |
| `EDIT_OLDSTRING_CHECK` | DROP | no | server behaviour | 0 for tok/s | changes behaviour | medium | as above |
| `TEST_BEFORE_DONE` | DROP | no | server behaviour | 0 for tok/s | changes behaviour | medium | as above; no record of it in ledger or plan |
| `SIDE_QUERY_ONESHOT` | OPEN | half: the engine takes ckpt=0 (program/generate.cpp:31929, serve/server.py:2386), the server never sets it | agent clients that send title or summary requests | one checkpoint save per side request; the parent conversation is parked anyway | exact | ~15 + test | next in line, over the limit of eight. Credit: ElXreno 4373596a |
| `TOOLSEARCH_PASSTHROUGH` | DROP | no | server behaviour | 0 for tok/s | changes the prompt | medium | needs a behaviour review |
| `KEEPALIVE_DATA` | DROP | keep-alives as comments (serve/server.py:102, 9995) and progress data (server.py:10953) | server | 0 | exact | small | upstream chose comments on purpose |
| `TP_PREFILL_OWNROWS` | DROP | no | none: two GPUs | 0 | exact | large | one GPU here |

## Class E branches

| Branch | Verdict | Switch | Reason |
|---|---|---|---|
| `perf-expert-gfx11-0245` | OTHER AGENT | EXPERT_GFX11 | with another agent (reopen/iq3-down-sub8 field) |
| `upstream-pr-10c-expert-gfx11` | OTHER AGENT | EXPERT_GFX11 | same content |
| `perf-ring2-0247` | DROP | FS_RING_INPUT, _PACE, _STATS | closed (T-2472); ring work is in the fork diff |
| `hybrid-copy-lane-0246` | OTHER AGENT | COPY_LANE | a preset over LOOKUP_SKIP, drop-tail, DRAFT_VFILE and SUFFIX_KEEP; the first three are in the fork or on perf/hybrids-0248. SUFFIX_KEEP is ported here |
| `hybrid-route-memory-0246` | OTHER AGENT | ROUTE_MEM | a second witness for the Foresight ring (FS_RING), which is in the fork diff; Flash-Next only, never compiled |
| `perf-draft-virtualfile-0245` | OTHER AGENT | DRAFT_VFILE | +1255 lines; already on perf/hybrids-0248 |
| `perf-drafter-0245` | DROP | --draft dmtp | +601; closed on Qwen4 |
| `perf-ideas-draft-0245` | PORTED | SUFFIX_KEEP, MMVF_ROWS_EXACT | ported from the up/ branches |
| `up/suffix-keep` | PORTED | SUFFIX_KEEP | 5e35ce906 |
| `up/mmvf-rows-exact` | PORTED | MMVF_ROWS_EXACT | 7365b4d1e |
| `perf-ideas-kernels-0245` | PORTED | L2_PF on HIP | older form of the next row; MMVQ_ONE_PASS is class D |
| `up/l2-readahead-hip` | PORTED | L2_PF on HIP | 6280c493a |
| `up/gfx11-dpp-sums` | OPEN | HIP_GFX11_DPP (build option) | +332, never measured; overlaps with reopen/dpp-shfl, test that first |
| `up/ple-window-only` | PORTED | PLE_WINDOW_ONLY | c91a0c3ba |
| `up/pcie-skip-empty` | DROP | PCIE_SKIP_EMPTY | changes text for an unknown reason; disturbed run -2.7 % |
| `up/wmma-small-t` | DROP | WMMA_SMALL_T | never engaged (T-2452) |
| `perf-kernels-0245` | DROP | WMMA_SMALL_T, GDN_REC_XOR, ATTN_PRE75_F16, PF_CVEC_FUSE_TOK | GDN_REC_XOR is in the current kern/gdnxor test; the rest is not reached |
| `perf-ideas-memory-0245` | PORTED | FORK_CKPT, ARENA_LOCK_FIRST, PCIE_RECALIB | FORK_CKPT ported (8e83418d6). The other two stay OPEN: Flash-Next only, about +180 lines each |
| `archive/2026-12-31/idea-mem-before-fixes` | DROP | same three | older copy |
| `port/positives-attn-page-prefetch` | DROP | ATTN_PAGE_PREFETCH | inert with ATTN_V3=1 |
| `port/positives-launch-fusion` | DROP | DECODE_FUSE_INJECT_NORM | one-token graph decode only |
| `dev-r-slab-weighted-tier` | DROP | TIER_READ_WEIGHT | see above |
| `upstream-pr-9a-head-q4` | OTHER AGENT | HEAD_Q4 | closed PR |
| `upstream-pr-9f-hip-dpp-shfl` | OTHER AGENT | HIP_DPP_SHFL | reopen/dpp-shfl |
| `upstream-pr-9g-spill-stream` | OTHER AGENT | SPILL_STREAM | closed PR |
| `tx-k-r12` | PORTED | RDNA_UNR | 26bcc2b7d |
| `tx-k-r15` | DROP | NH_TILE | see above |
| `tx-q3k` | DROP | RDNA_Q3K | only dense Q3_K tensors; none known in the served packs |
| `q20-audit` | DROP | RDNA_Q3K | same |
| `dm-disp` | DROP | PF_DISPATCH | ceiling 0-1.5 % of prompt time |
| `dm-policy` | OTHER AGENT | REQUEST_ECAP, WINDOW_POLICY | ECAP with another agent; WINDOW_POLICY dropped above |
| `dm-quant` | DROP | hybrid pack builder | makes a new, lossy pack; not an engine switch |
| `tx-b4-telemetry` | DROP | TELEMETRY | observation only |
| `port/v0227-qwen4` | DROP | NAN_CTX, NAN_RESTART, SPEC_ADAPT_MTP | robustness not wired; SPEC_ADAPT_MTP needs SPEC_ADAPT, which upstream lacks |
| `port/v0227-quality` | DROP | HOT_OVERLAY | not wired |
| `dev24` | DROP | NH_DYNQ, NH_XLDS | +0.2 to +0.7 %; XLDS impossible on this card |
| `dev24-iq3-all` | DROP | CPU_Q4REPACK, RESIDENT_CLEAN, PROFILE_PRIOR, GPU_NT_LOADS | no gain; its COST_GUARD is with another agent |
| `dev-v0229-probe` | DROP | DQ_Q8_PADLD, Q4_GU_* | dropped / inert; the probe fix is upstream |

## Class B

| Feature | Verdict | Known | Reason |
|---|---|---|---|
| `STRATA_DENSE_MMQ` | DROP | lossy, 32K prompt +31.6 % (T-2312) | upstream removed these kernels on purpose: clean room and owner decision, not a port |
| `STRATA_ADAPT_COST_GUARD` | OTHER AGENT | IQ3_S without the arena | reopen/cost-guard |
| `STRATA_INK_LOOKUP` | PORTED | edit +17.3 % with a 16 % control spread (T-2335) | f5e7ae3d3 |
| `Launcher default --lookup-max-t 16` | CONFIG TEST | edit +14.5 % (T-2443) | no code needed; 0.2.48 picks 0 on RX 7000 on purpose (program/generate.cpp:6856) |
| `STRATA_Q36_FUSED_W11` | DROP | lossy, +7.3 / +4.4 % prompt (T-2307) | measured against an old default; by-hand port, needs token forcing |
| `STRATA_MTP_LOOKUP_HOLD` | DROP | edit +1.7 % in a disturbed run | below the noise; partly superseded by MTP_LOOKUP_SKIP in the fork |

## Unsure

- None of the eight ports has been compiled. A compile error in the HIP build is possible, above all in `q36_engine.cu` and `rdna_mmvq.cu`.
- The Qwen3.6 ceiling assumes that reading the K/V cache limits decode at 32K (114 tok/s short against 46-47 at 32K, T-2216 and T-2320). No profile of that decode exists.
- `RDNA_UNR`: the microbenchmark is from the old code; the kernels changed since. Repeat it with `rdna_unr_parity --time` before any engine run.
- `ROUTE_MEM` and `COPY_LANE` were judged from their commit messages, not from the code.
- Port sizes marked "est.", "small", "medium" and "large" are guesses. So are the ceilings of switches without a ledger id.
- `POOL_MICRO_Q2FMA2` and `POOL_MICRO_SWIGLU` were measured after all, so the source list needs a correction.
