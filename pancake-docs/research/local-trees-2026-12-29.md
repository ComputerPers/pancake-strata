# Local trees: what never reached fork main, and what was never tested

Date: 2026-12-29. Question: do the old local trees hold features with a good result that never reached main, or features that were
never tested? Read only; nothing in those trees was changed. No GPU test was run for this note.

T-NNNN are rows of `TEST_LEDGER.md`. Rows T-2451 to T-2466 exist only on the branch `ledger-night-2026-12-13`, not on this one.
All speeds are from an RX 7900 XT (gfx1100) unless a line says otherwise.

## Answer

- **Four features had a gain or an unconfirmed gain and were in no current tree. One more was on by default in our old main and never
  measured alone.** All five are now on the branch `perf-recovered-0245`, off by default. It builds and its host tests pass. No GPU
  test has run on this base yet.
- **The largest is the small prompt tiles: +14 % prompt speed on Qwen4 in two runs.** Our old main ran them without a switch, so the
  list of lost switches (`lost-in-port-2026-12-24.md`) did not show them.
- One more positive, for Qwen3.6, was left out; the reason is in its section.
- 75 other switches have no usable measurement. Most have a written estimate under 2 % or need data we do not have.
- 342 switches were measured with no gain worth keeping, or were left out for a written reason. They stay out.

## What was searched

| Source | Amount |
|---|---|
| Git trees and worktrees | 88, of which 55 were checked for uncommitted changes; no stashes |
| Exported source trees without git | about 36, plus 1 installed package |
| Git bundles | 517, with 5,338 heads; 11 heads were in no local repository |
| Unique commits at branch, tag and bundle heads | 603 |
| Files compared with the git objects | 209,605; 1,224 had no object |
| Box result files | 5,731 |

- 1,192 of the 1,224 files are the installed package, whose port repository was not in the comparison. The other 32 are test variants,
  bench specs, one pilot port and a patch that upstream now has (#8738). None holds a feature that is missing elsewhere.
- Uncommitted changes in git trees: bench specs, one test driver, README edits and line endings.
- 45 commits are on no remote branch or tag that was checked. Their switches are in the counts below.

**Method and its limits.** A switch counts when the source reads its quoted name or the build has an option of that name, and no old
upstream tag had it. The class comes from the ledger, the LEADS registers, the 2026-12 port audit and the stored box results. Where a
switch was measured only as part of a family, it has the family's verdict. Features without a switch were searched by comparing GPU
kernel names only, so a change inside an existing function can still be missing here.

## Counts

820 switches of ours were never in an old upstream tag. 576 are in trees of v0.2.x layout, 244 only in the older layout.

| Class | v0.2.x layout | Older layout | Total |
|---|---|---|---|
| In upstream today | 6 | 0 | 6 |
| Only in fork main | 21 | 0 | 21 |
| Only on a branch of this week | 11 | 0 | 11 |
| Gain or unconfirmed gain, missing, now ported | 4 | 0 | 4 |
| Gain, missing, not ported | 1 | 0 | 1 |
| Upstream or another branch has the same, or flat on 0.2.41 | 11 | 2 | 13 |
| No usable measurement (one of them ported) | 64 | 12 | 76 |
| Measured without a gain to keep, or left out for a written reason | 189 | 153 | 342 |
| Old NVIDIA head kernels, see below | 0 | 2 | 2 |
| Server switches (no engine speed) | 65 | 0 | 65 |
| Sub-settings, tools, diagnostics, test hooks | 204 | 75 | 279 |

In upstream today: `DQ_FAST`, `HIP_WAVE32_KERNELS`, `KV_HOST_LAZY`, `KV_HOST_SHRINK`, `ROPE_TABLE_SKIP`, `SUPERSEDE_DEBUG`.

## Ported to `perf-recovered-0245`

Base: upstream v0.2.46. One commit per feature, all off by default.

| Switch | Model | Exact? | Evidence, on older versions | State |
|---|---|---|---|---|
| `STRATA_PF_BK64_SMALL_TILES=1` | Qwen4 | same bits expected from 512 rows up; below that a new path | prompts +13.9 / +13.7 / +14.3 % at 3K / 10K / 64K (T-2462, n=3); second run +12.5 / +14.3 / +14.0 %, muddy at 3K; token forcing PASS | builds; parity test not run |
| `STRATA_PF_DIRECT_Q=1` | Qwen4 | same bits expected | never measured alone; a related change gave nothing (T-2370) | builds; parity test not run |
| `STRATA_INK_DEC_FUSE=31` | Inkling-2-Mini | same bits (T-2245) | v0.2.41, two runs: decode +5.2 % at 4K, +4.2 % at 32K; v0.2.27: +5.0 / +4.3 % (T-2278) | builds; host test passes |
| `STRATA_ADAPT_COST_GUARD=1` | Flash-Next IQ3_S, experts resident in RAM | moves experts only | decode +33 / +70 / +34 % (T-2058, one start an arm, drift 8 to 22 %); nothing with the arena (T-2121) | builds; host test passes |
| `STRATA_INK_LOOKUP=4` | Inkling-2-Mini | drafts are checked | edit +17 % against a control spread of 16 %; 4K / 32K -0.9 / -3.1 % (T-2335, n=2) | builds; host test passes |

- The tile gain was measured without `STRATA_RDNA23=1`, which the tuned Qwen4 set has now. It can be smaller today.
- The cost guard may not be needed any more: upstream now applies swaps without waiting, but only from page-locked memory.
- `STRATA_INK_GQA_SHARED` in fork main changes the same attention code as `STRATA_INK_DEC_FUSE`. The merge has to pick one per layer.
- Sources: moro-mugi (#8433) and AlligatorDan for the tiles, AlligatorDan for the direct Q8_0 product.

### Tests

`pancake-docs/scripts/recovered_ab.py` on that branch. Each speed test starts every arm twice and throws away the first pass of each
start. It has not run against a server yet.

```
python recovered_ab.py unit BUILD_DIR                                    # kernel parity, run this first
python recovered_ab.py speed tiles  QWEN4.json      OUT --exe ENGINE     # small tiles and direct Q8_0
python recovered_ab.py kl    tiles  QWEN4.json      OUT --exe ENGINE
python recovered_ab.py inkparity MODEL.strata       OUT --exe INKLING    # layer hashes for each fusion
python recovered_ab.py inkspeed  MODEL.strata       OUT --exe INKLING
python recovered_ab.py speed guard   FLASH_IQ3.json OUT --exe ENGINE     # needs --resident-experts
python recovered_ab.py speed inklook INKLING.json   OUT --exe INKLING
python recovered_ab.py speed turns   QWEN4.json     OUT --exe ENGINE     # upstream switch, see below
python recovered_ab.py speed tail    FLASH_IQ2.json OUT --exe ENGINE     # upstream switch, see below
```

## Settings that need only a test

Upstream has these. Our old results were good, and nobody has measured them on the current base.

| Setting | Old result |
|---|---|
| `STRATA_CACHE_MESSAGE_BOUNDARY=1` | Our own version, `MSG_CKPT_TAIL`, cut prompt time by 37 % on turns that reuse the conversation (T-1747) and read 36 % fewer tokens (T-1729). A park took 80 ms instead of 42 |
| `STRATA_ROUTE_TAIL_SKIP=7` on Flash-Next IQ2_XS, lossy | edit +11.5 %, short +3.9 % (T-2206); task gate and token forcing PASS (T-2157, T-2231) |
| `STRATA_ROUTE_TAIL_SKIP=4` on Flash-Next IQ2_XS, lossy | edit +28.6 %, short +12.4 %; task gate PASS, token forcing inconclusive |
| `--mtp-draft-vocab` | T-1720, one run |

## A gain, but not ported

`STRATA_Q36_FUSED_W11` (Qwen3.6): +7.3 / +4.4 %, measured against a prompt route that is no longer the default.

The dense prompt kernels taken from llama.cpp are not a lost switch: upstream removed them on purpose in v0.2.16. Bringing them back is
the owner's decision.

## Gains that are gone or covered

| Switch | Today |
|---|---|
| `KV_FP8_BUILD` (the "nofp8" build) | Flat on 0.2.41: code 186.4 against 185.3 tok/s, 16K prompt 3,738 against 3,743 |
| `MTP_DROP_TAIL` | Flat on 0.2.41: 185.8 against 186.8 tok/s. It is on `perf-droptail-0245` |
| `Q36_PF_GROUPED`, `Q36_REQUANT_DOWN` | No effect on 0.2.41: the Ornith layers already use the int8 kernels |
| `DRAFT_PROBE_FULL` | Always on upstream |
| `DRAFT_GUESS_NO1` | Not upstream (corrected 2026-12-31); alone it changed nothing (T-2416) |
| `CACHE_DIVERGE` | Same idea as `STRATA_FORK_CKPT` on `perf-ideas-memory-0245` |
| `PF_TILESEL` | Same gain as the small tiles |
| `SUFFIX_INDEX_FILE` | Edit +18.9 % came from repeated prompts (T-823); replaying a real session gave no reliable gain (T-962) |
| `HIPBLASLT_AUTOTUNE` | +17 % only where no tuning table exists (T-2100); dropped after T-2127 |
| Route budget, stand-ins | Edit +5 to +7 % (T-901), closed: 7 to 8 % of the top tokens changed |
| `Q5K_HEAD`, `MTP_PROXY` | On by default in the oldest line. Measured on an RTX 3060 only: draft pick 0.113 against 0.179 ms (T-547). The draft step is a small part of a window, so 1 to 2 % at most |

## No usable measurement, not ported

Update 2026-12-31: each one is judged against 0.2.48 in `old-untested-2026-12-31.md`.

A run that did nothing, crashed or drifted too much counts as no measurement.

- **GPU kernels:** `NH_TILE`, `RDNA_UNR` (microbenchmark +6 to +61 %, the full run was spoiled, T-2208), `RDNA_Q40`, `MMVQ_WAVE_ROWS`,
  `ATTN_WINDOW`, `ATTN_WMMA_ROWS`, `ATTN_PAGE_PREFETCH`, `BFLA_SPARSE`, `DECODE_FUSE_INJECT_NORM`, `FUSE_DENSE_MMVQ`, `GRAPH_LINEAR`,
  `GDN_SNAP_IN_CHUNK`, `GDN_WMMA_PREFILL`, `EXP9_GU`, `Q8P_GRID`, `Q2_LEGACY`, `Q4_GU_IQ4XS`, `Q4_GU_RPW`, `Q4_SWIGLU_NOH`,
  `PF_COPY_BATCH`, `PF_AHEAD_DEPTH`, `PF_W16_RESERVE_MIB`, `PLE_PIPE`
- **CPU experts:** `CPU_GRID_GPR`, `CPU_UNROLL_HINTS`, `CPU_IQ3S_MULTIROW` (corrected 2026-12-31: `POOL_MICRO_Q2FMA2` -3.0 %, T-913, and `POOL_MICRO_SWIGLU` -7.9 %, T-914, had been measured)
- **Drafting:** `DF2_GEMM_WMMA`, `DF2_HEAD_Q6P`, `DF2_SELQ_REUSE`, `DF2_TOPK_REG`, `DRAFT_ROUTE_MTP_MIN`, `DRAFT_UFAC`, `HEAD_SHORTLIST`,
  `Q36_SPEC_SAMPLE`, `MTP_ZC_INSTALLS`, `THINK_PROBE`, `REQUEST_ECAP`
- **Expert tier and RAM:** `HOT_OVERLAY`, `LOOKAHEAD_WEIGHTS`, `SHADOW_MISS`, `PERSIST_LAYER`, `DOMAIN_PROFILES`, `SEED_HOLD`,
  `SWAP_BUDGET_RESIDENCY`, `TIER_MISS_FILE`, `TIER_READ_WEIGHT`, `IDLE_ADAPT_DRAIN`, `IC_WARM_DEFER`, `WINDOW_POLICY`, `PSI_SHED`,
  `HIP_VRAM_ELASTIC`, `RESIDENT_COMMIT_THREADS`, `FREE_SETTLE_MS`, `ROUTE_PRIOR_AUTO`, `ROUTE_PRIOR_DEPTH`, `ROUTE_PRIOR_KEEP`
- **Conversation cache:** `CKPT_STRIDE`, `CLASS_POLICY` (did nothing in the replay, T-1729), `CONV_ROUTE`, `CONV_BUDGET`, `PARK_TTL_S`,
  `SESSION_KEEP_ROOT`, `SESSION_TWO_PASS`, `SNAPSHOT_PIN`, `SNAP_STATE_F16_DISK`
- **Server, grammar, two GPUs:** `GRAMMAR_EXT`, `EXTERNALIZE_TOKENS`, `EDIT_OLDSTRING_CHECK`, `TEST_BEFORE_DONE`, `SIDE_QUERY_ONESHOT`,
  `TOOLSEARCH_PASSTHROUGH`, `KEEPALIVE_DATA`, `TP_PREFILL_OWNROWS`

If more are wanted, start with `RDNA_UNR`: it is the only one with a measured kernel gain on this card.

The 65 server switches (tool output trimming, early tool calls, prompt memo, reading the prompt while the user types and others) were
not judged. They change behaviour, not engine speed, and need their own review.

## Results found on the box but not in the ledger

From 2026-12-13, Qwen4 unless noted.

| Card | Result |
|---|---|
| Small tiles, second run | +12.5 / +14.3 / +14.0 % at 3K / 10K / 64K; null 9.1 / 4.6 / 4.8 % |
| `Q4_OPT`, `WMMA_GEMM=auto` | no gain |
| `VERIFY_ECAP` | edit -4.3 % |
| `VERIFY_DEFER_CPU` | edit -9 to -19 % |
| `EXPERT_GFX11`, `EXPDEC`, `MMVF_EXACT78` | flat |
| `TIER_READ_WEIGHT` | no result: the log line that proves the switch ran is missing |
| `INK_SYNC_H2D` (Inkling) | flat, -0.1 to -0.4 % (n=2) |

## Corrections to other notes

- `lost-in-port-2026-12-24.md` says `MSG_CKPT_TAIL` has no measured number. It has two (T-1729, T-1747). The note also misses the
  small tiles and the direct Q8_0 product.
- The guard ledger on `perf-guard` lists as missing: `qwen4-nofp8-build` and `mtp-drop-tail`, both flat on 0.2.41, and
  `q36-pf-grouped`, which upstream covers. `ink-dec-fuse` is now on `perf-recovered-0245`.
- Merge or copy ledger rows T-2451 to T-2466 from `ledger-night-2026-12-13`; notes on other branches cite them.
