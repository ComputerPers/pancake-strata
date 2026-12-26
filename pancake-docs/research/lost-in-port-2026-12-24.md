# What the port to upstream v0.2.41 lost, and what to restore

Date: 2026-12-24. Old tree: tag `main-before-port-2026-12-24` (our patches on upstream `3c18849d1ec6`). New: `ours/main` (`d6d8ae913`). Upstream: `origin/main` (`b931c3063`). Repository: `<repo>/` (read only; nothing changed, nothing built, nothing benchmarked, GPU not used).

Ledger ids (T-NNNN) refer to `TEST_LEDGER.md` of the old tag. All measurements are from the RX 7900 XT (gfx1100), and all were taken on an OLDER base (v0.2.23 to v0.2.29). **None of them is verified on v0.2.41.** Every batch needs an A/B on the new base before it is kept.

"Patch applies" means a per-file 3-way merge in scratch (base `3c18849d1ec6`, ours `ours/main`, theirs old tag). A clean merge does not prove that it compiles or behaves.

Already ported: `STRATA_PROMPT_TAIL`, `ADAPT_KMISS`, `ADAPT_SWAPS_AUTO`, `GDN_AB_HIP`, `Q6_PACKED_MIN_COLS`, `--grammar`. Being restored by another agent (not repeated here): branch `restore-install-tiers` in `<repo>/`, commits `3c4c38be4` (install tiers, Qwen4 only) and `64f62db31` (Qwen4 101-row hipBLASLt table, +31.5 / +30.6 % 3K / 10K prefill, n=3, T-2288).

**Correct this in that branch:** its `install-tiers.json` says the nofp8 build is "already the dev code default on gfx1100" / "nofp8 build default". That is false on the new base until batch 1 is merged.

**Owner decision to confirm:** on 2026-12-23 the owner said not to port the Inkling and Qwen3.6 items. Batches 3 and 4 assume that "bring back as much as possible" replaces that.

## Summary

| Batch | What | Model | Exact? | Best measured gain (old base) | Patch | Verdict |
|---|---|---|---|---|---|---|
| 1 | nofp8 build | Qwen4 | exact | short +18.8 %, edit +28.7 % | clean | restore, keep only if A/B shows gain |
| 2 | MTP DROP_TAIL (+ launcher default) | Qwen4 | exact | edit +10 % to +28 % | hand port, small | restore |
| 3 | q36 prompt kernels | Qwen3.6, Ornith | lossy opt-in | prefill +25 to +61 %; Ornith x14 to x19 | clean | restore after confirmation |
| 4 | Inkling HIP stack | Inkling-2-Mini | mixed | prefill +75 to +87 % | clean | restore after confirmation |
| 5 | Real fixes (THP arena, 5.10, stdin lock) | Flash-Next, server | exact | fixes, no speed | small hand port | restore |
| 6 | VERIFY_ECAP / DEFER | Flash-Next | lossy | edit +14 to +44 % | heavy conflicts | restore last, Q2_0 first |

Order: Qwen4 first, then exact before lossy, then effort. Batch 5 is cheap and independent; it can go at any point.

## Batch 1. Qwen4 nofp8 build (STRATA_KV_FP8_BUILD)

- What: build option, AUTO leaves the fp8 KV code out of the HIP q4_lite build on gfx1100/1101/1102.
- Gain: short decode +18.8 %, edit +28.7 %, prefill flat (T-2280, n=3). Also +22.4 % / +27.3 % (T-2316, AM4 entry).
- Exactness: parity 4 of 25 requests differ against a null of 5 of 25 (T-2305).
- Old commits: `6701d891b`, `7b99c0921`. Files: `engine/cmake/strata_kv_fp8.cmake` (+ its test), a hunk in `strata_geometry.cmake`, a message hunk in `q4_mixers_fn.cu`. About +132 -3.
- Patch: no conflicts.
- Upstream: v0.2.41 still has an unconditional `add_compile_definitions(STRATA_KV_FP8=1)` (`strata_geometry.cmake`, about line 93; upstream `7e94c3e0c7`, `5c5b93a0b2`). Not an equivalent, not dropped.
- **Warning:** the new base with `STRATA_RDNA23=1` already decodes long T=0 at 212.5 tok/s against 206.8 for the old production setup. The gain may be partly or wholly gone. A/B two builds before keeping it.
- Effort: low. Verdict: **restore**, conditional on the A/B.

## Batch 2. Qwen4 MTP DROP_TAIL

- What: `STRATA_MTP_DROP_TAIL=1` does not count the low-confidence last draft token in the MTP chain. Used with `STRATA_MTP_MIN_CUM_P=0.3`. Only acts in the host loop (min_p > 0 or tau > 0).
- Gain: edit +10.0 %, short +8.4 % (T-2433, n=6; confirmed on the port build +10.3 % / +10.3 %, T-2435, n=5/6, without the slow start). With lookup 16 against no lookup flags: edit +28.0 % (T-2441, n=4), +17.2 % (T-2443, n=6), +33.9 % with the recipe env (T-2439, n=6). Short about -1 % in the lookup comparisons. DROP_TAIL without lookup windows gave nothing in that setup.
- Exactness: drafts are verified; token forcing passed (T-2438).
- Old commits: `fa54cdc873`, `5a08e15c8`.
- Patch: `mtp.cpp` has 7 conflicts for the whole old patch, so port the about 10 lines by hand. `MIN_CUM_P` already has an upstream equivalent (`STRATA_MTP_CONF_TAU`, `window_rule.hpp`, `mtp_continue_draft`). DROP_TAIL does not.
- The served config already passes `--lookup-max-t 16 --lookup-sizes 10,12,16` and does not set DROP_TAIL, so this is a possible gain over the old production setup too.
- Optional second commit: the old launcher default for gfx1100 (`qwen4_kind.lookup_dt_plan`, `qwen4_family.LOOKUP_DT_*`, about 80 lines of Python) added both lookup 16 and DROP_TAIL to fresh configs. Upstream's `kqp_default.lookup_args` is CUDA only, so HIP has no replacement.
- Effort: low. Verdict: **restore**.

## Batch 3. Qwen3.6 UD-Q4_K_XL and Ornith-1.5-35B (all lossy, default off)

| Switch | Measured | Loss |
|---|---|---|
| `STRATA_Q36_ATT_GROUPED` + `Q36_FA` + `Q36_FA_HEAVY_FIRST` | 32K / 64K prefill +25.3 % / +60.8 % (n=3, T-2312); short decode +6.2 % (T-2320) | KL 0.0022 (T-2268, T-2313) |
| `STRATA_Q36_FA_FAST` | +1.8 % / +3.0 % over FA (n=3, T-2314) | exact against FA |
| `STRATA_Q36_PF_GROUPED` (Ornith) | 16K prefill x13.98 (T-2269; one-run comparison) | KL 0.0082, decode after the read x0.919 |
| `STRATA_Q36_REQUANT_DOWN` + FA (Ornith) | 16K prefill x18.84 (T-2269; one-run) | KL 0.0058, decode after the read x0.881 |

- The Ornith factors are against a default where 130 of 256 experts per layer are in VRAM and the CPU pool does about 94 % of the prefill (about 82 tok/s, T-2200). `q36_engine.cu` is unchanged upstream, so this is probably still true.
- Task gate: Qwen3.6 FA + dense PASS (T-2321, 600 ref, 300 arm). Ornith has none; its switches shipped as owner override.
- Old files: `q36_engine.cu`, `q36_prompt_route.hpp`, `q36_requant.hpp`, `causal_order.hpp`. +553 -10.
- Patch: **clean**; upstream has not touched these files. Effort: low.
- Upstream: no WMMA flash attention or grouped route for q36.
- `FA_LAZY`: not restoring (dropped by us).
- Optional, separate commit: `STRATA_Q36_FUSED_W11` (`moe_fused_iq.cu`): prefill +7.3 % / +4.4 % at 32K / 64K (n=3, T-2307), KL 0.0018. 4 conflicts. Effort medium. Worth it only if Qwen3.6 is used often.
- Verdict: **restore** (after the confirmation above).

## Batch 4. Inkling-2-Mini HIP

| Switch | Measured | Class |
|---|---|---|
| `STRATA_INK_DEC_FUSE=31` | decode +5.0 % / +4.3 % (screen, n=2, T-2278) | exact (T-2245) |
| `STRATA_INK_GFX11_FAST=1` | prefill +68.7 / +81.9 / +87.4 % at 4K / 32K / 64K (n=3, T-2318) | lossy, KL 0.00235 |
| `STRATA_INK_GQA_SHARED` | decode +20.2 % at 32K (n=1 screen, T-2278) | lossy, KL 4.4e-4 |
| all together | prefill +74.5 / +86.6 %, decode +6.9 / +23.2 % at 4K / 32K (T-2343 to T-2345) | lossy-small |

- Task gate PASS for the FAST and GQA arms, on an older binary (T-2346).
- Old files: `engine/src/inkling2`, 17 files, +3169 -84. Patch: **clean**; upstream has not changed `inkling2/hip`. Effort: low to port, medium to verify.
- Upstream has `--turbo` tail skip for Inkling (`50487788a9`, `71c8110cb2`). That is a different feature. `MOE_I8` is already upstream.
- Left out (flat or unconfirmed): `SYNC_H2D`, `INK_VERIFY_ECAP`, `DF2_KV_COST`, `ROUTE_TRACE`, `Q8_TRUNK`, `Q8_UNEMBED`, `INK_LOOKUP` (+17 % edit with 16 % spread).
- Verdict: **restore** (after the confirmation above).

## Batch 5. Fixes for real problems

| Fix | Problem | State in v0.2.41 | Effort |
|---|---|---|---|
| Arena THP only when free 2 MiB blocks hold arena + 2 GiB (`a3b96f49a0`) | On this box systemd-oomd killed the load of a 33 GiB arena 13 starts in a row; with the fix 5 starts in a row loaded (commit message; measured on the older base) | **Missing.** `pinned.cu` still tests `free_huge_bytes() < bytes / 2` (#2126) | about 10 lines + test |
| Bug 5.10, client closes right after a JSON answer (`f80c97b8b7`) | Finished request counted and logged as "disconnected" | **Missing** (no `watch_lock`; `_json` does not retire the watcher before the write) | about 15 lines |
| Engine stdin writes under the write lock (part of `a34704feeb`) | A dead pipe on the VRAM and SAVE / RESTORE paths can surface as a server error; concurrent writes can interleave | **Partly upstream.** `_send` is locked; the writes near lines 1691 and 3793 of `server.py` are not | about 10 lines |

- The other half of `a34704feeb` (engine log limit, `log_guard.py`, 512 MiB): upstream rotates at 10 MB for Control starts (`runtime.py` `_rotate_log`). Not needed unless the service log grows.
- Verdict: **restore** all three. The THP fix matters only for Flash-Next.

Already upstream (nothing to do): PleReader hang on re-open; KV stream miss list bound (#10738); `ConversationCache::put` as one transaction (PR #5530); greedy rule for NaN and tiny temperature (`sampler_temperature_greedy`); `REASONING_WRAP_UP` for Qwen4.

## Batch 6. Flash-Next expert cap and deferral (lossy, default off)

| Switch | Quant | Measured | Task gate |
|---|---|---|---|
| `STRATA_VERIFY_ECAP=0` + `ECAP_MIN_ROWS=5` | Q2_0 | edit +27.6 % (T-2171, two bracketed runs) | PASS (T-2190) |
| `STRATA_VERIFY_ECAP=1` | Q2_0 | edit +13.7 % (T-2171) | PASS (T-2190) |
| `ECAP` | IQ2_XS | edit +44.2 % with +-45.6 % interval, not resolved (T-2174) | INCONCLUSIVE (T-2157) |
| `ECAP` | IQ3_S | dropped: history -4.7 points (T-2158, T-2242) | failed |
| `STRATA_VERIFY_DEFER_CPU` (+ `_TOP=2`) | Flash-Next | edit +8 to +17 % (T-1881); flat in one later run (T-1927) | none found |

- Qwen4: not applicable or not measured.
- Old files: `verify.cpp`, `verify.hpp`, `expert_source.cpp` and others (+915 -38). Conflicts: `verify.cpp` 19, `expert_source.cpp` 4, `verify.hpp` 1, and `generate.cpp` 39 for the whole old patch. **High effort**, a hand port.
- No upstream equivalent found.
- Verdict: **restore ECAP for Q2_0 only if Flash-Next is still used**; port DEFER only if ECAP is in and a new A/B justifies it.

## Settings or later work, not a code port

- **IQ3_S arena profile** (`pancake-iq3`): exact, short +46 %, edit +80 %, 32K decode +65 % against our resident stack (T-2047, one confirm pair, task gate PASS T-2072). It is `STRATA_RAM_KEEP_GIB` + `STRATA_ADAPT_OVERLAP`, both present upstream. It asked for at least 62 GiB RAM; this box reports 60.7 GiB.
- **Other pancake profiles** (`setup --profile ...`, `pancake_profile.py`): packaging only. Add after batches 3, 4 and 6, as non-Qwen4 tiers.
- **Flash-Next hipBLASLt table** (+21 to +30 % 64K prefill, T-2154, T-2033): upstream ships `gfx1100-hipblaslt-100500-rocm102.txt` with 73 rows; the grep comparison of its `bf16` / `f16` rows with ours showed no difference. **Already upstream as data.** Check in an engine log that it is the file loaded (the other upstream file, `...-100500.txt`, has different content).

## Dropped or replaced upstream

| Item | State |
|---|---|
| Draft policy probe fix (`STRATA_DRAFT_PROBE_FULL`, edit +9.4 to +27.6 %) | **Already upstream**, unconditional in `draft_policy.cpp` |
| Dense MMQ on HIP (`-DSTRATA_MMQ=ON`, `STRATA_DENSE_MMQ=1`) | **Dropped upstream on purpose** (zero-ggml work: `dad6ae9ae6`, `644d3ee1a0`, `7fc5638634`). The env name is still read, but the HIP kernels and the vendored ggml-cuda are gone. Measured with a reason to want it: 32K / 64K prefill +31.6 % / +17.7 % alone, +78 % / +111 % with FA (n=3, T-2312), lossy. **Not proposed**: high effort, re-adds third-party code against upstream. Owner may overrule. |
| `STRATA_MTP_MIN_CUM_P` | Replaced by `STRATA_MTP_CONF_TAU` (see batch 2 for DROP_TAIL) |
| Reasoning loop handling | Upstream has `reasoning_loop_recovery` (opt-in, thinking only) |

## Not restoring (no verified gain and no proven problem)

- Within noise or flat: `HIP_RAW_BUFFER_WEIGHTS` (+1.6 +-5.6 %), `GR_DOWN_PF=2`, `GR_UP_HIP`, `GR_DOWN_HIP`, `ROUTER_HIP`, `VERIFY_ASYNC_SAMPLE` (off-tests on the new base found no effect), `MTP_FUSE_PICK_HIP`, `RDNA_Q6K`, `DRAFT_GUESS_NO1`.
- Lossy and weak: `RDNA_MMVQ_WIDE`, `RDNA_MMVQ_WAVE`.
- No measured number: `EXPERT_GFX11`, `HEAD_Q4`, `SPILL_STREAM`, `SERVE_OWN_BUFFERS`, `FUSE_DENSE_MMVQ`, `RDNA_Q40`, `COMBINE_CPU`, `ROUTE_PUBLISH`, `WAIT_FUSE`, `ADAPT_COST_GUARD`, `ADAPT_COST_SHARE`, `ADAPT_PERSIST`, `LOOKAHEAD_GPU`, `PCIE_OFF`, `IDLE_ADAPT_DRAIN`, `CACHE_STATS`, `MMQ_TQ*`, `MMVF_*`, DPP shuffle family, other `DF2_*`, `DRAFT_*`, `MTP_DRAFT_VOCAB`, `SPEC_MIN_P`, `gfx1100-q4lite-hipblaslt-100500.txt`, small knowledge-base items.
- Server features, opt-in, no measured fix: `loop_guard.py` (off by default), `reasoning_budget_grace`, `status_page`, `tuned_flags`, `req_timeline`, gen-line cache, `TCP_NODELAY`, `TURN_LOG`, `AGENT_COUNTERS`, `SERVER_CPUS`, `MSG_CKPT_TAIL`, auto prefix pin.
- Fix of one of our own dropped switches: `DF2_KV_F16`.
- Name matches only, not real losses: `FILE_SEEK64`, `FILE_TELL64`, `VISION_FLAGS`, `SERVE_GATED`, `SERVE_NOTE`, `SERVE_IGNORED`, `GEN_KEYS`, `TOP_K_CAP`, `CONF`, `WINDOW`.

## Not verified

- No gain is verified on v0.2.41. Nothing was built or run.
- Whether batches 1, 3 and 4 compile on v0.2.41 (only textual merge was checked).
- Whether the engine picks the `-rocm102` table by itself on this box.
- `git log -S` / `-G` over upstream history failed on missing objects (partial clone). "Dropped upstream" rests on commit messages, current file contents and name searches, so a silent upstream removal of another item could be missed.
- The lost-name list was matched crudely. Items with a percentage were checked in the ledger; items without one were mostly not read one by one.
- Windows / sm_75 fixes (popcount) were not checked against v0.2.41.
- The IQ3_S profile's full argument list and its RAM need on a 60.7 GiB box.
