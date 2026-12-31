# Ranked proposals for pancake (2026-12-25)

Gains quoted are the source authors' numbers unless marked "ours". None was measured on the current tree.

| # | Proposal | Source | Claimed gain | Effort | First step |
|---|---|---|---|---|---|
| 1 | **Coded** (`STRATA_NH_Q4K`, on by default): Qwen4 Q4_K down on the fused gfx11 prompt kernel | android-imdad/Carnelian `3f5d75803` | ours: prefill +40% to +48% (4K-32K), decode unchanged | done, not merged | answer-quality check |
| 2 | **Tested, not adopted**: `STRATA_MTP_CONF_TAU=0.3 / 0.5` | our old `DROP_TAIL` recipe | ours, current tree: no gain beyond noise | - | - |
| 3 | (withdrawn) `STRATA_Q4_PF_I8=1` | nmrugg/Strata `4a1918068` | the switch belongs to the standalone q4lite engine; the served `strata` binary does not contain it | not a setting | none unless we switch engines |
| 4 | Qwen4: conversation state checkpoints | llama.cpp, ik_llama.cpp | avoids re-reading a 32K prompt on branches (about 8 s, derived) | medium | count resets in a real agent session |
| 5 | Small HIP decode kernels | Alon-W/Strata | 0.1-0.2 ms per window | small | one by one |
| 6 | **Tested, not adopted**: prompt chunk 3072/4096/16384, `SELECT_SIMT=2` | w00ch3a/Strata | ours: 3072 and 4096 lose 4-7% at 32K; 16384 gains 8% at 16K but loses 5% decode; SIMT2 no change | - | - |
| 7 | Block drafter (DFlash2 / DMTP) | Tencent, community | better acceptance; costs VRAM | large | offline acceptance replay |
| 8 | Zen3 CPU expert rows (IQ3_S, IQ2_S, IQ4_NL) | qwertie/Strataq `b5060a89f` | 10-15% per expert, one thread; engine speed within noise | small | only for IQ-quantized packs, not our Qwen4 |

## From the collector's commit list

Run 0008 (2026-12-24): about 34,000 commit rows from 376 forks. Filter: dated 2026-12-01 or later, message contains a number, a hardware term (gfx11, RDNA3, HIP, ROCm, AVX2, CPU experts) and a speed term: 319 distinct subjects. I read the titles of the 38 RDNA3/CPU ones and a few full messages, not every commit.

- New against the earlier reports: item 8 above (item 3 was withdrawn).
- pengin0503/strata-RX7800XT (gfx1101, a close relative of our card): many claims, mostly on its own KFD runtime path. `40e91c5c0` claims 100% VRAM residency for Qwen4 (+46.9% decode on a 16 GB card); the changed files are mostly Glimmer and KFD, so what it does for Qwen4 is unchecked.
- xxPetrouchkaxx `fb7e5235e` (chunked GDN on gfx11 WMMA): a chunked GDN WMMA scan exists in the q4lite engine (`engine/src/q4lite/q4_gdn_wmma.cu`); whether the served engine needs it is unchecked. Not proposed.

## CPU work (not started)

E1 pool cost per call, E2 CPU/GPU split on Flash-Next, E6a CPU prefill share on Qwen4. No new code needed. Details: `cpu-role-2026-12-24.md`.

## Settings screen on Qwen4 (2026-12-25, RX 7900 XT, one run per arm)

31 variants against the base setup, prefill at 4K/16K/32K and one 600-token decode. Only the `Q4_K` down kernel is a clear gain (repeated: 3198/3742/3880 tok/s with it off, against 4732/5233/5591 on). Tried with no gain beyond about 2%: `SELECT_TWO_PASS`, `ATTN_PRE75`, `QSA_ROWS`, `QSA_FUSE_NR`, `QSA_FUSE_GATE`, `PREFILL_CPU_SHARE=auto`, `PF_BK64`, `PF_PAD`, `PF_ALIAS`, `PF_FEWROWS`, `PF_FUSE_COMBINE_WRITE`, `PF_FUSE_INJECT`, `PF_GDN_INLINE`, `PF_GDN_DOUBLE_STAGE`, `PF_HC_REGION`, `PF_SMALL`, `PF_TERMINAL_PRUNE`, `PREFILL_BORROW`, `ADAPT_FETCH=2`, `ADAPT_OVERLAP`, `PCIE_BALANCE`, `POOL_DEP`, min-p 0.3, draft length 3 (decode -6%) and 6. Prompt lookup off showed +3% decode in one run; not confirmed.
