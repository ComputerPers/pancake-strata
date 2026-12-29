# Extended engine survey (2026-12-29)

Follows `engines-survey-2026-12-24.md` and `proposals-2026-12-25.md` and does not repeat their items. The engine list is in `engine-watchlist.md`.

Scope: ideas for RX 7900 XT (gfx1100), ROCm 10.2, Ryzen 9 5950X, 64 GB DDR4, Qwen4-35B-A3B and Qwen3.8-Flash-Next. Code claims were checked by reading `origin/main` (233fe3b3d, release 0.2.45). Nothing was built, run or benchmarked. "Claimed gain" is the source authors' number on their hardware. No group of the survey failed.

## Ranked ideas that held

The order is a judgement from expected value and effort, not a measurement.

| # | Idea | Claimed gain (theirs) | State in origin/main and caveat | Effort | First step |
|---|---|---|---|---|---|
| 1 | Draft index that survives across requests and conversations. [QEngine](https://raw.githubusercontent.com/bpx03/QEngine/main/docs/advanced.md) (MIT), [Kinetic](https://github.com/Veloresearch/kinetic/blob/main/docs/src/how-it-is-fast.md) (Apache-2.0) | QEngine, RTX 3090: Qwen4 repeated request 716 to 811 tok/s, changed request 710 to 735; Flash-Next 484 to 763 in one test | No cross-request index found; the suffix drafter is reset per request and a test asserts no leakage. Helps repeated text only; other texts showed no gain. Must be opt-in (privacy between users) | S-M | Replay recorded agent sessions offline and count extra accepted tokens |
| 2 | [MALL read-ahead](https://github.com/gufo-org/gufo/blob/main/.agents/skills/optimize-kernel/tricks/memory-and-mall.md): touch the next weights while the GPU is memory-idle (MIT) | gfx1151: shared expert read-ahead 26.84 to 26.46 ms/token; +6.5% AR together with the screened head | A next-layer prefetch exists for CUDA only (`STRATA_L2_PF`), not HIP. Their data also shows losses (5-12.5%) when DRAM is already busy | 2-4 days | HIP prototype A/B |
| 3 | [Continuous re-calibration of the CPU/PCIe miss split](https://github.com/Veloresearch/kinetic/blob/main/crates/kinetic-models/src/cuda/experts/offload.rs) with a live host-slowdown factor (Apache-2.0) | none isolated | A per-layer share rule exists and is on by default for discrete RDNA3, but serve stops calibrating after about 3 updates unless pure DMA wins. Not checked for the Qwen4 q4_lite path | S-M | Check which path Qwen4 uses |
| 4 | [Chained GDN state](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md): skip the full state store on most steps (MIT) | gfx1151: AR +1.4%, MTP +1.6%, DFlash2 +2.4% to +3.6% | Not present. Likely smaller on GDDR6 | 1-2 weeks | Time the state write share |
| 5 | [Screened output head](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md) from a low-bit sketch (MIT) | gfx1151: head 1,601 to 813 us (1 row); served gain only AR +2.9%, DFlash2 +0.6-1.6%, MTP +1.0-1.4% | Only Inkling CUDA and Nemochonk screen the head, not the Qwen HIP path. Failure probability at most 2^-50, not strictly exact. Costs about 180 MB VRAM | 1-2 weeks | Measure head time on the 7900 XT |
| 6 | [Verify grammar-forced spans](https://github.com/gufo-org/gufo/blob/main/.agents/skills/optimize-kernel/tricks/speculative-serving-tp.md) without a drafter (MIT) | gfx1151: tool calls +0% to +27% | Already listed in `grammar-engines-2026-12-24.md` (item 8), so not new. Upstream has only the engine half of the mask exchange; needs our local grammar guard | 2-4 days | Check that the server can report single-token states |
| 7 | [Draft trees for sampled requests](https://github.com/nace-ai/kapitsa/blob/main/docs/kflash.md), same text for the same seed (Apache-2.0) | M4 Pro, dense models: +9.6% (4B), +2.8% (27B). No MoE number | Trees are greedy only. Blocked on gfx1100 (see below) | M | Fix greedy trees first |
| 8 | [Per-depth calibration of drafter probabilities](https://github.com/nace-ai/kapitsa/blob/main/docs/kflash.md) with recovery of locked-out depths (Apache-2.0) | no isolated number; their DFlash2 q=0.7 was accepted 55% at depth 1, 38% at depth 4 | Partial forms exist (rank EMA, per-block calibration); no per-depth fit. Blocked on gfx1100 | M | Only after trees pay off |
| 9 | [NF12](https://github.com/dphnAI/sonar/pull/1796): lossless 12-bit storage of BF16 weights (package Apache-2.0; Sonar is AGPL-3.0, do not copy from it) | RTX PRO 6000: weights -24.4%, +4.4% to +17.8% tok/s | Little BF16 in our packs: about 9-70 MiB in the Unsloth/UD IQ4_XS files; about 1457 MiB in the GSQ IQ2_XS Flash-Next pack (saving about 360 MiB), where `STRATA_HC_Q8` is an alternative. No gfx1100 kernels listed | 2-4 weeks | Not worth it unless the GSQ pack is used |
| 10 | [Idle-time restore of parked conversations](https://github.com/local-llm-net/mullama/blob/main/docs/AGENTIC_PERFORMANCE.md) (MIT) | latency shaping only, no number | Not present. Weak value with one live slot | S-M | Measure restore latency first |
| 11 | [Prefill while the message is being typed](https://github.com/Veloresearch/kinetic/blob/main/docs/src/how-it-is-fast.md) (Apache-2.0) | first token 0.13 s against 10.95 s (22.6K tokens, RTX 3060 laptop) | No `/v1/prefill`; idle warmup of the remembered history exists. Needs a client that sends drafts | M | Low priority |

### Blocker found: draft trees on gfx1100

`STRATA_UBTREE=1` (DFlash2 tree verify) cannot be screened by an environment switch on gfx1100. Serve builds the tree, then calls `run_tree16` / `commit_tree16` for branched or longer trees, and those refuse unless the R9700 or Strix path is active; a non-OOM failure there would make serve exit. The CLI path is gated to R9700 on HIP. It needs a code change (route 8-node trees in serve to `run_tree` / `commit_tree` with the matching walk). Source gains: Kapitsa 3-6% on code, -5% to +3% on long agent turns; mlx-dspark +6% over chains (both Apple).

### Cheap setting checks left over from rejected ideas

These are settings that already exist. None was run.

- `STRATA_SSD_KEEPALIVE=10` (default 100 ms), if the local SSD sleeps as fast as the one Gufo measured.
- A shortlisted MTP draft head on gfx1100: install a `draft_vocab.bin` (`tools/draft_vocab.py`) or raise the VRAM reserve; the built-in prefix head is skipped silently when less than 1600 MiB is free at bind (read in code; that this is the cause locally is an inference).
- `--pcie-mode direct` against `kernel` with `--pcie-frac` above 0 (expected gain small at high expert hit rates).
- `STRATA_KQ256_ZEN3=1` (low-spill CPU kernels).

## Rejected or unverified

| Idea | Reason |
|---|---|
| UBTree screen as an env-only A/B (Kapitsa) | Cannot work on gfx1100, see the blocker above |
| DFlash2 context order after zero-accept rounds (mlx-dspark) | By reading the code, the newest token is always the block anchor in Strata; it cannot be hidden this way |
| Wider grids for hyper-connection mix at few rows (Kapitsa) | Metal grid retune on one Apple chip; Strata has its own RDNA3 and few-row variants; belongs with the HIP decode kernels in progress |
| MTP chain length by calibrated survival (Gufo) | Already done: per-bucket measured acceptance in `DraftPolicy::keep_draft`; cost rule on by default for discrete RDNA3 in q4_lite |
| `hipStreamQuery(nullptr)` after graph instantiate (Gufo) | Affects eager launches into blocking streams only; Strata's execution streams are non-blocking. Whether ROCm 10.2 has the fix was not determined |
| NVMe keep-warm read (Gufo) | Already present (`STRATA_SSD_KEEPALIVE`) |
| Replay record folding accepted tokens into GDN state (NInfer) | Strata already commits only accepted tokens without rollback; the remaining recompute is likely very small (not timed) |
| Next draft while state folding retires (NInfer) | Already present through asynchronous commit; NInfer's overlap does not apply with host-tiered experts |
| Fused GDN conv+preprocess prefill (LMDeploy) | Already present (`STRATA_GDN_CONVL2`) |
| Single-group router top-k (LightLLM) | Removes a grouped Triton path that Strata does not have |
| Check AVX2 kernels for register spills (ONNX Runtime) | Already done in Strata's low-spill kernels |
| PCIe-only miss handling (FreeToken) | Mechanism exists, and the sweep is already planned in `cpu-role-2026-12-24.md` |
| Offline replay of global LRU against the heat tier (FreeToken) | Replay tool exists (`terminal/tools/bench_eviction.py`); only an exact model of the heat tier is missing |
| Saved expert heat profile (Radiance fork) | Already present (`--expert-profile-save`) |
| Non-temporal loads for host experts (Radiance fork) | The reported loss combines two switches, so it cannot be assigned to this one |
| Compute missed experts in place from the pinned arena (LocalMind) | Already present (`--pcie-mode direct`) |
| Shortlisted MTP draft head as new work (LocalMind) | Already present as a setting (see the checks above) |

## Outside reference points

- [tandem.cpp](https://github.com/ewhacc/tandem.cpp) publishes RX 7900 XTX + 64 GB DDR4 (PCIe 3.0) results: Qwen4-35B UD-Q4_K_XL decode 123-214 tok/s by text type, Qwen3.8-Flash-Next IQ3_S with MTP 68.9 tok/s. Not reproduced.
- [Caldera](https://github.com/yassinsolim/caldera) 7900 XTX figures use another weight format and are not comparable with Q4 packs.

## What was not checked

- Nothing was run; no gain above is confirmed on our hardware.
- Sources were read as docs, READMEs, release notes and PR descriptions; few diffs, no full papers beyond what is cited. Some projects were judged from titles or listings only (Candle, MLC LLM, RustingStrata, several sweep entries).
- QEngine's long document was read only for its first 200k of 268k characters.
- NInfer's record layout, Strata's full miss-placement policy, the Qwen4 q4_lite path for items 1-3, and the serve-side grammar mask answerer were not checked.
- Radiance's upstream repository could not be opened.
- ExLlamaV3, KTransformers, vLLM, SGLang, TensorRT-LLM, MLX and llama.cpp were not re-surveyed; see the 2026-12-24 report.
- That oMLX ships tree verify was not confirmed.
