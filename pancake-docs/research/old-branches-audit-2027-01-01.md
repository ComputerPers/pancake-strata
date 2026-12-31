# Audit of the old branches: what never reached main

Date: 2027-01-01. Base: fork main dd89d2192 (upstream 0.2.48). Scope: the 120 old branches of our own that are not in main, 885 commits. The
question: is there code or an option with a gain that a port dropped? Every option name in those branches was looked up in the code that
main reads, in the ledger and in the old logs. Nothing was measured for this report. All figures are old ones, on older engine versions.

813 names have a verdict: 332 were measured without a gain, 316 are not options (test flags, macros), 70 were never really tested, 36 are in
main under another name, 26 are obsolete, 15 had a gain and were missing (the cost guard is listed twice), 13 are other people's work, 5 are unclear.

**Added later the same night.** (1) The owner ordered the rest ported too, also what is marked "not carried" or "other people's work" below,
except what measured slower or cannot act: see MOD_PLAN.md, STATE 2027-01-01 night. (2) This audit covered the 120 older branches only. The
branches of 2026-12-29 to 12-31 were compared afterwards; 17 switches existed only there and are being ported. That comparison looked at every
name in the code. A search for `getenv` alone had missed switches that are read through helper functions, and counting names in the docs had
hidden others.

## Had a gain and was missing

| Option | Old figure | What happens now |
| --- | --- | --- |
| `STRATA_Q36_PF_GROUPED`, `STRATA_Q36_REQUANT_DOWN` | Ornith 16K prompt x14 and x19, decode after the read x0.92 and x0.88, KL 0.0082 and 0.0058 (T-2269, T-2214) | Carried over, branch `port-q36-prompt-routes`, off by default |
| `STRATA_Q36_FUSED_W11` | Qwen3.6 prompt +7.3 % at 32K, +4.4 % at 64K, KL 0.0018 (T-2307) | Carried over, same branch, off by default |
| `STRATA_Q36_EXPERTS_USED` | Qwen3.6 decode +18 % at 6 of 8 experts, +11 to +12 % at 7 (T-906). Quality never checked | Carried over, same branch, off by default. The quality check decides whether a level may use it |
| `STRATA_ADAPT_COST_GUARD` | Flash-Next IQ3_S decode +7 to +34 % without the arena, noisy (T-2058) | Carried over, branch `port-cost-guard` |
| `STRATA_LOOKUP_DT_DEFAULT` (`--lookup-max-t 16 --lookup-sizes 10,12,16`) | Qwen4 edit +14.5 to +33.9 %, short -1.5 % (T-2443) | The flags are in main. They go into the final tuning of the three levels, not into a hidden default |
| `STRATA_INK_LOOKUP` | Inkling edit +17 % with a 16 % control spread (T-2335) | Port exists (`old/re-untested-kernels`), confirm run queued |
| `STRATA_INK_Q8_TRUNK` | Inkling plain decode +4.9 to +8.6 %, n=3, lossy, KL never run | Ported 2027-01-01 (branch `port-ink-q8-trunk`), quality check open |
| Route prior guards | Flash-Next +4.5 / +3.3 %, lossy (T-911) | Not carried: tail skip, already in main, gave more in the same run |
| `STRATA_HIPBLASLT_AUTOTUNE` | Prompt 2548 against 2181 tok/s without a table, 2575 with our table (T-2100) | Not carried: main ships a table for this card |
| `STRATA_MTP_PROXY`, `STRATA_Q5K_HEAD` | NVIDIA only, RTX 3060 | Not carried: this box cannot check them |

Unclear: `STRATA_PF_TILESEL` (prompt +8 to +9 % on an old, slower base, T-2430), `STRATA_RDNA_UNR` (queued), `STRATA_OLDARM_RESTORE`,
`STRATA_PARK_TTL_S`.

## A fault the audit found in main and upstream

`STRATA_Q36_MTP_SAMPLED=1` made a sampled Qwen3.6 answer greedy after its first token, and the second token of every batch window greedy. Our
older line had the correct rule. It is carried over as `STRATA_Q36_SPEC_SAMPLE`, and the same rule now serves the old switch.

## Never tested and worth a try

| Option | What it could give | Port |
| --- | --- | --- |
| `STRATA_PIN_PARK_TOKENS` | No full re-read of an agent's parent conversation, exact | very small |
| `STRATA_SESSION_KEEP_ROOT` | A new chat with the same system prompt reuses its state, exact | small |
| `STRATA_STARTUP_WARM` | The first prompt and edit after a start are 15 to 20 % slow (T-1755) | small |
| `STRATA_SERVER_CPUS` | Less server noise during decode | small |
| `STRATA_CKPT_STRIDE` | Not needed: main has it as `--prompt-cache-every N` | small |
| `STRATA_TOOL_STEP_SPLIT`, `STRATA_TRAILING_REMINDER` | The cached prefix survives with some agent clients | small to medium |
| `STRATA_PREFILL_TYPING` | Shorter wait for the first token | medium |
| `STRATA_Q36_ATTN_WINDOW` | Qwen3.6 decode at long context, lossy; port exists | small |
| `STRATA_CONTEXT_DEDUP` | Shorter agent prompts, lossy | medium |

The other never-tested ones have an estimate of about zero, need a second card, or were only sketched. They are in the table below and are
not queued.

## Corrections to our documents

- MOD_PLAN says the cost guard is live on main. It was not; it is true once `port-cost-guard` is merged.
- `old-untested-2026-12-31.md` says `STRATA_Q36_SPEC_SAMPLE` is covered by `STRATA_Q36_MTP_SAMPLED`. It is not (see above).
- The same file lists `STRATA_SWAP_BUDGET_RESIDENCY` as untested. It was measured as a loss (T-2465).
- `STRATA_REQUEST_ECAP` and `STRATA_TIER_READ_WEIGHT` were measured without a gain and had no ledger row (T-2518, T-2519 now).
- `STRATA_PREFILL_STANDIN`, `STRATA_FS_AFFINITY`: the runs on record never switched the feature on, so their figures mean nothing.
- `docs/DETAILS.md` describes `STRATA_TAIL_SKIP_MAX_CACHED`, which no code reads. This is upstream's text too.

## Where the old code is

All old branches stay until the ports above are merged. Two archive tags hold code that exists nowhere else and must be kept:
`archive/port/rdna3-decode-2026-12-01` and `archive/integration/leads-v2-2026-12-01`.

## How far to trust this

The verdicts come from reading. "No gain" is often one old Flash-Next screen with one or two runs, not a measurement on Qwen4 or on 0.2.48.

## Every name

POSITIVE_MISSING had a gain, not in main. NEVER_TESTED no valid run. NEGATIVE measured, no gain. IN_MAIN_OTHER in main under another name.
NOT_AN_OPTION test flag, macro or text. FOREIGN someone else's work. The notes are shortened.

| Name | Verdict | Note |
| --- | --- | --- |
| `--apply` | NOT_AN_OPTION | Argument passed to tools/pancake/drafter_probe.py (not in main; deleted on dev-r-lowvram-bundle by a18494a74a). drafter probe |
| `--bench-wide` | NOT_AN_OPTION | Mode of a parity test. test |
| `--dflash-mtp-prefix` | NEGATIVE | T-1938: edit -3.7 % (-0.5 % against the recovered base), longdec32k -0.8 / +0.3 %: no gain. --draft auto |
| `--exact-only` | NOT_AN_OPTION | Option of a CPU bench. test |
| `--fast` | NOT_AN_OPTION | Flag of the dequant_wide_parity test. test |
| `--flat` | NOT_AN_OPTION | Option of the shadow pack tool. SHADOW_MISS (negative, T-251/T-252) |
| `--idle-sleep` | NEVER_TESTED | Sleeps the engine when idle (needs the CUDA driver process checkpoint: NVIDIA Linux only, no effect on AMD). No run. main has the coarser idle_unload_s. av-leads 4b0c97042. serve |
| `--lookup-cons` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--mtp-conf` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--mtp-tail` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--mtp-vocab` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--no-tuned-flags` | NOT_AN_OPTION | Off switch of strata_control/tuned_flags.py, a module main does not have; that commit ships no profile. main has install_tiers.py for tuned settings. tuned flags |
| `--num-draft` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--period` | NOT_AN_OPTION | Option of the spec_adapt_replay tool. SPEC_ADAPT |
| `--scope` | NOT_AN_OPTION | Argument of systemd-run inside pancake_profile.py. The pancake-iq3 profile packaging is not in main; its two switches are upstream's (T-2047 gain, lost-in-port-2026-12-24.md). pancake profiles |
| `--spec-eager` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--spec-host` | OBSOLETE | Flag of the standalone q4_lite engine, which main no longer builds (no q4_main.cpp). launcher table |
| `--start` | NOT_AN_OPTION | Option of the spec_adapt_replay tool. SPEC_ADAPT |
| `--stride` | NOT_AN_OPTION | Option of the shadow pack tool. SHADOW_MISS |
| `BFLA sparse / dense attention: bfla*.{hpp,cu}` | NEGATIVE | T-299 KL gate FAIL; T-2417 dense form flat. |
| `CPU expert deferral (STRATA_VERIFY_DEFER_CPU*): defer_fold.hpp, defer_rank.hpp` | NEGATIVE | T-2470 dropped (later than the +8..17 % of T-1881 and the flat T-1927); MOD_PLAN PR table #9528 "negative". |
| `CPU pool and tier variants: int4/r4 rows, iq_signs, pool_spin, pool_static_rows, pool_topo, iq3s_q4*, expert_tiers, vram_calib` | NEGATIVE | IQ_SIGN_FAST no difference (T-038); CPU_R4, LIGHT_EXPERT_CPU, VRAM_CALIB losses (T-626); CPU_PIN_TOPO flat (T-2417); CPU_Q4REPACK no gain (T-2045..T-2055); spin / static rows dropped (LEADS). |
| `Cache and state forms: cache_diverge, park_bounce, gdn_state_f16, ple_early, ple_warm, prefill_restore, knob_trial, free_settle` | NEGATIVE | T-1747 (-6 % mixed), T-1729, T-1706, T-1931, (box log) (+48.6 % prompt time, one rep), T-1939, T-927, T-963. |
| `Conversation disk tier: conversation_disk_tier.` | NEVER_TESTED | Host side only; blocked in the engine (MOD_PLAN port tracker). Covered by name in the other parts (CONV_DISK_*). |
| `Decode plumbing: decode_order, copy_batch, qsa_split, qsa_shared_scan_parity, cu_mask, xr_reduce` | NEGATIVE | Not confirmed or closed: T-1677, T-962, T-1665, T-1723; CPU_REDUCE_MISS hung gfx1100 and was removed (T-1745). |
| `Exact gate/up prompt kernel (PF_GU_EXACT): gu_exact.*, gu_tensile_` | NEGATIVE | T-607 dropped. |
| `Expert sparsity: ffn_sparse.cu, lqer.hpp, q2_skip / q2_hi parity, oea_route_parity` | NEGATIVE | TEAL, DOWN_T, LQER, OEA, CPU_ACT_SPARSE, SLICE_MISS: T-628 losses. |
| `GR int8 HC read (GR_RDNA_Q8 / A8 / INJ_UP): rdna_gr_q8.cu` | NEGATIVE | T-1032 quality gate rejects. |
| `HIP raw-buffer / global weight loads: raw_buffer.hpp, iq_moe_*_body.inc` | NEGATIVE | Within noise (+1.6 +-5.6 %, lost-in-port); GPU_* arms of the IQ3_S program no gain (T-2045..T-2055). |
| `IQ3_S cost guard (STRATA_ADAPT_COST_GUARD, _SHARE): adapt_cost_guard.hpp` | POSITIVE_MISSING | T-2044 edit 120 / 150 against 83 / 84 tok/s; T-2045 second pair 118 / 146 against 86 / 84 (one start each; inert inside the arena). Already being ported by another job (MOD_PLAN PR table #9529; AFTER-CHAIN.md portguard). |
| `Inkling prompt lookup (STRATA_INK_LOOKUP): ink_lookup.h` | UNSURE | T-2335: edit +17.25 % with a control spread of 16 %; 4K / 32K -0.9 / -3.1 %. Code kept on old/re-untested-kernels f5e7ae3d3. |
| `Inkling split decode attention (STRATA_INK_DEC_SPLITS, _MIN_CTX): ink_hip_port1.h and backend hunks; ad-pr-independent-measurements 7db4b6f5f` | IN_MAIN_OTHER | Same attention as STRATA_INK_GQA_SHARED, which main has. T-2118 n=2: decode 0 / +16 / +22.5 / +33 % at 4K / 32K / 64K / 118K with 16 splits; class "near", not bit-exact (T-2245). Nothing in main reads it (other-models-plan-2026-12-31.md says the same). Port: medium. |
| `Kernel and draft variants: mmvq_set, head_wide/sample, qsa_wave32, ngram_mod, device_accept, route_plan` | NEGATIVE | T-626, T-901, T-2417. |
| `MMQ and vendored ggml: moe_mmq.cu and stubs, ggml_cuda_host.cu, prefill_mmq_linear_test, third_party/strata-ggml (32 files)` | FOREIGN | Removed upstream under the clean-room rule. |
| `Message boundary checkpoint (STRATA_MSG_CKPT_TAIL): message_cut_test.cpp` | IN_MAIN_OTHER | main: STRATA_CACHE_MESSAGE_BOUNDARY (MOD_PLAN PR table #9529 "superseded"). The -37 % prompt time of T-1747 was our form; upstream's form is not yet A/B-run. |
| `Miss budget: miss_budget.hpp, tier_miss_budget.hpp` | NEVER_TESTED | Modeled only (T-967: 2.6 % decode at a 10 % budget); no engine arm. |
| `Miss handling and stand-ins: lookahead_skip/ctrl, actq_skip, pool_preread, standin_pool, fragile_recheck` | NEGATIVE | T-808 (-20..-40 % for the skips), T-961 quality REJECT. |
| `Old-arm restore (STRATA_OLDARM_RESTORE): oldarm_restore.hpp` | UNSURE | T-1871, T-1886: muddy, +5 % edit and +2 % long decode from one fast pair. |
| `Online draft cutoff (STRATA_SPEC_ADAPT): accept_ctl.hpp, spec_adapt_replay.cpp` | NEGATIVE | T-2417, T-2465: flat. |
| `Ornith down requant (STRATA_Q36_REQUANT_DOWN): q36_requant.hpp` | NEGATIVE | No effect on 0.2.41 (local-trees-2026-12-29.md). |
| `Own grammar engine: program/grammar/grammar.cpp, schema.cpp, json_value.hpp` | IN_MAIN_OTHER | main: program/grammar/guard.cpp (T-2511: no gain shown). |
| `Parity tests, benches, traces and diagnostics (all other files: *_parity, *_test of covered features, cache_stats, req_timeline, idle_drain, diag_rules, env_dump, f16 ablation, hipBLASLt timing and table guard)` | NOT_AN_OPTION | No behaviour of their own. |
| `Qwen4 build without fp8 KV: strata_kv_fp8*.cmake` | NEGATIVE | +18.8 / +28.7 % on the old base (T-2280), flat on 0.2.41 (local-trees-2026-12-29.md). |
| `Resident-mode memory forms: resident_clean/commit/dup/thp, profile_prior` | NEGATIVE | T-2045..T-2054: no gain beyond the cost guard; spare flat (T-2417); profile prior no gain (T-2063). |
| `STRATA_ABL_NO_DEQUANT` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_EPILOGUE` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_GLOBAL_LOAD` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_LDS_READ` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_LDS_STORE` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_WIDEN` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ABL_NO_WMMA` | NOT_AN_OPTION | Bench-only build macro of the kernel ablation ladder (T-1222, tools/pancake/f16_ablate.py). kernel ablation |
| `STRATA_ACTQ_SKIP` | NEGATIVE | -0.1 / +0.0 % (T-617); T-255 ceiling 0.1 to 0.3 %. Log: (box log) CPU activation quant |
| `STRATA_ACTQ_SKIP_NOCPU` | NEGATIVE | -0.2 / -0.7 % (T-617). Log: (box log) CPU activation quant |
| `STRATA_ACT_DUMP_RAW` | NOT_AN_OPTION | Activation dump hook. diagnostics |
| `STRATA_ACT_DUMP_RAW_MAX` | NOT_AN_OPTION | Activation dump hook. diagnostics |
| `STRATA_ADAPT_CLASSLRU` | NEGATIVE | T-622 screen +11.0 / +26.6 % flagged order effect; confirm T-901 arm adapt-classlru4: no difference. Removed from av-leads tip by 64fa450d03. tier (adapt): ClassLRU score |
| `STRATA_ADAPT_COPY2` | NEGATIVE | -4.8 / +2.0 %. Log: (box log) ptive tier copies |
| `STRATA_ADAPT_COST_GUARD` | POSITIVE_MISSING | T-2044 short +21 %, edit +63 %, 32K +25 %, 64K 84.1 vs 60.3; T-2058 +33 / +70 / +34 % (with the lowered ECAP gate, lossy). Exact-only pair +12.5 / -4 / +16 / +1 %, one noisy pair. Only for IQ3_S resident mode without the arena: in |
| `STRATA_ADAPT_COST_SHARE` | NOT_AN_OPTION | Time share the guard allows (default 5 %). ADAPT_COST_GUARD |
| `STRATA_ADAPT_DIRECT_SWAP` | NEGATIVE | T-970 confirm n=6: short +1.1 % +-8.0, edit -4.9 % +-5.3; dropped. tier (adapt): direct swap |
| `STRATA_ADAPT_FILL_FIRST` | NEGATIVE | both-ff70 -1.4 / -0.3 %; offline replay -0.09 points (T-929). Log: (box log) tier admission |
| `STRATA_ADAPT_FORECAST` | NEGATIVE | T-626 screen: short +4.6 / edit -8.9 %, dropped. Text differs. tier (adapt): forecaster |
| `STRATA_ADAPT_IDLE_COPY` | NEGATIVE | Changed from UNSURE after reading the logs. Default slice (4096 KiB) fails: T-613, and the crash came back in the later chain-AA diagnosis, not in the ledger (box log) copies for layer 13 never landed, HTTP 400). With IDLE_COPY_KB |
| `STRATA_ADAPT_IDLE_COPY_KB` | NOT_AN_OPTION | Slice size of ADAPT_IDLE_COPY. Logs: (box log) value 1024 exact, +0.8 / +1.4 %. ADAPT_IDLE_COPY |
| `STRATA_ADAPT_IDLE_COPY_TRACE` | NOT_AN_OPTION | T-613 diagnostic log lines. STRATA_ADAPT_IDLE_COPY |
| `STRATA_ADAPT_KMISS_MAX_CTX` | NOT_AN_OPTION | Context-length gate on ADAPT_KMISS (parent is in main, program/kmiss_tier.hpp). The gate itself is not in main; T-1989 (n=1): no clear gate effect. ADAPT_KMISS |
| `STRATA_ADAPT_LAYERWAIT` | NEGATIVE | confirm +2.2 +-9.5 / -1.2 % (T-845). Log: (box log) ptive tier |
| `STRATA_ADAPT_LEARNED` | NEGATIVE | T-626 screen: short +1.2 / edit -12.3 %, dropped. tier (adapt): learned policy |
| `STRATA_ADAPT_LONG_CTX_EVERY` | NOT_AN_OPTION | Values used above the long-context threshold; never measured. The parent is not read by main. STRATA_STACK_LONG_CTX |
| `STRATA_ADAPT_LONG_CTX_SWAPS` | NOT_AN_OPTION | Values used above the long-context threshold; never measured. The parent is not read by main. STRATA_STACK_LONG_CTX |
| `STRATA_ADAPT_PERSIST` | NEGATIVE | T-1201 "not HIGH": (box log) short +10.2 +-262 %, edit +7.3 +-25 %. Second screen (box log) short -2.7, edit -1.8, 32K +0.9 %, INCONCLUSIVE. persistent adapt worker thread |
| `STRATA_ADAPT_PLACE` | NEGATIVE | T-2045: no gain, inert (place 92.8/87.8 vs stack 80.8/84.2 short is inside the spread). IQ3_S expert placement |
| `STRATA_ADAPT_PROB_MASS` | NEGATIVE | confirm -10.2 / -6.8 % (screen +4.4 / +12.3 % was noise, T-622). Log: (box log) tier counts |
| `STRATA_ADAPT_PROMPT` | NEGATIVE | confirm prompts +0.3 / +0.7 %, decode -1.5 / +2.0 %: flat. Log: (box log) prompt-fed tier counts |
| `STRATA_ADAPT_PROMPT_W` | NOT_AN_OPTION | Weight of the prompt counts. STRATA_ADAPT_PROMPT |
| `STRATA_ADAPT_PROTECT` | NEGATIVE | six arms DROP, base ran slow, all inside noise (T-789). Log: (box log) tier protect |
| `STRATA_ADAPT_SIEVE` | NEGATIVE | T-901 confirm: edit -9.2 % +-5.3, short -7.6 % +-5.5 (worse). tier (adapt): SIEVE |
| `STRATA_ADAPT_SIEVE_SMALL` | NOT_AN_OPTION | Parameter of ADAPT_SIEVE. ADAPT_SIEVE |
| `STRATA_ADAPT_SPEC_AGE` | NOT_AN_OPTION | Sizes of the speculative copy stage; parent small -2.5 / -1.1 %, big -9.3 / -15.4 % (box log) . STRATA_ADAPT_SPEC_COPY |
| `STRATA_ADAPT_SPEC_CONF` | NOT_AN_OPTION | Admission threshold of ADAPT_SPEC_COPY. ADAPT_SPEC_COPY |
| `STRATA_ADAPT_SPEC_COPY` | NEGATIVE | T-971: screen win was an order effect, confirm no gain; B147 closed. tier (adapt): speculative early copy |
| `STRATA_ADAPT_SPEC_MAX` | NOT_AN_OPTION | Sizes of the speculative copy stage; parent small -2.5 / -1.1 %, big -9.3 / -15.4 % (box log) . STRATA_ADAPT_SPEC_COPY |
| `STRATA_ADAPT_SPEC_SLOTS` | NOT_AN_OPTION | Sizes of the speculative copy stage; parent small -2.5 / -1.1 %, big -9.3 / -15.4 % (box log) . STRATA_ADAPT_SPEC_COPY |
| `STRATA_ADAPT_SWAPS_AUTO_MAX_CTX` | NOT_AN_OPTION | Context-length gate on ADAPT_SWAPS_AUTO (parent in main, program/swap_budget.hpp). Gate not in main; T-1989 (n=1): no clear effect. ADAPT_SWAPS_AUTO |
| `STRATA_ADAPT_TRANSITION` | NEGATIVE | offline replay only: -0.06 points (T-929); the engine arms of specs 212 / 213 never ran. tier transition matrix |
| `STRATA_ADAPT_TRANSITION_DECAY` | NOT_AN_OPTION | Matrix parameters. STRATA_ADAPT_TRANSITION |
| `STRATA_ADAPT_TRANSITION_SWITCH` | NOT_AN_OPTION | Matrix parameters. STRATA_ADAPT_TRANSITION |
| `STRATA_ADAPT_VICTIM_FALLBACK` | NOT_AN_OPTION | Fallback mode of ADAPT_VICTIM_UNUSED. ADAPT_VICTIM_UNUSED |
| `STRATA_ADAPT_VICTIM_K` | NOT_AN_OPTION | Window K of ADAPT_VICTIM_UNUSED. ADAPT_VICTIM_UNUSED |
| `STRATA_ADAPT_VICTIM_UNUSED` | NEGATIVE | T-952 replay +0.00 points; T-970 screen -0.7 / -1.4 %; family dropped. tier (adapt): victim choice |
| `STRATA_ADMIT_CACHE_AWARE` | NEVER_TESTED | --batch admission order by uncached prompt tokens (exact). Gain: time to first token with several clients; none for one user. Hook exists: ADMIT_SHORT_FIRST / _admit_next in main terminal/serve/server.py:865-872, 3072. Commit 5eee |
| `STRATA_AGENT_COUNTERS` | NOT_AN_OPTION | Behaviour counters, log only (T-513). diagnostics |
| `STRATA_API` | NOT_AN_OPTION | STRATA_API is a C export macro in check_stubs.py. none |
| `STRATA_ARENA_POPULATE` | NEGATIVE | confirm +0.7 / -0.6 %; load time no better (29.9 s against 29.7 s, pinning 9.6 against 8.6 s). Log: (box log) expert arena load |
| `STRATA_ARENA_THP_SLACK` | IN_MAIN_OTHER | The arena + 2 GiB rule is now the default: engine/include/strata/core/arch_defaults.hpp:108 arena_thp_blocks_short (STRATA_ARENA_THP=1 overrides). T-2464 flat, T-2488 no load time gained. arena huge pages |
| `STRATA_ASYNC_COMPACT` | NEVER_TESTED | Precomputes the compaction summary in an idle window (lossy). T-818 arm +0.3 % +-34.6 % but the ledger says it was probably not exercised (no check for a compaction request). Gain: the compaction wait (author: -11 to -40 %). Needs |
| `STRATA_ASYNC_COMPACT_KEEP` | NOT_AN_OPTION | Number of summaries kept. ASYNC_COMPACT |
| `STRATA_ASYNC_COMPACT_MARK` | NOT_AN_OPTION | Regex that recognises a compaction request. ASYNC_COMPACT |
| `STRATA_ATTN_LANECELL_W12` | NEGATIVE | T-963 -7.1 / +27.1 % (one base run), closed as no winner; T-2430 lanecell-w12 -12.0 / -8.3 / -13.1 %, same-state -0.9 / -0.1 / -5.1, flat. decode attention: lane-cell |
| `STRATA_ATTN_LAZY_NOSKIP` | NOT_AN_OPTION | Variant of ATTN_LAZY_RESCALE. Measured: T-2448 lazy2_noskip +0.5 / -0.0 / +0.0 % prompt, flat. ATTN_LAZY_RESCALE |
| `STRATA_ATTN_LAZY_RESCALE` | NEGATIVE | T-2448 card n=4: lazy2 -0.2 / +0.1 / +0.0, lazy8 +0.0 / +0.3 / +0.0 % prompt at 3K / 10K / 64K. Lossy (rounding). prompt attention rescale |
| `STRATA_ATTN_MERGE_BOUND` | NEGATIVE | -3.8 / +1.0 %. Log: (box log) ttention merge |
| `STRATA_ATTN_PAGE_PREFETCH` | NEVER_TESTED | Register look-ahead of K / V cells (exact). Coded, never carded (T-2448). Inert with ATTN_V3, which is default on this card (gfx11_extra.hpp:65), and with LANECELL; chunk kernel still exists in qsa_decode_attn.cu. Gain about 0 her |
| `STRATA_ATTN_PRE75_NC` | NOT_AN_OPTION | Test knob (cells per step) of the STRATA_ATTN_PRE75 kernel, which main has. Measured: T-2449 attn-pre75-nc2 flat at n=6. ATTN_PRE75 |
| `STRATA_ATTN_QMAJOR` | NEGATIVE | T-907 confirm: longdec10k +1.1 % +-8.2, longdec32k -1.1 % +-2.8; T-901 short -0.0, edit -2.1 %. decode attention: q-major |
| `STRATA_ATTN_VWIN` | NEGATIVE | T-626 short -14.7 / edit -34.5 %; T-963 -2.3 / -1.4 %; T-2430 unreadable. decode attention: verify window |
| `STRATA_ATTN_VWIN_ROWS` | NOT_AN_OPTION | Row count of the ATTN_VWIN kernel. Measured: T-963 -2.5 / -3.7 %, T-2449 flat at n=6. ATTN_VWIN |
| `STRATA_ATTN_WINDOW` | NEVER_TESTED | No engine run (T-332 CPU emulation bitwise PASS, T-342 compile only; the 48.6 to 68.2 tok/s at 200K is the author's figure). Decode attention reads each K/V chunk once; q36 split kernel exists in main. Ported as STRATA_Q36_ATTN_WI |
| `STRATA_ATTN_WMMA` | NEGATIVE | T-019 / T-032 neutral end to end at 36K (kernel bench x1.5-1.8; token forcing PASS T-300). Bypassed by ATTN_V3 default. decode attention: WMMA |
| `STRATA_ATTN_WMMA_ROWS` | NOT_AN_OPTION | Row count of the ATTN_WMMA kernel. Measured: T-963 edit -0.6 / -0.7 / -39.6 % (2 / 4 / 8 rows). ATTN_WMMA |
| `STRATA_AUTO_PIN` | NEGATIVE | request simulation -1.32 % (T-171). conversation cache pin |
| `STRATA_AUX_CU_MASK` | NEGATIVE | T-1723 rescreen: mask ff / ffff flat, no arm repeats a gain (T-1686 muddy). aux stream CU mask |
| `STRATA_B6_WIDE` | NOT_AN_OPTION | Test hook. diagnostics |
| `STRATA_BANDIT` | NEGATIVE | T-266 short +2.3 / edit -3.6 % (bandit-top), other forms -4 to -42 %; T-814 +1.2 / -0.4; T-1979 no gain. epoch bandit |
| `STRATA_BANDIT_CORRECT` | NEGATIVE | T-814 bandit-top-correct +0.0 / +0.7 % (screen n=2); parent bandit-top +1.2 / -0.4 %. epoch bandit (STRATA_BANDIT) |
| `STRATA_BANDIT_DECAY` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BANDIT_EPOCH` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BANDIT_EXACT` | NOT_AN_OPTION | Limits the bandit to exact switches (T-266 -17.1 / -18.5 %). BANDIT |
| `STRATA_BANDIT_LOG` | NOT_AN_OPTION | Log switch. BANDIT |
| `STRATA_BANDIT_MARGIN` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. T-425 (simulation) left the margin open. STRATA_BANDIT |
| `STRATA_BANDIT_RULE` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BANDIT_SEED` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BANDIT_SKIP` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BANDIT_TYPE` | NOT_AN_OPTION | Sub-parameter of STRATA_BANDIT. Parent is NOT in any part list although main does not read it (see appendix); parent T-814: no gain. STRATA_BANDIT |
| `STRATA_BFLA` | NOT_AN_OPTION | Old alias: turns nothing on and prints a note. STRATA_BFLA_DENSE / _SPARSE |
| `STRATA_BFLA_DENSE` | IN_MAIN_OTHER | Full causal flash attention on the matrix cores for the Qwen3.6 prompt. Main has the same kind of kernel: STRATA_Q36_FA=1 (with STRATA_Q36_ATT_GROUPED), qwen35/q36_engine.cu:2308, k_attn_fa_wmma:967. Old measurement T-99 / T-104:  |
| `STRATA_BFLA_ETA` | NOT_AN_OPTION | Share of blocks kept. BFLA_SPARSE |
| `STRATA_BFLA_KMAX` | NOT_AN_OPTION | Block maximum. BFLA_SPARSE |
| `STRATA_BFLA_KMIN` | NOT_AN_OPTION | Block minimum. BFLA_SPARSE |
| `STRATA_BFLA_LOCAL` | NOT_AN_OPTION | Local blocks always kept. BFLA_SPARSE |
| `STRATA_BFLA_MIN` | NOT_AN_OPTION | Minimum chunk end for either BFLA path (32768). BFLA_DENSE / BFLA_SPARSE |
| `STRATA_BFLA_QGLOBAL` | NOT_AN_OPTION | Selection variant. BFLA_SPARSE |
| `STRATA_BFLA_SINK` | NOT_AN_OPTION | A block-selection parameter of the sparse attention; the parent failed its KL gate (T-299) STRATA_BFLA_SPARSE |
| `STRATA_BFLA_SPARSE` | NEGATIVE | Speed gain (T-99: 128K prompt 386.9 to 1219.8 tok/s, 1.6x over dense) but quality FAIL, T-299: KL 0.0014 (64K) / 0.0045 (128K) over the 1e-3 rule, only 48 tokens. old-untested: replaced by Q36_FA. BFLA block selection (lossy) |
| `STRATA_BFLA_TAIL` | NOT_AN_OPTION | Tail tokens attended in full. BFLA_SPARSE |
| `STRATA_BUDDY` | NEGATIVE | -18.3 / +14.2 % (noisy edit) (T-622). Log: (box log) BuddyMoE tier |
| `STRATA_BUDDY_MIN` | NOT_AN_OPTION | Threshold. STRATA_BUDDY |
| `STRATA_CACHE_DIVERGE` | NEGATIVE | T-1729: +15 points of reuse, 26 % fewer tokens read; T-1747: net time within noise, nothing on top of MSG_CKPT_TAIL (-8.2 vs -7.6 s). T-1914 retest queued, not run. Similar idea on old/re-untested-kernels as STRATA_FORK_CKPT (8e83 |
| `STRATA_CACHE_FORK_POINT` | NEGATIVE | -14.2 / -31.9 %. Log: (box log) cache checkpoints |
| `STRATA_CACHE_ROOT_PAST` | NEGATIVE | live replay -3.7 % +-42: no difference (T-826). It also fixes a corner case (T-652); main has other root code. Log: (box log) prompt cache root |
| `STRATA_CACHE_STATS` | NOT_AN_OPTION | Adds GB/s to park / restore lines (T-1734, no cost). diagnostics |
| `STRATA_CACHE_TOOL_BOUNDARY` | NEGATIVE | replay simulation: marks about 0, upper bound 0.5 % (T-170, "keep off"); spec 181 never ran. cache checkpoints |
| `STRATA_CACHE_TOOL_BOUNDARY_GAP` | NOT_AN_OPTION | Spacing and count of the marks. STRATA_CACHE_TOOL_BOUNDARY |
| `STRATA_CACHE_TOOL_BOUNDARY_MAX` | NOT_AN_OPTION | Spacing and count of the marks. STRATA_CACHE_TOOL_BOUNDARY |
| `STRATA_CALIBRATE` | NEGATIVE | -17.0 / -30.4 %, very wide intervals. Log: (box log) PCIe share calibration |
| `STRATA_CALIBRATE_CACHE` | NOT_AN_OPTION | Cache file and share floor. STRATA_CALIBRATE |
| `STRATA_CALIBRATE_MIN_SHARE` | NOT_AN_OPTION | Cache file and share floor. STRATA_CALIBRATE |
| `STRATA_CANONICAL_TOOLS` | IN_MAIN_OTHER | Main keeps the first-seen tool order by default: terminal/serve/frontend.py:871 _stable_tool_order, called at :923. Difference: the branch sorts by name and also sorts each tool's keys, and needs no memory across a server restart. |
| `STRATA_CAPTURE_BEAT` | NEVER_TESTED | Correctness only: progress beat after a window-graph capture, so a first request does not look like a stall to the watchdog. Main Verifier::capture ends without a beat (verify.cpp:7175-7184). Never seen to fire here (T-654 host te |
| `STRATA_CKPT_EVICT_FLOPS` | NEGATIVE | replay -10.2 % +-25: no difference (T-928). Log: (box log) cache eviction |
| `STRATA_CKPT_MOVE_PARK` | NEGATIVE | -18.5 / -0.8 % (T-617). Log: (box log) checkpoint parking |
| `STRATA_CKPT_STRIDE` | IN_MAIN_OTHER | `--prompt-cache-every N` (prompt_checkpoint_grid.hpp) puts checkpoints at R+N, R+2N from the resume point; no limit of 3 a request. |
| `STRATA_CKPT_STRIDE_MAX` | NOT_AN_OPTION | Checkpoints per request under CKPT_STRIDE. CKPT_STRIDE |
| `STRATA_CLASS_POLICY` | NEVER_TESTED | Stops parking conversation families that never return (exact). Only runs were inert (T-1701, T-1729: threshold never reached; (box log) T-1916 queued, not run. old-untested: DROP. Gain: fewer useless parks under cache pressure, ab |
| `STRATA_CLASS_PROFILE_MAX` | NOT_AN_OPTION | Sub-parameter of STRATA_CLASS_POLICY. Parent is NOT in any part list although main does not read it; parent never really tested (T-1729 inert, T-1916 not run). STRATA_CLASS_POLICY |
| `STRATA_CLASS_PROFILE_PATH` | NOT_AN_OPTION | Sub-parameter of STRATA_CLASS_POLICY. Parent is NOT in any part list although main does not read it; parent never really tested (T-1729 inert, T-1916 not run). STRATA_CLASS_POLICY |
| `STRATA_COMBINE_CPU` | NEGATIVE | T-009 adopted only in a bundle; T-2027 one run 32K +8 %; latest T-2180: +3.3 +-44 %, 32K -1.5 %, FLAT: DROP. fused CPU combine |
| `STRATA_COMBINE_HITS` | IN_MAIN_OTHER | It only forces STRATA_FUSE_HITS on (comment in the old verify.cpp); main reads STRATA_FUSE_HITS. STRATA_FUSE_HITS |
| `STRATA_COMBINE_POLL1` | NEGATIVE | +2.7 / +0.3 % then -0.6 / +1.3 %: flat. Logs: (box log) combine poll |
| `STRATA_COMPLEMENT_HUGETLB` | NEGATIVE | -22.3 / -10.0 %. Log: (box log) huge pages |
| `STRATA_CONTEXT_DEDUP` | NEVER_TESTED | Lossy: drops repeated blocks from agent prompts (ContextPilot port, Apache-2.0; 274 lines plus test, f3c3c56d1). Possible gain: shorter prompts, unknown size. server.py message handling exists in main. prompt de-duplication |
| `STRATA_CONVERSATION_DISK_DIR` | IN_MAIN_OTHER | Upstream has its own SSD tier: --conversation-spill-dir / -mib / -persist (generate.cpp about 22046). conversation disk tier |
| `STRATA_CONVERSATION_DISK_KEY_ENV` | NOT_AN_OPTION | Extra names for the disk key; the tier is host code never wired into the engine; main uses conversation_spill.hpp. fork conversation disk tier |
| `STRATA_CONVERSATION_DISK_MAX_GIB` | NOT_AN_OPTION | Size and admission limits of the disk tier. STRATA_CONVERSATION_DISK_DIR |
| `STRATA_CONVERSATION_DISK_MIN_GAIN` | NOT_AN_OPTION | Size and admission limits of the disk tier. STRATA_CONVERSATION_DISK_DIR |
| `STRATA_CONVERSATION_DISK_MIN_TOKENS` | NOT_AN_OPTION | Size and admission limits of the disk tier. STRATA_CONVERSATION_DISK_DIR |
| `STRATA_CONV_BUDGET` | IN_MAIN_OTHER | Covered by conversation_cache_budget_args (terminal/serve/server.py:6009), as old-untested-2026-12-31.md says. cache budget |
| `STRATA_CONV_BUDGET_CAP_MIB` | NOT_AN_OPTION | Arguments of the budget rule. STRATA_CONV_BUDGET |
| `STRATA_CONV_BUDGET_MARGIN_MIB` | NOT_AN_OPTION | Arguments of the budget rule. STRATA_CONV_BUDGET |
| `STRATA_CONV_DISK_ONLY` | IN_MAIN_OTHER | Upstream writes straight to the SSD tier (generate.cpp spill_direct, about 23079: "not parked in RAM"). conversation disk tier |
| `STRATA_CONV_DISK_WANTS` | IN_MAIN_OTHER | The fix (a disk-only save obeys --conversation-cache-min-tokens, T-651) holds in main: conversations.wants() is checked before the park (generate.cpp about 22619). conversation disk tier |
| `STRATA_CONV_DUAL_PARK` | OBSOLETE | Part of the old disk tier, replaced by the upstream spill tier. The only run was inert: its log says "it is off" (win6-94-pass2-exact). conversation disk tier |
| `STRATA_CONV_KEEP_GIB` | NOT_AN_OPTION | Arguments of the budget rule. STRATA_CONV_BUDGET |
| `STRATA_CONV_REWRITTEN_TAIL` | IN_MAIN_OTHER | The rewritten-tail rule is always on in main: core/conversation_cache.hpp:352 conversation_rewritten_tail_held, no env gate. The branch only added an opt-in gate. T-2464 no effect. conversation cache rule |
| `STRATA_CONV_ROUTE` | NEVER_TESTED | Serve-side classification of requests by traffic shape, sends TUNE lines (author: single-shot TTFT -42 %, prefill +10 % with cache off). No ledger row. No conv_router in main; needs the STRATA_TUNE engine line (other part). 094a63 |
| `STRATA_CONV_ROUTE_BATCH_AFTER` | NOT_AN_OPTION | Parameter of CONV_ROUTE. CONV_ROUTE |
| `STRATA_CONV_ROUTE_CACHE_ON` | NOT_AN_OPTION | Parameter of CONV_ROUTE. CONV_ROUTE |
| `STRATA_CONV_WORKSET` | NEGATIVE | replay no difference (T-774); with MATCH edit -8.3 % (T-814). Log: (box log) conversation work set |
| `STRATA_CONV_WORKSET_MATCH` | NOT_AN_OPTION | Match floor and weight. STRATA_CONV_WORKSET |
| `STRATA_CONV_WORKSET_TOKENS` | NOT_AN_OPTION | Match floor and weight. STRATA_CONV_WORKSET |
| `STRATA_CPU_ACT_SPARSE` | NEGATIVE | -14.1 / -2.4 % (T-628), lossy. Log: (box log) CPU sparse activations |
| `STRATA_CPU_ACT_SPARSE_UNION` | NEGATIVE | -4.8 / -29.1 % (T-628). Log: (box log) CPU sparse activations |
| `STRATA_CPU_GRID_GPR` | NEVER_TESTED | Build option: AVX2 IQ3_S / IQ2_S grid indices through two registers (bit-identical). No speed run (T-2360). Gain at most 1 % (old-untested). kernels/cpu/iq_avx2.cpp exists. d320e4a179 +184 lines, small. Logs: (box log) the build v |
| `STRATA_CPU_IQ3S_MULTIROW` | NEVER_TESTED | IQ3_S CPU experts, several rows at once. Never run on the box; ceiling 1-2 % (T-2165). Hook exists (iq_avx2.cpp). Size inside the merge commit 0066822dbb not isolated (the SWAP commit); medium. Logs: no arm config in any result fo |
| `STRATA_CPU_IQ_OWN1` | NEGATIVE | -25.9 / -12.5 %, all-exact1 -10.1 / -13.3 %; host kernel 7 to 11 % slower (T-730). Log: (box log) CPU IQ2 kernel |
| `STRATA_CPU_PIN_TOPO` | NEGATIVE | T-2049: inside noise, closed; T-2430 cpu-pin-topo +2.2 / +1.8 / -0.1 % unreadable. CPU pool pinning |
| `STRATA_CPU_POOL_COST` | NEGATIVE | -0.3 / -3.8 % (T-617). Log: (box log) CPU pool |
| `STRATA_CPU_PRESUM` | NEGATIVE | -16.7 to +8.2 % short, -7 to -15 % edit across three runs. Logs: (box log) 04d-presum-retest CPU presum |
| `STRATA_CPU_Q4REPACK` | NEGATIVE | T-2051 NO-GO: short -20..-30 %, 32K -27 %. IQ3_S repack |
| `STRATA_CPU_R4` | NEGATIVE | -12.7 / +0.7 %. Log: (box log) CPU R4 rows |
| `STRATA_CPU_REDUCE_MISS` | NEGATIVE | T-1952: edit +1.7, 32K -3.8 %, drop (box log) earlier gfx1100 hang (T-1745), fixed (T-1956). host sum of CPU rows |
| `STRATA_CPU_REDUCE_WAIT_MS` | NOT_AN_OPTION | Wait limit. CPU_REDUCE_MISS |
| `STRATA_CPU_STATS` | OBSOLETE | strata-poly engine switch; the engine is not in main and stays out by owner decision (MOD_PLAN.md:1764, T-794, T-867). strata-poly |
| `STRATA_CPU_UNROLL_HINTS` | NEVER_TESTED | Build option: GCC unroll pragmas in the AVX2 i-quant rows (bit-identical). No speed run. Gain at most 1 %. e6adffc5d1 +173 lines, small. Logs: (box log) the build variant for it was not built or run. CPU expert rows |
| `STRATA_DALI` | NEGATIVE | -20.4 / -14.5 % and -26.9 / -25.5 % (T-605). Log: (box log) PCIe / CPU miss split |
| `STRATA_DALI_EVERY` | NOT_AN_OPTION | Summary interval. STRATA_DALI |
| `STRATA_DATA` | NOT_AN_OPTION | Data folder path of tools/pancake scripts. harness tool |
| `STRATA_DECODE_COPY_BATCH` | NEGATIVE | T-1677 not confirmed; T-2182 -0.9 +-28.5 %, NO EFFECT: DROP. batched expert copies |
| `STRATA_DECODE_FUSE_INJECT_NORM` | OBSOLETE | Hooks the standalone q4_lite decode graph (q4lite/q4_hc.cu, q4_decode_fuse.hpp). Upstream retired that engine (153ab922e1 "retire 153 dead legacy engine files"); not in main. Never carded (T-2448). Replaced by the q4_lite build of |
| `STRATA_DECODE_ORDER_SMALL` | NEGATIVE | T-1677 not confirmed; T-2177 edit -19.3 (-4.3 repeat), 32K -7 to -9 %: DROP. decode op order |
| `STRATA_DENSE_` | NOT_AN_OPTION | Truncated prefix of a name filter in mq_gate.sh. none |
| `STRATA_DEVICE_ACCEPT` | NEGATIVE | confirm -0.1 / -2.1 %: flat. Log: (box log) evice accept |
| `STRATA_DEVICE_SPIN` | NEGATIVE | +2.6 / -1.1 % then -0.6 / +1.4 %: flat. Logs: (box log) 2026-11-10-test-phase/04c-gpu-retest device spin |
| `STRATA_DF2_COUPLED` | FOREIGN | Code is AlligatorDan's (Patrick, MIT), per commit 46612e6510. Coupled sampling, lossy. T-2464 (greedy) neutral. DFlash2 (AlligatorDan code) |
| `STRATA_DF2_COUPLED_MIN_P` | FOREIGN | Sub-parameter of DF2_COUPLED, same author. DFlash2 (AlligatorDan code) |
| `STRATA_DF2_GATE` | NEGATIVE | Upstream removed it in 0.2.13 because it measured 2.7 to 4.9 % slower (comment in engine/include/strata/spec/window_rule.hpp:158). DFlash2 window gate |
| `STRATA_DF2_GEMM_NCOLS` | NEGATIVE | Kernel bench up to 2.1x at one column (T-1972) but whole step flat: T-1971 edit -1.5, 32K -2.3 %; T-2180 drop. Excluded by owner. DFlash2 GEMM width |
| `STRATA_DF2_GEMM_WMMA` | FOREIGN | AlligatorDan's code (d92e283f33 message); MOD_PLAN: "another author's code, never measured here: not sent". DFlash2 (AlligatorDan code) |
| `STRATA_DF2_HEAD_LOG` | NOT_AN_OPTION | Log switch. diagnostics |
| `STRATA_DF2_HEAD_Q6P` | FOREIGN | AlligatorDan's code (d92e283f33 message). Never measured here. DFlash2 (AlligatorDan code) |
| `STRATA_DF2_RING_F16` | NEGATIVE | T-1936 fast rows: edit -1.6, short +0.3, 32K -6.2 %: drop (lossy). DFlash2 ring fp16 |
| `STRATA_DF2_ROW_MS` | NOT_AN_OPTION | Row time of the gate. STRATA_DF2_GATE |
| `STRATA_DF2_SELQ_REUSE` | NEVER_TESTED | Selector reuses its pass (bitwise). Parity on PC only (T-1901); spec 523 ran without this arm (box log) the box bench did not time it. Gain about 3 us a window (old-untested). dflash2.cpp is in main. f7119eb3b +272: small port. DF |
| `STRATA_DF2_TOPK_REG` | NEVER_TESTED | Register-resident draft top-k (bitwise). Not timed on gfx1100 (box bench has the default topk only, (box log) slower on sm_75 (T-1901). Gain about 0. Same commit f7119eb3b. DFlash2 micro-cuts |
| `STRATA_DIRECT_LOAD_FAULT` | NOT_AN_OPTION | Fault injection for the direct load. diagnostics |
| `STRATA_DISCO` | NEGATIVE | T-455 offline: +1.1 % (+0.3 % of all), DROPPED. Engine switch never run. learned draft chain stop |
| `STRATA_DISCO_ENTROPY` | NEGATIVE | confirm -1.3 / -1.7 %. Log: (box log) MTP chain stop |
| `STRATA_DISCO_TRACE` | NOT_AN_OPTION | Trace file. DISCO |
| `STRATA_DISK_NO_DRAFT` | IN_MAIN_OTHER | The fix (no draft layer in the disk image without --mtp, T-657) holds in main: generate.cpp about 23186 passes nullptr when the draft layer is not used. conversation disk tier |
| `STRATA_DISPATCH_SERVED` | NOT_AN_OPTION | Diagnostic: served-path census counters (T-1605, T-1917 not run). diagnostics |
| `STRATA_DMA_COALESCE` | NEGATIVE | confirm -0.4 / -1.7 %: flat. Log: (box log) DMA coalescing |
| `STRATA_DMA_FLAG_WRITE` | NEGATIVE | -11.3 / -14.2 % (T-605). Log: (box log) DMA flag write |
| `STRATA_DOMAIN_PROFILES` | NEVER_TESTED | Seeds the expert tier from per-domain profiles (placement only). T-215 build check only; T-774 names no arm for it (MOD_PLAN: UNDECIDED). Estimate +0.6 to +1.5 hit points at start. Expert cache exists; program/expert_seed.hpp (128 |
| `STRATA_DOWN_SWIGLU` | NEGATIVE | confirm +1.0 / -0.8 % (T-845). Log: (box log) own projection |
| `STRATA_DOWN_T` | NEGATIVE | T-628: short -50.5 %, edit -42.3 % (`(box log) FFN sparsity (TEAL file) |
| `STRATA_DQ_Q8_PADLD` | NEGATIVE | T-2370: -0.04 to +0.10 % in all four cases; DROP Q8_0 dequant |
| `STRATA_DQ_Q8_VEC` | NEGATIVE | T-2370: -0.08 to +0.23 %; DROP Q8_0 dequant |
| `STRATA_DRAFT_CLIP` | NEGATIVE | confirm +0.4 / -1.8 %. Log: (box log) rafting |
| `STRATA_DRAFT_DUAL` | IN_MAIN_OTHER | Corrected 2027-01-01: main has it as engine arguments, `--draft auto` with `--draft-rule df2\|mtp\|learn` (generate.cpp); only the launcher switch was missing. No gain over DFlash2 (T-1961, T-1963, T-1990); kept by the owner, default off. |
| `STRATA_DRAFT_EARLY` | NEGATIVE | confirm -0.2 / -1.8 % (launched early on 34 of 68 to 197 of 198 windows, so it acted). Log: (box log) rafting |
| `STRATA_DRAFT_ENTROPY` | NEGATIVE | -13.7 / -21.0 %. Log: (box log) rafting |
| `STRATA_DRAFT_GUESS_NO1` | NEGATIVE | T-2416: changes nothing alone; T-2449 flat at n=6. Not upstream. draft policy |
| `STRATA_DRAFT_PROBE_FULL` | IN_MAIN_OTHER | Upstream does it unconditionally: spec/draft_policy.cpp:665-671 (need_probe in the winning-lookup return). Gain T-2416 edit +9.4 % is already in main. draft policy |
| `STRATA_DRAFT_ROUTE_MTP_MIN` | NOT_AN_OPTION | Prompt-size threshold of the dual drafter route. Parent STRATA_DRAFT_DUAL is not in main and not in any part list; T-1990 no gain, but the owner decided to KEEP it (T-1961). STRATA_DRAFT_DUAL |
| `STRATA_DRAFT_RULE` | IN_MAIN_OTHER | The engine argument `--draft-rule` in main. |
| `STRATA_DRAFT_SCALE` | NEGATIVE | -0.3 / -6.0 % (T-617). Log: (box log) rafting |
| `STRATA_DRAFT_SUFFIX_SKIP` | NEGATIVE | -15.6 / -19.6 %. Log: (box log) rafting |
| `STRATA_DRAFT_UFAC` | NEVER_TESTED | Cost fit for draft widths not measured yet (drafts only). Spec 156 is a skeleton, not run (T-763). old-untested: DROP, covered by SPEC_COST which is 0 in the served setup. draft_policy.cpp is in main. 1c4df6877 +123: small port. d |
| `STRATA_DS4_TQ_WORDS` | FOREIGN | Upstream switch of the dsv41 engine (v0.2.13). Its own comment: no gain on an R9700 (13.8 against 14.2 ms a token). upstream dsv41 |
| `STRATA_DUAL_LOOKUP_T` | NOT_AN_OPTION | Lookup width added in dual starts. Same parent; T-1990 no gain with real lookup-12. STRATA_DRAFT_DUAL |
| `STRATA_ENV_DEF` | NOT_AN_OPTION | STRATA_ENV_DEF is a source macro named in ft_src.sh. none |
| `STRATA_ENV_DUMP` | NOT_AN_OPTION | Diagnostic: prints effective STRATA_* at startup. diagnostics |
| `STRATA_EVENT_WAIT` | NEGATIVE | T-2183 (with --draft auto): no gain, arm within noise (screen n=2). window-end sync |
| `STRATA_EXP9_DOWN` | NEGATIVE | T-2123 (with STRATA_EXP_MODE=9, 42:10, Q2_0): -1.6 / +0.5 / +1.3 / -1.4 / -0.2 %, noise STRATA_EXP_MODE=9 (mode 9 is not in main) |
| `STRATA_EXP9_GU` | NOT_AN_OPTION | Per-format gate/up override of mode 9; no run ever set it (searched the result folders); old-untested-2026-12-31.md: DROP, no path on the served packs STRATA_EXP_MODE=9 |
| `STRATA_EXPDEC_NT` | NEGATIVE | -0.6 / -1.8 %. Log: (box log) EXPDEC |
| `STRATA_EXPDEC_SWIGLU` | NEGATIVE | Alone: +0.6 / +1.1 % (n=6, T-042). UNRESOLVED as part of a stack of seven exact switches: +6.4 % short, same text (T-635); confirm inconclusive, rerun never done (T-909). Log: (box log) EXPDEC |
| `STRATA_EXPDEC_V2` | NEGATIVE | +1.3 / -18.4 % (T-612). Log: (box log) EXPDEC |
| `STRATA_EXPERT_ENTROPY` | NOT_AN_OPTION | Measurement only: prints the compressibility of expert blobs, computes nothing differently. diagnostics (A29; EXPERT_ENTROPY_TIER is separate) |
| `STRATA_EXPERT_ENTROPY_TIER` | NEVER_TESTED | RAM saver: entropy-codes cold experts in the arena. Both screens were INERT: the log says "off: 0 blobs coded" (win6-94 and win8-107), so +4.9 / +1.6 % and +0.2 / -1.6 % measure nothing. Gain: RAM, not speed; unknown on IQ2_XS. Ol |
| `STRATA_EXPERT_ENTROPY_TIER_GIB` | NOT_AN_OPTION | Budget, floor, staging and threads. STRATA_EXPERT_ENTROPY_TIER |
| `STRATA_EXPERT_ENTROPY_TIER_MIN` | NOT_AN_OPTION | Budget, floor, staging and threads. STRATA_EXPERT_ENTROPY_TIER |
| `STRATA_EXPERT_ENTROPY_TIER_SLOTS` | NOT_AN_OPTION | Budget, floor, staging and threads. STRATA_EXPERT_ENTROPY_TIER |
| `STRATA_EXPERT_ENTROPY_TIER_THREADS` | NOT_AN_OPTION | Budget, floor, staging and threads. STRATA_EXPERT_ENTROPY_TIER |
| `STRATA_EXPERT_SLOTS_MAX` | NOT_AN_OPTION | Test knob: caps the expert slots so two runs hold the same experts. test-only |
| `STRATA_FAST_GDN` | NOT_AN_OPTION | Upstream test-only switch. diagnostics |
| `STRATA_FATTN` | OBSOLETE | strata-poly engine switch; the engine is not in main and stays out by owner decision (MOD_PLAN.md:1764, T-794, T-867). strata-poly |
| `STRATA_FDEC` | OBSOLETE | strata-poly engine switch; the engine is not in main and stays out by owner decision (MOD_PLAN.md:1764, T-794, T-867). strata-poly |
| `STRATA_FDEC_FROM` | OBSOLETE | Start step of FDEC, strata-poly only. strata-poly |
| `STRATA_FETCH_ADMIT` | IN_MAIN_OTHER | The fork name for STRATA_ADAPT_FETCH, which wins when both are set; main reads STRATA_ADAPT_FETCH. STRATA_ADAPT_FETCH |
| `STRATA_FETCH_BLOCKS` | NEGATIVE | T-814 short +2.5 % / edit -0.6 %, text differed; T-2449 fetch-blocks192 flat at n=6 (the 96-block value got no confirm). PCIe share copy grid |
| `STRATA_FLAG_DIAG_VERDICTS` | NOT_AN_OPTION | Path of a diagnostics file. status page |
| `STRATA_FORK_FIX_TEST` | NOT_AN_OPTION | Test hook. diagnostics |
| `STRATA_FRAGILE_BRAKE` | NOT_AN_OPTION | Budget brake and factor. STRATA_FRAGILE_RECHECK |
| `STRATA_FRAGILE_K0` | NOT_AN_OPTION | Budget brake and factor. STRATA_FRAGILE_RECHECK |
| `STRATA_FRAGILE_RECHECK` | NEGATIVE | standin-recheck -10.9 / +5.5 %, lossy; the HotRod stand-in family is closed (T-901, T-961). Log: (box log) HotRod stand-ins |
| `STRATA_FREE_SETTLE_MS` | NEGATIVE | T-963 spec 191: short -0.2, edit +0.9 % (box log) . No proof line, so it may have been inert. Robustness, not speed. VRAM settle wait |
| `STRATA_FS_AFFINITY` | NEVER_TESTED | Affinity table as a second prediction source of the foresight swap (ExFlow). The only run was inert: it set no STRATA_FS_SLOTS, without which the swap space is not created (T-814 +2.5 +-2.2 % short is noise; (box log) . Needs FS_S |
| `STRATA_FS_STALE_DROP` | NEGATIVE | confirm -0.2 / -1.7 %. Log: (box log) expert prefetch ring |
| `STRATA_FUSE_COMBINE` | NEGATIVE | -14.6 / -3.7 %. Log: (box log) kernel fusion |
| `STRATA_FUSE_PLAN` | NEGATIVE | -27.5 / -4.0 %. Log: (box log) kernel fusion |
| `STRATA_FUSE_QGEMV` | NEGATIVE | confirm +0.3 / -0.8 % (screen +4.0 / +3.7 % with MMVF_ROWS). Log: (box log) kernel fusion |
| `STRATA_FUSE_SHGATE` | NEGATIVE | -3.2 / -4.2 %. Log: (box log) kernel fusion |
| `STRATA_FUSE_SWIGLU_DOWN` | NEGATIVE | -10.1 / -24.5 %. Log: (box log) kernel fusion |
| `STRATA_GDN_AB_MULTI_EXACT` | NEGATIVE | T-2464 -0.25 / -0.05 / +0.44 / +0.17 % (exact). gdn_ab_multi 7/8-token instances |
| `STRATA_GDN_COLS` | OBSOLETE | strata-poly engine switch; the engine is not in main and stays out by owner decision (MOD_PLAN.md:1764, T-794, T-867). strata-poly |
| `STRATA_GDN_NORM128` | NEGATIVE | -6.8 / +1.4 %. Log: (box log) GDN norm |
| `STRATA_GDN_SNAP_IN_CHUNK` | NEVER_TESTED | Snapshot inside a prompt chunk. Only the rule, host test and kernel are coded; the prompt loop was never wired, so nothing can be measured. Gain unknown (cheaper checkpoints). gdn_snap.hpp is not in main: large to finish. Logs: no |
| `STRATA_GDN_SPECLA` | NEGATIVE | confirm -3.9 / -1.9 %. Log: (box log) GDN checkpoints |
| `STRATA_GDN_WMMA_PREFILL` | NEGATIVE | T-1027 / T-1503: -9.5 % longdec64k; also falls back on q4_lite (T-2316). prompt GDN scan |
| `STRATA_GEMM_SMALL_TILED` | OBSOLETE | strata-poly only, engine out by owner decision. =0 measured -7.2 / -7.7 % (T-787), so the tiled path was the better one there. strata-poly |
| `STRATA_GEN_LINE_CACHE` | NEVER_TESTED | Caches the id text of the GEN line in the server (exact). Spec 750 arm never ran (only the timelines arm did, (box log) . Ceiling under 1 % of a reusing turn (T-1832, T-1833). terminal/serve/server.py is in main. gen_line.py 52 li |
| `STRATA_GPU_DPP_SHFL` | NEGATIVE | T-2052: dpp arm +6 / +1 / -2 / +1 %, inside noise; T-2061 ceiling 0-1 %; bit-exact T-2053 IQ3_S expert kernels |
| `STRATA_GPU_GLOBAL_WEIGHTS` | NEGATIVE | T-2052: -9 / +1 / -1 / +1 %; T-2053 bit-exact IQ3_S expert kernels |
| `STRATA_GPU_MOE_WAVES` | NEGATIVE | T-2052: -7 / +1 / +0 / -1 %; T-2053 bit-exact IQ3_S expert kernels |
| `STRATA_GPU_NT_LOADS` | NEGATIVE | T-2049: +4 / -22 / +1 / +0 %, no gain; T-2053 bit-exact IQ3_S expert kernels |
| `STRATA_GPU_POWER_PROFILE` | NEGATIVE | T-2201: +0.9 to +2.5 % inside noise, cold 32K prompt -3.0 %. amdgpu COMPUTE profile |
| `STRATA_GRAPH_LINEAR` | NEVER_TESTED | One launch instead of three copies at a layer-split handoff (exact). Reaches only a two-GPU layer split, so it cannot run on this one-card box (T-736). copy_from_mapped_multi exists in main; 4e57ced976 (+187 lines, shared with 3 o |
| `STRATA_GRUP_PF` | NEGATIVE | -4.7 / +1.0 %. Log: (box log) GR up prefetch |
| `STRATA_GRUP_WIDE` | NEGATIVE | confirm +1.9 / -1.5 %. Log: (box log) GR up wide |
| `STRATA_GR_DOWN_HIP` | FOREIGN | Patrick's (AlligatorDan) kernel, b0c441354 / f8b777da63. Also flat (lost-in-port 2026-12-24), PR 9516 superseded or no gain. HC kernels (AlligatorDan) |
| `STRATA_GR_DOWN_PF` | NEGATIVE | T-1702 had +3 to +6 %; later T-1746 confirm against plain: short +1.8, edit -1.7, 32K -0.7 %, no difference; lost-in-port: flat hyper-connection down |
| `STRATA_GR_FUSE` | NEGATIVE | confirm +1.7 / -1.7 %. Log: (box log) HC read fusion |
| `STRATA_GR_INJ_CHECK` | NOT_AN_OPTION | Check hook. diagnostics |
| `STRATA_GR_INJ_UP` | IN_MAIN_OTHER | int8 inject rows: `engine/src/kernels/cuda/rdna_gr.cu` (inject_slice, inject_slice_q8_raw; on by STRATA_GR_RDNA / HIP_FAST_DEC, int8 weights by HC_Q8 / HC_REQ8). Never confirmed alone anyway (T-1019 inconclusive) RDNA3 hyper-conne |
| `STRATA_GR_Q32_PL` | NEVER_TESTED | Pipeline variant of the HC read q32 kernel. Gain unknown, probably small. STRATA_GR_Q32_G exists in main, this variant does not. STRATA_GR_Q32_G |
| `STRATA_GR_RDNA_A8` | IN_MAIN_OTHER | rdna_gr.cu `rdna_gr_down_a8` and the A8 template of the up kernel, under STRATA_HC_REQ8. T-378 weak / mixed (+1.9 / +1.8 %) RDNA3 hyper-connection read |
| `STRATA_GR_RDNA_ONLY` | NOT_AN_OPTION | Bench selector. STRATA_GR_RDNA |
| `STRATA_GR_RDNA_Q8` | IN_MAIN_OTHER | rdna_gr.cu `rdna_gr_down_q8_raw` (raw Q8_0 under STRATA_HC_Q8) and int8 per-32 under STRATA_HC_REQ8. Inconclusive on the old line (T-1024) RDNA3 hyper-connection read |
| `STRATA_GR_RDNA_RW` | NOT_AN_OPTION | Read variant 0 to 2, default 2. STRATA_GR_RDNA |
| `STRATA_GR_UPPRE` | NEGATIVE | -18.4 / -22.4 %. Log: (box log) HC read |
| `STRATA_GR_UP_HIP` | FOREIGN | Same as GR_DOWN_HIP. HC kernels (AlligatorDan) |
| `STRATA_HC_GATED16` | NEGATIVE | T-2430 hc-gated16: prompt +0.2 / +0.5 / +0.1 % at 3K / 10K / 64K, flat (dev-relative; no proof line, so may have been inert). Earlier T-630 aborted before the arm. HC gated read FP16 |
| `STRATA_HC_PERSIST_Q8` | NEGATIVE | -27.4 / +0.1 %. Log: (box log) persistent HC |
| `STRATA_HC_WN4` | NEGATIVE | T-2430 hc-wn4: prompt -0.4 / -0.6 % flat (dev-relative). The T-626 arm was inert (kernel landed later, 2b76efb3f3). HC write+norm kernel |
| `STRATA_HEAD_ARGMAX_FUSED` | NEGATIVE | -2.3 / -2.4 % (T-812). Log: (box log) verify head |
| `STRATA_HEAD_BOUND_PRUNE` | NEGATIVE | T-2446: KILLED, head time +2.8 % / +7.9 %. LM head pruning |
| `STRATA_HEAD_DUMP` | NOT_AN_OPTION | Diagnostic: dumps final hidden rows for the offline head_bound tool. HEAD_BOUND_PRUNE offline tool |
| `STRATA_HEAD_DUMP_MAX_ROWS` | NOT_AN_OPTION | Row limit of HEAD_DUMP. HEAD_DUMP |
| `STRATA_HEAD_SAMPLE` | NEGATIVE | -6.9 / -39.6 %. Log: (box log) on-device sampling |
| `STRATA_HEAD_SHORTLIST` | NEVER_TESTED | Lossy clustered output head. Only host tests (T-672, T-694, T-759); quality gate spec 131 never run. On av-leads only the reference mask form is wired (no speed-up); ceiling 1.9-4.2 % of a verify window (T-691). Head path exists.  |
| `STRATA_HEAD_SHORTLIST_CLUSTERS_SCORED` | NOT_AN_OPTION | Cluster count of the shortlist head. Parent is a lossy reference form with no kernel; quality gate spec 131 never run (MOD_PLAN:3450). STRATA_HEAD_SHORTLIST |
| `STRATA_HEAD_SHORTLIST_GATHER` | NOT_AN_OPTION | Kernel form of the lossy shortlist; spec 155 never ran (T-761) and the parent never passed a gate. STRATA_HEAD_SHORTLIST |
| `STRATA_HEAD_WIDE_GRID` | NOT_AN_OPTION | Grid override of the old HIP head_wide.cu (gfx1030 port, 80b0d34ba). Parent flat in the same speed state (T-2449, n=6). Main's STRATA_HEAD_WIDE is a different upstream kernel (2048 inputs, 9 to 32 tokens; head_wide.hpp). STRATA_HE |
| `STRATA_HEAD_WIDE_V` | NOT_AN_OPTION | Kernel variant 2 or 3 of the same old kernel. STRATA_HEAD_WIDE (old HIP form) |
| `STRATA_HIDDEN_DUMP` | NOT_AN_OPTION | Dumps hidden rows for training (T-641, dumped nothing). diagnostics (A19) |
| `STRATA_HIPBLASLT_AUTOTUNE` | POSITIVE_MISSING | T-2100 (old base): with no tuning table 2548 tok/s prompt against 2181 (heuristic) and 2575 (table); about +31 % over the no-table fallback of about 1940 (T-2091, another run). 0 % with a valid table. T-2127: on Q2_0, with only th |
| `STRATA_HIPBLASLT_AUTOTUNE_BUDGET_S` | NOT_AN_OPTION | Time budget of the autotune (60 s). STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_CACHE` | NOT_AN_OPTION | Cache file of the winners. STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_MARGIN_PCT` | NOT_AN_OPTION | Win margin before a candidate replaces the heuristic. STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_MAX_MIB` | NOT_AN_OPTION | Scratch cap (768 MiB). STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_N` | NOT_AN_OPTION | Candidates timed per shape. STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_SHAPES` | NOT_AN_OPTION | Shape list file. STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_AUTOTUNE_SPLITK` | NOT_AN_OPTION | Also tries split-K; default off, not measured alone. STRATA_HIPBLASLT_AUTOTUNE |
| `STRATA_HIPBLASLT_DESC_CACHE` | NEGATIVE | T-101 drop; T-1202 short -2, edit 0, long64k prompt +4 %; rescreen s307b edit -8.9, long3k +7.8, long64k -0.0 %: drop. No gain repeated (`(box log) hipBLASLt |
| `STRATA_HIPBLASLT_HEURISTIC` | NEGATIVE | T-2090 / T-2091: the tuned table main ships beats it by +17 to +21 % (T-2127: -12.5 %). It did beat the no-table fallback by +10 to +12 %; main has no heuristic for calls without a row (falls back to hipBLASEx), except its own bf1 |
| `STRATA_HIPBLASLT_HEURISTIC_COUNT` | NOT_AN_OPTION | Top N of the heuristic; never tested (T-1918 pending). Parent is not read by main and is not on this list. STRATA_HIPBLASLT_HEURISTIC |
| `STRATA_HIPBLASLT_NAMEKEY` | NEGATIVE | T-2099: name-keyed table 2546 against 2548 tok/s: no speed gain. It is a safety guard (rejects wrong rows by name). hipBLASLt table format V3 |
| `STRATA_HIPBLASLT_REPORT` | NOT_AN_OPTION | Diagnostic: table health line and per-shape counts. hipBLASLt table loader |
| `STRATA_HIPBLASLT_TABLE_MIN_APPLIED` | NOT_AN_OPTION | Refuses to start when too few table rows apply; a guard hipBLASLt table policy |
| `STRATA_HIPBLASLT_TABLE_NEAREST` | NOT_AN_OPTION | Table-loader policy (take an older table); never set in a run hipBLASLt table policy |
| `STRATA_HIPBLASLT_TABLE_STRICT` | NOT_AN_OPTION | Refuse / report mode of the table; verified T-2098; not a speed switch hipBLASLt table policy |
| `STRATA_HIPBLASLT_TUNING_V` | NOT_AN_OPTION | Header magic of the tuning file format, not a setting. none |
| `STRATA_HIPBLASLT_TUNING_V3` | NOT_AN_OPTION | Header magic of the tuning file format, not a setting. none |
| `STRATA_HIPBLASLT_WARM` | NEGATIVE | T-2094: edit +4.7, long64k +0.9, short +6.0 %, inside noise; "do not change steady-state speed" hipBLASLt first call |
| `STRATA_HIPBLASLT_WARMUP` | NEGATIVE | T-2094: edit -3.8, long64k +1.3, short +0.0 %: drop hipBLASLt first call |
| `STRATA_HIPBLASLT_WARMUP_MAX_MIB` | NOT_AN_OPTION | Scratch cap of the warmup. Parent never tested (T-1918 pending), not read by main, not on this list. STRATA_HIPBLASLT_WARMUP |
| `STRATA_HIPBLASLT_WARN_MISSING` | NOT_AN_OPTION | Prints when the table is silently unused and which shapes fall back; diagnostic hipBLASLt table policy |
| `STRATA_HIP_DPP_SHFL` | NEVER_TESTED | No speed figure: the build option built (nbmake-dpp) but the run `nbiso-dpp` ended rc 2. Register-move wave shuffles on gfx11, bitwise the same. On `up/re-dpp-shfl` 9615b10b3 (4 files, +310); the closest test (STRATA_GPU_DPP_SHFL) |
| `STRATA_HIP_GLOBAL_WEIGHTS` | NEVER_TESTED | Build macro: global loads instead of flat loads in EXPDEC. Compile census only (T-050: GPU A/B pending). Gain unknown; the later runtime raw-buffer switch (T-894) covers other kernels. iq_kernels build macro |
| `STRATA_HIP_RAW_BUFFER_WEIGHTS` | NEGATIVE | T-2308 end to end, n=3: short +6.4 +-7.4, edit -1.7 +-3.0, 32K +1.6 +-5.6 %; T-2464 +0.70 / +0.09 %. Microbench up to +9.4 % (T-2253) RDNA dense GEMVs (L11) |
| `STRATA_HIP_VRAM_ELASTIC` | NEGATIVE | Screen with the proof line present: short -16.6, edit +38.2 %, both inside the interval: drop (`(box log) . Its job is giving VRAM back, not speed; main's `--vram-elastic` expert cache is not available on this HIP build (`expert_c |
| `STRATA_HIP_WMMA_Q4` | NEGATIVE | Q4_0 KV only: prompts -19.0 % at 32K, +33.7 % at 64K against the fp32 path (edit -9.6 %); int8 KV, which is served, was faster (+37.1 %) (T-768). Judgement call: a gain in one case only. Log: (box log) Q4_0 KV attention |
| `STRATA_HOT_OVERLAY` | NEVER_TESTED | Lossy higher-precision copy of the hottest experts. Serving was never wired; the switch only checks the file and logs a plan (T-2223). Possible gain: unknown (quality or memory, not speed). Hooked expert kernels exist; the overlay |
| `STRATA_HYDRA_TOP2` | NEGATIVE | T-626: arm ssd-lite-hydra +2.3 % short, -14.5 % edit (old base). Measured only together with STRATA_SSD_LITE. Hydra top-2 drafter |
| `STRATA_IC_WARM_DEFER` | NEGATIVE | T-963 spec 203: short -1.2 to +0.6 %, edit -10.4 to -3.6 %: dropped. STRATA_IC_WARM_MB |
| `STRATA_IC_WARM_MB` | NEGATIVE | T-963 / T-964: warm64 short -0.2 % +-9.7, edit +1.9 % +-3.8: no difference. instruction cache warm |
| `STRATA_IDLE_ADAPT` | NEGATIVE | confirm -0.3 / -2.1 %; ceiling 0.26 % (T-449). Log: (box log) idle tier rounds |
| `STRATA_IDLE_ADAPT_DRAIN` | NEVER_TESTED | Finishes the adapt round in flight while idle, so the next request does not wait for it (exact reorder). Host tests only (T-1830); spec 750 arm never ran. Gain: that wait at request start, size not measured. The adapt tick is in m |
| `STRATA_INK_DEC_SPLITS` | IN_MAIN_OTHER | STRATA_INK_GQA_SHARED=1 uses up to 16 KV splits on the same one-token global visits (`ink_hip_backend.hip.cpp` 9843, `ink_hip_gqa.hip.h`), and measured better: +20 / +35 / +51 % plain decode at 32K / 64K / 118K (T-2117) against +1 |
| `STRATA_INK_DEC_SPLITS_MIN_CTX` | NOT_AN_OPTION | Threshold of DEC_SPLITS STRATA_INK_DEC_SPLITS |
| `STRATA_INK_DF2_KV_COST` | NEGATIVE | T-2119: -6 / -11 % at 64K / 118K; T-2335 flat DFlash2 window model |
| `STRATA_INK_DSPARK` | NEVER_TESTED | T-1730: launcher unit tests only; no engine run found. Drafts with DSpark instead of DFlash 2; gain unknown. Main's engine still parses `--dspark` (`ink_main.cpp:1186`); whether it loads a DSpark file is not verified. ade4a235e (+ |
| `STRATA_INK_FAST_ATTN_GLOBAL` | NOT_AN_OPTION | One part of the bundle STRATA_INK_GFX11_FAST, which main has (global visits use the fused kernel). Alone +1.2 / +7.7 % prefill (T-2318) STRATA_INK_GFX11_FAST |
| `STRATA_INK_FAST_ATTN_SWA` | NOT_AN_OPTION | Part of the bundle in main; alone +4.3 / +3.8 % (T-2318) STRATA_INK_GFX11_FAST |
| `STRATA_INK_FAST_CHUNK` | NOT_AN_OPTION | Part of the bundle in main (STRATA_INK_GFX11_CHUNK); alone 0 (T-2304) STRATA_INK_GFX11_FAST |
| `STRATA_INK_FAST_FLUSH` | NOT_AN_OPTION | Part of the bundle in main (non-blocking flush); alone 0 (T-2304) STRATA_INK_GFX11_FAST |
| `STRATA_INK_FAST_LOOPCTRL` | NOT_AN_OPTION | Part of the bundle in main (k1_loop_ctrl_fused_norm_halo); alone 0 (T-2304) STRATA_INK_GFX11_FAST |
| `STRATA_INK_GQA_CHUNK` | NOT_AN_OPTION | Fixed at its default 256 in main STRATA_INK_GQA_SHARED |
| `STRATA_INK_GQA_SPLITS` | NOT_AN_OPTION | Fixed at its default 16 in main STRATA_INK_GQA_SHARED |
| `STRATA_INK_KV_INT8` | NEGATIVE | T-2335 quality gate FAIL (KL 0.0052), decode -2.5 / -3.3 %; T-2119 loss; excised by a02a14b0a Inkling KV |
| `STRATA_INK_LOOKUP` | POSITIVE_MISSING | T-2335 screen, n=2: edit decode +17.25 % (control spread 16.0 %, so only just above it), 4K -0.93 %, 32K -3.08 %, text identical; the confirm was never run (`(box log) . Main has lookup drafting only in the Strix Halo set. f5e7ae3 |
| `STRATA_INK_LOOKUP_MAX` | NOT_AN_OPTION | Draft length of INK_LOOKUP STRATA_INK_LOOKUP |
| `STRATA_INK_Q8_TRUNK` | POSITIVE_MISSING | Plain decode (--draft off, n=3, control drift none): q8trunk +8.6 / +6.5 / +4.9 % at 4K / 32K / 64K, q8qkv (_WO=0) +8.4 / +6.3 / +4.9 % (`(box log) proof "24 of 24 layers hold a Q8 copy"). With DFlash2, noisy: +3.0 / +7.3 / +1.3 % |
| `STRATA_INK_Q8_TRUNK_WO` | NOT_AN_OPTION | =0 keeps wo on BF16. Parent: q8trunk +7.3 % inside the noise at 32K, prompts unchanged, lossy (T-2304). Parent is not read by main and is not on this list. STRATA_INK_Q8_TRUNK |
| `STRATA_INK_Q8_UNEMBED` | NEGATIVE | Measured on the box (lossy switch): on SQ-10 it is a NOOP, the unembedding is already held at 8 bit or less; 61.2 tok/s, +0.2 %. Missed by T-2304. Log: (box log) (NOOP_ARMS=q8unembed q8both). Another Inkling pack with a wider unem |
| `STRATA_INK_ROUTE_TRACE` | NOT_AN_OPTION | Writes a routing trace diagnostic |
| `STRATA_INK_SYNC_H2D` | NEGATIVE | Speed flat (T-2335: -0.16 / -0.43 % decode). It is a hedge against a copy corruption a fork saw on gfx1101 Windows (LEADS AE4), never reproduced; that hedge is not in main correctness hedge |
| `STRATA_INK_VERIFY_ECAP` | NEGATIVE | T-2119 no gain; T-2335 edit -3.5 %, others +0.07 % DFlash2 verify |
| `STRATA_IOMMU_CHECK` | NOT_AN_OPTION | Diagnostic start-up note about the IOMMU. diagnostics |
| `STRATA_IO_URING` | NEGATIVE | +0.0 / -2.3 %, -0.2 / +0.1 %: flat. Log: (box log) CPU-side io_uring |
| `STRATA_IQ2S_PAIR` | NEGATIVE | neutral (T-008). IQ2_S decode |
| `STRATA_IQ2XS_GUPAIR` | NEGATIVE | Screens showed gains, confirm T-1949 flat (edit -4.8 / -1.5, 32K +1.7 %); later "promote" was a slow late base (T-2183) CPU IQ2_XS rows |
| `STRATA_IQ2XS_SCTAB` | NEGATIVE | T-1949: edit -1.0 / -0.6, 32K +1.7 %: drop; T-2183 CPU IQ2_XS rows |
| `STRATA_IQ4_W4A8` | FOREIGN | Upstream switch (read in upstream v0.2.13); NVIDIA kernel that follows llama.cpp MMQ arithmetic (clean-room rule). upstream W4A8 kernel |
| `STRATA_IQ_LUT_DUP` | NEVER_TESTED | Duplicated codebook in LDS (exact). No engine run; ceiling 0.15 to 0.55 % of kernel time, dropped on that ceiling (T-046, T-060). Not worth a run. iq_kernels |
| `STRATA_IQ_SIGN_FAST` | NEGATIVE | T-038 short -11.3, edit +5.3 %, no difference; in the 7-switch stack T-909 edit +5.4 +-5.4 %, no difference CPU / IQ decode |
| `STRATA_IQ_SILU_VEXP` | NEGATIVE | T-1949 flat (edit -3.1 / +1.5 %); T-2174 no effect CPU gate/up rows |
| `STRATA_KEEP_REASONING` | IN_MAIN_OTHER | Main does this by default: terminal/serve/server.py `_restore_reasoning` (def near line 9604, called at 9133); preserve_thinking passthrough in frontend.py `preserve_kwargs`. reasoning keeper |
| `STRATA_KNOB_TRIAL` | NEGATIVE | +0.8 / -0.1 % (T-927). Log: (box log) online tuning |
| `STRATA_KNOB_TRIAL_CANDIDATES` | NOT_AN_OPTION | Candidate list and minimum. STRATA_KNOB_TRIAL |
| `STRATA_KNOB_TRIAL_MIN_TOKENS` | NOT_AN_OPTION | Candidate list and minimum. STRATA_KNOB_TRIAL |
| `STRATA_KTUNE_SCORES` | NEGATIVE | T-1947: edit -7.4, 32K -1.7 % QSA kernels |
| `STRATA_KTUNE_TOPK` | NEGATIVE | T-1940, fast rows: +0.6 / +2.8 %, long64k +0.5 %, under the 3 % lossy bar (the +14.7 % in s950.stdout comes from a slow base) QSA kernels |
| `STRATA_KV_PF_RESIDENT` | NEGATIVE | prompts -1.1 / -0.1 / -0.1 %. Log: (box log) K/V prefill resident |
| `STRATA_KV_RING_ADAPT` | NEGATIVE | DROPPED (T-291): adaptive ring no faster than static rings. K/V ring |
| `STRATA_KV_STAGE_REQ` | NEGATIVE | prompts +0.7 / +1.1 / +0.1 %: no speed gain. Its memory saving was not measured. Log: (box log) K/V staging pool |
| `STRATA_LAUNCH_CHECK_VERBOSE` | NOT_AN_OPTION | Verbose launch check, used to debug PF_COMBINE_WRITE. diagnostics |
| `STRATA_LDS_ONLY_BARRIER` | NEGATIVE | T-2448: prompts +0.4 / +0.5 / 0.0 % (3K / 10K / 64K, n=4): flat. The decode-kernel build macro of the same name was not measured. prefill bundle |
| `STRATA_LIGHT_EXPERT_CPU` | NEGATIVE | -24.9 / +1.6 %. Log: (box log) light experts on CPU |
| `STRATA_LIGHT_EXPERT_MAX_MIB` | NOT_AN_OPTION | Size gate. STRATA_LIGHT_EXPERT_CPU |
| `STRATA_LINK_DEFAULTS` | NEGATIVE | confirm -3.8 / -0.9 % (screen +12.4 / +28.4 % was noise). Log: (box log) PCIe link defaults |
| `STRATA_LOAD_DONTNEED` | IN_MAIN_OTHER | Main drops the page cache behind each chunk of experts.bin by default (engine/include/strata/core/page_cache_drop.hpp). expert load |
| `STRATA_LOG_ROTATE_MIB` | IN_MAIN_OTHER | Main rotates the engine log before a start (terminal/strata_control/runtime.py:847 _rotate_log), with a fixed size. A plain `serve` start was not checked. engine log |
| `STRATA_LOOKAHEAD_AFTER_PUB` | NEGATIVE | -21.0 / -14.1 % (T-612). Log: (box log) lookahead |
| `STRATA_LOOKAHEAD_B` | NOT_AN_OPTION | Predictor budget. LOOKAHEAD_WEIGHTS |
| `STRATA_LOOKAHEAD_CTRL` | NOT_AN_OPTION | Control measurement of the look-ahead hit rate (T-711 not run). LOOKAHEAD_WEIGHTS (measurement) |
| `STRATA_LOOKAHEAD_GPU` | NEGATIVE | T-2027: worse on the launch-diet stack; port screens s302 -27 / -21 %, s317 long64k -26 % routing prefetch |
| `STRATA_LOOKAHEAD_SKIP_DROPPED` | NEGATIVE | -14 to -24 % short, -29 to -44 % edit (T-808). Log: (box log) lookahead |
| `STRATA_LOOKAHEAD_SKIP_RES` | NEGATIVE | -0.2 / -0.1 % (T-617). Log: (box log) lookahead |
| `STRATA_LOOKAHEAD_TAU` | NOT_AN_OPTION | Score floor. LOOKAHEAD_WEIGHTS |
| `STRATA_LOOKAHEAD_WEIGHTS` | NEVER_TESTED | Trained next-layer expert predictor (placement only). Logic tested on synthetic data (T-704); no data run, so no weight file (T-710); spec 136 not run. Gain unknown. Expert source is in main. d5c43fe2e +697: large (needs training) |
| `STRATA_LOOKUP_COPYLANE` | NEGATIVE | chain3 +2.7 / -4.8 %, chain7 -0.2 / -4.1 % (T-963); the later +8 / +12 % screen matched its own control (T-1692). Log: (box log) lookup chain source |
| `STRATA_LOOKUP_DT_DEFAULT` | POSITIVE_MISSING | Off switch of a launcher default (Qwen4 UD-IQ4_XS on gfx1100: --lookup-max-t 16, --lookup-sizes 10,12,16, DROP_TAIL, MIN_CUM_P). Old base: edit +33.9 %, short -1.5 % for the whole recipe (commit 83115e69f); lookup 16 with PROBE_FU |
| `STRATA_LOOKUP_OLDER` | NEGATIVE | T-617: lookup-older8 short -1.6 %, edit -2.0 %. suffix drafter |
| `STRATA_LOOKUP_PROBE_AFTER` | NEGATIVE | T-2424 / T-2450: no effect on the short loss; the upstream draft probe fix already covers the case. draft policy |
| `STRATA_LOOP_BEHAVIOUR` | NEVER_TESTED | pancake's own add-on inside Maya's loop guard: logs (or notes to the model) edits without a test run. No speed; needs the guard ported first. No result file beyond name lists. loop guard |
| `STRATA_LOOP_BEHAVIOUR_EDITS` | NOT_AN_OPTION | Thresholds. STRATA_LOOP_BEHAVIOUR |
| `STRATA_LOOP_BEHAVIOUR_READS` | NOT_AN_OPTION | Thresholds. STRATA_LOOP_BEHAVIOUR |
| `STRATA_LOOP_GUARD` | FOREIGN | Project Maya loop_guard.py (MIT), logic unchanged. Never measured. The whole feature is absent from main. loop guard |
| `STRATA_LOOP_GUARD_COLLAPSE_MAX` | FOREIGN | Sub-setting of loop_guard.py, ported unchanged from Project Maya (MIT). Never measured. The whole loop guard is absent from main (no loop_guard.py), see notes. STRATA_LOOP_GUARD |
| `STRATA_LQER` | NEGATIVE | T-628: lqer8 short -22.5, edit -14.3 % (`(box log) low-rank error correction |
| `STRATA_LQER_MATCH` | NOT_AN_OPTION | Tensor-name filter of LQER STRATA_LQER |
| `STRATA_MCP_ASYNC` | NEGATIVE | T-821: success +0.0 pts, 7.3 s against 6.9 s per success; INCONCLUSIVE (n=24), engine logs not checked. No speed gain. server-side MCP |
| `STRATA_MCP_EARLY_STOP` | NEGATIVE | T-821: -4.2 pts, 8.5 s against 6.9 s per success; INCONCLUSIVE, no gain. server-side MCP |
| `STRATA_MCP_SPEC` | NEGATIVE | T-821: +0.0 pts, 7.5 s against 6.9 s per success; INCONCLUSIVE, no gain. server-side MCP |
| `STRATA_MCP_SPEC_MAX` | NOT_AN_OPTION | Size limit of speculative results. STRATA_MCP_SPEC |
| `STRATA_MCP_SPEC_TOOLS` | NOT_AN_OPTION | Regex of the tools allowed to run early. STRATA_MCP_SPEC |
| `STRATA_MCP_SPEC_TTL_S` | NOT_AN_OPTION | Lifetime of a speculative result. STRATA_MCP_SPEC |
| `STRATA_MISS_BUDGET` | NEVER_TESTED | Skips the least important missed experts per token (LOSSY). Rule test only (T-732); specs 144 / 998 not run. Gain unknown. Expert source is in main. 948aa8013 +180: small port plus quality gate. miss budget |
| `STRATA_MISS_SKIP_CUM` | NEGATIVE | cum90 -9.3 / -9.7 %, cum95 -1.2 / -0.1 %, lossy. Log: (box log) miss skip |
| `STRATA_MISS_SKIP_W` | NEGATIVE | -13 to -16 % short, -18 to -45 % edit, lossy. Log: (box log) miss skip |
| `STRATA_MMQ_LINEAR` | FOREIGN | llama.cpp MMQ split (llama.cpp #31047); MMQ is barred. Also T-630: prompts -43 / -12 % (n=1). llama.cpp MMQ |
| `STRATA_MMVF_AUX` | NEGATIVE | -15.2 / -29.0 %. Log: (box log) BF16 projections |
| `STRATA_MMVF_EXACT78` | NEGATIVE | T-2027: no exact switch beats the stack beyond noise; local-trees: flat BF16 GEMV |
| `STRATA_MMVF_ROWS1` | NEGATIVE | T-612 short -24.6 %, edit +1.1 % (old base); T-2448 rows1 -0.3 / 0.0 % (Qwen4): kill rule met. decode bundle |
| `STRATA_MMVQ_ILP_ROWS` | NOT_AN_OPTION | Row table override. STRATA_MMVQ_IL_PLAIN |
| `STRATA_MMVQ_IL_CHECK` | NOT_AN_OPTION | Diagnostic check (T-678: +0.0 / -0.3 %). STRATA_MMVQ_IL_PLAIN |
| `STRATA_MMVQ_IL_PLAIN` | NEGATIVE | first crashed (T-602); fixed run -13.1 / -10.3 %, the cost of GR_RDNA=0 (T-649, T-650). Log: (box log) interleaved MMVQ |
| `STRATA_MMVQ_R` | IN_MAIN_OTHER | Same idea as STRATA_MMVQ_WAVE_R (rows per wave), main engine/src/kernels/cuda/native_mmvq.cu about 3865. STRATA_MMVQ_WAVE_R |
| `STRATA_MMVQ_SET` | NEGATIVE | confirm -1.1 / -4.3 %. Log: (box log) MMVQ row sets |
| `STRATA_MMVQ_WAVE_ROWS` | NEVER_TESTED | Rows-per-wave table for the wave kernel (bitwise). Built-in table is gfx906 only and empty on RDNA; on gfx1100 it needs a hand-written sweep spec. Author figure +4.0 % on MI50. native_mmvq_wave_kernel exists in main. The only scre |
| `STRATA_MOBILE` | NEGATIVE | +0.4 / -5.3 %. Log: (box log) mobile experts |
| `STRATA_MODEL` | NOT_AN_OPTION | Model path of bench_win.py. none |
| `STRATA_MOE_MAX_BM` | NEGATIVE | prompts -38.6 % (T-801); retest +0.3 %. Log: (box log) F16 expert kernels |
| `STRATA_MSG_CKPT_TAIL` | IN_MAIN_OTHER | Main has the same checkpoint in front of the last message: STRATA_CACHE_MESSAGE_BOUNDARY=1 (program/message_boundary.hpp, generate.cpp:37437), opt-in, prefixes of 8192 tokens or more. The fork form measured -37 % prompt time on re |
| `STRATA_MTP_DROP_TAIL` | NEGATIVE | T-2476 (0.2.45, served Qwen4): edit -0.2, code +0.7, explain -1.6 %; 651 of 660 drafts accepted. Overrules T-2433 / T-2435 (+10 %) and T-2439 (+33.9 % with lookup 16) from an older base. Ready on restore-droptail 1e7b931600 and up |
| `STRATA_MTP_EAGER` | NEGATIVE | +8.6 +-27 / +1.6 %, dropped (T-136, T-145); token forcing passed. Log: (box log) MTP drafting |
| `STRATA_MTP_HC_Q8` | NEGATIVE | -1.0 / -7.9 % (T-617). Log: (box log) MTP draft layer |
| `STRATA_MTP_IN_VERIFY` | NEGATIVE | confirm +0.2 / -1.8 %. Log: (box log) MTP in verify graph |
| `STRATA_MTP_MIN_CUM_P` | NEGATIVE | T-2476 (0.2.45, 2 starts): edit -0.2 %, code +0.7 %, explain -1.6 %. Overrules T-2433 (+10 %). STRATA_MTP_DROP_TAIL |
| `STRATA_MTP_NATIVE_SLOTS` | IN_MAIN_OTHER | Default now: main mtp.cpp `can_draft_rows` (about line 3829) accepts native-expert sidecars and only requires all slots alike; the batched draft has a native_experts_ branch. batched slot drafting |
| `STRATA_MTP_ONE_GRAPH` | NEGATIVE | -0.5 / -0.5 %. Log: (box log) MTP one graph |
| `STRATA_MTP_PROXY` | POSITIVE_MISSING | T-547: 2-bit two-stage draft pick 0.113 vs 0.179 ms (IQ4_XS, x1.59), Q6_K x2.31, pick 200/200 exact; T-111 engine A/B off/on short 52.75,51.80 -> 52.46,55.56, edit 75.16,70.44 -> 72.28,81.41 (1 run each, noisy). RTX 3060 only. CUD |
| `STRATA_MTP_QFUSE_NATIVE` | IN_MAIN_OTHER | STRATA_QFUSE_HC=1 does it: main mtp.cpp about 2256 and 2356 writes q8 into hit_xq_ and skips the separate quantize. As its own switch it was also DROP (T-2462: +0.36 / +0.11 / -0.01 %). STRATA_QFUSE_HC |
| `STRATA_MTP_SELECT_WIDE` | NEGATIVE | T-845 confirm short +2.3% +-8.1, edit -1.1% +-7.0. MTP_SELECT_WIDE |
| `STRATA_MTP_SPIN_US` | NEGATIVE | T-617 screen short -2.1%, edit -18.8% (n=2). MTP_SPIN_US |
| `STRATA_NAME` | NOT_AN_OPTION | Prefix string inside tools/pancake/promote.py, not a switch. |
| `STRATA_NAN_CTX` | NOT_AN_OPTION | Diagnostic log line on non-finite logits. non-finite handling |
| `STRATA_NAN_RESTART` | NEVER_TESTED | After N non-finite requests in a row the engine exits so the server restarts it (robustness; not wired in batch handlers). Host test only (T-2227). Speed gain 0; saves a stuck server. Main has nonfinite_row and exit_gpu_fatal, and |
| `STRATA_NGRAM_MOD` | NEGATIVE | T-901 confirm short +0.1%, edit -2.9% (screen +19.4% short did not hold). NGRAM_MOD |
| `STRATA_NH_DYNQ` | NEGATIVE | T-2430: short -5.2 %, 3K +0.1 %, 10K 0.0 %: flat. expert prefill kernel |
| `STRATA_NH_TILE` | NEVER_TESTED | Wider token tile (192 / 256) in native_h11p, exact. Estimate 0.7 to 1.6 % of prompt time (T-2165); IQ2_XS gate/up cannot use it (LDS). native_h11p exists in main; large port; old-untested says DROP. Arms t192 / t256 were queued (s |
| `STRATA_NH_XLDS` | NEGATIVE | T-2019: cannot run on gfx11 (74,768 B of LDS, limit 65,536). expert prefill kernel |
| `STRATA_NOT_READ_BY_ENGINE` | NOT_AN_OPTION | Placeholder env a test tool writes on purpose. |
| `STRATA_NT_COPY` | NEGATIVE | T-626 screen short -0.5%, edit -5.0%. NT_COPY |
| `STRATA_NW_COLSKIP` | NEGATIVE | T-630 long3k prompt -29 % (n=1, old base); T-2430 flat (+0.4 / +0.6 / +0.1 %). W11 prompt kernel |
| `STRATA_OEA` | NEGATIVE | T-628 short -9.9%, edit -6.6% (lossy). OEA |
| `STRATA_OLDARM_RESTORE` | IN_MAIN_OTHER | A bundle that only sets 3 or 8 other switches; main reads all 8 (EXCHANGE_ROTATE, VERIFY_QDEDUP, FUSE_CONVAB, GDN_CHUNKED, PREFILL_CPU_SHARE, _MAX, STAGER_RING, ADAPT_OVERLAP). T-1886 about +5 % edit, MUDDY. preset bundle |
| `STRATA_PARITY_SKIP_Q4` | NOT_AN_OPTION | Test only. parity test |
| `STRATA_PARK_BOUNCE` | NEGATIVE | T-1729: park times equal the controls, flat. park copy via pinned buffers |
| `STRATA_PARK_DIVERGENCE_CHARS` | NOT_AN_OPTION | Its context length. PARK_DIVERGENCE_LOG |
| `STRATA_PARK_DIVERGENCE_LOG` | NOT_AN_OPTION | Diagnostic server log. diagnostic |
| `STRATA_PARK_NOFILL` | NEGATIVE | T-1729: flat. park buffers without zero fill |
| `STRATA_PARK_REWIND_MAX` | NEGATIVE | T-774 replay prompt time +9.1% +-26.0, no difference. PARK_REWIND_MAX |
| `STRATA_PARK_TRUNCATE` | NEGATIVE | T-184 -23.1% prompt time against the bare base, but T-587 on top of the adopted cache budget (flags main has) -1.7% +-40.8. PARK_TRUNCATE |
| `STRATA_PARK_TTL_HOLD_S` | NOT_AN_OPTION | Hold time for a tool-pending branch. Parent only changes eviction order (0 tok/s, old-untested DROP), never measured, not read by main, not on this list. STRATA_PARK_TTL_S |
| `STRATA_PARK_TTL_S` | UNSURE | Engine screens show no decode cost but the rule never acted (T-638, T-909). Only a simulator measured the effect (T-422, T-423): shared-prefix trace 133.7 to 87.6 s, synthetic trace total +19.3 s worse than default. The agent repl |
| `STRATA_PARK_TTL_SHARE` | NOT_AN_OPTION | Shared-prefix length. PARK_TTL_S |
| `STRATA_PARK_TTL_SUB_RATIO` | NOT_AN_OPTION | Sub-agent TTL ratio. STRATA_PARK_TTL_S |
| `STRATA_PA_KCVT` | NEGATIVE | T-2430: -5.1 / -0.1 / 0.0 %: flat. The switch printed its proof line, so it acted. Second run +0.9 / +0.4 / +0.5 % (muddy) in (box log) prompt attention variants |
| `STRATA_PA_VFRAG` | NEGATIVE | T-2430: +4.5 / +0.3 / +0.3 %: flat. The switch printed its proof line, so it acted. prompt attention variants |
| `STRATA_PCIE0_NO_STAGING` | NEGATIVE | T-617 screen short -4.5%, edit -6.4% (claimed gain is ~61 MiB VRAM, not speed; not measured). PCIE0_NO_STAGING |
| `STRATA_PCIE_FORK` | IN_MAIN_OTHER | PCIe pass on a side stream is upstream STRATA_PCIE_SIDE (engine/src/core/verify.cpp:2144, default on for gfx103 Linux). Ours -12.2/-14.7% (T-605). PCIE_FORK |
| `STRATA_PCIE_FRAC` | NOT_AN_OPTION | Label mapping in a box-queue tool; the engine flag --pcie-frac is in main. --pcie-frac |
| `STRATA_PCIE_OFF` | NEGATIVE | T-1711 (with --pcie-frac 0): edit -6 %, 64K decode -10 %; T-1201 pcie arms looked worse. no PCIe share |
| `STRATA_PERSIST_LAYER` | NEVER_TESTED | One persistent launch per decode layer. Decode was never wired (T-887), so it cannot act. Launcher code is not in main. Gain unknown; old-untested says DROP. The only screen list marks it NOT-IN-BINARY (box log) . persist launcher |
| `STRATA_PF_AHEAD` | NEGATIVE | T-846 confirm long1k -15.7% (screen +60% was order effect). PF_AHEAD |
| `STRATA_PF_AHEAD_DEPTH` | NOT_AN_OPTION | Depth 2 of the ahead stager. Parent PF_AHEAD measured -15.7 % (T-846); depth screen inconclusive, no prompt rows (T-918). STRATA_PF_AHEAD |
| `STRATA_PF_AHEAD_KV` | NOT_AN_OPTION | Knob or A/B switch of PF_AHEAD (parent lost, T-846). PF_AHEAD |
| `STRATA_PF_AHEAD_MIN` | NOT_AN_OPTION | Knob or A/B switch of PF_AHEAD (parent lost, T-846). PF_AHEAD |
| `STRATA_PF_AHEAD_SLOTS` | NOT_AN_OPTION | Knob or A/B switch of PF_AHEAD (parent lost, T-846). PF_AHEAD |
| `STRATA_PF_BK64_SMALL_TILES` | NEGATIVE | T-2468 (0.2.45): prompts +0.1 / +0.6 %, edit 0 %. Overrules T-2462 (+13.9 / +13.7 / +14.3 % on the old PR head). Main has STRATA_PF_GEMM_MIN_N, which admits narrow N with other tiles. prompt GEMM tiles |
| `STRATA_PF_COMBINE_WRITE` | IN_MAIN_OTHER | Main has STRATA_PF_FUSE_COMBINE_WRITE (engine/src/prefill/kernels.cu:485 and :6374), the same MoE combine + HC write + norm fusion. Ours crashed on gfx1100 (T-630, T-792). PF_COMBINE_WRITE |
| `STRATA_PF_COPY2` | NEGATIVE | T-606 short -19.9%; with PF_LEAN_ISSUE long3k +1.1% only, under the bar (T-846). PF_COPY2 |
| `STRATA_PF_COPY_BATCH` | NOT_AN_OPTION | Batch size of the ahead stager; on dev only a host rule, no engine reader (T-1924). Parent PF_AHEAD -15.7 % (T-846). STRATA_PF_AHEAD |
| `STRATA_PF_DISPATCH` | NEGATIVE | T-2430 pf-dispatch-auto -1.1 / +0.5 / +0.5 / 0.0 %: flat. Table mode from the head-to-head harness never measured; ceiling about 0 to 1.5 %. per-shape GEMM dispatch |
| `STRATA_PF_DISPATCH_BF16` | NOT_AN_OPTION | Second opt-in for the bf16 dense kernel; never run on a GPU. STRATA_PF_DISPATCH |
| `STRATA_PF_DISPATCH_MARGIN_PCT` | NOT_AN_OPTION | Win margin. STRATA_PF_DISPATCH |
| `STRATA_PF_DISPATCH_TABLE` | NOT_AN_OPTION | Table file path. STRATA_PF_DISPATCH |
| `STRATA_PF_DISPATCH_TABLE_V1` | NOT_AN_OPTION | Header line of the dispatch table file, not an env name. STRATA_PF_DISPATCH |
| `STRATA_PF_DOWN_STREAMS` | NEGATIVE | T-607 long1k -29.2%. PF_DOWN_STREAMS |
| `STRATA_PF_DQ_OVERLAP` | NEGATIVE | T-607: -0.9 % with GU_EXACT (old base); T-2448: inert on q4_lite. prefill bundle |
| `STRATA_PF_F16_VAR_BM` | NEGATIVE | T-801 about -39% long1k. PF_F16_VAR_BM |
| `STRATA_PF_F16_VAR_BM16` | NEGATIVE | T-917 NO GAIN (edit +5.7% with +10% order effect). PF_F16_VAR_BM16 |
| `STRATA_PF_GG_DEFER` | NEGATIVE | T-846 confirm no difference. PF_GG_DEFER |
| `STRATA_PF_GU_EXACT` | NEGATIVE | T-607 -0.2/-0.6% prompt. PF_GU_EXACT |
| `STRATA_PF_GU_EXACT_MINT` | NOT_AN_OPTION | Debug threshold of GU_EXACT. PF_GU_EXACT |
| `STRATA_PF_GU_TENSILE` | NOT_AN_OPTION | =0 turns off the Tensile kernel inside GU_EXACT. Parent DROP (T-607). STRATA_PF_GU_EXACT |
| `STRATA_PF_HCDOWN_64` | NEGATIVE | T-2462: +0.20 / -0.08 / -0.12 %: DROP. prompt HC down tile |
| `STRATA_PF_LEAN_ISSUE` | NEGATIVE | T-846 long1k -0.7% +-0.6, long3k +0.1%. Upstream has its own STRATA_PREFILL_COPY_WAIT_DEDUPE. PF_LEAN_ISSUE |
| `STRATA_PF_NTSTORE` | NEGATIVE | T-2417 / T-2430: flat (3K 0.0, 10K -0.2 %). kernel_bk64 variants |
| `STRATA_PF_SCHED` | NEGATIVE | T-2430: flat (3K -0.1, 10K -0.1 %). kernel_bk64 variants |
| `STRATA_PF_SEL_BATCH` | NEGATIVE | T-614 -0.4..-2.1% (its claim is VRAM at 1M context, not measured). PF_SEL_BATCH |
| `STRATA_PF_SPLIT_ACTUAL` | NOT_AN_OPTION | Knob or A/B switch of PF_AHEAD (parent lost, T-846). PF_AHEAD |
| `STRATA_PF_SWIGLU_Q8` | OBSOLETE | Needs llama.cpp mmq::swiglu_quant; main has only a stub (engine/src/prefill/mmq_absent.cpp:35). Never measured (T-630 aborted first). FK-36 |
| `STRATA_PF_TILESEL` | UNSURE | T-2430: prompts +9.0 / +7.8 % (3K / 10K), null 1.2 / 1.0, but only against the old dev base (45 % slower in prompts than positives, T-2417). The port was dropped because positives already had kernel_bk64_128; main has no such kern |
| `STRATA_PF_XSWZ` | NEGATIVE | T-2430: 3K -5.8, 10K -6.1 %. kernel_bk64 variants |
| `STRATA_PIN_PARK_TOKENS` | NEVER_TESTED | A branch longer than N tokens past a pin parks like any conversation instead of never parking (default 2048). Could avoid a full re-read of an agent parent (LEADS B107, a claim, not ours). Hook exists: pin_sibling at engine/src/pr |
| `STRATA_PLACE_COMMIT_US` | NOT_AN_OPTION | Cost constant of the placement rule. Parent inert at default constants (T-2045); other constants never tried. Parent is not read by main and is not on this list. STRATA_ADAPT_PLACE |
| `STRATA_PLACE_CPU_US` | NOT_AN_OPTION | Cost constant. STRATA_ADAPT_PLACE |
| `STRATA_PLACE_D2H_US` | NOT_AN_OPTION | Cost constant. STRATA_ADAPT_PLACE |
| `STRATA_PLACE_H2D_US` | NOT_AN_OPTION | Cost constant. STRATA_ADAPT_PLACE |
| `STRATA_PLACE_HORIZON` | NOT_AN_OPTION | Windows of expected residence. STRATA_ADAPT_PLACE |
| `STRATA_PLACE_HYST` | NOT_AN_OPTION | Hysteresis factor. STRATA_ADAPT_PLACE |
| `STRATA_PLE_EARLY` | NEGATIVE | T-1928..T-1931: prompt time +17 % worse, DROP. PLE early read |
| `STRATA_PLE_FUSE4` | NEGATIVE | T-2433: pw_ple flat (n=6). Code is AlligatorDan's (upstream PR #8894). PLE post-ops fusion |
| `STRATA_PLE_GATHER_THREADS` | NOT_AN_OPTION | Gather thread count of PLE_PIPE. PLE_PIPE |
| `STRATA_PLE_PIPE` | NEVER_TESTED | Flash-Next prompt: PLE gather on N threads, in N slices, started early. No ledger row, no result file. Could cut a gather stall on cold prompts, size unknown. Main has PLE_COMPACT / COPY_STREAM / BATCH but no threaded or sliced ga |
| `STRATA_PLE_SLICES` | NOT_AN_OPTION | Gather slice count of PLE_PIPE. PLE_PIPE |
| `STRATA_PLE_WAIT_TRACE` | NOT_AN_OPTION | Diagnostic: one PLE wait line per chunk. PLE_PIPE |
| `STRATA_PLE_WARM` | NEGATIVE | T-2055 replay: warm variants +31..49 % slower (box log) ecode screen -20 % (T-923, wrong measure). PLE page-cache warm |
| `STRATA_POLICY_DRAFTER` | NEGATIVE | Per-request drafter choice: turn_s 58.0 / 55.7 (sel-tps, sel-tps-len) vs 50.9 fixed DFlash2 and 46.2 dual-route: (box log) (n=1, mostly noisy). REQUEST_POLICY |
| `STRATA_POLY_EXE` | NOT_AN_OPTION | Path used by tools/pancake/bench_win.py. strata-poly bench |
| `STRATA_POLY_TEST_MODEL` | NOT_AN_OPTION | Model path of a strata-poly test. strata-poly test |
| `STRATA_POOL_ADAPTIVE_SPIN` | NEGATIVE | T-1739: short +6.8 but edit -6.9 %. CPU pool spin |
| `STRATA_POOL_DAG` | NEGATIVE | T-617 -2.6/-0.7%. POOL_DAG |
| `STRATA_POOL_DEFER_ACTQ` | NEGATIVE | T-626 short -11.8%, edit -4.6%. POOL_DEFER_ACTQ |
| `STRATA_POOL_FUSE_MIN` | NOT_AN_OPTION | Row threshold of FUSE_PHASES. POOL_FUSE_PHASES |
| `STRATA_POOL_FUSE_PHASES` | IN_MAIN_OTHER | Same scheduling (pool mode 7, one batch) is the upstream default STRATA_POOL_DEP, engine/src/kernels/cpu/pool.cpp:1011, bit-exact. Our own form failed token forcing +2.19 pt (T-1195) after edit +2.5% (T-224); do not port ours. POO |
| `STRATA_POOL_FUSE_Q2` | NOT_AN_OPTION | Also fuse Q2_0 layers in FUSE_PHASES. POOL_FUSE_PHASES |
| `STRATA_POOL_GUIDED` | NEGATIVE | T-617 -5.2/-2.2%. POOL_GUIDED |
| `STRATA_POOL_GUIDED_MIN` | NOT_AN_OPTION | Smallest range of POOL_GUIDED. POOL_GUIDED |
| `STRATA_POOL_IDLE_LOG` | NOT_AN_OPTION | CPU pool idle share (T-2049). diagnostics |
| `STRATA_POOL_LAZY_PARK` | NEGATIVE | T-232 +8.8% +-33 / +2.0% +-4.4, no difference; in the 7-switch stack confirm (T-909) edit +5.4% +-5.4, no difference. POOL_LAZY_PARK |
| `STRATA_POOL_MICRO_Q2FMA2` | NEGATIVE | T-913: -3.0 % edit. CPU pool micro-kernels |
| `STRATA_POOL_MICRO_SWIGLU` | NEGATIVE | T-914: -7.9 %. CPU pool micro-kernels |
| `STRATA_POOL_MWAITX` | NEGATIVE | T-233 +9.2% +-36, no difference. POOL_MWAITX |
| `STRATA_POOL_PREREAD` | NEGATIVE | T-806 short -3.5, edit -3.1 %; T-2027 lowest arm. CPU pool pre-read |
| `STRATA_POOL_ROW_SPLIT` | NEGATIVE | T-612 64: edit -10.5%; 256: -17.1/-23.3%. POOL_ROW_SPLIT |
| `STRATA_POOL_STATIC_ROWS` | NEGATIVE | T-1991: inside noise, DROP. static CPU rows |
| `STRATA_POOL_TAIL4` | NEGATIVE | T-235 +9.0% +-38, no difference; same stack confirm (T-909). POOL_TAIL4 |
| `STRATA_POOL_TOUCH_NEXT` | NEGATIVE | T-612 edit -34.6%. POOL_TOUCH_NEXT |
| `STRATA_PRED_DUMP` | NOT_AN_OPTION | Writes the training trace. LOOKAHEAD_WEIGHTS |
| `STRATA_PREFETCH_PREV` | NEGATIVE | T-806 no effect against POOL_PREREAD. PREFETCH_PREV |
| `STRATA_PREFILL_EQUAL_TAIL` | IN_MAIN_OTHER | Evening out a short last chunk is now the default on one GPU: engine/include/strata/prefill/equal_cut_rule.hpp (STRATA_PREFILL_EQUAL). Ours measured -1.7..+1.1% (T-679). PREFILL_EQUAL_TAIL |
| `STRATA_PREFILL_EQUAL_TAIL_MAX` | NOT_AN_OPTION | Keeps the short tail only up to N tokens. PREFILL_EQUAL_TAIL |
| `STRATA_PREFILL_EQUAL_TAIL_MIN` | NOT_AN_OPTION | Smallest tail evened out (main has its own floors kEqualMinChunk). PREFILL_EQUAL_TAIL |
| `STRATA_PREFILL_POOL_RETRY` | NEGATIVE | T-905 confirm -0.1..+0.9%, no difference. PREFILL_POOL_RETRY |
| `STRATA_PREFILL_RESTORE` | NEGATIVE | T-1939: short +3.2, 64K prefill -3.9, 100K +3.4 %: MIXED, drop. It only sets switches that main also reads. preset bundle |
| `STRATA_PREFILL_STANDIN` | NEVER_TESTED | Lossy: routes prompt chunks to resident experts. The only run (T-814) was INERT: its engine log says "needs ... STRATA_ROUTE_RESIDENT=<margin> > 0 (or STRATA_STANDIN=1): off" (box log) so its +2.4 / +0.5 % measures nothing. Claime |
| `STRATA_PREFILL_SWIGLU_QUANT` | OBSOLETE | Same MMQ dependency; blocked in MOD_PLAN (T-1942). FK-36 |
| `STRATA_PREFILL_TYPING` | NEVER_TESTED | Web UI sends the draft being typed to /v1/prefill so the send reads only the rest (T-1606 port, host tests only; T-1920 pending, never run). Could cut time to first token. No /v1/prefill in main. PREFILL_TYPING |
| `STRATA_PREFILL_TYPING_MIN` | NOT_AN_OPTION | Smallest draft (tokens) that is warmed, default 512. PREFILL_TYPING |
| `STRATA_PRESUM_VRAM` | NEGATIVE | T-242 short +2.3% +-12, edit -7.3% +-25, no difference. PRESUM_VRAM |
| `STRATA_PROFILE_PRIOR` | NEGATIVE | T-2050: nothing beyond the cost guard, not separable. tier seeding from the profile |
| `STRATA_PROMO_CHUNK` | NEGATIVE | T-1690 edit -34..-36% in three runs (longdec64k +6..10%). PROMO_CHUNK |
| `STRATA_PROMPT_MEMO` | FOREIGN | Memo inside Project Maya's loop_guard.py (default on there). Never measured. STRATA_LOOP_GUARD |
| `STRATA_PROMPT_NL_NORMALIZE` | NEGATIVE | T-1708 flat; T-963 case pep8 +0.3 / -0.5 % (lossy). prompt newline folding |
| `STRATA_PROMPT_TAIL_MAX_CTX` | NOT_AN_OPTION | Skips the prompt-tail round above N tokens. Main has STRATA_PROMPT_TAIL without the gate; this gate was not measured alone. STRATA_PROMPT_TAIL |
| `STRATA_PSI_GUARD` | IN_MAIN_OTHER | The load-pause half: terminal/serve/oomd_pacer.py stops the engine under memory pressure while it loads (server.py about 1465). It acts only with systemd-oomd and before READY. The park-skip half is missing (PSI_PARK_PCT). memory  |
| `STRATA_PSI_MAX_PAUSE_MS` | NOT_AN_OPTION | Total pause budget. STRATA_PSI_GUARD |
| `STRATA_PSI_PARK_PCT` | NEVER_TESTED | Skips parking a conversation under memory pressure (same tokens, safety only; 0 tok/s). Main's conversation cache exists; no PSI check there. Small port. No result file measures it. STRATA_PSI_GUARD |
| `STRATA_PSI_PAUSE_PCT` | NOT_AN_OPTION | Pause threshold. STRATA_PSI_GUARD |
| `STRATA_PSI_RESUME_PCT` | NOT_AN_OPTION | Resume threshold. STRATA_PSI_GUARD |
| `STRATA_PSI_SHED` | NEVER_TESTED | Under Linux memory pressure (PSI) drops parked conversations. Robustness only, no speed claim (results/dsc2-triage.tsv: NOT-A-SPEED-FLAG); only host tests T-593, T-595. main has the conversation cache but not the PSI reader (engin |
| `STRATA_Q2_FAST` | NEGATIVE | T-612: edit -24.9 %; T-2123 noise CPU Q2_0 |
| `STRATA_Q2_LEGACY` | NOT_AN_OPTION | Switch back to the old kernel when STRATA_Q2_FAST=1. Parent measured: T-612 q2-fast edit -24.9 %, T-264 1.03x at 8 threads. STRATA_Q2_FAST (not in main) |
| `STRATA_Q2_PREFETCH` | NEGATIVE | T-218 / T-250: within +-1.5 % CPU Q2_0 |
| `STRATA_Q36_` | NOT_AN_OPTION | Prefix match in a shell gate script. |
| `STRATA_Q36_ATTN_GQA` | NEGATIVE | T-615 screen short -7.0%, edit -2.4%, long32k +2.1%. Q36_ATTN_GQA |
| `STRATA_Q36_EXPERTS_USED` | POSITIVE_MISSING | Qwen3.6: K of the 8 experts per token. T-906 confirm n=6: decode short / edit +17.8 / +17.9 % (K=6), +12.3 / +10.8 % (K=7), 32K prompt +1.7 / +1.3 %; LOSSY, the KL check was never run (MOD_PLAN section 5 item 25). Log: (box log) m |
| `STRATA_Q36_FA_LAZY` | NEGATIVE | T-2202: +0.5 / +0.9 % prompt at 32K / 64K, text different (below the 3 % line). Q36_FA |
| `STRATA_Q36_FUSED_W11` | POSITIVE_MISSING | T-2307 confirm n=3: 32K prompt +7.3 %, 64K +4.4 %, decode flat; LOSSY-SMALL (KL 0.0018, top-1 95.4 %). Main takes the fused kernels in strata-q36 on gfx12 only. 320db991d9 (+78/-5) and 69c53784b2; restore-perf dropped its half por |
| `STRATA_Q36_PF_GROUPED` | POSITIVE_MISSING | Ornith prompt: x13.98 at 16K, x11 at 32K (T-2269), x7.7 at 64K (T-2214). LOSSY-SMALL (KL 0.0082), decode after the read x0.919; dropped by the -3 % rule and kept as opt-in by owner override. No Ornith task gate. eaf18bfd64 in rest |
| `STRATA_Q36_PREFILL_TIMING` | NOT_AN_OPTION | Prefill timing print (T-2203). Qwen3.6 prefill |
| `STRATA_Q36_PROMPT_SWAPS` | NEGATIVE | T-908 confirm n=6: long3k -0.0 %, short +0.9 %, edit +0.3 %; uncapped +0.0 / -0.3 / +0.2 %. Qwen3.6 tier |
| `STRATA_Q36_REQUANT_DOWN` | POSITIVE_MISSING | T-2269: x18.84 at 16K with the FA stack; alone x7.5 at 64K (T-2214). LOSSY-SMALL (KL 0.0058), decode after the read x0.881; owner override; no task gate. (s500 / T-1953 was inert and says nothing.) eaf18bfd64 in restore-perf Ornit |
| `STRATA_Q36_SPEC_SAMPLE` | NEVER_TESTED | Speculative sampling for sampled Qwen3.6 requests: drafts accepted so that the sampled distribution is kept. Not the same as main's STRATA_Q36_MTP_SAMPLED: by code read, spec_step there accepts by argmax (engine/src/qwen35/q36_eng |
| `STRATA_Q36_SWIGLU_SKIM` | NEGATIVE | T-908 confirm edit +2.2% +-2.2, under the 3% lossy bar. SWIGLU_SKIM |
| `STRATA_Q4_GU_IQ4XS` | NEVER_TESTED | V2K gate/up kernel variant, ported from upstream PR #8603 (another author). No arm ran: it cannot act on our Qwen4 UD-IQ4_XS pack (down tensors Q4_K, not Q5_K), so do not benchmark it on the current packs (box log) INERT by header |
| `STRATA_Q4_GU_RPW` | NEVER_TESTED | V2K gate/up kernel variant, ported from upstream PR #8603 (another author). No arm ran: it cannot act on our Qwen4 UD-IQ4_XS pack (down tensors Q4_K, not Q5_K), so do not benchmark it on the current packs (box log) INERT by header |
| `STRATA_Q4_SWIGLU_NOH` | NEVER_TESTED | V2K gate/up kernel variant, ported from upstream PR #8603 (another author). No arm ran: it cannot act on our Qwen4 UD-IQ4_XS pack (down tensors Q4_K, not Q5_K), so do not benchmark it on the current packs (box log) INERT by header |
| `STRATA_Q5K_HEAD` | POSITIVE_MISSING | T-546: IQ4_XS head GEMV under this switch x1.07/x1.27/x1.24 at 1/2/5 columns, x1.02-1.17 at 6-8, bitwise; code comment: Q5_K x1.28 at 5 rows. Microbenchmark, RTX 3060 only; T-113 engine A/B was noise (timed unchanged code). CUDA-o |
| `STRATA_QSA_FORCE_THREAD` | NOT_AN_OPTION | Forces the STRATA_SCORES_THREAD kernel past its guard for testing STRATA_SCORES_THREAD |
| `STRATA_QSA_PAGE_SEL` | NEGATIVE | T-616 -3.9..-31.3%. QSA_PAGE_SEL |
| `STRATA_QSA_PAGE_TOPP` | NOT_AN_OPTION | Pages kept by QSA_PAGE_SEL. QSA_PAGE_SEL |
| `STRATA_QSA_PARTIAL_TOPK` | NEGATIVE | T-616 -11.4/-5.8%. QSA_PARTIAL_TOPK |
| `STRATA_QSA_SPLIT_GRID` | NEGATIVE | T-964 split-84: short +6.7, 10K -11.3 %; T-1674 not confirmed; T-2176 no effect decode attention split |
| `STRATA_QSA_WAVE32` | NEGATIVE | T-626 screen short +6.9%, edit -4.1% (dropped, not confirmed). QSA_WAVE32 |
| `STRATA_QUANT_GATHER` | OBSOLETE | Read only in the MMQ build path upstream removed in 0.2.16 (register: retired); `quantize_scatter` replaced it MMQ prompt quantize |
| `STRATA_RDNA_KQ_CHAINS` | NEGATIVE | T-2448 n=4: short -1.3 %, edit -1.0 %. RDNA decode GEMV |
| `STRATA_RDNA_KQ_MAXCOLS` | NEGATIVE | T-699 confirm: 8 vs 16 columns no difference; T-081 +1.8 +-7.8 / +4.3 +-5.0 % (noise). RDNA decode GEMV |
| `STRATA_RDNA_MMVQ_WAVE` | NEGATIVE | =3: per-flag screen -1.7 % (T-1000), T-2123 noise, T-2027 flat; =1: -4.5 % (T-072) decode GEMVs |
| `STRATA_RDNA_MMVQ_WIDE` | NEGATIVE | T-2427: short +2.2, edit +0.4, long3k -4.0, long10k +1.2 %; T-2426 parity FAILED on the exactness claim. RDNA decode GEMV |
| `STRATA_RDNA_Q3K` | NEGATIVE | T-2123 screen: +3.9 / +1.2 / +4.4 / -0.2 / -0.7 % = no gain, not exact. Only for the Q3_K dense tensors of the Q2_0 pack (LEADS V24). The later =exact form passed parity (T-2130) and was never speed-run. RDNA Q3_K |
| `STRATA_RDNA_Q3K_FUSE` | NOT_AN_OPTION | Sub-option; no speed run (parity only, T-2130); dsc2-triage: not applicable to the served models. RDNA_Q3K |
| `STRATA_RDNA_Q3K_HOIST` | NOT_AN_OPTION | Sub-option; no speed run (parity only, T-2130); dsc2-triage: not applicable to the served models. RDNA_Q3K |
| `STRATA_RDNA_Q3K_REPACK` | NOT_AN_OPTION | Sub-option; no speed run (parity only, T-2130); dsc2-triage: not applicable to the served models. RDNA_Q3K |
| `STRATA_RDNA_UNR` | UNSURE | Microbenchmark gain (T-2208; (box log) : Q4_K / Q5_K at 4 columns +5..14 %, Q6_K at 2 columns +52..61 %, 6 columns about 0. The only engine run is contaminated by slow starts (box log) gainst the rq control: rq-unr8 short -11 %, e |
| `STRATA_RDNA_WMMA_IQ4SHARE` | NEGATIVE | T-596 confirm n=8: no gain (short -8.4% +-19, edit +7.2% +-25, lossy). RDNA_WMMA_IQ4SHARE |
| `STRATA_RDNA_WMMA_KS` | NOT_AN_OPTION | K-slice count of the matrix-core few-column kernel. RDNA_WMMA_MINCOLS |
| `STRATA_RDNA_WMMA_MINCOLS` | NEGATIVE | T-084 short -1.7%, edit -5.4% (worse). RDNA_WMMA_MINCOLS |
| `STRATA_RDNA_WMMA_MINROWS` | NOT_AN_OPTION | Row floor of the same kernel. RDNA_WMMA_MINCOLS |
| `STRATA_REFILL_ASYNC` | NEGATIVE | T-846 short -1.3%, edit -2.5%, no difference. REFILL_ASYNC |
| `STRATA_REQUEST` | NOT_AN_OPTION | Prefix string in mp_speed.sh assert. |
| `STRATA_REQUEST_CAPTURE` | NOT_AN_OPTION | Diagnostic: saves incoming requests. diagnostic |
| `STRATA_REQUEST_CAPTURE_MAX_MB` | NOT_AN_OPTION | Its size cap. REQUEST_CAPTURE |
| `STRATA_REQUEST_ECAP` | NEGATIVE | Per-request form of the expert cap. Measured, without a ledger row: (box log) rm pol-default short +19.5 %, edit +48.2 %, longdec32k -4.8 % against exact; the global cap arm of the same run (ecap0) +12.1 / +43.3 (edit intervals +- |
| `STRATA_REQUEST_FAST_CAP` | NOT_AN_OPTION | Expert cap the policy uses for the fast class. REQUEST_POLICY |
| `STRATA_REQUEST_POLICY` | NEGATIVE | Spec 1401 screen: pol-default edit +45.4% vs ref, but the fixed cap arm ecap0 +43.3% (that is STRATA_VERIFY_ECAP, already in main); 32K decode -2.9%. Mixed replay turn_s 57.2 (policy) vs 54.6 (fixed ECAP), n=1. (box log) mmix/summ |
| `STRATA_REQ_TIMELINE` | NOT_AN_OPTION | Request-path timestamps (T-1884). diagnostics |
| `STRATA_RESIDENT_CLEAN` | NEGATIVE | T-2050: adds nothing reliable. resident RAM cleaner |
| `STRATA_RESIDENT_CLEAN_OVERLAP` | NOT_AN_OPTION | Also in tier-round windows. RESIDENT_CLEAN |
| `STRATA_RESIDENT_CLEAN_SLOTS` | NOT_AN_OPTION | Pool size. RESIDENT_CLEAN |
| `STRATA_RESIDENT_COMMIT_LOG` | NOT_AN_OPTION | Log switch. diagnostics |
| `STRATA_RESIDENT_COMMIT_THREADS` | NEGATIVE | T-2046: commit4 -11 / -2.6 / -3.4 %, no difference (box log) . exchange copy threads |
| `STRATA_RESIDENT_DUP` | NEGATIVE | T-2045, T-2048 no gain; T-2054 no gain at 3 GiB. duplicate resident experts |
| `STRATA_RESIDENT_DUP_RESERVE_GIB` | NOT_AN_OPTION | Reserve of STRATA_RESIDENT_DUP; the parent gave no gain at 3 GiB (T-2054) STRATA_RESIDENT_DUP |
| `STRATA_RESIDENT_SPARE` | NEGATIVE | T-2048 no gain; T-2054 no gain at 3 GiB; T-2430 +7.8 / +3.3 % unreadable. spare slots |
| `STRATA_RESIDENT_THP` | NEGATIVE | T-1703 muddy (inside the spread); T-2046 thp +0.1 / -4.9 / -5.1 %. huge pages for resident copy |
| `STRATA_RF_TOPLEVEL_SCHEMA` | NEVER_TESTED | Compatibility, not speed: accepts llama.cpp's top-level "schema" in response_format. Quality gate passed, 90/90 (T-819; (box log) othing to time. main: terminal/serve/structured.py treats json_object as any object and ignores that |
| `STRATA_RKV` | NEGATIVE | T-629 longdec10k +6.0%, 32k -4.9% (n=1, lossy). RKV |
| `STRATA_RKV_BUFFER` | NOT_AN_OPTION | R-KV knob. RKV |
| `STRATA_RKV_LAMBDA` | NOT_AN_OPTION | R-KV knob. RKV |
| `STRATA_RKV_RECENT` | NOT_AN_OPTION | R-KV knob. RKV |
| `STRATA_RKV_SINK` | NOT_AN_OPTION | R-KV knob. RKV |
| `STRATA_ROCM_BASE` | NOT_AN_OPTION | Harness tool setting (tools/pancake/rocm_root.py). harness |
| `STRATA_ROCM_CLANG` | NOT_AN_OPTION | Path override for tools/pancake/isa_default_check.py (test tool; tools/pancake is not in main). harness |
| `STRATA_ROCM_INCLUDE` | NOT_AN_OPTION | Path override for tools/pancake/isa_default_check.py (test tool; tools/pancake is not in main). harness |
| `STRATA_ROCM_ROOT` | NOT_AN_OPTION | Which ROCm folder the scripts use. harness tooling |
| `STRATA_ROUTE` | NOT_AN_OPTION | Prefix string in the same assert. |
| `STRATA_ROUTE_BUDGET` | NEGATIVE | T-961 quality gate REJECT (top-1 93.231 %, 637 differences); closed. stand-in family |
| `STRATA_ROUTE_BUDGET_AUTO` | NEGATIVE | T-901 edit +5.2% +-4.3 but T-961 token forcing REJECT (top-1 agreement 92.0%). ROUTE_BUDGET_AUTO |
| `STRATA_ROUTE_BUDGET_AUTO_B0` | NOT_AN_OPTION | Start budget of ROUTE_BUDGET_AUTO. ROUTE_BUDGET_AUTO |
| `STRATA_ROUTE_BUDGET_TAIL` | NOT_AN_OPTION | Sub-option of ROUTE_BUDGET. ROUTE_BUDGET |
| `STRATA_ROUTE_FAST` | NEGATIVE | T-068 confirm n=6: short -2.0 %, edit -11.8 %, dropped; T-2417 (box log) same-state deltas within 1.5 %. router |
| `STRATA_ROUTE_PLAN` | NEGATIVE | T-626: route-plan -6.4 / -35.9 %. router |
| `STRATA_ROUTE_PRIOR_AUTO` | NEVER_TESTED | Route prior only in lookup windows. Spec 88 aborted at a later arm (T-613): one repeat only, short 106.7/96.6 vs base 107.8/92.2, edit 89.6/136.1 vs 91.2/122.4 (box log) o verdict. Unit test T-335 only. Lossy; base prior failed to |
| `STRATA_ROUTE_PRIOR_AUTO_MIN_T` | NOT_AN_OPTION | Smallest lookup window for ROUTE_PRIOR_AUTO. ROUTE_PRIOR_AUTO |
| `STRATA_ROUTE_PRIOR_DELTA` | NEGATIVE | T-628 -15.8/-12.0%. ROUTE_PRIOR_DELTA |
| `STRATA_ROUTE_PRIOR_DEPTH` | NEGATIVE | turbo-depth75 -0.3/-1.3%, n=2: (box log) (06 turbo-depth screen). ROUTE_PRIOR_DEPTH |
| `STRATA_ROUTE_PRIOR_ERANK` | NEGATIVE | T-628 -6.1/-0.5%. ROUTE_PRIOR_ERANK |
| `STRATA_ROUTE_PRIOR_KEEP` | NOT_AN_OPTION | Second name of ROUTE_PRIOR_PROTECT (the larger wins). ROUTE_PRIOR guards |
| `STRATA_ROUTE_PRIOR_KEEP_P` | POSITIVE_MISSING | T-911 confirm (n=6): turbo-l07-guards (ROUTE_PRIOR 0.7 + PROTECT=2 + KEEP_P=0.5 + SCOPE=answer) short +4.5% +-4.3, edit +3.3% +-2.0, both above the 3% lossy bar; (box log) LOSSY, quality and task gates never run; plain prior faile |
| `STRATA_ROUTE_PRIOR_MARKS` | NOT_AN_OPTION | Marker token ids for the route prior think scope and the think probe. ROUTE_PRIOR |
| `STRATA_ROUTE_PRIOR_ON_PROMPT` | NOT_AN_OPTION | Keeps the bonus on during prompts. ROUTE_PRIOR guards |
| `STRATA_ROUTE_PRIOR_PROTECT` | POSITIVE_MISSING | T-911 confirm (n=6): turbo-l07-guards (ROUTE_PRIOR 0.7 + PROTECT=2 + KEEP_P=0.5 + SCOPE=answer) short +4.5% +-4.3, edit +3.3% +-2.0, both above the 3% lossy bar; (box log) LOSSY, quality and task gates never run; plain prior faile |
| `STRATA_ROUTE_PRIOR_SCOPE` | POSITIVE_MISSING | T-911 confirm (n=6): turbo-l07-guards (ROUTE_PRIOR 0.7 + PROTECT=2 + KEEP_P=0.5 + SCOPE=answer) short +4.5% +-4.3, edit +3.3% +-2.0, both above the 3% lossy bar; (box log) LOSSY, quality and task gates never run; plain prior faile |
| `STRATA_ROUTE_PRIOR_STATS` | NOT_AN_OPTION | Diagnostic. ROUTE_PRIOR |
| `STRATA_ROUTE_PUBLISH` | NEGATIVE | T-009 adopted only in a bundle; T-2027 wait+route arm flat (32K 84.2 vs stack 87.6); was the cause of non-finite logits under deferral (T-317). fused top-10 and publish |
| `STRATA_ROUTE_RANGE` | NEGATIVE | T-807 short -14.0..-1.9%, edit -28.9..+2.4%. ROUTE_RANGE |
| `STRATA_ROUTE_TAIL_SKIP_LAYERS` | NEGATIVE | T-901 confirm short +0.9% +-6.2, edit +0.3% +-3.4 (lossy). ROUTE_TAIL_SKIP |
| `STRATA_ROUTE_TRACE` | OBSOLETE | strata-poly trace; main has no engine/src/poly. A community README in main docs only says it was off. strata-poly |
| `STRATA_ROWS_ACC2` | NEGATIVE | T-617 short -14.9%, edit -34.5%. ROWS_ACC2 |
| `STRATA_ROWS_LOADS_FIRST` | NEGATIVE | T-845 confirm no gain; T-2448 -0.1 / 0.0 %. verify copy |
| `STRATA_SAMPLER_X8` | NEGATIVE | T-612 -10.1 / -22.5 %; T-2448 +0.1 / +0.2 %. sampler |
| `STRATA_SAMPLE_ASYNC` | NEGATIVE | T-626 short -16.0%, edit -7.4%. SAMPLE_ASYNC |
| `STRATA_SCAN_UNROLL` | NEGATIVE | T-845 short +1.7% +-12, edit -0.7% +-7.8. SCAN_UNROLL |
| `STRATA_SEED_HOLD` | NOT_AN_OPTION | Sub-option of the domain seed. STRATA_DOMAIN_PROFILES |
| `STRATA_SEED_SCALE` | NOT_AN_OPTION | Sub-option of the domain seed. STRATA_DOMAIN_PROFILES |
| `STRATA_SELECT_SPLIT2` | NEGATIVE | T-629 longdec10k +10.7%, 32k -3.4% (n=1, lossy, base spread +-10%); weak evidence. SELECT_SPLIT2 |
| `STRATA_SER` | NEGATIVE | T-628 +0.4 / +0.6 %, T-633 -0.0 / +2.2 %, T-901 flat at confirm expert skipping |
| `STRATA_SERVER_CPUS` | NEVER_TESTED | Pins the Python server threads away from the engine pool (auto or CPU list). Spec 800 never run (T-1852/1853 are host tests and lint only). Could cut server noise on decode. Hook exists: terminal/serve/server.py (main has only rep |
| `STRATA_SERVE_ASYNC_STREAM` | NEGATIVE | T-818 replay, 3 reps: -3.3 +-12.3 %, no resolved gain. serve |
| `STRATA_SERVE_DRAFT_FLAGS` | OBSOLETE | Gates the drafting flags handed to the standalone q4_lite engine; that engine (q4_main.cpp) and the flag table are gone from main. launcher |
| `STRATA_SER_LAYERS` | NOT_AN_OPTION | Layer list of SER STRATA_SER |
| `STRATA_SER_POOL` | NOT_AN_OPTION | Pool variant of SER (measured with it, flat) STRATA_SER |
| `STRATA_SESSION_GOLDEN_PRINT` | NOT_AN_OPTION | Test only; main already reads it (engine/src/core/conversation_file_test.cpp:221). test |
| `STRATA_SESSION_KEEP_ROOT` | NEVER_TESTED | Saved sessions keep the root checkpoint, so a new chat with the same system prompt reuses it (exact). Only a decode screen (T-926 INCONCLUSIVE); the save / restore test never run (T-735). Gain: system-prompt read on a restored ses |
| `STRATA_SESSION_STREAMED` | NEVER_TESTED | Restores a session FILE without holding the K/V in RAM. The T-818 arm could not act: its restores come from the RAM conversation cache (box log) sc2-triage says NEEDS-INPUT. Gain: lower peak RAM on restore (ElXreno: 198K tokens in |
| `STRATA_SESSION_TWO_PASS` | NEVER_TESTED | Also streams the running state on SAVE and RESTORE, no host copy (implies SESSION_STREAMED). Spec 986 was written and never run. Gain: RAM headroom on session save. Hook exists. av-leads bbb37b702, 9 files +1026/-105. SESSION_STRE |
| `STRATA_SHADOW_MISS` | NEGATIVE | Measured offline and dropped: T-251 (about 1-3 % decode), T-252 (rel. L2 error 0.44-0.92). Engine switch never run (no shadow GGUF). shadow pack for misses (lossy) |
| `STRATA_SHADOW_MISS_W` | NOT_AN_OPTION | Router-share gate. SHADOW_MISS |
| `STRATA_SKIP_UNUSED_ACTQ` | NEGATIVE | T-1739: flat. CPU actq skip |
| `STRATA_SLICE_MISS` | NEGATIVE | T-628 short +0.3%, edit -5.6%. SLICE_MISS |
| `STRATA_SLICE_MISS_MB` | NOT_AN_OPTION | Cache cap of SLICE_MISS. SLICE_MISS |
| `STRATA_SLOTS_WARP` | NEGATIVE | T-617 short -17.3%, edit -2.1% (source claim was on the Qwen3.6 poly engine, not measured there). SLOTS_WARP |
| `STRATA_SNAPSHOT_PIN` | NEGATIVE | Arm ran, no gain: the park pool makes the pin path dead in our config, restore 36.5 vs 35.8 ms (T-1733; (box log) forced again also inert (T-1954). Restore already runs at 10 GB/s. conversation cache |
| `STRATA_SNAP_STATE_F16_DISK` | NEVER_TESTED | Stores checkpoint GDN state as FP16 on disk (LOSSY). All runs inert (T-1709, T-1731); T-1921 not run. Gain: disk size only. conversation_file.cpp is in main. 2ff2d629b (bundle): medium port. session files |
| `STRATA_SOFTMAX_REG` | OBSOLETE | strata-poly kernel switch (T-787: turning it off reads -10.7/-3.2%, within drift); main has no strata-poly. strata-poly |
| `STRATA_SPEC` | NOT_AN_OPTION | Prefix string in the same assert (main sycl test passes STRATA_SPEC=4 as a dummy). |
| `STRATA_SPEC_ADAPT` | NEGATIVE | T-1932: edit -1.7, short +9.8 +-160, 32K -3.9 %: no gain. online draft cutoff |
| `STRATA_SPEC_ADAPT_MTP` | NEGATIVE | T-2465 same-state short +0.0, edit +0.0, longdec10k +1.1 %: DROP; T-2417 within 3 %. STRATA_SPEC_ADAPT (not in main) |
| `STRATA_SPEC_ADAPT_PERIOD` | NOT_AN_OPTION | Period. SPEC_ADAPT |
| `STRATA_SPEC_ADAPT_TOL` | NOT_AN_OPTION | Tolerance. SPEC_ADAPT |
| `STRATA_SPEC_CUM` | NEGATIVE | T-455 offline +1.9 %; T-2430 spec-cum0.4 -1.9 / -0.7 / +1.6 % unreadable. cumulative-probability draft stop |
| `STRATA_SPEC_DEPTH_DECAY` | NEGATIVE | T-617 -4.9/-2.0%. SPEC_DEPTH_DECAY |
| `STRATA_SPEC_ENTROPY` | NEGATIVE | T-901 svip edit -7.2% +-6.1, adasd -2.1/-0.5%; adaedl dropped at screen (T-626). Flash-Next only; LEADS lists it ON HOLD for Qwen4. SPEC_ENTROPY |
| `STRATA_SPEC_LOOKUP_Q` | NEGATIVE | T-617 -0.3/-0.6%. SPEC_LOOKUP_Q |
| `STRATA_SPEC_MIN_P` | NOT_AN_OPTION | Label mapping in a box-queue tool; the engine flag --spec-min-p is in main. DOC DEFECT: main README-7900XTX.md:72 lists env STRATA_SPEC_MIN_P, which no code of main reads. --spec-min-p |
| `STRATA_SPEC_MISS_WIN` | NEGATIVE | T-901 short -2.6%, edit -1.6%. SPEC_MISS_WIN |
| `STRATA_SPEC_REASON` | NEGATIVE | T-628 +0.6 / +0.5 %; T-901 confirm no difference. No engine-log line shows it acted (box log) . spec reason |
| `STRATA_SPEC_REASON_FLOOR` | NOT_AN_OPTION | Sub-option. SPEC_REASON |
| `STRATA_SSD_LITE` | NEGATIVE | T-626 +4.5 / -1.8 %; T-901 confirm no difference. recycle drafters |
| `STRATA_STACK_LONG_CTX` | NEGATIVE | Context-length gates for stack members. n=1: T-1989 no clear gate effect (box log) the loss it targets was not reproduced (T-1975, T-1976). context gates |
| `STRATA_STAGER_PROBE` | NEGATIVE | T-901 -0.8/-1.5%. Only measured with the model in RAM; the source claim (+26%) is for a RAM-short PC. STAGER_PROBE |
| `STRATA_STANDIN` | NEGATIVE | T-961 quality gate REJECT (top-1 92.019 %); closed. stand-in family |
| `STRATA_STANDIN_APPLY` | NOT_AN_OPTION | Lossy apply half of STANDIN_LEARN; never run. STANDIN_LEARN |
| `STRATA_STANDIN_LEARN` | NEVER_TESTED | HotRod stand-in scale learner on CPU, observe only; spec 158 never run (T-772 NOT MEASURED). The arm named standin in specs is STRATA_STANDIN, not this. Low value: the stand-in family failed the gate (T-961) and the sibling learne |
| `STRATA_STARTUP_WARM` | NEVER_TESTED | Throwaway requests before the server reports ready (level 2 adds edit-like prompts). Specs 616/617 never run, no result file. Target: first long prompt ~15% slower and first edit ~20% slower after a start (T-1755, T-1006), once pe |
| `STRATA_STARTUP_WARM_TOKENS` | NOT_AN_OPTION | Size of the warm prompt; spec 616 arm never run. STARTUP_WARM |
| `STRATA_SUBFIT_APPLY` | NEGATIVE | T-632 -43.6..-49.8%. SUBFIT |
| `STRATA_SUBFIT_GAIN_FIT` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_GAIN_REVOKE` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_LADDER` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_LEARN` | NEGATIVE | T-632 short -49.1%, edit -46.1% (observe only). SUBFIT |
| `STRATA_SUBFIT_LOG` | NOT_AN_OPTION | Sample log of the learner (observe only). SUBFIT |
| `STRATA_SUBFIT_PAIRS` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_PAIR_MIN_SEEN` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_PROBE_EVERY` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_RANK` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_SHADOW` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_SHADOW_CPU_YE` | NOT_AN_OPTION | Knob of the substitute-fit learner. SUBFIT |
| `STRATA_SUBFIT_TRACE` | NOT_AN_OPTION | Timing trace (T-770). SUBFIT |
| `STRATA_SUFFIX_INDEX` | NEGATIVE | T-962 live replay: no reliable gain; T-823 edit +18.9% came from repeated prompts. SUFFIX_KEEP (another switch) is on old/re-untested-kernels. SUFFIX_INDEX |
| `STRATA_SUFFIX_INDEX_FACTOR` | NOT_AN_OPTION | Parameter of SUFFIX_INDEX. SUFFIX_INDEX |
| `STRATA_SUFFIX_INDEX_FILE` | NOT_AN_OPTION | Parameter of SUFFIX_INDEX. SUFFIX_INDEX |
| `STRATA_SUFFIX_INDEX_MB` | NOT_AN_OPTION | Parameter of SUFFIX_INDEX. SUFFIX_INDEX |
| `STRATA_SUFFIX_INDEX_MIN_PROB` | NOT_AN_OPTION | Parameter of SUFFIX_INDEX. SUFFIX_INDEX |
| `STRATA_SUFFIX_INDEX_RULE` | NOT_AN_OPTION | Parameter of SUFFIX_INDEX. SUFFIX_INDEX |
| `STRATA_SWAP_BUDGET_CLOCK` | IN_MAIN_OTHER | The clock fix is part of STRATA_SWAP_BUDGET_FIX in main (program/swap_budget.hpp:30-39 says so). Measured alone: T-2179 no effect. swap budget clock |
| `STRATA_SWAP_BUDGET_RESIDENCY` | NEGATIVE | T-2465: edit about -22 % with lower acceptance (mode changed), a regression in any reading. adaptive tier |
| `STRATA_SWAP_BUDGET_RESIDENCY_GATE` | NOT_AN_OPTION | Sub-option. SWAP_BUDGET_RESIDENCY |
| `STRATA_SWAP_HALF` | OBSOLETE | strata-poly hook; main has no strata-poly. strata-poly |
| `STRATA_SWIGLU_SKIM` | NEGATIVE | T-633 -0.9/-0.2 and +3.1/-4.8% (lossy, no gain). SWIGLU_SKIM |
| `STRATA_SWITCH_CLASS_LINE` | NOT_AN_OPTION | Prints one exact / lossy line at start. diagnostics |
| `STRATA_TAIL_SKIP_MAX_CACHED` | OBSOLETE | DOC DEFECT: main and upstream docs/DETAILS.md:1366 and terminal/data/settings-register.json still describe it, but no code in main reads it and the tail skip (engine/src/core/expert_source.cpp:6400-6430) has no cached-share limit. |
| `STRATA_TCP_NODELAY` | NEVER_TESTED | Sets TCP_NODELAY on the server socket (exact). Spec 750 arm never ran. Gain: milliseconds of stream latency at most. server.py is in main: trivial port. request-path speed |
| `STRATA_TEAL` | NEGATIVE | T-628: -6.7 / -17.3 %. expert sparsity |
| `STRATA_TEAL_UNION` | NEGATIVE | T-628: -10.2 / -11.3 %. TEAL |
| `STRATA_TELEMETRY` | NOT_AN_OPTION | Observation only (class E0). diagnostics |
| `STRATA_THINKING_POLICY` | NEVER_TESTED | Turns thinking off for requests classified as short and direct (lossy for behaviour). Only a quality gate ran: 90/90 (T-819; (box log) run time as base, so no gain was shown or could be with those tasks. Hook exists. av-leads 2d94 |
| `STRATA_THINK_BRAKE` | NEGATIVE | T-901 short -13.2%, edit -34.6% (worse). THINK_BRAKE |
| `STRATA_THINK_PROBE` | NEVER_TESTED | No run found. Stops thinking early from a probe on the hidden state; needs trained probe weights; no tok/s gain, changes behaviour. The serve loop hook is not in main. 255a40c8c (8 files, +1022, with HIDDEN_DUMP) own feature |
| `STRATA_TIER_LRU` | NEGATIVE | T-901 short -2.2%, edit -1.1% (screen +12/+17% did not hold). TIER_LRU |
| `STRATA_TIER_MISS_BUDGET` | NEVER_TESTED | Keeps the least important experts out of the fast tier (placement only). Rule tested (T-666); offline model 0.4-2 % decode (T-967); no engine A/B. Expert source is in main. e3a6a565a (bundle; header 115 lines): small port plus a t |
| `STRATA_TIER_MISS_FILE` | NOT_AN_OPTION | Importance table file. TIER_MISS_BUDGET |
| `STRATA_TIER_READ_WEIGHT` | NEGATIVE | RAN, although T-2455 still says PENDING: (box log) =3: short +0.8 %, edit -8.0 %, long3k -1.3 % (null 8..9 / 4 %). The switch's line is in every readw engine log. Caveat: the harness itself printed INERT because its env check fail |
| `STRATA_TIER_REWARM` | NEGATIVE | T-846 confirm long1k -1.7 %; T-2465 -4.7 / -4.2 / -6.1 %, DROP. extra tier round after a long prompt |
| `STRATA_TIER_REWARM_MAX` | NOT_AN_OPTION | Sub-option; parent measured no gain (T-846, T-2465 DROP). STRATA_TIER_REWARM (not in main) |
| `STRATA_TIER_REWARM_MIN` | NOT_AN_OPTION | Sub-option; parent measured no gain (T-846, T-2465 DROP). STRATA_TIER_REWARM (not in main) |
| `STRATA_TOKENIZER` | NOT_AN_OPTION | Tokenizer folder; main tests read the same name (terminal/serve/test_detok.py). test / tool path |
| `STRATA_TOKEN_RECYCLE` | NEGATIVE | T-626 +2.7 / -3.4 %, dropped. recycle drafters |
| `STRATA_TOOL_CALL_TOKEN` | NOT_AN_OPTION | Token id of <tool_call> for the park TTL hold. STRATA_PARK_TTL_S |
| `STRATA_TOOL_IDLE` | NOT_AN_OPTION | Alone it only records and reports tool durations (T-818: -0.9 +-44.8 %). TOOL_IDLE_PREWARM |
| `STRATA_TOOL_IDLE_ALPHA` | NOT_AN_OPTION | Knob of TOOL_IDLE / TOOL_IDLE_PREWARM; parents measured, no gain (T-941: prompt time +0.6% +-12.9). TOOL_IDLE |
| `STRATA_TOOL_IDLE_DEFAULT_S` | NOT_AN_OPTION | Knob of TOOL_IDLE / TOOL_IDLE_PREWARM; parents measured, no gain (T-941: prompt time +0.6% +-12.9). TOOL_IDLE |
| `STRATA_TOOL_IDLE_LEAD_S` | NOT_AN_OPTION | Knob of TOOL_IDLE / TOOL_IDLE_PREWARM; parents measured, no gain (T-941: prompt time +0.6% +-12.9). TOOL_IDLE |
| `STRATA_TOOL_IDLE_MIN_S` | NOT_AN_OPTION | Knob of TOOL_IDLE / TOOL_IDLE_PREWARM; parents measured, no gain (T-941: prompt time +0.6% +-12.9). TOOL_IDLE |
| `STRATA_TOOL_IDLE_PREWARM` | NEGATIVE | T-941 confirm 5 reps: +0.6 % prompt time, lost a parked conversation in 2 of 5. tool idle |
| `STRATA_TOOL_SNIP` | NEVER_TESTED | Cuts long tool results to head, tail and diagnostic lines (lossy prompt). Only a quality gate: 90/90 (T-819; (box log) token saving never measured. Gain: paper claims about half the tokens (not ours). Hook: server message handling |
| `STRATA_TOOL_SNIP_HEAD` | NOT_AN_OPTION | Sub-option. TOOL_SNIP |
| `STRATA_TOOL_SNIP_KEEP` | NOT_AN_OPTION | Sub-option. TOOL_SNIP |
| `STRATA_TOOL_SNIP_TAIL` | NOT_AN_OPTION | Sub-option. TOOL_SNIP |
| `STRATA_TOOL_STEP_SPLIT` | NEVER_TESTED | Splits a client-merged tool turn back into its steps so the cached prefix survives. No run. Gain: less re-reading with such clients (prompt time only). main still issues call_ + 24 hex ids and does not split (terminal/serve/fronte |
| `STRATA_TOPK_REGKEYS` | NEGATIVE | T-604 screen short -4.8%, edit +1.0% (with TOPK_SCAN). TOPK |
| `STRATA_TOPK_REG_MIN_BLOCKS_FAST` | IN_MAIN_OTHER | STRATA_TOPK_REG_MIN_BLOCKS=2048 does the same (engine/src/kernels/cuda/qsa_select.cu; program/runtime_config.hpp:91). Also no gain: T-2464. QSA top-k |
| `STRATA_TOPK_SCAN` | NEGATIVE | Same arm, T-604. TOPK |
| `STRATA_TRAILING_REMINDER` | NEVER_TESTED | Moves a transient trailing <system-reminder> message into the trailing system turn so the conversation checkpoint is reused. No run. Gain: prompt time with such clients. Hook exists (render_prompt, --tail-role-token). av-leads b4b |
| `STRATA_TUNE` | NEVER_TESTED | POST /v1/tune: changes prompt_cache in the running engine. No run (T-1666 / T-1724 are TUNE_PAIRED, another switch). Gain unknown; the PR author reports -42 % TTFT on single-shot prompts with the cache off (not ours). av-leads 094 |
| `STRATA_TUNED_FLAGS` | IN_MAIN_OTHER | Applying measured per-card flags is done in main by the engine per-arch default tables (engine/include/strata/core/gfx11_extra.hpp etc.) and terminal/strata_control/autotune.py, tune_apply.py, calibration.py. tuned_flags.py itself |
| `STRATA_TUNED_FLAGS_FILE` | NOT_AN_OPTION | Path of a user profile for tuned flags. TUNED_FLAGS |
| `STRATA_TURN_LOG` | NOT_AN_OPTION | One JSON line of numbers per request. diagnostics |
| `STRATA_TURN_MARGINS` | NOT_AN_OPTION | Adds per-token top-2 margins to the turn log. TURN_LOG / rumination meter |
| `STRATA_TYPICAL_THINK` | NEGATIVE | T-628 -4.5/-2.9%. TYPICAL_THINK |
| `STRATA_VERIFY` | NOT_AN_OPTION | Prefix string in the same assert. |
| `STRATA_VERIFY_DEFER_AUTO` | NEGATIVE | T-262 auto-closed arm -12.5% (IQ2_XS). VERIFY_DEFER_AUTO |
| `STRATA_VERIFY_DEFER_AUTO_MIN_T` | NOT_AN_OPTION | Smallest window that defers. VERIFY_DEFER_AUTO |
| `STRATA_VERIFY_DEFER_CHECK` | NOT_AN_OPTION | Finite check of the deferred rows STRATA_VERIFY_DEFER_CPU |
| `STRATA_VERIFY_DEFER_CPU` | NEGATIVE | T-1874 had +8 to +13 % (gate PASS T-1879); later T-1927 flat alone (-3.5 %) and nothing on top of ECAP; negative-results-2026-12-31.md: not separated from noise, useless beside ECAP. Reopen only if ECAP is rejected expert deferral |
| `STRATA_VERIFY_DEFER_CPU_BELOW` | NOT_AN_OPTION | Weight threshold of the deferral (T-1876: no better than default) STRATA_VERIFY_DEFER_CPU |
| `STRATA_VERIFY_DEFER_CPU_FOLD` | NOT_AN_OPTION | Sub-switch (TOP=2 + FOLD gate inconclusive, T-1883) STRATA_VERIFY_DEFER_CPU |
| `STRATA_VERIFY_DEFER_CPU_TOP` | NOT_AN_OPTION | Rank guard of the deferral (T-1881 / T-1883) STRATA_VERIFY_DEFER_CPU |
| `STRATA_VERIFY_ECAP_MAX_CTX` | NOT_AN_OPTION | Context gate of the cap. STACK_LONG_CTX |
| `STRATA_VERIFY_ECAP_MAX_ROWS` | NOT_AN_OPTION | Upper window size for the cap. VERIFY_ECAP_ROWS |
| `STRATA_VERIFY_ECAP_MINP` | NEGATIVE | T-916: minp05 short -6.6, edit -27.1 % (`(box log) STRATA_VERIFY_ECAP |
| `STRATA_VERIFY_ECAP_ROWS` | NEGATIVE | T-916: edit -25 .. -41 %. ECAP v2 |
| `STRATA_VERIFY_ECAP_WBUDGET` | NEGATIVE | Faster than the count cap on IQ2_XS (edit +22.8 / +33 %, T-2134), but failed quality: IQ3_S token forcing wb30 REJECT, +0.82 pt, 2 large-margin events (register note on `ours/dev-v0227`; no ledger row) STRATA_VERIFY_ECAP |
| `STRATA_VERIFY_PROFILE_SEL` | NOT_AN_OPTION | Diagnostic. diagnostic |
| `STRATA_VERIFY_SHARED_SCAN` | NEGATIVE | T-1665 rescreen equals control; T-2178 flat verify attention |
| `STRATA_VMM_ZERO_BACK` | NEGATIVE | T-950 vmm_test FAILED on gfx1100; rerun still fails and falls back to the plain range: (box log) T-964 166 no difference. VMM_ZERO_BACK |
| `STRATA_VRAM_CALIB` | NEGATIVE | T-626 screen short -18.7%, edit -31.9%. VRAM_CALIB |
| `STRATA_VRAM_CALIB_MARGIN_MIB` | NOT_AN_OPTION | Margin of VRAM_CALIB. VRAM_CALIB |
| `STRATA_VRAM_ELASTIC_VMMRANGE` | NOT_AN_OPTION | Allocator back end, test hook (T-896). HIP_VRAM_ELASTIC |
| `STRATA_W4A8_CFG` | OBSOLETE | Config index of the W4A8 kernel that replaced llama.cpp MMQ (NVIDIA only, same arithmetic); removed with MMQ, stale settings-register entry remains. W4A8 (MMQ) |
| `STRATA_WAIT_COMBINE` | NEGATIVE | T-845 +0.3% +-1.6 / +0.4% +-1.6. WAIT_COMBINE |
| `STRATA_WAIT_COPY256` | NEGATIVE | T-901 confirm no difference; T-2417 (arm combined with ROUTE_FAST) within 1.4 %. verify wait |
| `STRATA_WAIT_FUSE` | NEGATIVE | T-077: turning it off -2.0 / -0.2 %, inside noise (main has upstream's STRATA_FUSE_WAIT) verify wait |
| `STRATA_WAIT_FUSE_ROWS` | NEGATIVE | T-604 alone short -5.5%, edit +0.7%. WAIT_COMBINE |
| `STRATA_WARMUP_REPLAY` | NEGATIVE | T-941 confirm: +15.8 % prompt time. main has its own idle warm-up (STRATA_IDLE_WARMUP, serve/server.py). serve |
| `STRATA_WARM_CU_MASK` | NEGATIVE | T-901 short -0.5%, edit -1.4%. WARM_CU_MASK |
| `STRATA_WINDOW_CANARY` | NOT_AN_OPTION | Debug pattern guard, log only. diagnostics |
| `STRATA_WINDOW_EVICT_LONG` | NEGATIVE | T-2417 (box log) : same-state deltas -1.1 .. +0.1 %. By code read a no-op in HIP builds (window 16 rows = kVerifyLongT). It can only matter in 8-row (CUDA) builds under VRAM pressure, where main still evicts only up to kWindowMaxT |
| `STRATA_WINDOW_POLICY` | NEVER_TESTED | Keeps the rows the last windows accepted and caps experts on later rows (lossy). Specs 141 and 989 never run (no result folder). Depends on a window trace and the ECAP row rule, which measured negative (T-916). Hook exists (verify |
| `STRATA_WINDOW_SPLIT` | NOT_AN_OPTION | Timeline instrument (T-1995). diagnostics |
| `STRATA_WINDOW_TRACE` | NOT_AN_OPTION | Window trace recorder. diagnostics |
| `STRATA_WINDOW_TRACE_EVERY` | NOT_AN_OPTION | Sub-option of the window trace. STRATA_WINDOW_TRACE (not in main) |
| `STRATA_WINDOW_TRACE_MAX_MB` | NOT_AN_OPTION | Sub-option of the window trace. STRATA_WINDOW_TRACE (not in main) |
| `STRATA_WINDOW_TRACE_NORMS` | NOT_AN_OPTION | Sub-option of the window trace. STRATA_WINDOW_TRACE (not in main) |
| `STRATA_WINDOW_TRACE_TARGET` | NOT_AN_OPTION | Trace content (T-518 identity PASS). STRATA_WINDOW_TRACE |
| `STRATA_WINDOW_TRACE_TIMING` | NOT_AN_OPTION | Sub-option of the window trace. STRATA_WINDOW_TRACE (not in main) |
| `STRATA_WINDOW_TRACE_WEIGHTS` | NOT_AN_OPTION | Trace content (T-967). STRATA_WINDOW_TRACE |
| `STRATA_WS_FAST` | OBSOLETE | Fast path of the weight-stationary GP100 kernels in strata_mmq (moe_ws.cu includes mmq.cuh); those sources are gone from main (only moe_ws.hpp and a stale settings-register entry remain). MMQ weight-stationary |
| `STRATA_XATTN` | NEVER_TESTED | Lossy block-sparse prompt attention for Qwen3.6 above 65,536 positions. T-631 ran it, but the 64K case is at or under the start point: identical text, -0.7/+0.0%, so it never acted. Claimed up to 13.5x attention at 256K (paper). H |
| `STRATA_XATTN_MIN` | NOT_AN_OPTION | XAttention knob. XATTN |
| `STRATA_XATTN_STRIDE` | NOT_AN_OPTION | XAttention knob. XATTN |
| `STRATA_XATTN_TAU` | NOT_AN_OPTION | XAttention knob. XATTN |
| `Shadow expert pack: shadow_pack.*, shadow_miss_gate.hpp` | NEGATIVE | T-251, T-252. |
| `Standalone q4_lite files: q4_limits.*, q4_decode_fuse.hpp and its tests, q4_hc_inject_parity` | OBSOLETE | main keeps only the shared q4lite codec and CPU MoE; the standalone GPU engine is gone. |
| `Think probe, hidden dump, learned chain stop, trained look-ahead: think_probe.hpp, route_prior_scope, disco.hpp, row_miss.hpp, lookahead_weights.hpp` | NEVER_TESTED | No usable run (T-641 void: no file written; the last three need trained weights). |
| `causal_order.hpp, stop_rule.hpp, ckpt_async_plan.hpp, wmma_gemm_mode.hpp` | IN_MAIN_OTHER | main has the switches: STRATA_Q36_FA_HEAVY_FIRST, STRATA_STOP_LAYERS, STRATA_CKPT_ASYNC, STRATA_WMMA_GEMM. |
| `kv_ring_model.hpp, fold_merge.hpp, dpp_shfl_parity (HIP_DPP_SHFL), session keep-root` | NEVER_TESTED | KV ring growth and merge fold: design / host test only; DPP shuffles ported again as #9520, held; keep-root inconclusive (T-926). |
