# What did not work: tests of 2026-12-29 to 2026-12-31

Purpose: nobody should have to test these again without a new reason. Each row says what was tried, what was measured, why it is closed, and what would reopen it.

Box: Ryzen 9 5950X, RX 7900 XT 20 GB (gfx1100), ROCm 10.2, 60 GB RAM. Engine base: 0.2.45. Qwen4 = Qwen4-35B IQ4_XS in the served configuration; Flash-Next = Qwen3.8-Flash-Next IQ2_XS.
Qwen4 arms ran off / on / on / off, two starts each; repeats agree to about 1 %. Flash-Next is far noisier: two starts of the same arm can differ by 10 to 30 %. Decode is judged first on the `edit` prompt: where the text of an arm changes, the draft acceptance changes too, and decode speed on the other prompts moves in both directions for that reason alone.

## 1. Measured, no gain or slower

| idea | switch | model | result | why closed | reopen when |
|---|---|---|---|---|---|
| DFlash2 drafter instead of MTP | drafter `dflash2` | Qwen4 | decode 15-20 % lower, prompts about 9 % lower than MTP | MTP drafts are cheaper here and accepted often enough. The two were measured in neighbouring campaigns, not in one mirrored run | a better drafter pack for this model |
| DFlash2 Q4_K kernels | kern `df2` | Qwen4 | chat -0.7 / -0.3 %, agent -1.7 / -1.1 %, 32K prompt 0 % | no effect | - |
| Split speculative window | `--spec-split` | Qwen4 | decode -24 to -31 % | the extra round trip costs more than it saves | - |
| In-place Q6_K head | `STRATA_Q6_INPLACE` | Qwen4 | edit -3.6 % | slower than the packed head | - |
| All fusions at once | `STRATA_XTX_FUSE`, full mask | Qwen4 | edit -2.9 % | some fused kernels are slower; the subset 7782399 gives +4.3 % | per-bit measurement of the rest |
| Fused router | `STRATA_ROUTER_FUSED` | Qwen4 | edit +1.3 %, others -4.4 to +2.3 %, text differs in 5 of 6 | the only comparable case gains too little for changed text | - |
| Shared-expert Q8_0 reuse | `STRATA_SH_Q8_REUSE` | Qwen4 | -0.1 to +0.3 %, text identical | correct, no gain. The first screen (+6.2 % chat) was noise | - |
| Row padding against bank conflicts | `STRATA_ROW_PAD` | Qwen4 | engine edit +1.2 %; microbenchmark: +128 B is 3 to 5 % slower at 1-5 tokens; +3.8 % at 8 tokens, but the 2048 B control gains the same | the stride is not the cause of any gain seen | a card with another channel layout |
| Small prompt tiles | `STRATA_PF_BK64_SMALL_TILES` | Qwen4 | prompt +0.1 / +0.6 %, edit 0 % | no effect | - |
| Direct Q path in prompts | `STRATA_PF_DIRECT_Q` | Qwen4 | -0.4 / +0.1 % | no effect | - |
| Attention look-ahead | `STRATA_ATTN_V3_AHEAD=8` | Qwen4 | prompt -0.1 / +0.6 %, edit +0.2 % | no effect | - |
| One-pass matrix-vector | `STRATA_MMVQ_ONE_PASS=1,2` | Qwen4 | edit -0.1 / +0.1 % | no effect | - |
| CPU matrix kernels in AVX2 | E6 | CPU part | 1.13 to 1.15x in the kernel test, 1.5x was the bar | too small to show in a window | a CPU with AVX-512 or AMX |
| 4-bit KV cache | `--kv k8v4`, `--kv q4_0` | Qwen4 | long prompts -27 to -32 %, edit decode -4.3 / -2.2 % (two starts, both agree) | slower; only saves VRAM. Already in the do-not-repeat list from an older base, now seen again on 0.2.45 | only when VRAM at very long context is the limit |
| Drop weak MTP tail drafts | `STRATA_MTP_MIN_CUM_P=0.3`, with and without `STRATA_MTP_DROP_TAIL=1` | Qwen4 | two starts per arm; both switches: edit -0.2 %, code +0.7 %, explain -1.6 %; cumulative limit alone: edit -1.0 %, code -0.5 %, explain -9.6 % (one slow start); prompts unchanged | the drafts on edits are nearly all accepted (651 of 660), so there is no tail to drop; elsewhere the saved draft time is lost in shorter windows | a drafter with a much lower acceptance |
| Larger PCIe staging | `STRATA_PCIE_STAGING=64` | Flash-Next | -13 to -26 % | slower | - |
| Pool: small calls on half the CPU, grouping | small1, small2, depq2 | Flash-Next | -2.5 to +3.4 % on average | inside the noise | - |
| Deferred CPU experts | `STRATA_VERIFY_DEFER_CPU` (also with TOP=2) | Flash-Next | +6 / +9 % on average against a base that includes one slow start; nothing on top of ECAP=1 (+22.1 against +22.0 %) | not separated from noise alone, useless beside ECAP | ECAP being rejected for quality |
| Expert prefetch into the VRAM ring | `STRATA_FS_RING=16` | Flash-Next | against the served default, four starts per arm: median edit -0.4 %, code -0.4 %, explain +1.1 %, list -0.3 % | the +21 .. +24 % of the first screen came from its control, which forced `--pcie-frac 0`. 38.9 % of the predicted experts were right and 61.5 % of the ring was used, but only 13.2 % of the misses were served, and the expert cache already hits 94 % | a machine with a slower PCIe link or a much lower hit rate; a predictor that serves far more of the misses |
| ECAP alone on the default drafter | `STRATA_VERIFY_ECAP=2` | Flash-Next | DFlash2: edit +0.7 %, code -0.7 %, explain -2.0 %, list -2.7 %; MTP: -7.5 .. +11.6 %, overlapping | the earlier +33 % was ECAP=1 with the MTP drafter; plain DFlash2 is already faster than that base | only together with `STRATA_ROUTE_TAIL_SKIP=7` |

## 2. Works as designed, but the effect cannot be seen

| idea | switch | finding |
|---|---|---|
| Bounce removal in the adaptive tier | `ADAPT_BOUNCE` | the cause was real (join 0.51 to 0.03 ms per window), but that is at most 2 % and drowns in Flash-Next noise |
| Fused prefill routes | `PREFILL_FUSED_ROUTES` | no visible change on Flash-Next |
| Higher threshold for huge pages | 0.2.45 rule | no speed gain; huge pages matter for load safety instead (section 5) |

## 3. Void: the switch never ran

These say nothing about the idea. They are closed because the served configuration never reaches the code.

| switch | why it never ran |
|---|---|
| `STRATA_GDN_REC_XOR` | `STRATA_GDN_CHUNKED=2` takes the chunk first |
| `STRATA_WMMA_SMALL_T` | no window in the test reached the kernel |
| `STRATA_NH_Q4K`, deciding run of 12-31 | every arm logged "40 of 40 layers on the int8 kernels"; all five arms were identical |

Rule taken from this: an arm counts only with a log line or a counter that proves its code ran.

## 4. Looked good at first, not proven

| idea | first number | what is wrong with it | what settles it |
|---|---|---|---|
| ECAP=2 with the route tail skip, Flash-Next (`STRATA_VERIFY_ECAP=2` + `STRATA_ROUTE_TAIL_SKIP=7`) | default DFlash2 drafter: edit +13.8 %, code +17.6 %, explain +13.2 %, list +12.6 %; MTP drafter: +25.2, +27.4, +26.4, +22.1 % (two starts per arm and drafter; every start with the pair beat every base start) | quality of the pair: +0.324 points (90 % interval 0.135 to 0.539) INCONCLUSIVE and +0.260 (0.091 to 0.443) PASS with one event; the tail skip alone +0.282 (0.050 to 0.542) INCONCLUSIVE. A small loss is real and close to the 0.5 point limit | one decision, fixed in advance: a new set of 96 items and a task gate with known answers |
| `STRATA_PCIE_SKIP_EMPTY`, `STRATA_MTP_LOOKUP_HOLD` | edit -2.7 % and +1.7 % | the measurement was disturbed, and SKIP_EMPTY changes the text for an unknown reason | a repeat, and the cause of the text change |
| `STRATA_GDN_CHUNKED=1` | agent decode +6.9 % | the other cases are mixed | a precise repeat |

## 5. Mistakes of method, and what we do now

- **An unfair gate closed Q4_K.** The old test compared 52 positions by KL (0.22, 85 % same first token). Changing only the prompt chunk size, with no new kernel, already gives 0.089 and 88 %. Quality is now judged by token forcing over 9,410 positions with two stock arms. `STRATA_NH_Q4K` stays off because `STRATA_XTX_Q4_PF` covers the same tensors, is faster and passed.
- **Two starts are too few on Flash-Next.** Claims there need at least three starts per arm against the served configuration.
- **Controls must be what is served**, not a convenient setting.
- **A gain larger than the arithmetic allows is a warning**, not a success.
- **Model loads can take the machine down.** With huge pages on fragmented memory, loading Flash-Next kept memory pressure at 82-87 % for over six minutes and systemd-oomd ended the session. `STRATA_NO_ARENA_THP=1` keeps it under 1 % and loads in under a minute. No compile or test suite runs beside a model load.

## Quality checks that misled (T-2480 to T-2482)

- **Text written by one of the arms.** On text from Qwen4 with the switches off, `STRATA_XTX_Q4_PF=fp16` lost 0.5 to 0.7 points and was rejected once. On text from Qwen4 with fp16 on, the stock engine lost 0.62 to 0.65 points. The set measured who wrote it. Rule: only a neutral writer decides; a set written by an arm needs its reversed twin.
- **A control that changed nothing.** `STRATA_PF_FUSED=0 STRATA_PF_F16=0` was taken as another arithmetic for the experts. For the IQ4_XS / Q4_K pair both settings leave the path as it is. Rule: before a control counts, check in the code or the log that the path changed.
- **A length rule from a split made after the fact.** The loss seemed to sit in prompts below 2K tokens; the neutral set did not show it. No threshold was built.
- **One stock run as the reference for free text (T-2486).** The switch differed from the first stock run in 45 of 48 texts and looked like a bug; the second stock run differed from the first in 45 of 48 too. Rule: for text equality on a spilled card use `STRATA_REPEATABLE=1` in both arms, and always run stock twice.

## Huge pages for the expert arena (T-2488)

- `STRATA_ARENA_THP_SLACK=1` was written after two loads of Flash-Next stalled the box on 0.2.45. On 0.2.47 the stall could not be reproduced: Flash-Next no longer asks for huge pages in that state, and with Qwen4 the request cost 0.5 to 4.4 s of stalls but no load time. Not sent upstream.

## On top of the 0.2.47 winners (T-2489 to T-2492)

- `STRATA_HIP_LEVELS=1`: it engages (390 of 1,493 programs beside another one) and loses 6 to 7 % in decode.
- `STRATA_SH_STREAM=0 STRATA_SIDE_MIXER=0`, so that every group of `STRATA_XTX_FUSE` can run: loses 5 % in edits. The branches are worth more than the last joins.
- `STRATA_ADAPT_OVERLAP=1` with `STRATA_VERIFY_DEVICE_HITS=1`: same speed as without the overlap.
- A test that proved nothing: the first repeatable-text run of `STRATA_VERIFY_DEVICE_HITS` had `--pcie-frac 1` (the repeatable mode's default) and never printed the line that the switch prints when it plans hits. 32 of 32 equal answers there say nothing. Check the start-up line before reading a result.

## Upstream 0.2.48 and the upstream PRs (T-2494 to T-2499)

- `STRATA_Q4_TIER_RESET` (upstream default): about 100 ms more before the first token of a short new conversation. It only buys repeatable answers, so #12802 proposes it on request.
- `STRATA_SPEC_FIXED=1`: -23 % in edits. Not for daily use.
- A code comment of ours said that answers differ anyway without SPEC_FIXED. Wrong: the reset does make them repeat. Corrected before publishing and stated in the PR.
- Speed runs beside other work: an agent downloaded 35 GB during T-2499, so that table has to be measured again. Rule: agents run no tests or downloads while a measurement runs.
- PRs that were too large: #11390 (1,268 lines) and most of the 27 closed on 12-21/22 were closed for size or conflicts, not after a review of the idea. Rule: at most 600 lines and 15 files, one subject, a few at a time.
- Coming too late: #11419 (install tiers) and #11390 (grammar) waited until upstream had shipped its own answer to most of the problem. Rule: check a waiting PR against each new release.
- `STRATA_TOOL_GUARD` on 0.2.48 (T-2511): 412 requests per arm, no wrong call with or without it, so there was nothing to gain. It cost no measurable speed. Not sent upstream.

## The port of 2027-01-01 (T-2520 to T-2527)

- `STRATA_REFILL_OVERLAP`, alone and with `STRATA_REFILL_SDMA`: no gain on two 32K prompts (T-2526).
- Void until repeated: `STRATA_GDN_REC_XOR` and `STRATA_WMMA_SMALL_T` never ran in T-2469. They need `STRATA_GDN_CHUNKED=0`, or `--short-read 8`.
- `STRATA_INK_DEC_FUSE=63` is read as off; 31 is the largest useful value.
- A check that skips names "already in the documents" skips the good ones too. The third check had to judge 421 of them again.
- `STRATA_INK_LOOKUP` on Inkling: 6 to 8 % slower in decode, also when editing (T-2529).
- `STRATA_CACHE_MESSAGE_BOUNDARY` on Qwen4: reads far less, but from the fourth turn on a wait for an SSD write costs more than it saves (T-2530). Solved the same day with STRATA_BOUNDARY_SUPERSEDE (T-2532): now a gain of 40 to 70 %.
