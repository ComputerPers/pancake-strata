# Community pull requests on upstream Strata: conflicts resolved in our fork (2026-12-29)

Open upstream pull requests that no longer merge. Each resolved one has a branch `community/pr-<number>` in
this fork: the author's own commits, unchanged, plus one merge commit of upstream main that resolves the conflicts.
Nothing is merged into our main, and nothing was posted or pushed upstream.

- Base: upstream main `d339af10f` (v0.2.46).
- Licence: upstream is MIT ("Niko1221 and the Strata contributors"); authorship stays on the original commits. None of the
  group A patches adds a licence or copyright header of its own. If any of this is ever merged into pancake, credit the author
  in README section 9 and RESEARCH_AND_FINDINGS section 4.
- "Compiled" means a HIP compile and link of the affected target (engine for gfx1100; NemoChonk for gfx1100 and gfx1031;
  Glimmer for gfx1100, gfx1031 and gfx1151). No binary or test was run, so behaviour and speed are unverified.
- Titles, gains and notes about intent come from the pull request descriptions.

## Group A: the 19 relevant ones

16 resolved (0 compiled), 2 already upstream, 1 skipped.

| PR | Title (author) | State | Branch | RX 7900 XT with Qwen4 / Flash-Next | Claimed gain (author's, not re-measured) | Notes |
|---|---|---|---|---|---|---|
| 10705 | HIP RDNA2: opt-in inline preset (STRATA_RDNA2_PERF=inline) (zacharyblasczyk) | resolved, compile check pending | `community/pr-10705` | No: RDNA2 (gfx103x) preset only | none claimed (isolation switch) | Upstream had dropped SIDE_MIXER=2 from the preset and made SH_STREAM=1 Linux-only; with =inline both are now set to 0 ahead of the table. Partly overtaken by that upstream change. |
| 10819 | DFlash2: opt-in planar Q4_0 draft head (STRATA_DF2_HEAD_Q4=2) (Alon-W) | resolved, compile check pending | `community/pr-10819` | Possible: DFlash2 drafting; opt-in, kernel tuned for gfx103x, unmeasured on gfx11 | gfx1031: draft round -0.53 ms (-17%), -62 MiB VRAM | Combined with upstream's STRATA_DF2_HEAD_TC_V2. Seen while resolving, not changed: only the single-chat block path reads the planar head; the Eagle, two-branch, batch/joint and cloned-drafter paths would read it as ordinary Q4_0 (wrong drafts, same output). |
| 11067 | Glimmer HIP: opt-in GPU sampler (GLIMMER_GPU_SAMPLE) (AlligatorDan) | resolved, compile check pending | `community/pr-11067` | No: Glimmer engine | gfx1031: sampled decode +15% (1 slot) to 2.1x (8 slots) | Constructor initialiser next to upstream's draft_offer_k change. |
| 11153 | HIP QSA: packed-FP16 tiled prompt scorer (STRATA_SCORES_THREAD_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11153` | Possible: prompt QSA scoring; opt-in, unmeasured on gfx1100 | gfx1031: qsa select at 16K prefill about 306 -> 157 ms | Only the generated settings page and register conflicted. |
| 11159 | DFlash2: packed-FP16 attention (STRATA_DF2_ATTN_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11159` | Low: meant for cards without WMMA; the WMMA path is chosen first | gfx1031: df2_attention 0.316 -> 0.155 ms per round | Only the generated settings page conflicted. |
| 11377 | HIP QSA: 8-lane packed-FP16 decode scorer (STRATA_SCORES_MULTI_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11377` | Possible: decode QSA scoring (up to 8 queries); opt-in, unmeasured on gfx1100 | gfx1031: scoring kernel 2.0x-2.4x faster | Only the generated settings page conflicted. |
| 11609 | NemoChonk HIP IQ: 256-row pre-quantised w1, cnt==1 dedup fast path (Alon-W) | resolved, compile check pending | `community/pr-11609` | No: NemoChonk engine | gfx1031: DEDUP=2 verify 28.1 -> 26.6 ms | Upstream rewrote the verify grouper for 128 threads; the PR's new DEDUP=2 path now launches it with 128 too. |
| 11698 | NemoChonk HIP IQ: M=5 and M=6 GEMV specialisations (Alon-W) | resolved, compile check pending | `community/pr-11698` | No: NemoChonk engine | gfx1031: T=5 verify 35.1 -> about 32.5 ms | Cases placed in upstream's K <= 3072 branch; upstream's new tiled kernel has no M=5/6 case. |
| 11860 | NemoChonk HIP: dynamic DSA KV (8K, growing to the context) (Alon-W) | resolved, compile check pending | `community/pr-11860` | No: NemoChonk engine | gfx1031, 128K context: about 730 MiB VRAM freed, +450 resident experts | Now applies only without upstream's streamed or elastic KV. On by default (NCX_HIP_DYN_KV=0 turns it off). |
| 11934 | NemoChonk HIP: int8 activation quantisation fused into the norm kernel (Alon-W) | resolved, compile check pending | `community/pr-11934` | No: NemoChonk engine | gfx1031: decode +1.3%, speculative +1.0% | Kept upstream's new sm120 and INT8 prompt paths in qlin. |
| 11941 | NemoChonk HIP: fused BF16 GEMVs for decode/verify (Alon-W) | resolved, compile check pending | `community/pr-11941` | No: NemoChonk engine | gfx1031: decode +3.2% | Upstream restructured the DSA key/value append; the fused GEMV replaces only the three projections. |
| 11965 | SYCL BMG: Qwen4 Q8_1 rounding matches greedy decode (xiangyuT) | resolved, not compiled (no SYCL toolchain on the build machine) | `community/pr-11965` | No: Intel Arc (SYCL) only | correctness: 41/41 greedy replies with DFlash 2, up from 1/41 | Condition combined with upstream's A770 GDN16 case. |
| 12017 | NemoChonk HIP: opt-in RDNA2 one-wave DSA indexer scores (NCX_IDX_R2=1) (Vop3p) | resolved, compile check pending | `community/pr-12017` | No: NemoChonk engine, RDNA2 | RX 6900 XT: prefill +3.5% at 47K tokens, +9% at 116K | Placed inside upstream's restructured indexer block, on the same key-cache pointer. |
| 12037 | NemoChonk HIP: int8 quantisation fused into GDP o_norm (Alon-W) | resolved, compile check pending | `community/pr-12037` | No: NemoChonk engine | gfx1031: verify about -0.16 ms per step | Same qlin and header overlap as 11934 (same author). |
| 12040 | NemoChonk HIP IQ: L0 GEMV for M=2..4, rd32 on RDNA2, M=3 (Alon-W) | resolved, compile check pending | `community/pr-12040` | No: NemoChonk engine | gfx1031: verify about -0.23 ms per step | Upstream's K <= 12288 condition (with its tiled kernel) kept in place of the PR's narrower widening. |
| 12102 | Glimmer HIP: cached prompt tails match a cold prefill (GLIMMER_HIP_MATCH_PREFILL) (LeoStehlik) | resolved, compile check pending | `community/pr-12102` | No: Glimmer engine | correctness; with the switch on, cached prefill costs about 63 ms more (median) | Upstream now restores SWA checkpoints inline; the PR's prefix clamp is passed to both upstream matchers. |
| 10954 | gfx906: build current main through the HIP compat path (rpcribari) | skipped | - | No: gfx906 | build fix | Superseded. Upstream since added the forced include, both compat defines and its own gfx906 support. The PR's remaining guard would, by reading, remove the only definition of the grouped KV append in other HIP builds. |
| 11606 | NemoChonk: enforce the Linux TTM 85% cap with --ram-gib (Alon-W) | already upstream | - | No: NemoChonk engine | avoids a long stall | Upstream applies the cap for automatic and explicit --ram-gib. Only the PR's NCX_NO_TTM_CAP opt-out is not upstream. |
| 12316 | gfx12_extra_test: expect 12 WMMA defaults (Skyrion9) | already upstream | - | No: unit test | none | Upstream's test already expects 12 entries and checks the new one. |
