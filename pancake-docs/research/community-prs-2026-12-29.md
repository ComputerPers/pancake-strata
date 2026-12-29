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

16 resolved (11 compiled), 2 already upstream, 1 skipped.

| PR | Title (author) | State | Branch | RX 7900 XT with Qwen4 / Flash-Next | Claimed gain (author's, not re-measured) | Notes |
|---|---|---|---|---|---|---|
| 10705 | HIP RDNA2: opt-in inline preset (STRATA_RDNA2_PERF=inline) (zacharyblasczyk) | resolved + compiled | `community/pr-10705` | No: RDNA2 (gfx103x) preset only | none claimed (isolation switch) | Upstream had dropped SIDE_MIXER=2 from the preset and made SH_STREAM=1 Linux-only; with =inline both are now set to 0 ahead of the table. Partly overtaken by that upstream change. |
| 10819 | DFlash2: opt-in planar Q4_0 draft head (STRATA_DF2_HEAD_Q4=2) (Alon-W) | resolved, compile check pending | `community/pr-10819` | Possible: DFlash2 drafting; opt-in, kernel tuned for gfx103x, unmeasured on gfx11 | gfx1031: draft round -0.53 ms (-17%), -62 MiB VRAM | Combined with upstream's STRATA_DF2_HEAD_TC_V2. Seen while resolving, not changed: only the single-chat block path reads the planar head; the Eagle, two-branch, batch/joint and cloned-drafter paths would read it as ordinary Q4_0 (wrong drafts, same output). |
| 11067 | Glimmer HIP: opt-in GPU sampler (GLIMMER_GPU_SAMPLE) (AlligatorDan) | resolved + compiled | `community/pr-11067` | No: Glimmer engine | gfx1031: sampled decode +15% (1 slot) to 2.1x (8 slots) | Constructor initialiser next to upstream's draft_offer_k change. |
| 11153 | HIP QSA: packed-FP16 tiled prompt scorer (STRATA_SCORES_THREAD_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11153` | Possible: prompt QSA scoring; opt-in, unmeasured on gfx1100 | gfx1031: qsa select at 16K prefill about 306 -> 157 ms | Only the generated settings page and register conflicted. |
| 11159 | DFlash2: packed-FP16 attention (STRATA_DF2_ATTN_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11159` | Low: meant for cards without WMMA; the WMMA path is chosen first | gfx1031: df2_attention 0.316 -> 0.155 ms per round | Only the generated settings page conflicted. |
| 11377 | HIP QSA: 8-lane packed-FP16 decode scorer (STRATA_SCORES_MULTI_F16=1) (Alon-W) | resolved, compile check pending | `community/pr-11377` | Possible: decode QSA scoring (up to 8 queries); opt-in, unmeasured on gfx1100 | gfx1031: scoring kernel 2.0x-2.4x faster | Only the generated settings page conflicted. |
| 11609 | NemoChonk HIP IQ: 256-row pre-quantised w1, cnt==1 dedup fast path (Alon-W) | resolved + compiled | `community/pr-11609` | No: NemoChonk engine | gfx1031: DEDUP=2 verify 28.1 -> 26.6 ms | Upstream rewrote the verify grouper for 128 threads; the PR's new DEDUP=2 path now launches it with 128 too. |
| 11698 | NemoChonk HIP IQ: M=5 and M=6 GEMV specialisations (Alon-W) | resolved + compiled | `community/pr-11698` | No: NemoChonk engine | gfx1031: T=5 verify 35.1 -> about 32.5 ms | Cases placed in upstream's K <= 3072 branch; upstream's new tiled kernel has no M=5/6 case. |
| 11860 | NemoChonk HIP: dynamic DSA KV (8K, growing to the context) (Alon-W) | resolved + compiled | `community/pr-11860` | No: NemoChonk engine | gfx1031, 128K context: about 730 MiB VRAM freed, +450 resident experts | Now applies only without upstream's streamed or elastic KV. On by default (NCX_HIP_DYN_KV=0 turns it off). |
| 11934 | NemoChonk HIP: int8 activation quantisation fused into the norm kernel (Alon-W) | resolved + compiled | `community/pr-11934` | No: NemoChonk engine | gfx1031: decode +1.3%, speculative +1.0% | Kept upstream's new sm120 and INT8 prompt paths in qlin. |
| 11941 | NemoChonk HIP: fused BF16 GEMVs for decode/verify (Alon-W) | resolved + compiled | `community/pr-11941` | No: NemoChonk engine | gfx1031: decode +3.2% | Upstream restructured the DSA key/value append; the fused GEMV replaces only the three projections. |
| 11965 | SYCL BMG: Qwen4 Q8_1 rounding matches greedy decode (xiangyuT) | resolved, not compiled (no SYCL toolchain on the build machine) | `community/pr-11965` | No: Intel Arc (SYCL) only | correctness: 41/41 greedy replies with DFlash 2, up from 1/41 | Condition combined with upstream's A770 GDN16 case. |
| 12017 | NemoChonk HIP: opt-in RDNA2 one-wave DSA indexer scores (NCX_IDX_R2=1) (Vop3p) | resolved + compiled | `community/pr-12017` | No: NemoChonk engine, RDNA2 | RX 6900 XT: prefill +3.5% at 47K tokens, +9% at 116K | Placed inside upstream's restructured indexer block, on the same key-cache pointer. |
| 12037 | NemoChonk HIP: int8 quantisation fused into GDP o_norm (Alon-W) | resolved + compiled | `community/pr-12037` | No: NemoChonk engine | gfx1031: verify about -0.16 ms per step | Same qlin and header overlap as 11934 (same author). |
| 12040 | NemoChonk HIP IQ: L0 GEMV for M=2..4, rd32 on RDNA2, M=3 (Alon-W) | resolved + compiled | `community/pr-12040` | No: NemoChonk engine | gfx1031: verify about -0.23 ms per step | Upstream's K <= 12288 condition (with its tiled kernel) kept in place of the PR's narrower widening. |
| 12102 | Glimmer HIP: cached prompt tails match a cold prefill (GLIMMER_HIP_MATCH_PREFILL) (LeoStehlik) | resolved + compiled | `community/pr-12102` | No: Glimmer engine | correctness; with the switch on, cached prefill costs about 63 ms more (median) | Upstream now restores SWA checkpoints inline; the PR's prefix clamp is passed to both upstream matchers. |
| 10954 | gfx906: build current main through the HIP compat path (rpcribari) | skipped | - | No: gfx906 | build fix | Superseded. Upstream since added the forced include, both compat defines and its own gfx906 support. The PR's remaining guard would, by reading, remove the only definition of the grouped KV append in other HIP builds. |
| 11606 | NemoChonk: enforce the Linux TTM 85% cap with --ram-gib (Alon-W) | already upstream | - | No: NemoChonk engine | avoids a long stall | Upstream applies the cap for automatic and explicit --ram-gib. Only the PR's NCX_NO_TTM_CAP opt-out is not upstream. |
| 12316 | gfx12_extra_test: expect 12 WMMA defaults (Skyrion9) | already upstream | - | No: unit test | none | Upstream's test already expects 12 entries and checks the new one. |

## Group B: the other stuck small ones (91)

already upstream: 14, resolved: 60, skipped: 17.

| PR | Title (author) | State | Branch | RX 7900 XT with Qwen4 / Flash-Next | Claimed gain | What was done |
|---|---|---|---|---|---|---|
| 9230 | [GUI] Allow wrapping single-line code blocks (MarrasFederico) | already upstream | - | No: desktop or web UI | - | the wrap button is already rendered for every code block |
| 10038 | [GUI] Show engine update failures after the confirmation closes (xioFelix) | skipped | - | No: desktop or web UI | - | upstream moved the Settings engine update into a different flow; the PR dialog has no place to attach |
| 10103 | [TUI] Recover retained model files with caller-supplied pins (MarrasFederico) | resolved, syntax checked (Python / JavaScript) | `community/pr-10103` | Low: installer download recovery | - | terminal/setup.py: keep upstream's stale .part cleanup and record the digest that was actually computed, as the PR does. |
| 10105 | [GUI] Fix dictation in the desktop app by disabling the Ceto speech service (krvjohnny) | resolved, not compiled (TypeScript / Rust) | `community/pr-10105` | No: desktop or web UI | - | app/desktop/src-tauri/src/main.rs: keep upstream's window-token initialisation script and the PR's `let builder` form, so the Windows browser arguments can still be added. |
| 10107 | [GUI] Keep text from earlier photo messages in agent branches (MarrasFederico) | already upstream | - | No: desktop or web UI | - | upstream's conversation handoff already takes the text parts of array content |
| 10115 | [Other] Run the E4M3 KV conversion test in CTest (MarrasFederico) | resolved, not compiled (docs or test registration only) | `community/pr-10115` | No: other target | - | engine/CMakeLists.txt conflicted only through line endings; merged with LF and written with upstream's line ending. The added CTest registration is unchanged. |
| 10121 | [GUI] Clear Windows Harness records on non-ASCII paths (MarrasFederico) | resolved, syntax checked (Python / JavaScript) | `community/pr-10121` | No: desktop or web UI | - | app/host/server/agent: upstream moved where the Harness record is removed (the child's exit handler, confirmedOffline, stopStaleAgent). Keep upstream's flow and use the PR's removeRecordFile at those three places and for the update pause marker, so no record removal is left on rmSync. |
| 10175 | [GUI] Distinguish scheduled task timeouts from manual stops (MarrasFederico) | already upstream | - | No: desktop or web UI | - | upstream reports a task time limit separately from a manual stop |
| 10177 | [Docs] Select SYCL when the Linux AppImage picks CUDA (MarrasFederico) | resolved, not compiled (docs or test registration only) | `community/pr-10177` | No: documentation | - | docs/TROUBLESHOOTING.md: both sides added a troubleshooting entry at the same place; keep both. |
| 10215 | [GUI] Keep model startup details in saved diagnostics (MarrasFederico) | resolved, syntax checked (Python / JavaScript) | `community/pr-10215` | No: desktop or web UI | - | app/host/server/index.mjs: upstream changed the desktop-log line and the PR the server-log block next to it; keep upstream's line followed by the PR's block. |
| 10267 | [Engine] Show why an update fell back to the previous engine after the switch (MarrasFederico) | resolved, syntax checked (Python / JavaScript) | `community/pr-10267` | Low: engine update message | - | terminal/strata_control/engine_component.py: upstream added a resolve cache and a second place where the folder is scanned. Keep upstream's flow; the PR's `rejected` mapping is filled from the scan problems once both scan paths have run, and its reject() helper follows upstream's list initialisation. Upstream's new "withdrawn in the signed feed" rejection is recorded the same way. |
| 10316 | [GUI] Accept Ren'Py scripts as chat attachments (MarrasFederico) | resolved, not compiled (TypeScript / Rust) | `community/pr-10316` | No: desktop or web UI | - | Upstream rewrote the composer and widened FILE_ACCEPT; its extension list in ComposerControls is gone. Keep upstream's component and add .rpy to upstream's FILE_ACCEPT. The PR's browser test was written for the old composer and was not run. |
| 10548 | [Engine] ncx: opt peer pools into P15 prefill super-batching with FP64 accumulation (ibbobud) | resolved, compile check pending | `community/pr-10548` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_peer_hip_stub.cpp: keep the PR's combine_accum stub and upstream's new dispatch signature. |
| 10550 | [Engine] ncx: enable trunk_dp and expert_i8=2 by default on Pascal (sm_61) (ibbobud) | resolved, compile check pending | `community/pr-10550` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_arch.hpp: keep the PR's Pascal case and upstream's new RDNA4 case. |
| 10568 | [Engine] CPU: opt-in STRATA_CPU_IQ_EXACT1_TYPES and STRATA_CPU_IQ_EXACT1_DOWN for the exact one-token IQ rows (Skyrion9) | resolved, compile check pending | `community/pr-10568` | Possible: opt-in exact CPU IQ rows (CPU experts) | - | Merges cleanly; no hand edits. |
| 10581 | [Engine] nemochonk serve: emit deferred tools in [AVAILABLE_TOOLS] without breaking the prompt cache (brandostrong) | resolved, syntax checked (Python / JavaScript) | `community/pr-10581` | No: NemoChonk engine | - | terminal/serve/nemochonk_dialect.py: upstream added a patch for images in tool results at the same place as the PR's added_tools patches. Keep both; upstream's tool block is applied first, and the PR's anchor (the block's first two lines) still matches once afterwards. |
| 10636 | [Engine] Pipeline Q4 CUDA expert swaps with rotating pinned slots (resumeee) | skipped | - | No: other target | - | upstream deleted the q4lite file it changes (dead legacy engine files retired) |
| 10671 | [Engine] ncx: pin h_lat/h_ycpu on CUDA, restrict f16tc to sm_70, and improve pool staging (oberdfr) | resolved, compile check pending | `community/pr-10671` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu: keep the PR's pp_aliasing choice for aq_two_plane together with upstream's new pack.is_gguf condition (GGUF packs need two planes either way). Kept upstream's comment on the pinned vectors. |
| 10672 | [Engine] ncx: hybrid CPU+GPU tail-expert prefill (NCX_CPU_PP) for PCIe 3.0 links (oberdfr) | resolved, compile check pending | `community/pr-10672` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu: upstream already pins the CPU-expert vectors on CUDA too; keep upstream's comment and take the PR's smaller cpu_p sizes for h_ycpu, d_ycpu and d_cpidx. |
| 10680 | [Engine] ncx: borrow elastic hot pool VRAM for GPU vision scratch (defijoker) | skipped | - | No: NemoChonk engine | - | upstream added OOM retry and cancellation inside the vision encode path the PR restructures; needs the author |
| 10725 | [Engine] ncx: borrow larger d_idx_scores from pp-pool to avoid long-context indexer cliff (brandostrong) | resolved, compile check pending | `community/pr-10725` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu, pp_begin: upstream added the streamed-KV VRAM mirror to the same borrowed arena. Keep both. The PR's indexer scores are sized against upstream's new total (mirror included, tables only with super batches) and added to it. |
| 10757 | [Engine] ncx: sequential 2M-THP pinned expert loading and zero-copy mmap embeddings (pro100andrey) | skipped | - | No: NemoChonk engine | - | upstream rewrote the pinned-expert loader (file-offset order, chunked reads); the THP and mmap parts need redoing on it |
| 10773 | [Engine] Add opt-in sliding window attention to QSA (TooYoungTooSimp) | resolved, compile check pending | `community/pr-10773` | Possible: opt-in sliding window in QSA | - | engine/src/kernels/cuda/qsa_select.cu, qsa_two_pass_on: the PR's sliding-window early return goes before upstream's new single-pass F16 return, so a window still turns two-pass selection off. |
| 10813 | [Engine] serve(openai): add opt-in return_token_ids on POST /v1/chat/completions (jingx8885) | resolved, syntax checked (Python / JavaScript) | `community/pr-10813` | Possible: server API option | - | terminal/serve/server.py: upstream added a `raw` completion mode next to the places the PR gates with want_raw_ids. Keep upstream's code and add the PR's `not want_raw_ids` condition beside `not raw`; keep the PR's request check for return_token_ids before upstream's wider predicted-output condition. |
| 10824 | [GUI] Let users paste a workspace folder path on Windows (polarisecho) | skipped | - | No: desktop or web UI | - | upstream added cancellation through the same folder-picker functions; combining changes their signatures and cannot be type-checked here |
| 10848 | [GUI] Keep Python bytecode out of the signed macOS app (huiming23344) | resolved, syntax checked (Python / JavaScript) | `community/pr-10848` | No: desktop or web UI | - | app/host/server/control-runtime.mjs: import line only; keep upstream's statSync and the PR's sep. |
| 10859 | [Other] Let strata scan find nested models under companion-only folders (kevin-kuantso) | resolved, syntax checked (Python / JavaScript) | `community/pr-10859` | Low: model scan | - | terminal/strata_control/models.py: upstream widened the file test; put the PR's `(depth > 0 or not skip_root)` guard in front of upstream's condition. |
| 10907 | [Engine] serve: reject empty messages on /v1/messages before loading the engine (RibatTRW) | resolved, syntax checked (Python / JavaScript) | `community/pr-10907` | Possible: server fix | - | terminal/serve/server.py, _anthropic: the PR moves svc.load() below the request checks; upstream added the client's thinking/effort capture after the old call. Keep the capture and drop the early load, as the PR does. |
| 10915 | [Engine] serve: set TCP_NODELAY and drain queued token bursts on SSE streams (VitalyAnkh) | resolved, syntax checked (Python / JavaScript) | `community/pr-10915` | Possible: server streaming | - | terminal/serve/server.py: keep upstream's HTTP/1.1 upgrade comment and add the PR's disable_nagle_algorithm. |
| 10937 | [GUI] Let a scheduled task carry its own run limit (Ashnadin) | skipped | - | No: desktop or web UI | - | upstream rewrote task execution and the task detail view; re-adding the run limit would be new design |
| 10944 | [Engine] Count speculative pages once in the macOS free-memory estimate (macintog) | resolved, compile check pending | `community/pr-10944` | No: macOS | - | engine/metal/src/engine/window.cpp: keep both includes. In the refill, use the PR's sys_avail() helper inside upstream's new flow (arena add-back and keep-alive resume). Metal code: not compiled. |
| 10946 | [Engine] Report that macOS places the CPU expert workers (macintog) | resolved, compile check pending | `community/pr-10946` | Low: CPU worker placement report | - | docs/DETAILS.md: keep the PR's per-platform wording of --pool-cores and add upstream's new sentence about dual-CCD Ryzen with V-Cache. |
| 10958 | [Engine] AUTO NO-BORROW: honor STRATA_AUTO_NOBORROW=1 with one request at a time (lucasezer) | already upstream | - | No: other target | - | upstream refactored the rule and already honours STRATA_AUTO_NOBORROW=1 |
| 10983 | [Engine] add STRATA_FILL_STAGED for slow mapped-file copies (kk1987) | resolved, compile check pending | `community/pr-10983` | Possible: opt-in staged copy of expert data from slow mapped files | - | Only the generated settings page and register conflicted: upstream's files plus what the PR added. |
| 10988 | [Engine] Hy4 serve: keep a finished reply's own tokens in the next prompt when its text is identical (opt-in) (LeandrosCatania) | resolved, syntax checked (Python / JavaScript) | `community/pr-10988` | No: Hy4 engine | - | terminal/serve/server.py: upstream changed how the prompt is encoded (reasoning scope, thread, `closed`). Keep upstream's code and add the PR's opt-in Hy4 reply splice right after the ids are encoded. |
| 11001 | [Engine] Metal: clamp DFlash2 attention floor on same-lineage ring rewinds (macintog) | resolved, not compiled (Metal) | `community/pr-11001` | No: Metal | - | engine/metal/src/engine/dflash2.inc: keep upstream's image-aware common prefix with the PR's simpler `stale` test, and the PR's floor clamp with upstream's image keys stored on a rebuild. Metal code: not compiled. |
| 11018 | [Engine] glimmer tests: accept the Pascal DP4A path in the Q4_K T=32 buffer check (randomchaos7800-hub) | resolved, not compiled (CUDA-only code, no NVIDIA toolchain) | `community/pr-11018` | No: Glimmer engine | - | engine/src/glimmer/tests/glimmer_unit_tests.cu: keep the PR's DP4A branch and use upstream's longer list of accepted buffer formats in the other branch. |
| 11038 | [Engine] ncx: add whole-row bf16 TC MQA prefill kernel for Q8_0 KV (NCX_MQA_WR_Q8=1) (brandostrong) | resolved, compile check pending | `community/pr-11038` | No: NemoChonk engine | - | ncx: the PR's whole-row Q8_0 MQA prefill and upstream's new code were added at the same places in ncx_dsa_prefill.cuh, ncx_kernels.cu and ncx_kernels.hpp; keep both. In ncx_main.cu upstream restructured the attention dispatch (planar KV, streamed KV), so the PR's Q8_0 kernel is tried in upstream's last branch, under the same conditions as its BF16 whole-row kernel. |
| 11040 | [Engine] STRATA_ARENA_READERS: let unbuffered arena loads use fewer reader threads (Asdow) | resolved, compile check pending | `community/pr-11040` | Possible: reader thread count while loading | - | engine/src/core/expert_source.cpp: keep both, the PR's copy timing right after the copy and upstream's page-cache drop after it. |
| 11060 | [TUI] Recognize Meta Muse-Glimmer 1.5 30B local files and DFlash-2 companions in model_scan (Nicksxs) | resolved, syntax checked (Python / JavaScript) | `community/pr-11060` | No: terminal tool | - | terminal/strata_control/model_scan.py: keep upstream's dfly classification and use the PR's mtp condition after it (adds the dflash names). In build_sets keep the PR's glimmer companion pins with upstream's extra closing parenthesis. |
| 11081 | [Engine] glimmer(metal): pass -mmacosx-version-min when compiling Metal shaders (uep1up) | already upstream | - | No: Glimmer engine | - | upstream passes -mmacosx-version-min |
| 11158 | [Engine] generate: account for STRATA_DF2_HEAD_Q4 in df2_head_bytes VRAM auto-sizing (Alon-W) | resolved, compile check pending | `community/pr-11158` | Possible: DFlash2 head VRAM estimate | - | engine/src/program/generate.cpp, df2_head_bytes: keep the PR's Q4 head estimate and add upstream's bytes for the packed Q6_K copy after it. |
| 11172 | [Engine] ncx: opt-in peer-side sum of expert rows in prefill (2.1x prefill at 65K on 2x RTX 3090, peer on PCIe 3.0 x4) (Sugoi-TI) | skipped | - | No: NemoChonk engine | 2.1x prefill at 65K on 2x RTX 3090, peer on PCIe 3.0 x4 | upstream added its own peer-side expert sum using the same buffers |
| 11182 | [Other] shape engines decide per backend; engines for several cards coexist (mdjou) | skipped | - | No: other target | - | upstream added its own backend-aware engine version choice in the same functions (7 hunks) |
| 11203 | [GUI] Web chat: code blocks on a list line, and lists where every item says 1. (Szilagyi-Sandor-Matyas) | resolved, syntax checked (Python / JavaScript) | `community/pr-11203` | No: desktop or web UI | - | terminal/serve/web/app.js, list rendering: upstream added handling for a fence that starts an item (`leadingFence`) and for a still-streaming snippet. Keep both, and add the PR's numbering loop and its "label: ```bash" form (skipped when the item already starts with the fence). |
| 11229 | [GUI] Web chat: keep the answer when the page is reloaded or closed mid-answer (saved-chats list on) (Szilagyi-Sandor-Matyas) | resolved, syntax checked (Python / JavaScript) | `community/pr-11229` | No: desktop or web UI | - | terminal/serve/web: upstream made the final save awaited and debounces checkpoints. Keep that; add the PR's beforeunload removal beside clearTimeout, apply the PR's "nothing new, do not save" condition to the awaited save, and in chats-ui.js keep upstream's `unconfirmed` mark together with the PR's from-thinking branch. |
| 11288 | [TUI] launch: size preset name and model columns to fit content and window width (pewu78) | skipped | - | No: terminal tool | - | upstream added a column inside the same sizing logic; adapting the widths is a choice for the author |
| 11307 | [Engine] ncx: sm_70 GDP prompt-scan kernels (bit-exact) (aleesposito85) | resolved, compile check pending | `community/pr-11307` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_gdp_prefill.cuh: keep upstream's probe and NCX_GDP_SCAN read, followed by the PR's sm_70 detection. |
| 11324 | [Engine] serve: a long prompt read gives way to a returning conversation that has little left to read (router0mail) | already upstream | - | No: other target | - | upstream's unread-token give-way carries this change (it names the PR) |
| 11348 | [Engine] Metal: enable GEMV_DECODE_ONCE on Apple8 (M2) (hayashikentaro) | already upstream | - | No: Apple | - | upstream already enables it on Apple7 and Apple8 (it names the PR) |
| 11353 | [Engine] NVLink/P2P for the layer split: race-free P2P probe, helper P2P, first/last chunk help, startup pair report (klimov88) | resolved, compile check pending | `community/pr-11353` | No: multi-GPU layer split | - | engine/src/prefill/prefill.cpp: keep the PR's ordered, race-free P2P enable and add upstream's new p2p_topology_safe() condition in front of it. |
| 11369 | [Engine] glimmer: auto-chunk 2048 + MXFP8/NVFP4 hybrid threshold on BwSmall (+39% to +65%) (cobra91) | resolved, not compiled (CUDA-only code, no NVIDIA toolchain) | `community/pr-11369` | No: Glimmer engine | +39% to +65% | engine/src/glimmer/glimmer_engine.cu: upstream has since set its own NVFP4 threshold for BwSmall (T < 1536 uses MXFP8), so the PR's 2048 threshold and its flag are dropped. The PR's 2048 auto prefill chunk for BwSmall is kept. CUDA code: not compiled. |
| 11380 | [Engine] dsv41: cap marks_inside() YOCO sacrifice on large-chunk GPUs (yidinghan) | resolved, not compiled (dsv41 build not set up) | `community/pr-11380` | No: DeepSeek engine | - | engine/src/dsv41/CMakeLists.txt: keep the PR's test registration and upstream's new tests. |
| 11438 | [Engine] Add opt-in GPU 1 KV cache and attention for NemoChonk ncx (rluisr) | skipped | - | No: NemoChonk engine | - | collides with upstream's streamed and planar KV in the same allocation and planning code; needs the author |
| 11439 | [Engine] glimmer: overlap both sm_86 GPUs while serve mode reads a prompt (+48% prefill on 2x RTX 3090) (tarasmurzenkovv) | already upstream | - | No: Glimmer engine | +48% prefill on 2x RTX 3090 | upstream has its own two-GPU prefill overlap (pp2_async_progress) |
| 11454 | [Engine] ncx: read the MTP draft layer and the vision projector from GGUF (ppkrol) | resolved, compile check pending | `community/pr-11454` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_pack.cpp: keep the PR's MXFP4 code for MTP layers and upstream's longer unsupported-dtype message. |
| 11455 | [Engine] ncx: load split GGUF models with MXFP4 experts (UD-Q4_K_XL) (ppkrol) | resolved, compile check pending | `community/pr-11455` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_pack.cpp: keep the PR's MXFP4 code for split GGUF experts and upstream's longer unsupported-dtype message. The PR moved the offset assignment out of this loop, so it stays removed. |
| 11456 | [Engine] glimmer: let two cards overlap during serve prefill (+56% at 32K on 2x RTX 3060) (alexandrepossebom) | already upstream | - | No: Glimmer engine | +56% at 32K on 2x RTX 3060 | upstream has its own two-GPU prefill overlap (pp2_async_progress) |
| 11469 | [TUI] Failed engine repair keeps the old folder; strata launch reuses only a checked model, and a cancel always ends (Szilagyi-Sandor-Matyas) | resolved, syntax checked (Python / JavaScript) | `community/pr-11469` | No: terminal tool | - | terminal/strata_control/shape_engine.py: keep the PR's `kept =` form with upstream's new backend argument. |
| 11470 | [TUI] Monitor update: say that the engine was not updated when the pass after a new Control fails (#11443) (Szilagyi-Sandor-Matyas) | already upstream | - | No: terminal tool | - | upstream's monitor update already reports the failed engine pass |
| 11583 | [Engine] dsv41: bypass PCIe mailbox on VRAM layers, fuse Q8 Markov argmax, and eliminate decode tap/pre copies (yidinghan) | resolved, not compiled (dsv41 build not set up) | `community/pr-11583` | No: DeepSeek engine | - | engine/src/dsv41/ds4_model.cu: keep upstream's SM120 overlap shortcut first, then the PR's GPU-only shortcut, then the mailbox path; in the window setup keep both the PR's taps_on_dev reset and upstream's overlap-table sync. |
| 11632 | [Other] update NemoChonk GSQ-RCO Hugging Face revision pin (sachin-detrax) | already upstream | - | No: NemoChonk engine | - | upstream already pins that revision |
| 11637 | [Engine] ncx: opt-in long verify windows for answers that repeat text of the request (--copy-window) (ShualYearot) | resolved, compile check pending | `community/pr-11637` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu: keep the PR's copy-window setup, then upstream's new automatic conversation-cache sizing. |
| 11703 | [TUI] launch with rocminfo installed: ask it once, not at every look at the model tables (Tomte-Fan) | resolved, syntax checked (Python / JavaScript) | `community/pr-11703` | No: terminal tool | - | terminal/strata_control/hy4_gguf.py: keep both new imports. |
| 11734 | [Engine] Specialize grouped DeepSeek down projection for short CUDA windows (Zhunbao138) | resolved, not compiled (dsv41 build not set up) | `community/pr-11734` | No: other target | - | engine/src/dsv41/CMakeLists.txt: keep the PR's short-down test block and upstream's two new SM120 test blocks, each with its own endif(). |
| 11757 | [Engine] restore 2-GPU overlapped prefill in strata-glimmer --serve mode (pcie16) | already upstream | - | No: Glimmer engine | - | upstream restored the pipelined two-GPU prefill |
| 11760 | [Engine] honor reasoning_effort=none/off on Muse and forward ignore_eos / STRATA_PROMPT_CACHE=0 (pcie16) | resolved, syntax checked (Python / JavaScript) | `community/pr-11760` | No: Glimmer serving | - | terminal/serve/test_muse_dialect.py: both sides added a test at the same place; keep both. |
| 11772 | [GUI] fix(i18n): restrict count-unit regex fallbacks to numeric slots (ziyewang2025-collab) | resolved, not compiled (TypeScript / Rust) | `community/pr-11772` | No: desktop or web UI | - | app/host/src/lib/i18n.ts: keep upstream's longer slot lists and word check and add the PR's numericTemplateSlots table after them. |
| 11814 | [Engine] serve: an on-demand picture reader whose file is missing is said at the start, not as an error for every picture (router0mail) | resolved, syntax checked (Python / JavaScript) | `community/pr-11814` | No: other target | - | terminal/serve/server.py: keep the PR's missing-reader-file check and upstream's new reference-error check before the reader is started. |
| 11827 | [GUI] Default Models tab selection to last-used model (klosixgaming-arch) | skipped | - | No: desktop or web UI | - | upstream replaced the default model selection with a recommendation-based one |
| 11828 | [Other] Docker V100 image: CUDA 12.8 sm_70 build, AVX-floor ISA dispatch, q4_lite vision packaging (rachelos-cn) | skipped | - | No: other target | - | upstream deleted the q4lite files it changes |
| 11831 | [Engine] Bit-exact Phase 9 wins: DFlash2 split-head guard, peer fallback, GDN AB kburst, HC L2 prefetch (klosixgaming-arch) | resolved, compile check pending | `community/pr-11831` | Low: mostly CUDA kernel changes | - | engine/src/kernels/cuda/fused_gr.cu: upstream dropped the preprocessor wrapper of the down kernel and added a SoA128 up kernel after it. Keep upstream's code and put the PR's L2 prefetch block at the end of the down kernel. |
| 11846 | [Engine] nemochonk: opt-in switch to always think before answering (j-gavran) | resolved, syntax checked (Python / JavaScript) | `community/pr-11846` | No: NemoChonk engine | - | terminal/serve: keep upstream's new tool_call_openers method and parser construction (raw / no-tools / tools) and add the PR's open_thinking method and the call that uses it. |
| 11861 | [Engine] ncx: enable P15 prefill on image turns, LRU image cache, and vision STOP checks (ibbobud) | skipped | - | No: NemoChonk engine | - | upstream has its own image embedding cache and stop checks in the same loop |
| 11889 | [Engine] start on the Jetson AGX Orin (sm_87) again (superuser5) | resolved, not compiled (CUDA-only code, no NVIDIA toolchain) | `community/pr-11889` | No: NVIDIA Jetson | - | engine/tests/moe_provider_test.cpp: the list of compute capabilities now has both the PR's 87 and upstream's 110. |
| 11905 | [Engine] ncx: enable pp_begin / layer-major prefill_super and auto keep_homeless in --peer-pool mode (dankfir) | skipped | - | No: NemoChonk engine | - | upstream redesigned the peer pool (weights, all-reduce) in the same code |
| 11950 | [GUI] fix(sidebar): align the engine status dot with the secondary line (BrenoFariasdaSilva) | skipped | - | No: desktop or web UI | - | upstream moved or removed the sidebar styles the PR edits |
| 11955 | [GUI] app tests: end a host that comes up too late (penica) | resolved, syntax checked (Python / JavaScript) | `community/pr-11955` | No: desktop or web UI | - | app/host/tests: upstream already ends a late host in the four conflicting test files; keep upstream there. The PR's change to the other test files is kept. |
| 11982 | [Engine] Fix Hy4.1 SYCL draft startup, GGUF builds and buffer bounds (xiangyuT) | resolved, not compiled (SYCL) | `community/pr-11982` | No: Hy4 engine | - | Hy4.1 SYCL: upstream already accepts and normalises --draft dfly2.1 in sy_main.cpp, so its code is kept there. CMakeLists.txt: keep upstream's new fused CPU sources and apply the PR's move of sy_gguf_tables.cpp to the GPU library. SYCL code: not compiled. |
| 11983 | [Engine] Honor Hy4.1 DFly2.1 anchor rows and scaled confidence on SYCL (IQ2_CH on B70: 14.52% → 33.03% draft acceptance) (xiangyuT) | skipped | - | No: Hy4 engine | IQ2_CH on B70: 14.52% → 33.03% draft acceptance | upstream rewrote the SYCL drafter file (12 conflicting hunks) |
| 11984 | [Engine] Invalidate Hy4.1 SYCL graphs when the MLA workspace grows (xiangyuT) | resolved, not compiled (SYCL) | `community/pr-11984` | No: Hy4 engine | - | engine/src/hy4flash/sycl/sy_hy41_unit_test.cpp: upstream added tests and headers where the PR added its own; keep both, with one main() that has the PR's --graph-workspace switch and upstream's test calls. SYCL code: not compiled. |
| 12031 | [Engine] ncx: avoid zero-fill page faults on pageable expert slab and prioritize 1-token cold misses for CPU (Alon-W) | resolved, compile check pending | `community/pr-12031` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu: take the PR's uninitialised buffer in upstream's loader, which now sorts by file offset and hands out experts in chunks of eight. |
| 12078 | [Engine] nemochonk/ncx allocate pinned RAM expert tier in slices (nussdk) | resolved, compile check pending | `community/pr-12078` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu: upstream now hands out pinned experts in chunks of eight; use that loop over the PR's per-slice copy jobs. |
| 12092 | [Engine] glimmer: round VMM elastic KV growth to physical granule size (Deniz1923) | resolved, not compiled (CUDA-only code, no NVIDIA toolchain) | `community/pr-12092` | No: Glimmer engine | - | engine/src/glimmer/tests/glimmer_unit_tests.cu: both sides added tests at the same place; keep both. CUDA test file: not compiled. |
| 12124 | [Engine] serve: continue_final_message - ban the think-end token for the first 256 thinking tokens only (abddba1313-art) | resolved, syntax checked (Python / JavaScript) | `community/pr-12124` | Possible: server thinking budget | - | terminal/serve/server.py: keep the PR's think-end ban and upstream's new drafting downgrade. |
| 12173 | [Engine] ncx: opt-in FP32 trunk scratch keeps the cuBLAS prefill path on Pascal sm_61 (NCX_TRUNK_F32) (lyesrock) | resolved, compile check pending | `community/pr-12173` | No: NemoChonk engine | - | engine/src/nemochonk/ncx/ncx_main.cu, bf16_linear: keep upstream's new RDNA2 FP16 path and replace the final cuBLAS call with the PR's scratch selection. |
| 12179 | [Engine] SYCL: opt-in request-scoped deterministic adaptive tier (miaojiangmin) | skipped | - | No: Intel Arc | - | its profile restore would bypass upstream's new mirror bookkeeping in the same code |
| 12182 | [Engine] layer split auto: price the packed decode copies, the last card's head and the first card's late reserve (remulocosta) | resolved, compile check pending | `community/pr-12182` | No: multi-GPU layer split | - | engine/src/core/native_dense.cpp: keep the PR's `separate` counter and upstream's new split_listed_tensors. |
| 12192 | [Engine] Join the GEMM warm-up thread before main returns (JayOfTheKeyboard) | resolved, compile check pending | `community/pr-12192` | Low: shutdown fix | - | engine/CMakeLists.txt conflicted only through line endings; merged with LF and written with upstream's line ending. |
| 12272 | [Engine] native_head: serve BF16 output.weight as Q8_0 (#4741) (Epochofdawnlight) | already upstream | - | No: other target | - | nothing is left once merged: upstream serves BF16 output.weight as Q8_0 |
| 12305 | [GUI] Keep the Muse-Glimmer drafter after updating to 0.2.45 (dontcryme) | already upstream | - | No: desktop or web UI | - | upstream fixed the legacy Glimmer drafting config |

## Group C: the larger conflicting ones (176)

103 resolved (6 where only the generated settings page, register or line endings conflicted, 97 by hand), 18 skipped, 55 not attempted.

| PR | Title (author) | State | Branch |
|---|---|---|---|
| 10428 | [Engine] nemochonk: fix MXFP4 W1 warp divergence and validate FP8 F32 scales (sdroege) | resolved, not compiled | `community/pr-10428` |
| 10543 | [Engine] --cvec-combine separate (rank-2 projection) and the Qwen4-35B-A3B experimental-speed-projection package, off by default (HanJammer) | resolved, not compiled | `community/pr-10543` |
| 10580 | [Engine] ncx serve: add opt-in disk tier for conversation cache (--conversation-cache-dir / --conversation-cache-gb) (brandostrong) | resolved, not compiled | `community/pr-10580` |
| 10657 | [Engine] ncx_cpuexp: optimize AVX2 int8 kernels, add selective quantizer and multi-RHS dot (oberdfr) | resolved, not compiled | `community/pr-10657` |
| 10670 | [Engine] ncx: Turing sm_75 FP16 MMA for GDP WY C=16 and Q4_0/Q8_0 MQA prefill (oberdfr) | resolved, not compiled | `community/pr-10670` |
| 10741 | [Engine] hip: pipeline 2x8 MiB pinned bounce ring and batched async staging for conversation snapshots (discochuck) | resolved, not compiled | `community/pr-10741` |
| 10759 | [Engine] ncx: borrow prefill trunk/WY scratch from expert pool and prequantize grouped INT8 activations (pro100andrey) | resolved, not compiled | `community/pr-10759` |
| 10793 | [Engine] metal: add opt-in NVFP4-G16 KV cache (-45.5% KV RAM), compact draft token_embd subset (-785 MB), and lossless F32->BF16 router narrowing (Silhouette-my) | resolved, not compiled | `community/pr-10793` |
| 10815 | [GUI] Add Italian language support (paki81) | resolved, not compiled | `community/pr-10815` |
| 10825 | [Engine] Add CPU checks for CUDA launch plans, portability and VRAM budgets (zacharyblasczyk) | resolved, not compiled | `community/pr-10825` |
| 10838 | [GUI] Add Swedish localization (yeager) | resolved, not compiled | `community/pr-10838` |
| 10840 | [Engine] Restrict Blackwell grouped kernels to the probed GPU (yarik1390) | resolved, not compiled | `community/pr-10840` |
| 10860 | [Engine] add an opt-in CUDA and HIP hybrid build (sakuumomo) | resolved, not compiled | `community/pr-10860` |
| 10861 | [Engine] let a HIP helper read pinned expert rows in place (sakuumomo) | resolved, not compiled | `community/pr-10861` |
| 10863 | [Other] serve: session ladder -- conversations survive an engine unload (sakuumomo) | resolved, not compiled | `community/pr-10863` |
| 10864 | [Other] serve+webui: unload that works -- pre-staged checkpoints, polite waits, honest answers (sakuumomo) | resolved, not compiled | `community/pr-10864` |
| 10869 | [Other] serve: add opt-in Responses continuation (mdwsk88) | resolved, not compiled | `community/pr-10869` |
| 10871 | [Engine] ncx: opt-in card <-> RAM expert exchange (NCX_EXCHANGE=1) (Lokza) | resolved, not compiled | `community/pr-10871` |
| 10873 | [Other] Setup: --gpus on Windows AMD: RDNA 2, 3 and 4 cards sharing one model (lwYeo) | resolved, not compiled | `community/pr-10873` |
| 10882 | [Engine] serve: opt-in continuous_usage_stats (vLLM-style cumulative usage on chunks) (woniubility) | resolved, not compiled | `community/pr-10882` |
| 10889 | [Engine] Keep active conversation caches ahead of closed sessions (ianmin2) | resolved, not compiled | `community/pr-10889` |
| 10980 | [Engine] add grouped --lora / --lora-scaled support for Qwen4 (persano) | resolved, not compiled | `community/pr-10980` |
| 10991 | [Engine] make --aux-cpus place helper threads on Windows too (dgeelen) | resolved, not compiled | `community/pr-10991` |
| 10999 | [Engine] Report Hy4 expert placement in /v1/status (doctor-phil) | resolved, not compiled | `community/pr-10999` |
| 11000 | [Engine] glimmer: build the CUDA 12 package for Pascal sm_61 (randomchaos7800-hub) | resolved, not compiled | `community/pr-11000` |
| 11039 | [Engine] build_hip_linux.sh: build against ROCm 10.x (grooby) | resolved, not compiled | `community/pr-11039` |
| 11049 | [Engine] serve: add opt-in STRATA_ORJSON fast JSON serialization (yidinghan) | resolved, not compiled | `community/pr-11049` |
| 11051 | [Engine] core: add opt-in ConversationCache idle TTL and throttled malloc_trim (yidinghan) | resolved, not compiled | `community/pr-11051` |
| 11063 | [Engine] Glimmer: reclaim CUDA vision cache when elastic KV growth fails (sankerXD) | resolved, not compiled | `community/pr-11063` |
| 11064 | [Engine] glimmer: include 512 in planner kCandidates for Windows RDNA3/3.5 (AlligatorDan) | resolved, not compiled | `community/pr-11064` |
| 11065 | [Engine] glimmer(hip): direct-on-load lossless IQ repack via single staging buffer (AlligatorDan) | resolved, not compiled | `community/pr-11065` |
| 11085 | [Engine] CUDA: opt-in bit-exact faster hyper-connection read for decode (STRATA_HC_FAST) (router0mail) | resolved, not compiled | `community/pr-11085` |
| 11135 | [TUI] Read Glimmer picture settings from the installed projector arguments (luke-opus) | resolved, not compiled | `community/pr-11135` |
| 11151 | [Engine] Try nearby CPU and GPU miss shares during single-token decode (luke-opus) | resolved, not compiled | `community/pr-11151` |
| 11166 | [Engine] metal: add control-vector (ESP) support across decode and prefill (Silhouette-my) | resolved, not compiled | `community/pr-11166` |
| 11215 | [Engine] add opt-in repeated edit lookup for Qwen4 (yarik1390) | resolved, not compiled | `community/pr-11215` |
| 11239 | [Engine] read the tags a reply writes about (bellkin) | resolved, not compiled | `community/pr-11239` |
| 11277 | [Engine] glimmer(hip): WMMA split-KV decode/verify for GQA16 (petzlux) | resolved, not compiled | `community/pr-11277` |
| 11308 | [Engine] ncx: sm_70 FP16 WMMA attention, indexer and top-k prefill (aleesposito85) | resolved, not compiled | `community/pr-11308` |
| 11312 | [Engine] Windows HIP: pad size-1 GEMMs for the ROCm 10.2 wheels (gfx1103) (likemusic) | resolved, not compiled | `community/pr-11312` |
| 11327 | [TUI] Add uep1up JA-EN Abliterated catalog support for Muse-Glimmer 1.5 (uep1up) | resolved, not compiled | `community/pr-11327` |
| 11334 | [Engine] Group Flash-Next experts and stream QSA selection on SYCL BMG (IQ2_XS on B70: 4.4–4.8% lower TTFT, 2.4–3.0% lower TPOT) (xiangyuT) | resolved, not compiled | `community/pr-11334` |
| 11335 | [Engine] Fuse Flash-Next HC upmix and verification packing on SYCL BMG (IQ2_XS on B70: 1.9–2.8% lower TTFT, 5.9% lower TPOT) (xiangyuT) | resolved, not compiled | `community/pr-11335` |
| 11336 | [Engine] Preview Qwen3.8 Flash-Next projections, QSA and HC fusion on SYCL BMG (IQ2_XS on B70: 11–17% lower TTFT, 13–14% lower TPOT) (xiangyuT) | resolved, not compiled | `community/pr-11336` |
| 11374 | [TUI] Hide custom API keys in launch logs and Connect previews (Ketock) | resolved, not compiled | `community/pr-11374` |
| 11382 | [Engine] dsv41: add opt-in pure-RAM slot cache with idle TTL and skip redundant rollback saves (yidinghan) | resolved, not compiled | `community/pr-11382` |
| 11383 | [Engine] dsv41: add opt-in early-half YOCO checkpoints for mid-history rollback (yidinghan) | resolved, not compiled | `community/pr-11383` |
| 11386 | [Engine] dsv41: add opt-in GGUF LoRA support (--lora / --lora-scaled) (suifei) | resolved, not compiled | `community/pr-11386` |
| 11401 | [Engine] nemochonk: restore hybrid cold-expert prefill, AVX-512 CPU kernels, and bound mmproj vision VRAM (PhoenixtheII) | resolved, not compiled | `community/pr-11401` |
| 11434 | [Engine] fix HIP compatibility with hipBLAS 2.x and ROCm 6.4 (Jasper-Leung) | resolved, not compiled | `community/pr-11434` |
| 11444 | [Engine] ncx: long-context sparse top-k fast paths (262k prefill +17%, 524k prefill 2.2x on 2x RTX 3090) (MEsfits) | resolved, not compiled | `community/pr-11444` |
| 11445 | [Engine] Restore resident GGUF expert IDs after releasing a VRAM reserve on Linux HIP (i-Vladimir-i) | resolved, not compiled | `community/pr-11445` |
| 11496 | [Engine] ncx: halve the GPU picture encoder's scratch (ppkrol) | resolved, not compiled | `community/pr-11496` |
| 11536 | [Engine] nemochonk metal: --dflash2, draft greedy replies with a DFlash2 block drafter (opt-in) (hotocoo) | resolved, not compiled | `community/pr-11536` |
| 11561 | [Engine] Place TP4 mapped buffers by NUMA node and tune FP32 reductions (Zhunbao138) | resolved, not compiled | `community/pr-11561` |
| 11567 | [Engine] serve: wire DeepSeek-V4.1 shared/marks/tail restore hints into GEN lines (yidinghan) | resolved, not compiled | `community/pr-11567` |
| 11582 | [Engine] Group pin-by-need arena registrations by expert tier (WUDANMU00) | resolved, not compiled | `community/pr-11582` |
| 11584 | [Engine] Bound the mapped expert complement on Windows (WUDANMU00) | resolved, not compiled | `community/pr-11584` |
| 11624 | [Engine] serve: make MuseDialect channel delimiters token-aware (feed_token) (fec123) | resolved, not compiled | `community/pr-11624` |
| 11635 | [Engine] Glimmer HIP: fused RDNA4 kernels and DFlash-2 V17b research (ugthiago) | resolved, not compiled | `community/pr-11635` |
| 11644 | [Engine] ncx: time the real copy path when choosing CPU experts on HIP (Lokza) | resolved, not compiled | `community/pr-11644` |
| 11673 | [Engine] HIP gfx103x (opt-in): dense prompt GEMMs as W8A8 int8 on v_dot4 (STRATA_DENSE_I8) — V620-certified, rebased to main (WhatIsMyOldUserName) | resolved, not compiled | `community/pr-11673` |
| 11700 | [Engine] ncx(spec2): opt-in lossless speculative tree verification (NCX_SPEC_TREE=1/2) (Alon-W) | resolved, not compiled | `community/pr-11700` |
| 11713 | [Engine] Add opt-in DFlash2 drafting for Qwen3.6-35B-A3B (Thymos2027) | resolved, not compiled | `community/pr-11713` |
| 11716 | [Engine] ncx: opt-in O_DIRECT file-offset-sorted expert loader (NCX_ODIRECT_LOAD=1) (Alon-W) | resolved, not compiled | `community/pr-11716` |
| 11724 | [GUI] Add Arabic (ar) UI translation (zxstack) | resolved, not compiled | `community/pr-11724` |
| 11738 | [Engine] Add opt-in immediate conversation cache release endpoint (#7749) (nussdk) | resolved, not compiled | `community/pr-11738` |
| 11743 | [Engine] Glimmer CUDA: opt in to adaptive DFlash verification width on two GPUs (sankerXD) | resolved, not compiled | `community/pr-11743` |
| 11751 | [Engine] add opt-in split-VRAM IQ4_NL PLE table over NVLink (klosixgaming-arch) | resolved, not compiled | `community/pr-11751` |
| 11762 | [Engine] support logprobs, token-id prompts, return_token_ids, and cache/spec usage on /v1/completions (pcie16) | resolved, not compiled | `community/pr-11762` |
| 11779 | [Engine] Accept Q8_0 vision projectors in Glimmer’s CUDA BF16 path (t04dJ14n9) | resolved, not compiled | `community/pr-11779` |
| 11788 | [Engine] Run partially resident Qwen4 experts across CPU and GPU on SYCL BMG (Compact v3 Q4S on B580: 11% lower total time at 1K and 4K) (xiangyuT) | resolved, not compiled | `community/pr-11788` |
| 11789 | [Engine] Reuse the Qwen4 embedding allocation for prompt and HC work on SYCL BMG (Compact v3 Q4S on B580: 10% lower TTFT, 8% lower total time) (xiangyuT) | resolved, not compiled | `community/pr-11789` |
| 11790 | [Engine] Share packed Qwen4 expert panels across refill, prefill and verification on SYCL BMG (Compact v3 Q4S on B580: 6% lower TTFT at 4K) (xiangyuT) | resolved, not compiled | `community/pr-11790` |
| 11791 | [Engine] Overlap Qwen4 prompt transfers and reuse expert panels on SYCL BMG (Compact v3 Q4S on B580: 25–53% lower TTFT) (xiangyuT) | resolved, not compiled | `community/pr-11791` |
| 11792 | [Engine] Reduce Qwen4 long-context QSA selection and attention work on SYCL BMG (Compact v3 Q4S on B580: 3–5% lower TPOT at 4K and 32K) (xiangyuT) | resolved, not compiled | `community/pr-11792` |
| 11793 | [Engine] Preview native Qwen4 with a partial expert cache on SYCL BMG (Compact v3 Q4S on B580: 28–32% lower total time at 1K–32K) (xiangyuT) | resolved, not compiled | `community/pr-11793` |
| 11822 | [Engine] conversation spill: check the disk minimum on every SSD write, and end the endless idle writes (penica) | resolved, not compiled | `community/pr-11822` |
| 11824 | [TUI] launch: --set names the engine does not list are warned and dropped, never fabricated into engine flags (jheide44) | resolved, not compiled | `community/pr-11824` |
| 11833 | [Engine] Add opt-in sm_75 INT8 Tensor Core hc_up kernel over SoA128 (STRATA_HC_TC_SM75=1) (klosixgaming-arch) | resolved, not compiled | `community/pr-11833` |
| 11838 | [Engine] ncx: opt-in Leviathan-Chen speculative sampling (NCX_SPEC_SAMPLED=2) (abenzerps) | resolved, not compiled | `community/pr-11838` |
| 11852 | [Engine] Flash-Next: opt-in expert helper on a second card, also of another vendor (Linux) (router0mail) | resolved, not compiled | `community/pr-11852` |
| 11862 | [Engine] Restore prefill chunk size after the last decoding slot finishes (Famyoff) | resolved, not compiled | `community/pr-11862` |
| 11879 | [Engine] dsv41: opt-in DS4_DOWN_FIRST / DS4_CPU_FAST (decode CPU-lane overlap + block sizing) (0x1a27) | resolved, not compiled | `community/pr-11879` |
| 11898 | [Engine] dsv41: opt-in RDNA2 prompt tiles, 34% faster DeepSeek V4.1 Flash prompts on an RX 6800 (tehut-io) | resolved, not compiled | `community/pr-11898` |
| 11916 | [Engine] dsv41: accept F16 dense raw .weight tensors with kFmtF16 (#11890) (lil-sassy) | resolved, not compiled | `community/pr-11916` |
| 11918 | [Engine] ncx(rdna2): double-buffered 2D 64x64 sdot4 grouped MoE prefill (Alon-W) | resolved, not compiled | `community/pr-11918` |
| 11928 | [Engine] ncx(hip): RDNA2 fdot2 DSA indexer + whole-row sdot4 Q8_0 MQA prefill (Alon-W) | resolved, not compiled | `community/pr-11928` |
| 11932 | [Engine] ncx(hip): LDS-cache IQ2/IQ3 grid LUTs + persistent grid-stride fast3k GEMV (Alon-W) | resolved, not compiled | `community/pr-11932` |
| 11936 | [Engine] gfx11: keep HC_Q8 off by default (fix gfx1101 verify warm-up crash) (fredme01) | resolved, not compiled | `community/pr-11936` |
| 11942 | [GUI] Use the resolved backend for component launches (Burntgogi) | resolved, not compiled | `community/pr-11942` |
| 11966 | [Engine] Prune Q6_K scores for exact Qwen4 argmax on SYCL BMG (UD-IQ4_XS on B70: 3.4–3.5% lower DFlash 2 TPOT) (xiangyuT) | resolved, not compiled | `community/pr-11966` |
| 11967 | [Engine] Batch Qwen4 draft projections and shortlist tokens on SYCL BMG (UD-IQ4_XS on B70: 5.4–6.1% lower DFlash 2 TPOT) (xiangyuT) | resolved, not compiled | `community/pr-11967` |
| 11999 | [Engine] gfx906: opt-in W8A8 dense prompt GEMM stack (STRATA_GFX906_DENSE_W8=1) (zxhdt) | resolved, not compiled | `community/pr-11999` |
| 12000 | [Engine] gfx906: opt-in 32/64-row wide lookup windows (STRATA_GFX906_WIDE_*=1) (zxhdt) | resolved, not compiled | `community/pr-12000` |
| 12011 | [Engine] Add mixed gfx1030 W8A8 for Qwen4 with FP16 K, V and indexer projections (Xipong) | resolved, not compiled | `community/pr-12011` |
| 12018 | [Engine] ncx(hip): opt-in RDNA2 one-wave prompt attention over a Q8_0 K/V cache (NCX_MQA_R2=1) (Vop3p) | resolved, not compiled | `community/pr-12018` |
| 12065 | [Engine] nemochonk metal dflash2: measured draft depth, copy drafts, draft sampled requests (hotocoo) | resolved, not compiled | `community/pr-12065` |
| 12073 | [Engine] serve: add Windows runtime memory guard and account for WDDM pinned slack (dayuanzong) | resolved, not compiled | `community/pr-12073` |
| 12103 | [Engine] MCP: makes Strata able to read images, returned by MCP tool (dsvi) | resolved, not compiled | `community/pr-12103` |
| 12140 | [Engine] serve: run Anthropic's server-side web_search against a local SearXNG (novashandler) | resolved, not compiled | `community/pr-12140` |
| 12184 | [Engine] Allow a wider CUDA Q6_K grid for single-token head refinement (zacharyblasczyk) | resolved, not compiled | `community/pr-12184` |
| 12229 | [Other] app host: publish reasoning metadata in /v1/models for native models (nikola-andrijevic) | resolved, not compiled | `community/pr-12229` |
| 10777 | [Engine] HIP/QSA: opt-in packed-FP16 Q4_0 decode & single-pass prompt attention (STRATA_ATTN_PRE75_F16=1, -952ms 16K) (Alon-W) | skipped: upstream restructured the prompt attention dispatch; porting the new path into it needs the author | - |
| 10811 | [Engine] Separate backend providers, execution planning and model descriptors from #10530 (zacharyblasczyk) | skipped: superseded: upstream has its own newer version of the same provider and descriptor files (same author) | - |
| 10872 | [Engine] ncx: opt-in kernel copy of missed experts during decode (NCX_KCOPY=1) (Lokza) | skipped: already upstream (NCX_KCOPY is in main) | - |
| 11028 | [Engine] strata-glimmer: long prompt reads give way, and a client that leaves no longer ends other answers (router0mail) | skipped: upstream restructured the chunked prompt loop the new code sits in; needs the author | - |
| 11161 | [Engine] nemochonk: cross-chunk INT8 super-prefill experts and LUT-free S3_K decode (warc0s) | skipped: upstream changed the accumulator it writes into from float to double; the new kernel would need porting | - |
| 11204 | [Engine] Reuse idle K/V tails for GPU experts and preserve weights across session resets on HIP (i-Vladimir-i) | skipped: upstream reworked elastic K/V growth around the changed code; needs the author | - |
| 11236 | [Engine] dsv41 & quant/x86: sm_80+ PTX MMA/WMMA prefill, AVX2 dot/Q1_0 decode, and multi-GPU borrow/DMA pipeline (RubenTorney) | skipped: upstream and the PR choose opposite RTX 3090 kernel settings (fat_rows); only the author can re-measure | - |
| 11279 | [GUI] fix host/UI errors, add compressed async static serving, and optimize i18n & bundle splitting (Mosky87) | skipped: upstream extended the inline static file handler the PR moves into its own module; needs porting by the author | - |
| 11447 | [Engine] glimmer(hip): fix Windows WDDM 0-free-VRAM fallback and add Q8_0/fused-GELU/SMEM vision (rimuwu1) | skipped: upstream restructured the HIP vision weight upload; porting the Q8_0 path into it needs the author | - |
| 11562 | [Engine] Fuse DeepSeek TP4 decode operations for resident experts (Zhunbao138) | skipped: upstream restructured the same dsv41 layer loop (fused residual/norm path); needs the author | - |
| 11563 | [Engine] Capture DeepSeek FFN graphs and group MoE window work (Zhunbao138) | skipped: upstream restructured the same dsv41 layer loop (overlap/TP4 paths); needs the author | - |
| 11759 | [Engine] add opt-in 2-slot host-RAM SWA ring checkpoints (--swa-checkpoints) to strata-glimmer (pcie16) | skipped: superseded: upstream has its own 2-slot host-RAM SWA checkpoints (#11615) | - |
| 11766 | [Engine] metal: stream Qwen4 .strata experts in a bounded arena on tight-RAM Macs (Jacko-K) | skipped: Metal: upstream moved the prompt chunk choice; needs the author | - |
| 11823 | [Engine] conversation spill: keep a conversation's older copy until the longer one is written (penica) | skipped: upstream rewrote the conversation cache supersede logic the PR changes; needs the author | - |
| 11969 | [Engine] Batch Qwen4 PLE rows and fuse QKV and index projections on SYCL BMG (UD-IQ4_XS on B70: 2.3–2.6% lower DFlash 2 TPOT) (xiangyuT) | skipped: upstream rewrote the q projection block the PR changes (SYCL); needs the author | - |
| 12064 | [TUI] Delta updates for re-pinned model files: fetch the changed parts, opt-in (shikaku2) | skipped: upstream changed the same download/verify paths in setup.py; needs the author | - |
| 12068 | q4lite: park conversations in host RAM (cjdell) | skipped: upstream deleted the q4lite files it changes | - |
| 12094 | [Engine] glimmer: pin HostFfnPool workers to distinct physical cores on Linux SMT CPUs (Deniz1923) | skipped: superseded: upstream already pins pool workers to distinct physical cores (#11340) | - |

Not attempted: large or intertwined conflicts where a faithful merge needs the author (hunks outside generated files / conflicting files), smallest first:

| PR | Hunks | Files | Title (author) |
|---|---|---|---|
| 10492 | 4 | 3 | [Engine] ncx: Pascal fixes - GGUF serve (#10327), lazy vision, honest INFO, arch-61 link (lyesrock) |
| 11123 | 4 | 3 | [Engine] Metal: run on a discrete GPU (no unified memory) (shaderforge) |
| 11471 | 4 | 3 | [Engine] Add opt-in control vector projection to strata-glimmer (rstewardii) |
| 11761 | 4 | 3 | [Engine] add LP logprobs support to strata-glimmer and expose on Muse when advertised (pcie16) |
| 11005 | 4 | 4 | [Engine] Runtime LoRA: --lora/--lora-scaled on 12 layers + output head, MTP draft head, wide single-pass head (S-Litvinov) |
| 11739 | 4 | 4 | [Engine] add opt-in FV51 Neutrino-2 family to the Inkling engine, terminal and app (vargha1) |
| 11413 | 5 | 2 | [Engine] ncsy: CPU Pixtral vision (--vision PACK, --vision-mode cpu) (sheigl) |
| 10866 | 5 | 4 | [Engine] session-file v3: incremental append saves under --session-save-append (sakuumomo) |
| 10870 | 5 | 4 | [Engine] stream session files through bounded staging — abort-to-watermark restore, the fleet's v3 append log included (sakuumomo) |
| 11280 | 5 | 4 | [GUI] Add AMD X3D CCD topology detection and multi-tier RDNA 4 VRAM tuning (Mosky87) |
| 11958 | 5 | 5 | Fix DeepSeek-V4.1-Flash wrap-up prefix cache misses and long low-effort thinking (senchacha) |
| 11388 | 6 | 1 | [Engine] nemochonk metal: load MXFP4 and multi-part GGUFs (UD-Q8_K_XL), stream experts that do not fit in memory (hotocoo) |
| 11535 | 6 | 1 | [Engine] nemochonk metal: --kv q8_0, the K/V cache in 8 bits (opt-in) (hotocoo) |
| 10796 | 6 | 2 | [Engine] metal: closed-loop macOS memory-pressure expert arena balancer with hot-expert migration and physical MAP_FIXED decommit (STRATA_METAL_ARENA_BALANCE=1) (Silhouette-my) |
| 10758 | 7 | 3 | [Engine] ncx: borrowed GPU vision in CPU vision mode and active pp_begin/DMTP-5 on image turns (pro100andrey) |
| 10795 | 7 | 3 | [Engine] metal: add FP16 Q3_K/Q2_K streaming MoE & vectorized decode kernels, split-MoE table/complete/held-skip fixes, and SAME_CB_SAMP (Silhouette-my) |
| 11421 | 7 | 3 | [Engine] glimmer: park conversations in host RAM, opt-in, CUDA (#11286, #11341) (erkineren) |
| 11787 | 7 | 4 | [Engine] Reuse SnapshotStore for Glimmer session caching with unified RAM parking (ji-tz) |
| 11674 | 8 | 2 | [Engine] HIP gfx103x (opt-in): RDNA2 QSA prompt attention (pa_w32, modes 1-9) + dense int8 chain upgrades — V620 production-certified (WhatIsMyOldUserName) |
| 11949 | 8 | 4 | [Engine] NemoChonk ncx: opt-in expert helper on a second card, also of another make (Linux) (router0mail) |
| 11970 | 8 | 4 | [Engine] Pack Qwen4 HC weights and defer GDN commits on SYCL BMG (UD-IQ4_XS on B70: 12% lower DFlash 2 TPOT, 16–17% lower greedy TPOT) (xiangyuT) |
| 10832 | 9 | 3 | [Engine] Group pinned NemoChonk transfers and fixed expert reads on SYCL BMG (Compact on B70, 4K: 2.9% lower TTFT, 5.2% lower TPOT) (xiangyuT) |
| 11971 | 9 | 4 | [Engine] Accelerate Qwen4 QSA selection and fuse attention gating on SYCL BMG (UD-IQ4_XS on B70: 2.9–3.5% lower DFlash 2 TPOT) (xiangyuT) |
| 12164 | 9 | 4 | [GUI] Highlight downloaded and loaded models in the Models dropdown (presetslrdev) |
| 11004 | 10 | 2 | [Engine] glimmer: FP16 tensor-core decode and cuBLAS prompt path for Volta sm_70 (V100 16 GB: code 12.6 -> 86 tok/s) (Abdelhayali) |
| 11573 | 10 | 2 | [GUI] enable Muse-Glimmer xhigh (512) thinking level in Web UI (cyx0215) |
| 10830 | 10 | 4 | [Engine] Preview native NemoChonk Compact optimizations on SYCL BMG (Compact on B70, 4K: 18.0% lower TTFT, 8.7% lower TPOT) (xiangyuT) |
| 11137 | 10 | 6 | [GUI] Show the GPU selection used when saved roles disagree (luke-opus) |
| 10694 | 11 | 3 | [Engine] NemoChonk: opt-in layer split across two GPUs (--layer-split K) (ShualYearot) |
| 11981 | 11 | 3 | [Engine] Match Hy4.1 SYCL GGUF verification and cache commits to greedy decode (IQ2_CH on B70: DFly2.1 matches greedy in 6/6 replies, 32-token prefill +0.74%) (xiangyuT) |
| 11616 | 11 | 5 | [Engine] Integrate NCX with USCE for unified RAM and SSD session caching (ji-tz) |
| 11972 | 11 | 5 | [Engine] Group Qwen4 expert inputs and reuse weights on SYCL BMG (UD-IQ4_XS on B70: DFlash 2 TTFT down 3.3–3.7%, TPOT down 9.2–9.9%) (xiangyuT) |
| 11974 | 11 | 5 | [Engine] NemoChonk: a request goes on when its expert helper is lost (router0mail) |
| 12165 | 11 | 7 | [Engine] NemoChonk HIP peer-pool: use a second AMD card for the routed experts (MKesenheimer) |
| 11037 | 12 | 4 | [Engine] ncx: add opt-in 8-bit INT8 DSA indexer cache matching NemoChonk model card (NCX_IDX_I8=1) (brandostrong) |
| 11283 | 12 | 9 | [GUI] Guard getter-only window.fetch and unify English i18n catalog (Mosky87) |
| 11973 | 14 | 7 | [Engine] Preview Qwen4 GGUF decode on SYCL BMG (UD-IQ4_XS on B70: 34% lower DFlash 2 TPOT vs fixed baseline, 30–31% lower greedy TPOT) (xiangyuT) |
| 8886 | 15 | 10 | [Engine] Experimental Windows gfx906 & heterogeneous Wave64/Wave32 HIP 5.7 COv4 support (tuandat3019) |
| 12085 | 16 | 3 | [Engine] nemochonk: add native batched decode slots (auryn-macmillan) |
| 12190 | 16 | 6 | [Engine] Restore layer-split conversations from SSD (beforetheflood) |
| 11429 | 16 | 15 | [GUI] show a QR code with the shared serving address (Mosky87) |
| 8889 | 18 | 7 | [Engine] HIP: opt-in RDNA Wave32 dense Q4_K/Q6_K MMVQ, gfx1030 IL tables, and fused LM head argmax (tuandat3019) |
| 11893 | 20 | 9 | [GUI] cut streaming jank: per-flush render cost + WebKit hardware acceleration guard (Hobbler7) |
| 11753 | 21 | 13 | [GUI] add pre-load NVLink peer mode toggle on Models tab and Main-first GPU ordering (klosixgaming-arch) |
| 8124 | 24 | 6 | [Engine] Overlapped Speculative Pipeline (OSP) — --pipeline-windows 2: 2-parity hand-off, async Stage-1, and non-P2P Stage-0 MTP (tuandat3019) |
| 8894 | 29 | 12 | [Engine] HIP: opt-in RDNA Wave32 verify-window GDN, router, QSA, and fused kernels (tuandat3019) |
| 8854 | 35 | 5 | [Engine] HIP: opt-in DFlash2 fast kernels (FP16 KV, SoA Q4 repack, fused head top-k, full LSE) (tuandat3019) |
| 11011 | 56 | 8 | [Engine] Preserve Muse-Glimmer multimodal prefix cache across unchanged image history (nmmiklos) |
| 11985 | 63 | 9 | [Engine] Batch Hy4.1 experts across CPU and SYCL BMG (IQ2_CH on B70: 55–90% higher prefill, 65–70% higher greedy decode) (xiangyuT) |
| 12020 | 65 | 24 | [Engine] NemoChonk 8-slot long-context scheduler and solo GEN crash fix (saatvik-viniak) |
| 12021 | 65 | 24 | [Engine] V100 DSA prefill WMMA scorer and parallel Top-K for NemoChonk (saatvik-viniak) |
| 12022 | 65 | 24 | [Engine] Q8 sparse MQA prefill kernel for NemoChonk (saatvik-viniak) |
| 11987 | 72 | 11 | [Engine] Schedule hybrid Hy4.1 verification on SYCL BMG (IQ2_CH on B70: 11–14% higher greedy decode, 10–11% higher DFly2.1 decode) (xiangyuT) |
| 11986 | 73 | 13 | [Engine] Accelerate Hy4.1 projections and attention on SYCL BMG (IQ2_CH on B70: 213–296% higher prefill, 9% higher greedy decode) (xiangyuT) |
| 11988 | 82 | 14 | [Engine] Preview Hy4.1-Flash GGUF on SYCL BMG (IQ2_CH on B70 over the three fixes: 477–515% higher prefill, 131–139% higher greedy and 236–249% higher DFly2.1 decode) (xiangyuT) |
