# Invention pass, 2026-12-29

Target: RX 7900 XT 20 GB, Ryzen 9 5950X, 64 GB DDR4, PCIe 4.0, NVMe. Models: Qwen4-35B-A3B UD-IQ4_XS (coding agent) and Qwen3.8-Flash-Next (experts partly in RAM).

**Every idea here is read only and open.** Nothing was built or run. No bound below is a measured gain of the idea.

Method: a list of drafted and scored ideas, with duplicates merged. For the top 8, the writer checked the main code claims on `origin/main` 0.2.45 (233fe3b3d) and the main ledger rows. Novelty comes from short web searches made during scoring; the links were not opened again. "Not found" is not proof.

Base labels as in `gain-map-2026-12-29.md`: **[244]** 0.2.44 port, one diagnostic run; **[241]**; **[229]** served v0.2.29 log; **[0.2.29]** builds on that base; **[OLD]** fork line v0.2.27 or older.

Score = gain (0-10) x feasibility (0-10) of the best-scored version of the idea. These are judgements, not measurements. Ties go to the more novel idea. Pass and fail thresholds are proposals. A failed CPU test means "do not build now"; dropping an idea still needs a measurement on the card.

## 0. What reading the code changed

- 0.2.45 already skips the duplicate packed output head when experts are only partly on the card (rule A13). The "one copy head" idea is now about kernel speed, not expert slots.
- The expert arena is not locked when the whole range registers with the driver.
- `STRATA_SUFFIX_V3` (strips line numbers from copy sources) is off by default on HIP.
- On RX 7000 the wide lookup window is off by default, because greedy text diverges past 5 rows (`engine/include/strata/core/lookup_default.hpp`). Gains that need wide windows carry that drift.

## 1. The best 8

| rank | idea | gain | feas. | score | novelty /10 | output | model |
|---|---|---|---|---|---|---|---|
| 1 | Lock the expert arena | 6 | 9 | 54 | 1 | exact | both |
| 2 | Virtual working copy | 6 | 8 | 48 | 7 | exact drafts | both |
| 3 | Route recall from the copy source | 5 | 7 | 35 | 7 | placement only | Flash-Next |
| 4 | Draft head that fits the last-level cache | 7 | 5 | 35 | 2 (batched confirm 6) | exact target | Qwen4 first |
| 5 | Next-turn pre-read | 5 | 6 | 30 | 3 | exact reuse | both |
| 6 | No draft chain before a copy window | 3* | 9* | 27 | 5 | exact drafts | Qwen4 |
| 7 | Packed head in place | 3 | 9 | 27 | 1 | exact | both |
| 8 | GDN redo log for the reply tail | 4 | 6 | 24 | 4 | exact for decoded rows | both |

\* Writer's estimate. This idea was only scored inside a hybrid (5 x 8).

### 1. Lock the expert arena

**Mechanism.** On AMD the registered arena is ordinary host memory that the driver maps. If the kernel moves or reclaims such a page, the driver stops all GPU queues of the engine until it has checked the range again. The path that logs `cudaHostRegister PORTABLE ok` does not lock the range (`engine/src/core/pinned.cu`); only memory the driver did not register is locked. Fix: lock before registering. `STRATA_ARENA_LOCK_FIRST=1` is committed, opt-in and unmeasured, on branch `perf-ideas-memory-0245`. The lock, its order and the sysctl are LMCache's finding (Apache-2.0, issue 5361, PR 5710).

A read-only look at a running 0.2.41 server showed the arena mapping with `Locked: 0` (not a ledger row), although `vm.compact_unevictable_allowed=0` was set to protect a locked arena (T-2060).

**Bound.** Up to 2,116 of 9,509 s (22%) of served engine time [229], 1,297 s of it in 10 requests. The share caused by unlocked pages is unknown and can be 0. It does not fix VRAM pressure. Cost: about 16 GiB more locked RAM on Qwen4.

**Kill test.** (a) CPU only, during normal use: once a second log `evicted_ms`, `pswpout`, `pgmigrate_success` and `compact_stall` from `/proc/vmstat`, and the arena's swapped size. (b) Then A/B the switch on the card under the same controlled host memory load.

**Pass / fail.** (a) passes if at least half of the growth of `evicted_ms` after READY falls within 2 s of swap-out or page migration. (b) passes if `evicted_ms` with the lock is at most half of that without it, 2 repeats, decode loss under 1%. If (a) fails, spend no GPU window on it yet.

### 2. Virtual working copy

**Mechanism.** The server reads the tool calls (read result, edit old and new, write content), strips line numbers, applies the edits and keeps the current text of each file. That text goes to the suffix drafter as draft-only tokens that the model never sees, preferred over older copies. Today the index holds only the literal history, so after an edit the current file appears nowhere in it. First step without code: `STRATA_SUFFIX_V3=1`. `predict=` is sent only for other model families, so Qwen4 needs a new drafter segment. An opt-in build is being written, uncommitted and unmeasured.

**Bound.** It recovers only tokens where a copy breaks today. That share `f` is unmeasured. Wide edit rounds carry 7.9-9.7 tokens in 25.8-28.7 ms (T-2435, [0.2.29]); narrow rounds take about 17 ms for at most 4 tokens (T-2403, [0.2.29]). With `f` the share of output tokens that move from narrow to wide rounds, the decode gain is about 0.2-0.3 x `f`. On served traffic, drafted tokens are already about 79% of generated tokens (a log count, [229]).

**Kill test.** CPU only: build edit sessions from this repository's git history (numbered old file as context; an edit, then a second edit, as targets). Model the 3 and 6-gram most-recent drafter in Python with the served tokenizer, windows capped at 16. Compare raw, line numbers stripped, and the view after edits. At night, A/B `STRATA_SUFFIX_V3=1`.

**Pass / fail.** Build the parser if the view after edits adds correct drafts for at least 3% of output tokens over stripping alone. Keep V3 if edit decode gains 3% or more and short loses under 1.5%, 2 repeats.

### 3. Route recall from the copy source

**Mechanism.** Keep the routed expert ids of every layer for every context position (under 1 KB per position). When a lookup window copies from position `s`, the experts recorded at `s` onward are the forecast. Copy the missing ones to VRAM before the window starts and protect them from eviction. Forget rows of rejected drafts. The router still decides what is computed. The hooks exist: `on_routes` in prefill, routed ids at the pool dispatch, `SamBranch::source_pos`, `ForesightSwap::predict`. Setting `on_routes` turns off last-layer prefill pruning. Not bit-exact: moving an expert between CPU and GPU changes rounding.

**Bound.** Flash-Next copy windows: CPU 2.1-3.5 + adapt join 0.65-0.85 + stage 0.7-1.2 = 3.45-5.55 ms of 29.8-34.7 ms [244], so 12-16% at perfect recall. CPU rows cannot compute early. A replayed oracle stager gave 6.8-8.5% of a window (T-971, [OLD]). Qwen4: 2-4% of copy windows.

Tried and measured with other predictors: staging the next round's experts did not move decode on the card (T-971; replay hit rate 0.273).

**Kill test.** One GPU run, no code: drafting off, `STRATA_ROUTE_DUMP`, a prompt that makes the model print the same file twice (check first that the served path writes the dump). CPU script: per layer, how many of the second copy's missed experts the first copy's ids name, against two baselines (previous token's set, most popular experts).

**Pass / fail.** Pass at 50% recall or more and at least 15 points above the better baseline. Then an A/B must show 3% or more on Flash-Next edit, because wasted copies compete for DRAM (T-1986). Below 50%, do not build.

### 4. Draft head that fits the last-level cache

**Mechanism.** Each MTP step reads the whole draft head: 248,320 rows x 1,680 bytes = 417 MB (the served log says `draft_vocab.bin` cannot be opened; not a ledger row). A token subset limits only what can be drafted. Step one is configuration only: `--mtp-draft-vocab` with the shipped `draft_vocab_en.bin` (40,525 ids, 68 MB, under the 80 MB Infinity Cache) or `draft_vocab.bin` (106,299 ids, 178 MB). The ids reach 248,319; still check them against the Qwen4 tokenizer.

Follow-ups only if acceptance drops:
- add the ids seen in this conversation (published: NanoSpec);
- a small head per step, then one 3-row pass of the full head over the whole chain, cutting at the first different pick (batched form not found published);
- a rank-256 int8 factor of the full head, 64 MB, fitted on real draft hidden states (similar work: SlimSpec).

**Bound.** At most about 1-1.8 ms of a 17.1-17.8 ms window (6-10% decode), if all 3 draft steps run and acceptance holds. The min-p rule often ends the chain sooner. The head time (about 0.6 ms per one-row call) is derived from census shares on [0.2.29] (T-2445), not timed on the current base.

Tried and measured nearby: smaller MTP heads gave +3.6 to +6.7% short and +2.9 to +3.2% edit against an MTP control before Qwen4 (T-1720, T-1722). Older subset tests were flat (T-121, T-146, T-151).

**Kill test.** Served setup with and without the subset, 2 repeats. Read draft ms per window, acceptance and tok/s.

**Pass / fail.** Pass if draft time falls by 0.5 ms per window or more and tok/s gains 3% or more on edit and short. Build a follow-up only if draft time falls but acceptance drops by more than 2 points. If draft time falls by less than 0.5 ms, stop all of them.

### 5. Next-turn pre-read

**Mechanism.** When a reply ends, the server builds the part of the next prompt it already knows: history, the reply as this client sends it back, then the predictable tool message (edit and write acknowledgements learned from earlier turns; a repeated read equals the last copy plus the model's own edits, the file map of idea 2). Otherwise it stops at the tool-response header. It sends this as `GEN 0 prefill=1` in cancellable pieces. No tool is run. Second level: when the whole prompt is predicted, also generate ahead and release the reply only on an exact token match.

State is reused only on identical tokens, as today. Resumed and cold logits are already not bit-equal (MOD_PLAN, 2026-12-29).

**Bound.** Latency only. Per turn at most the smaller of the idle gap and the read time. Gaps: p50 0.3 s, p90 24.5 s, 39 of 169 over 5 s (T-627, [OLD]). 0.3 s is about 1.2K tokens at 4K tok/s [241]. Reading is about 32% of engine time [229]. Today's checkpoints already bring a 46K next turn down to 1.8 s (MOD_PLAN, 2026-12-29).

Tried and measured nearby: replaying the warm-up made prompt time 15.8% worse and a tool-idle prewarm gained nothing (T-941). A simulator upper bound gave mean first token -14 to -25%, median -0.7 to -2.8% (T-668).

**Kill test.** Shadow logger in the server, no GPU: after each reply build the predicted prompt; when the real request arrives log counts only (new tokens, matched tokens, gap), no text.

**Pass / fail.** Over at least 200 agent turns, level one passes if the reading time it could hide in gaps is at least 10% of all reading time. Level two passes if whole-prompt hits cover at least 5% of engine time. It must never park or evict a real conversation.

### 6. No draft chain before a copy window

**Mechanism.** Ask the suffix drafter first. If the policy would take the lookup window, run one MTP step (it still has to agree) instead of the chain. `STRATA_MTP_LOOKUP_SKIP=N` is committed, opt-in and unmeasured, on branch `perf-ideas-draft-0245`. Idea: ExLlamaV3 PR 856 (MIT).

**Bound.** 1.1-2 ms of a 28.7 ms edit window (4-7%, mixed bases). Nothing on other windows.

Earlier try: an older, similar switch, `STRATA_DRAFT_SUFFIX_SKIP`, was screened once on Flash-Next with a very noisy base: short -15.6%, edit -19.6% (T-626, 2 runs). Lead FK-33 put its cap near 1%. Not measured on Qwen4.

**Kill test.** A/B the switch on Qwen4, edit and short, 2 repeats.

**Pass / fail.** Edit +3% or more, short not below -1.5%, identical greedy text. Otherwise it stays off.

Port first (not an invention): MTP drop-tail. With the minimum cumulative probability it measured about +10% (T-2435); together with a 16-token lookup window, edit +17 to +34% over no lookup (T-2439, T-2441, T-2443, [0.2.29]). It is not in `origin/main`; branch `perf-droptail-0245` restores it.

### 7. Packed head in place

**Mechanism.** 0.2.45 loads the output head with the packed copy deferred, and skips that copy when experts are only partly on the card (`engine/src/core/native_head.cpp`). So on 0.2.45, even with `STRATA_Q6_PACKED=1`, both models would run the unpacked Q6_K head kernel. The layers' packed copies are skipped by the same rule (`STRATA_Q8_PACKED_FORCE=1` overrides it for layers; the head has no override). The packed form has the same byte count, so write it into the original buffer: packed kernel, no slot cost. Every reader of the old layout must be handled (draft subset heads that gather rows, host move, split and bypass paths). A `STRATA_Q6_INPLACE` build is being written, uncommitted.

**Bound.** The head is about 11-12% of decode wall with the packed kernel (T-2445, [0.2.29]). The speed difference between packed and unpacked on this card has no ledger row. Against 0.2.41, which kept both copies, it also returns about 245 expert slots on Qwen4.

**Kill test.** Kernel microbenchmark: packed against unpacked head at 1 and 4 columns.

**Pass / fail.** Build if packed is at least 10% faster (about +1% decode). The kernels are bit-equal by design; a parity test must confirm it for the in-place layout.

### 8. GDN redo log for the reply tail

**Mechanism.** Keep the per-row qkv, h, gate, beta and indexer rows of the last N tokens in a ring in host RAM. When the next request's common prefix ends at token `m` inside the ring, restore the checkpoint at or before `m`, run the same batched commit up to `m`, and read from `m`. `gdn_commit_layers` is documented as bitwise equal to the per-layer calls. Rows from the chunked prompt path need their own bit check.

**Bound.** From a count on the served log [229], not a ledger row: about 359K reply tokens were read again, 95-150 s of 2,998 s of reading, so 1-1.6% of engine time at most. About 0.6-1 GB of RAM for a median reply. Within one request, similar logs are published (FrontierReplay, ReplaySSM); keeping it for the next request was not found.

**Kill test.** CPU only, one log line per request: offset of the first differing token and its class.

**Pass / fail.** Build if the recoverable reading is at least 0.5% of engine time. It claims the same seconds as idea 5; count them once.

## 2. Best hybrid: the copy lane

A coding agent copies a lot. One fact, "where the tokens are being copied from", serves drafting, draft cost, expert placement and the idle-gap pre-read.

End to end:

1. **A reply ends.** The server applies the reply's edit and write calls to its file map (idea 2). Later, it can also pre-read the predictable part of the next prompt from that map (idea 5).
2. **The next request arrives.** The drafter indexes the history plus the current file text, with line numbers stripped. It keeps the derived indexes from the last request and builds only new blocks.
3. **Each round starts by asking the drafter** (host only, no GPU).
4. **If this is a copy:** one MTP step, not the chain (idea 6); a window up to 16 tokens with drop-tail. After a miss caused by re-indenting or renaming, learn the change and keep copying from the same source.
5. **If this is not a copy:** the normal MTP chain over the smaller draft head (idea 4).
6. **Flash-Next only:** before the window, copy to VRAM the experts recorded for the source span (idea 3).
7. **Verify as today.** Record routes for accepted rows only. The locked arena (idea 1) sits underneath.

**What can add up and what cannot.** Better copy sources raise tokens per window. The smaller head and the skipped chain lower ms per window. These multiply; do not add their percentages. Ideas 4 and 6 claim the same draft time on copy windows. Idea 3 claims CPU and staging time that other placement work also claims.

**Bound.** Better use of copies has measured at edit +17 to +34% on [0.2.29]. What the new parts add on top is unmeasured: the tokens now lost to stale, numbered or re-indented copies, 4-7% of an edit window from the skipped chain, and up to 12-16% of a Flash-Next copy window at perfect recall.

**Build and gates.** Each part has its own switch and is added one at a time: V3, drop-tail, chain skip, smaller head, file map, transforming cursor, kept indexes, route recall. A part stays if it gains 3% or more on edit (2 repeats) and passes the text check. The lane passes if edit and rewrite decode gain 10% or more over the same build with the new switches off, with drop-tail and lookup on in both arms. Windows wider than 5 rows need the quality gate on this card.

## 3. Every other idea

| idea | one line | score | status |
|---|---|---|---|
| Keep the copy indexes across requests | Fixed-position, hash-keyed JSON and diff automata instead of a rebuild per request; not worth building if a timer shows under 5 ms per build | 24 | read only, open |
| Transforming copy cursor | Keep copying through re-indents and renames; no published match found (novelty 8) | 21 | read only, open |
| TAGE-style arbiter | Tagged history picks among copy candidates, trained by rejected drafts | 16 | read only, open |
| Split-head MTP chain | Follow-up of idea 4: cheap head per step, one batched full-head confirm | 24 | read only, open |
| Rank-256 int8 draft head | Follow-up of idea 4: factor the full head, fitted on draft states | 20 | read only, open |
| Growing draft head | Follow-up of idea 4: add ids as the conversation shows them | 35 | read only, open |
| Canonical-echo prefill | Part of idea 5: prefill the reply as the client will re-send it, when that differs from what was generated | 28 | read only, open |
| Idle replay of reasoning-stripped history | Part of idea 5; no gain for a client that resends reasoning, as opencode did (T-166) | 12 | read only, open |
| Client mirror | The server reads local files to predict read results; assumes one machine and adds a privacy surface | 20 | read only, open |
| Turn builder | The full form of idea 5 (gives its score): file map plus a recurrent checkpoint as cheap undo | 30 | read only, open |
| Contribution-ranked expert skip | Skip prompt-token experts by router weight x expert size x write gate; lossy | 15 | read only, open |
| Rewind to any token | Seed from an older checkpoint and replay only the last H tokens; lossy | 15 | read only, open |
| Repeated-span splice | Skip the middle of a re-read file by copying K/V; lossy | 9 | read only, open |
| GDN block capsules | Compose a repeated block's recurrent update at a new position; lossy, published (HYPIC) | 6 | read only, open |
| Splice plus long-head capsules | Hybrid of the two rows above, capsules only for long-memory heads; lossy | 4 | read only, open |
| Packed head pays for a cheap head | Hybrid of ideas 7 and 4; its VRAM saving does not exist on 0.2.45 | 18 | read only, open |

Route replay, routing trace cache and copy-pointer memo are versions of idea 3. Shadow-workspace drafter and virtual post-edit files are versions of idea 2.

## 4. Order of kill tests

**A. Offline, CPU only, can start now**

1. Drafter replay on edit sessions from git history: idea 2, transforming cursor, how often copy candidates disagree (arbiter), and the index build time.
2. One script over turn logs, counts only: idea 8, canonical echo, stripped-history replay.
3. Draft-vocabulary ids against the Qwen4 tokenizer: idea 4.

**B. During normal use, no benchmark runs**

4. Eviction and memory sampler: idea 1.
5. Shadow pre-read logger (small server change): idea 5.

**C. One GPU trace that serves many (night, once per model)**

6. Prompt with the same file twice inside the first 8,192-token chunk; then the model prints it twice. Drafting off, `STRATA_ROUTE_DUMP`, `STRATA_DUMP_MOE_INPUT` with `STRATA_DUMP_MOE_LAYER=all`. Check first that the build writes both. It serves:
   - idea 3: recall from the decode routes;
   - splice: per-layer cosine of the two copies' MoE inputs (doubtful if late layers stay under 0.95 after 1K tokens);
   - capsules: expert overlap between the copies as a first measure of state drift;
   - expert skip: offline error of rank-only against rank x norm on the dumped inputs.

   The rank-256 head (draft hidden states) and the capsules (per-layer k, v, beta) need one small extra dump each.

**D. Night A/Bs, 2 repeats, discard the first run after each engine start**

7. Configuration only: `STRATA_SUFFIX_V3`, draft-vocabulary subset.
8. Branch builds: chain skip (idea 6), arena lock step (b) (idea 1), drop-tail port.
9. Packed head microbenchmark (idea 7).

## 5. Limits

- Scores are judgements. [244] timings are single diagnostic runs, and bases are mixed where marked.
- Counts from the served log and looks at a running server are not ledger rows.
- The list is what was drafted and scored; it is not a full search of the field.
- `MOD_PLAN.md` was not changed by this document.
