# pancake: Strata v0.2.48, tuned for the Radeon RX 7900 XT

pancake is upstream [Strata](https://github.com/Niko1221/Strata) plus speed work for AMD cards. Without its switches it takes upstream's code paths,
with one exception: `STRATA_VERIFY_DEVICE_HITS` is on by default for Qwen4 on gfx1100 (upstream PR #12825).
Install and use it as [README.md](README.md) describes; build the engine from this tree.

## Speed

Qwen4-35B-A3B UD-IQ4_XS, RX 7900 XT 20 GB, ROCm 10.2, Ryzen 9 5950X. Mean of two starts, tok/s, measured on 2026-12-31 in separate sessions of the
same day, so take the difference as a guide.

| decode | upstream v0.2.48 | pancake with its settings |
|---|---|---|
| editing a file | 345 | 386 |
| writing code | 168 | 195 |
| explaining | 177 | 196 |
| after an 8K prompt | 152 | 178 |
| after a 28K prompt | 135 | 149 |

First word of a reply in long chats (Qwen4, T-2532 to T-2534):

- A chat whose last message you edit: 0.75 to 0.86 s instead of 1.3 to 2.6 s, from the second turn on, with
  `STRATA_CACHE_MESSAGE_BOUNDARY=1 STRATA_BOUNDARY_SUPERSEDE=1 STRATA_ARENA_LOCK_FIRST=1`.
- Six agents that take turns: 0.4 s instead of 2.1 s with `--conversation-cache-slots 12`.

Quality on 48 prompts (11,920 positions): PASS twice, no non-finite value. The settings change output bits.

To use them: `winners` in [bench/pancake/profile-qwen4-gfx1100.json](bench/pancake/profile-qwen4-gfx1100.json), on top of its base settings.

## Where things are

- [bench/pancake/README.md](bench/pancake/README.md): every feature, its switch, its source and what was measured
- [bench/pancake/OPTIONS.md](bench/pancake/OPTIONS.md): all options carried over from the older branches, one line each, with their old figures
- [bench/guard/README.md](bench/guard/README.md): the performance guard. Every port runs `python tools/perf_guard.py check`, then
  `python tools/perf_guard.py run --model NAME --exe ENGINE`, and is merged on exit code 0 only
- [MOD_PLAN.md](MOD_PLAN.md): the plan; [TEST_LEDGER.md](TEST_LEDGER.md): all measurements;
  [negative results](pancake-docs/research/negative-results-2026-12-31.md): what did not work;
  [audit of the old branches](pancake-docs/research/old-branches-audit-2027-01-01.md): where each option of the earlier fork went;
  [the port of 2027-01-01](pancake-docs/research/port-night-2027-01-01.md): steps, faults found, what did not work

## In work

| model | state |
|---|---|
| Agnes 3.1 Flash | runs: build with `-DSTRATA_GEOMETRY=agnes31`. With its own MTP layer and the Qwen4 settings: code 167, 8K prompt 167, edit 290 tok/s, long prompts about 5,000 tok/s (RX 7900 XT). Those settings PASS the quality check on this model twice. Packed by hand, no catalog entry; upstream PR #12908 |
| All models: levels exact, balanced, performance | every option of the earlier fork is in main since 2027-01-01, all off by default. Which of them go into which level on the RX 7900 XT is being measured |
| Qwen3.6-35B-A3B | dense MMQ on top of flash attention: prompt 2,286 tok/s at 32K and 1,649 at 64K (1,076 and 683 with the engine defaults), quality PASS. Build with `-DSTRATA_MMQ=ON`, set `STRATA_DENSE_MMQ=1`; not in a level yet |
| Mistral 5 Nano (NemoChonk) | upstream already runs it on AMD; baseline on the RX 7900 XT is next |

## The earlier fork

Its engine kernels, tools and configs are kept at tag `main-before-port-2026-12-24`. Entries of MOD_PLAN.md and TEST_LEDGER.md from before
that date describe that fork: their switches and numbers apply to the tag.
