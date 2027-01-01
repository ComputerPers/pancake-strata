# The port of 2027-01-01: how it was done, what came in, what failed

Base: Strata v0.2.48. Machine: Radeon RX 7900 XT 20 GB, Ryzen 9 5950X, 60 GB RAM, ROCm 10.2.
Plan and order of work: `MOD_PLAN.md`, block "STATE 2027-01-01 night". Figures: `TEST_LEDGER.md`, T-2520 to T-2527.

## Steps

1. **Audit.** Every switch and command-line option of all old branches and archive tags (952 refs) was listed and compared with main. Each missing name was looked up in the ledger and in the old logs first, so that nothing already measured is measured again.
2. **Port in parts**, each on its own branch and in its own working copy: expert tier, host and sessions, server, kernels, December work, other authors' code. Everything new is off by default, has a row in `bench/pancake/OPTIONS.md` and an entry in the switch register.
3. **Two more checks.** The second one found gaps in the archive tags. The third found that the second had skipped names which the documents already called good; all 421 of them were judged again.
4. **Build and test.** Engines for Flash-Next, Qwen3.6, Inkling, Qwen4 and Agnes, then unit tests, then parity against the plain path on the card.
5. **Two pull requests to main:** #50 (the ports) and #51 (the rest, other authors' fixes, repaired checks). A pull request was merged when all engine builds passed and the red tests were known ones.
6. **Measure, then tune.** Only what has no figure yet is measured. The tuning of the levels exact, balanced and performance follows.

## Rules that were kept

- One engine at a time, no compile and no test beside a measurement, 45 GB of memory free before a start.
- Two starts for each setup, the first round of each start is dropped.
- A lossy option needs a quality pass before a level may use it.
- Code of other authors comes in with its licence and credit, and its authors send it upstream, not us.
- A task gate or quality set decides, not one good-looking text.

## Faults found on the way

| fault | how it showed | repair |
|---|---|---|
| `STRATA_Q36_MTP_SAMPLED=1` made a sampled answer greedy after its first token | 0 of 86 pairs of answers parted at the fourth and fifth token | fixed, T-2525 |
| the `domain` key reached the all-cards split engine, which ends the request on an unknown key | a test in the automatic checks | not sent there any more |
| results stored by `STRATA_EXTERNALIZE_TOKENS` were readable for other users | CodeQL | mode 0600; the alert itself stays open, since the option stores text by design |
| our AMD readings changed the `--vram-gib` of another model family | two tests | moved to the monitor reader |
| a damaged chat database recovered no rows on newer Node versions | a test | fixed |
| a Mac start with the draft layer lost `--spec 2` | a test | fixed |
| a card under 23 GiB could get the picture reader | a test | fixed |
| `GDN_REC_XOR` and `WMMA_SMALL_T` never ran in an older test, so its "no gain" says nothing | the log now names the path that ran | needs `STRATA_GDN_CHUNKED=0`, or `--short-read 8` |
| `STRATA_INK_DEC_FUSE=63` is read as off | the log | use 31 |

## What did not work

- `STRATA_REFILL_OVERLAP`, also with `STRATA_REFILL_SDMA`: no gain on two 32K prompts (T-2526). In repeatable mode the text is the same and the first token comes 1 to 5 % sooner, but on one of the two prompts that was lost by token 64. Stays off.
- Dense MMQ on Qwen4 is slower, on Flash-Next flat (T-2331, T-2322, older figures). It is for Qwen3.6.
- The first night start left out one stage because its script was not executable. It was repeated.
- One check was ended by the memory guard (24 GB free, high pressure). It was not a fault of the engine; the repeat passed.

## Still open

- Python `serve` on Linux and two host jobs run into their time limit in the automatic checks.
- Host tests that need the agent component are red there, because it is not installed.
- CUDA, Metal and SYCL are only compiled, never run.
- Ten small repairs are prepared for upstream. Their tests have not run yet and nothing was sent.
- The performance guard was not run for #50 and #51: it has no stored Qwen4 baseline on v0.2.48 yet. The tuning runs supply it.
