# The performance guard

Ports have lost speed that had to be found and brought back later: a switch was dropped, a tuning table was left out, a default changed.
The guard finds such a loss on the day of the port. It does not make anything faster.

It has two parts:

| part | needs | finds |
|---|---|---|
| `check` | Python, no GPU, about 2 seconds | a listed feature that is no longer in the source or the settings register; a setting that a shipped speed profile no longer has, or has with another value; an entry that was taken out of the ledger |
| `run` | the GPU and a quiet machine | a slower case, more memory, a changed reply, a feature that the config asks for and the engine does not turn on |

`check` also runs in the unit tests (`tools/test_perf_guard.py`), so `python tools/check --only py-tools` and CI fail when a listed feature is gone.

## The rule for ports

Every port, and every merge that touches the engine, runs the guard before it is merged. It is merged on exit code 0 only.

1. Set `upstream_base` in `ledger.json` to the upstream commit of the port. If the port starts from upstream's tree instead of a merge into ours, take
   `bench/guard/`, `tools/perf_guard.py`, `tools/perf_guard_core.py`, `tools/test_perf_guard.py` and the guard's lines in `.gitattributes` over **first**.
2. `python tools/perf_guard.py check`. Every `LOST` line is work of the port that is still open. The port is complete when there are none.
   To look at a port from another checkout: `check --tree ../port --upstream <upstream commit>`.
3. Build, then `python tools/perf_guard.py run --model NAME --exe <engine>`, for each model that has a baseline.
   The guard may run from another checkout than the port. It reads from the engine's CMake build folder which source tree it was built from, checks that
   tree, starts that tree's server and records its commit. An engine without a build folder needs `--tree`. Build right before the run: the guard cannot see
   that the tree has moved on since.
4. Act on the exit code:

| exit code | meaning | what to do |
|---|---|---|
| 0 | no loss beyond the noise, same replies | merge |
| 1 | a loss, changed replies, or a lost feature | find the cause. Do not record a new baseline to make it pass |
| 2 | no verdict | read the reason: no baseline yet, another card or driver, a machine that was not quiet, a value that could not be read, starts that disagree, a small loss that another day can cause too. Fix it and run again |

A loss that is accepted on purpose needs a new baseline with the reason (see below), in the same pull request as the change.

## Setting up a machine

Copy `local.example.json` to `local.json` in this folder and fill in the paths. `local.json` and `results/` are not tracked: paths of a machine do
not belong in the repository. The model names in it name the baseline files, so keep them the same on every machine.

`run --dry-run` shows the settings and whether the machine is quiet, and starts nothing.

## What a run does

The rules are those of the earlier benchmarks here: a quiet machine, a warm-up that is thrown away, two runs of each setup, and a check
that the replies are the same.

- It refuses to start when another program uses the GPU or the CPU, or when the port is taken. It stops only the server that it started.
- Two engine starts. Each start does one pass over all cases that is not counted, then two that are.
- The cases are fixed (`cases.json`): a short question, long decodes of code and of prose, a file printed again with a small change, cold prompts of
  about 4K, 16K and 32K tokens, and the next turn of a conversation after another conversation used the engine. The source text comes from
  `bench/corpus/src`, which is frozen. Every reply is greedy, with thinking off.
- It records tokens per second, time to first token, reused tokens, drafts, VRAM and memory of the engine, the clocks of the busy cores and the GPU, temperatures,
  the GPU driver and power limit, ROCm, the OS, the SHA-256 of the engine and a hash of every reply.
- `STRATA_*` names left over in the shell do not reach the engine. Only the config and `local.json` set them.

A run that was disturbed gives no verdict. The flags:

| flag | meaning |
|---|---|
| `low-clock` | the busy cores ran below half of the CPU's maximum clock. Once 16 busy threads ran at 546 MHz of 5,132: a loss measured there says nothing about the port |
| `foreign-cpu` | other programs used more than 1.5 cores |
| `foreign-gpu` | another program used the GPU: its VRAM grew by more than 256 MiB, or it kept the card busy for more than 5 % of the time. Only with AMD's Linux driver; on other cards only the check before each start looks for it |
| `gpu-power-limit` | the power limit of the card changed during the run |
| `swap` | memory was swapped during the measured passes |
| `cached` | a cold prompt came from the conversation cache |
| `busy` | the machine was not quiet before a start (the first one refuses without `--allow-busy`) |

A machine that is not the one of the baseline any more gives no verdict either, because a new driver can hide a loss or cause one: `gpu_driver`, `rocm`,
`cuda`, `os`, `governor`, `ram_gib`, `gpu_power_limit_w`, `gpu_perf_level`. Run the baseline's engine on it, record that, and compare the port with it.

`--accept-flag KIND` takes a flag or one of these names out of the verdict, when you have looked at it. Lost features fail with or without flags.
A lower GPU clock is shown beside a loss but is no flag: a port can lower the clock itself.

## How the limits are made

A limit is not a fixed percentage. It is the noise of the baseline's own engine starts: the one-sided 99 % limit for the difference of the two means.
Two or three starts say little about noise, so an assumed spread (`prior_sd` in `cases.json`) counts as four more starts. With more starts in the baseline
the measured spread takes over. With a quiet model, a two-start run gets these limits:

| starts in the baseline | decode | prompt | first token |
|---|---|---|---|
| 2 | 3.0 % | 1.8 % | 4.5 % |
| 3 | 2.3 % | 1.4 % | 3.5 % |
| 4 | 2.0 % | 1.2 % | 3.0 % |

A model with more noise gets wider ones. Flash-Next edit speeds of 95, 98, 95 and 93 tok/s give 4.1 %.

These limits hold for runs of the same day. A warmer room or a fuller memory can move a value further, and how far has not been measured. So against a baseline that
is more than 12 hours away a loss fails only beyond a wider limit (`day_sd` in `cases.json`, an assumption: with three starts about 4 % for speeds and 7.5 % for the first token). Between
the two limits the answer is "no verdict". To decide it, run the baseline's engine again on the same day and compare the two results:
`compare PORT_RESULT --against OLD_ENGINE_RESULT`. Do this too before you search long for the cause of a loss of a few percent.

- A case fails when the mean is beyond the limit **and** every start is slower than every start of the baseline. If the starts overlap, the answer is
  "no verdict": run again and compare both results together, `compare RESULT1 RESULT2`.
- **Replies.** Some models round differently from start to start (Flash-Next when an expert is read by the CPU instead of the GPU), so the same engine gives other
  replies. If all replies of all baseline starts are the same, a changed reply counts: two or more of them fail against a baseline of three starts, less is "no
  verdict". If the baseline's starts differ from each other, single replies say nothing. Then the answer is "no verdict" when every new start is further from every
  baseline start than those are from each other. Replies that changed on purpose, as with a lossy switch: look at the quality, then `--accept-flag replies`.
- **A value that is missing** in one start, of the baseline or of the new run, gives no verdict.
- **Small losses add up** over several ports. The baseline file keeps the means of all earlier baselines. A value that falls below the best of them by more than the
  wider limit gives no verdict, until the loss is accepted with a new baseline.
- **Chance.** In a simulation with the assumed noise, an unchanged engine failed in 2 % of the runs of one day. With replies that come in two forms, picked by chance
  for each reply, it failed in under 1 %; if whole starts switch between two forms, in up to 6 %. When a failure makes no sense, run again and pool the results.

## Baselines

One file for each model, GPU and CPU in `baselines/`. It holds every measurement, the noise and the reason.

    python tools/perf_guard.py run --model NAME --starts 3
    python tools/perf_guard.py baseline bench/guard/results/<folder>/result.json --why "first baseline, v0.2.44"

Record a new one only

- after a port that passed, when its numbers are better (the report says so), or the gain can be lost again unseen;
- when a loss or a changed reply was looked into and accepted. The command refuses a result that does not pass against the present baseline.
  `--accept-loss` records it all the same: `--why` says who accepted it and why, and the file lists what was accepted;
- after a change of hardware, driver, ROCm or of the case set. Then run the **old** engine once on the new setup, record it, and compare the port with that. The same
  engine file needs no `--accept-loss` there.

`baseline RESULT --add --why "more starts"` adds starts of the same engine and config, which narrows the limits. Use three starts for Qwen4 and at least four
for Flash-Next. The command refuses a disturbed run, a run with a lost feature and a file with names or paths of the machine. If it reports a wide limit, one of
the starts was slow: measure again instead of recording it.

## The feature ledger

`ledger.json` lists every speed feature that this fork carries or rests on. `python tools/perf_guard.py ledger` prints it.

| field | meaning |
|---|---|
| `status` | `carried`; `missing`: known to be lost, with the `reason`; `dropped`: given up on purpose, with the `reason` |
| `origin` | `fork` or `upstream`. Upstream's switches are listed when a shipped profile sets them |
| `env`, `args` | the switches and the value that turns each one on (`null`: any value but 0). The first one decides whether a config asks for the feature |
| `where`, `files` | text that must be in a source file; files that must exist, with a SHA-256 where the content matters |
| `settings` | what a shipped speed profile sets, place by place. `check` fails when a setting is gone, has another value or is new and not recorded. `ledger --settings` prints what the profiles set now |
| `log_proof` | a pattern for the line that the engine prints when the feature is on. `run` fails when the config asks for it and the line is not there |
| `gain` | what was measured, on which base, with the evidence. `pct` and `case` let `check` warn when the gain is smaller than the limit of that case |
| `protected_by` | the cases that get slower when it is lost, or `unprotected` with the reason |

- **A new speed feature** adds its entry in the same pull request, and its id to `feature-ids.txt`. `check` fails for a switch that upstream does not have and the ledger does not list, and
  for a switch in a shipped profile that has no entry. A switch that has nothing to do with speed goes to `not_speed` with a reason.
- **A feature without a switch** cannot be found by itself. Give it a `where` line with text from its code.
- **A feature that is given up** stays in the list as `dropped`, so the next port does not look for it again.
- **No entry is ever taken out.** `feature-ids.txt` has every id, and `check` fails when the ledger lacks one. Git keeps the lines of both sides when that file is
  merged, so a merge that takes the shorter `ledger.json` is noticed. A review has to notice a line that is taken out of `feature-ids.txt`.
- **A missing feature that comes back** makes `check` fail until its status is `carried`.

## What it does not do

- It does not judge quality. A lossy switch changes the replies, and the guard only says so. Quality has its own checks (`bench/quality`).
- The gains in the ledger are as old as their `base` says. The guard protects the speed of the baseline, not these numbers.
- It measures one conversation at a time: no parallel slots, no images, no sampling.
- `run` measures the config of `local.json`, not a shipped profile. The profiles are only compared with the ledger, by `check`.
- `run` needs Linux. `check`, `compare` and `baseline` run anywhere.
