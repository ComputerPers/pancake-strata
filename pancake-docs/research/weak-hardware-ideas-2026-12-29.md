# Ideas from weak-hardware engines: CPU, motherboard, RAM, statistical prediction (2026-12-29)

Box: Ryzen 9 5950X (2 CCDs, AVX2), MSI MPG X570 Gaming Edge WiFi (BIOS 1.S3), dual-channel DDR4-3200, 64 GB, NVMe, RX 7900 XT 20 GB, Linux. Models: Qwen4-35B-A3B and Qwen3.8-Flash-Next.

Method: web pages and raw source files, the earlier reports and the code and ledger of this repository. Nothing was built or run. Nothing here is a measured speed gain. 24 proposals were checked: 5 held, and they merge into the 3 items below; 19 were rejected.

Not repeated here: items already being coded (AVX2 multi-token GEMM, predictive next-layer expert copy, expert deferral, pool small-call changes).

## 0. Bottom line

No new decode speed gain was found. What held is one stability problem to diagnose and one cheap flag sweep. The exposed CPU expert time is small (gain map: 2-4% of a window on Qwen4, 7-10% on Flash-Next), so CPU, RAM and prediction ideas have little room.

## 1. Ideas that held

The observation behind items 1 and 2: once, all cores fell to about 546 MHz with 16 busy threads at 50-60 C CPU temperature. That is near `cpuinfo_min_freq` (556 MHz) and below `scaling_min_freq` (1.73 GHz), so it is likely forced by firmware or hardware and not by the Linux governor (inference). The cause is not proven.

### Code

**Rank 1. Log clocks and temperatures, and confirm that the drop recurs.**
- What: sample `scaling_cur_freq` per CPU, k10temp Tctl/Tccd, amdgpu power and, around pool calls, pool occupancy. No root. Judge only busy cores, because idle cores sit low anyway.
- Existing part: `tools/perf_guard.py` on branch `perf-guard` already gives a run no verdict on a `low-clock` flag. It is not in `origin/main`, and it guards benchmark runs, not normal use. Extend or reuse it. Old `abtest.py` logs hold mean CPU MHz and Tctl per sample; check them first.
- Gain: none in normal running. It discards bad A/B results and names the episodes.
- Not supported: an automatic fallback (fewer workers, less spin, more PCIe) while the clock is low. Nothing shows that it helps.
- First measurement: 1 Hz logger over a day of normal use and one 20-30 minute 16-thread load; count episodes, length, and what ran just before.
- Sources: https://raw.githubusercontent.com/Helldez/BigMoeOnEdge/master/docs/telemetry.md

### Owner (BIOS and hardware)

**Rank 2. Check for a board-side limit (VRM, PROCHOT, power settings).**
- What (hypothesis): an external PROCHOT or VRM protection fits "slow cores, moderate CPU temperature". The board exposes no VRM sensor to us. Check VRM heatsink airflow, CPU power connectors, PSU, and the PBO/PPT/TDC/EDC settings. If the drop recurs, add a fan over the VRM or lower PPT and compare. Do not disable PROCHOT.
- Support is weak: a TechSpot VRM stress test reports that this board throttled with a Ryzen 9 3900X (seen through a search summary, the page refused a direct fetch; an overclocked case at least in part). The der8auer overview rates the VRM low but names no throttle result for this board.
- Gain: unknown. It removes a very large slowdown if the hypothesis holds.
- First measurement: the Rank 1 logger during a sustained load, then the same load with the change.
- Sources: https://www.techspot.com/review/2044-amd-b550-motherboard-vrm/ , https://der8auer.com/x570-motherboard-vrm-overview/

### Setting

**Rank 3. Sweep the pool worker count on the 5950X (7 / 9 / 11 / 15).**
- What: `--pool-workers` with `--pool-cores`, so that low counts still spread over both CCDs. No worker-count sweep on this CPU was found (MOD_PLAN spec 532 was not run; older sweeps predate the CPU).
- Why it could matter: T-1986 found the pool far below the DRAM rate, limited by burst efficiency and sync, so fewer workers could lose or gain.
- Gain: expect about 0, possibly negative on Flash-Next; lower power. SMT workers and a one-CCD split were already negative and are not part of this.
- First measurement: one-expert pool bench and Flash-Next decode at the four counts, ABBA order, 2 repeats, clocks logged.

### Needs root

No idea held on its own. If Rank 1 records drops, board and VRM-area temperatures (`nct6775` module, chip not identified, https://docs.kernel.org/hwmon/nct6775.html ) and `turbostat` package power would help to name the cause. Both need the owner.

## 2. Already on record but not run (not new ideas)

These came up while rejecting proposals. They are the cheapest open measurements in this area.

| item | state | first measurement |
|---|---|---|
| Suffix draft consensus (`STRATA_SUFFIX_CONS`) | in the tree, off; its arm in T-2386 is still PENDING in the ledger | edit and agent cases, on/off, count accepted drafts and wasted rows |
| Look-ahead 100% control and per-layer table (lead I2, T-711) | queued, not measured | 200 windows: control must read 100%; precision on non-resident experts |
| Learned use-rate gate for copies (`STRATA_FS_RING`, branch `perf-prefetch-0245`) | coded, off | `STRATA_FS_RING_MIN=101` predicts without copying; read precision and coverage |
| Per-window Belady reference for the expert cache | planned in `expert-cache-design-2026-12-29.md` section 4 | run the planned replay before any new eviction or learned policy |
| Row software-prefetch distance (`STRATA_ROW_PF`) | off when unset; no distance sweep on the 5950X | one extra arm of an existing one-expert microbench; expect under 1% of decode |

## 3. Rejected

- VRM fan and CPU power limit as a standalone action: cause unproven; kept only as the follow-up inside Rank 2.
- Adaptive spin window: spin values from 0 to 1000 us were inside noise (T-901).
- Row prefetch as a new idea: earlier software prefetch screens gave -1.3% per round or nothing (T-220, T-1986).
- Keep the amdgpu interrupt core out of the pool (proposed twice; this is one): about 300 interrupts/s, under 1% of one core; IRQ moving is already in LEADS (Z4).
- The same, from the other engine survey: removes 1 of 15 workers, which confounds the test.
- `MADV_COLLAPSE` huge pages for the arena: 4 KB pages cost nothing from 4 threads up (T-1986).
- Predictive-copy gate by per-rank use chance: already coded (`STRATA_FS_RING`).
- In-engine RDPRU clock sensor: the guard already flags low clock from sysfs.
- Cap pool threads to protect PCIe copy speed: moves bandwidth between two needed paths; CCD split already negative (T-528).
- Spread bulk host writes over both CCDs: DRAM limits the copy first; park and restore use GPU DMA.
- Gate lookup drafts by suffix-automaton counts: that mode is off on this GPU, and a consensus switch already exists.
- Trained next-layer miss predictor: low ceiling here; wait until the predictive copy shows a gain.
- Fix the old eviction replay: the better replay is already planned.
- Pre-wake the pool from predicted misses: workers are already awake (20 ms spin).
- Online bandit over draft settings: run-to-run noise too high; a fixed-preset A/B is ordinary tuning.
- Published-overlap check of the predictor as a new idea: it is lead I2.
- Byte-budget and never-wait rules for predictive copies: mostly in `origin/main` already.
- Lossy route-ahead: assessed (lead I3); their gain removes SSD stalls we do not have.
- Load-time fallback to PCIe during a clock drop (part of the logger proposal): no measurement, and the same slowed CPU issues the copy.

## 4. Failed directions

None.
