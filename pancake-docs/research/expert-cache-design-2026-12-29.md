# Expert cache and prefetch design: proposal against the current engine (2026-12-29)

Read only: nothing was built or run. Every verdict here comes from reading code and records, so none of them closes an idea (test before judging).

Code: `origin/main` 0.2.45 (`233fe3b3d`). `gen` = `engine/src/program/generate.cpp`, `es` = `engine/src/core/expert_source.cpp`, `inc` = `engine/include/strata/core`.
[244] = one diagnostic run per model of the 0.2.44 port (no variance figure; the logs are not in the repo). T- numbers are `TEST_LEDGER.md` rows from older bases, noted where it matters.
Target: RX 7900 XT 20 GB, Ryzen 9 5950X, 64 GB DDR4, PCIe 4.0, NVMe. Qwen4-35B-A3B (q4_lite) and Qwen3.8-Flash-Next IQ2_XS.

## Conclusion

**Build very little.** The engine already has most of the proposal: one residency table keyed by (layer, expert), a VRAM slot cache, a pinned RAM arena, O_DIRECT for the SSD tier, a heat-based tier with hysteresis, a prompt-heat seed and router prefetch.

- Do first: capture routing traces (no engine change) and make the existing Python replay tools handle Qwen4's shape. About the size of a script change, no new C++ tool.
- Flash-Next only: one flag A/B (`--adapt-swaps 32`) and timing of the tier's copy loop, before any copy thread.
- No new eviction policy, no co-occurrence table, no hidden-state predictor, no new RAM tier.
- The copy thread (section 5) stays unbuilt until a measurement asks for it.

## 1. Numbers that bound the work [244]

| | Qwen4 | Flash-Next IQ2_XS |
|---|---|---|
| window, ms | 17.1-17.8 | 29.8-34.7 |
| exposed CPU expert time, ms | 0.41-0.75 | 2.1-3.5 |
| adapt join, ms per window | 0.00 | 0.65-0.84 |
| swaps per window | 2.6-3.6 | 13.6-16.9 (early 22) |
| cache slots | 8038 of 10240 (diagnostic config) | 10556 of 24576 |
| routed entries not served from VRAM | about 1.7% | about 7.5% |

- The Flash log's "hit rate 98.1%" leaves out experts read over PCIe; the VRAM share is 309435 of 334560, about 92.5%.
- Flash pins 35 of 48 layer slices (23 GiB); the other 13 layers are pageable.
- Derived CPU cost per distinct expert: Qwen4 about 38-40 us, Flash about 105-135 us.
- The Flash diagnostic ran without `--adapt-swaps`, so with cap 96. The pancake fork's Flash presets pass 32, so its copy load is probably above the served one.

## 2. The tier today, and it differs between the two models

Common: every `adapt_iv` verify windows (default 4), per layer, candidates are non-resident experts with decayed count >= 2.0 and victims are the coldest residents. The best swaps by gain are taken up to `--adapt-swaps` (96), then counts are multiplied by 0.7. Swaps stay inside one layer for uniform-slot packs, so per-layer budgets are fixed by the initial fill. Code: gen:22058-22395.

| | Qwen4 | Flash-Next |
|---|---|---|
| mode | adaptive **overlap** (on in the log) | **zero-stall** (overlap off) |
| swap test | candidate >= victim + 1.5 | adds the margin rule of `async_promo` (1.0 with fewer than 4 active slots) |
| slot cooldown | none | present, excludes nothing with fewer than 4 active slots |
| warm round after a long prompt | no (gen:34056 requires zero-stall) | yes, prompt of 256 tokens or more |
| in-flight safety | each layer waits on `AdaptGate` for its own copies | `adapt_stream` fenced behind `ver.stream()`; resident when the event lands |

`zero_stall_eligible` returns false when overlap is on (`inc/async_promo.hpp`). Prompt-route heat seeding happens on both.

Cooldown finding (zero-stall only): `cd_rounds` is 1 (gen:22078), `advance_round()` runs before selection (gen:22071) and `protected_slot` needs `gen - g < 1`. Not a safety hole; check what was intended.

## 3. The proposal element by element

| # | proposal | verdict | evidence |
|---|---|---|---|
| 1 | one key (layer, expert) | already | `ExpertCache::residency_[n_layers*n_expert]` (`inc/expert_cache.hpp:290`) |
| 2 | VRAM slab pool with device pointer table | already | fixed or sized slots, per-window plan pointers, device table upload |
| 3 | pinned RAM with H2D staging ring | already, except the tier's copies from unpinned layers (section 5) | DMA straight from the arena; ring in prefill |
| 4 | NVMe O_DIRECT / io_uring | already for O_DIRECT | Linux AIO with coalescing (es:3567-3677); io_uring only in hy4flash. Both models sit in RAM, so decode reads no SSD |
| 5 | SLRU | worse or flat in simulation, old base | SR-LRU 79.98% vs tier 81.17% hit (T-669); LRU -0.02 points (T-929); k-th-miss a tie at equal cap (T-625) |
| 6 | admission gate and warm start | mostly already | floor 2.0 plus margin 1.5; prompt routes seed heat (weight 0.5, cap +6); warm round on Flash only; prefill lends slots and refills the same experts; pinned hot set opt-in (`STRATA_CACHE_PIN_FRAC`). The floor counts rows, so two rows of one window pass it |
| 7 | never evict in-flight | already | two mechanisms, section 2; no new round while copies are pending (gen:22066) |
| 8 | score `wf*EWMA + wr*exp(-dt/tau) - wc*[prefetch window]` | `wf`: already. `wr`: flat | LRU, LFU, CRF, EWMA half-lives within +-2% (T-2064, simulation). The `wc` term has the wrong sign for a keep score. It is close to moot: swaps stay in their layer, and in the old replay only 1.7% of tier evictions were routed again within one window |
| 9 | eviction is a drop if RAM has a copy | already (arena mode) | resident-RAM mode has to copy back |
| 10 | RAM tier CLOCK/2Q with a cap | not a gap here | the arena holds all experts; complement mode has a budget |
| 11 | router prefetch for L+1 | present but weak; rework in progress elsewhere, do not duplicate | `RouterLookahead` covers 19-21% of misses at 13-16% precision (T-401). An uncommitted `STRATA_FS_RING` rework exists (not reviewed here); measure its recall on the current tree first |
| 12 | hidden-state proxy or draft tokens | weak or marginal | history predictors 20.4% cover (T-394); previous-window prefetch no effect (T-806); draft rows are already in the routed window |
| 13 | co-occurrence fallback table | worse | 26.2% cover, 69.3% waste (T-394) |
| 14 | demand and prefetch queues, watermarks | mostly already | `io_q_` before budgeted `io_jobs_`; separate GPU streams and copy budgets; no per-window DMA watermark for the tier's burst |
| 15 | NVMe to RAM to VRAM with an event before L+1 | already, better | nothing waits on a speculative copy; an unlanded expert goes to CPU or PCIe |
| 16 | throttled lookahead; no prefill prefetch unless skewed | decode already; prefill part worse | prefill streams exactly the routed experts |

The proposal's C++ skeleton arrived truncated and was not assessed.

## 4. Real gap 1: a replay that answers "how much is there to win" (do this first)

What exists:
- `STRATA_ROUTE_DUMP` (es:6044-6060), text, per layer-window: `layer n_tok nd nmiss | e:rows:res`. It exists only in the multi-token dispatch, which serve uses. It does not separate CPU from PCIe misses.
- `--dump-routing`, binary.
- `terminal/tools/replay_cache_policy.py` and `bench_eviction.py`. Both assume 48 layers, so a Qwen4 (40x256) trace yields nothing.
- On the pancake fork (not on `origin/main`): `tools/pancake/tier_laws.py`, which already has the tier rule, k-th-miss, SR-LRU, CR-LFU, CACHEUS, a protected core, a cost model, `--cap`, hold-out and a landing-gap metric.

A new C++ replay tool and a `tier_select.hpp` refactor were proposed in the draft and are **rejected for now**: the Python tools cover most arms.

### 4.1 Trace replay experiment

1. Capture `STRATA_ROUTE_DUMP` on the served config, at least 3 real agent sessions per model, `STRATA_VERIFY_DEVICE_PLAN` off. One GPU run by the owner; no code change.
2. Script change only: layer and expert counts as parameters (40x256, 48x512) and a reader for the text format.
3. Arm A, the engine's rule, **per model**:
   - Qwen4: plain `+1.5` test, no cooldown, no warm round, cap as served, copies land for the next window (delay 0).
   - Flash: zero-stall margin rule, warm round, copy delay as a parameter (0 or 1 window), no new round while pending.
   - Both: interval from `adapt_iv` (a warm cadence is possible), prompt seeding, and confirm that `pinned_pair`, `swap_skipped`, `evict_skipped` and `helper_holds` are empty on the served config.
4. Validation: arm A reproduces the logged `res` on at least 98% of entries and the VRAM share within 0.5 point. If Flash fails on copy timing, add the dump lines of 4.2.
5. Headroom: compare arm A with a per-window demand-MIN (Belady) reference at the same swap cap, then at no cap. The periodic tier can reload older experts, so this is a reference, not a strict bound.
6. Model time as `c_cpu*n_cpu + c_pcie*n_pcie + c_swap*n_swap` with ranges (c_cpu from section 1, c_pcie 0-63 us, c_swap 5-130 us). Without a CPU/PCIe split, report VRAM share only.
7. **Stop rule:** if the reference saves less than about 2% of window time, write no policy code. With 2 repeats and several percent of box noise, a smaller gain cannot be confirmed by a GPU A/B. The stop rule ends building; it does not close the idea.
8. If there is headroom: run the existing policies, plus SLRU (protected 0.7-0.8, second miss within 4 or 8 windows) and the score with the sign fixed (`keep = wf*heat + wr*exp(-age/tau) + wc*P`). Fit on some sessions, report on others, then GPU A/B the winner.

The draft's gate ("cut modelled miss cost by 10%") is **replaced**: 10% of the miss cost is about 0.2-0.4% of a Qwen4 window and about 1% of a Flash window, which cannot be measured.

A better hit share does not by itself mean faster: on this card the mid-coverage setting 2/192/0.92 was slower in 10 of 13 cells and is off on HIP (`inc/adapt_coverage_rules.hpp`).

### 4.2 Only if arm A cannot be validated (C++, under `STRATA_ROUTE_DUMP`, no output change)

```cpp
// shared by es (window lines) and gen (tier lines); one FILE*, flockfile around multi-printf lines
FILE* route_dump_file();
// I <layer> <e>...            residents after the initial fill
// R <prompt_tokens> <reused>  each request start
// P <layer> <n_tok> <e>:<n>   prompt routes (install sp.on_routes when dumping)
// A <layer>:<out>><in>...     each adapt round, in adapt()
// L <window> <count>          in apply_pending, when the copies become resident
// window line: written after the PCIe share is picked; res = 3 for PCIe
```

`A` alone is not enough: without the `L` line the landing delay cannot be reproduced.

A `tier_select.hpp` header shared by engine and replay is worth doing only if a policy wins. If so, each call site keeps its own margin and zero-stall values, and the CLI loops, which hard-code `+1.5f` (gen:39782, 39850), are left alone.

## 5. Real gap 2 (conditional, Flash-Next only): tier copies from pageable RAM

Observed: adapt join 0.65-0.84 ms on Flash, 0 on Qwen4. The join also includes selection, so "pageable copies cause it" is a **hypothesis**.

Order of work:
1. A/B `--adapt-swaps 32` (flag only) and read the join.
2. Time the copy loop and the selection separately.
3. `STRATA_PIN_BY_NEED=1` is the existing alternative; earlier screens were mixed (T-1012; removed from the default preset by owner order, T-1020).
4. Only if the join stays and the copy loop is the cause, build the thread below. Gain bound: the join, at most 2-3% on Flash, 0 on Qwen4.

`STRATA_ADAPT_COPY_THREAD=1`, default off, one GPU, zero-stall only:

```cpp
struct AdaptCopier {
    struct Job { void* dst; const void* src; size_t bytes; };
    std::mutex mu; std::condition_variable cv; std::thread th; bool quit = false;
    std::vector<Job> jobs;
    std::atomic<uint64_t> posted{0}, issued{0};
    std::atomic<bool> failed{false};
    cudaStream_t st;                 // IS adapt_stream, never a private stream
    cudaEvent_t ev;                  // IS adapt_ev
    void post(std::vector<Job>&&);   // under mu: take jobs, ++posted, notify
    void wait_issued();              // until issued >= posted
    void run();                      // set device; copy every job; record ev unless failed;
};                                   // issued.store(n, release) ALWAYS, also after a failure
```

Rules:
- **Stream:** copy only on `adapt_stream`, so the copies stay behind the `ver.stream()` fence already queued there.
- **Order:** `post()` is the last thing `adapt()` does, after its own pinned copies, the batched `copy_blobs` flush and the stream hand-off. `adapt()` does not touch the stream afterwards and, when it posts, does not record `adapt_ev`. Otherwise the event completes early and unfilled slots are published.
- **Publish:** `apply_pending` returns (or calls `wait_issued()` when waiting) while `issued < posted`, then checks `failed` before the event query. A failed copy is never published; it fails the request as a failed swap copy does today.
- **Other readers of `adapt_ev`:** the pipeline path (`pl_apply`, gen:34562) and the CLI's own `adapt()` are excluded by the zero-stall gate. Make that a hard check.
- **Overlap:** hard-off when overlap is on. There, per-layer landing signals are queued inside the copy loop, and a deferred copy would let a layer read its slot before the copy was issued.
- **Drain:** every path that rewrites slots (prefill lend and refill, conversation switch, shutdown) goes through `apply_pending(true)`; verify each. Join the thread before freeing the cache.
- **Verification:** zero-stall output depends on copy timing (CPU and GPU round differently), so token equality is not a correctness gate. Use `STRATA_ADAPT_CHECKRES` plus slot verification.
- Unverified: whether HIP's pageable `cudaMemcpyAsync` on a stream with a pending event wait blocks the caller or holds a runtime lock. If it stalls launches, copy into a small pinned ring on this thread and DMA from there.

## 6. Gain bounds

- Any eviction or prefetch policy is limited to miss-attributable time. Qwen4: about 4% of the window with zero misses, likely 0-2% realised. Flash: CPU is 7-10% of the window, plus PCIe waits not separated from GPU wait.
- Old-base simulation (T-2064, IQ2_XS routing): placement-only headroom about +6-7%, best online policies captured about a third; the box later measured two of them flat (T-2050). Per-layer budgets: 0.999.
- The old trace has a tier hit rate of 0.81 against about 0.91 served (T-627), and today's Flash VRAM share is 92.5%, so old-trace gaps likely overstate today's.
- `pancake-docs/research/gain-map-2026-12-29.md` guesses 0-2%, likely near 0, for eviction-policy replay.

## 7. Critiques: what was applied and what was not

Two reviews of the draft (correctness and value).

Applied:
- Qwen4 runs overlap, not zero-stall; arm A, the warm round and the safety description are per model.
- The copy thread's stream, ordering, error, reader and overlap defects (section 5).
- No new C++ tool or header first; a headroom stop rule instead of an unmeasurable gate.
- `--adapt-swaps 32` and timing before any copy thread.
- "Run rounds more often" is **not** recommended: the +4.7 hit points at twice the swaps (T-451) is offline only, and `--adapt-every 1` measured on the GPU gave short -5.4%, edit +3.0%, 64K decode -6.4% (T-1011). Small fixed swap caps screened positive in IQ3_S resident mode (T-2037, single runs, unconfirmed), so the cap is the flag to try.

Not applied, or only in part:
- "PCIe against CPU split is not needed": accepted for the first VRAM-share answer only. On Flash a time estimate needs it, so `res=3` stays in 4.2.
- "G1 is not justified": only the C++ tool is dropped. The capture and the script change stay, because no current-base trace exists and the ceiling has not been measured on it.
- "Most arms were already simulated flat": true for the old base and other configs; SLRU and the score remain as arms **behind** the headroom check, not dropped.
- "G2 is poor value": agreed as a build now; the design is kept so the races are not rediscovered.

Not checked: the uncommitted prefetch rework, the availability of the T-2064 simulator branch, and the old simulation figures themselves.

Applicability: section 4 applies to both models; section 5 only where the arena exceeds the pin limit. Q4S packs and the other engines are out of scope.

## Appendix: check of the proposed C++ skeleton

The skeleton arrived after this design was written.

Checked by compiling and running it (g++, host only):
- It does not compile: `SlotMeta` holds `std::atomic` members, so `table_[key] = meta` uses a deleted assignment.
- With the atomics replaced by plain fields, 400 demands against an empty 64-slot cache issued 0 NVMe reads and 0 copies. A slot is only obtained by evicting a resident expert, and there is no free list.

Found by reading only:
- The entry is marked as in VRAM before its copy completes, and a later hit waits on no fence.
- The NVMe path never sets `out_fence`, so a demand miss does not wait either.
- `dma_inflight` is never cleared, so a filled cache could not evict.
- A failed slot request returns silently and leaves the expert missing.
- `ewma_freq` only rises and is not used for eviction; the score formula is not implemented.
- Eviction looks only at the probation list; a demoted entry goes to its victim end.
- `publish_expert_ptr` is never called and the RAM tier is a TODO.
