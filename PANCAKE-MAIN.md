# pancake main: upstream Strata v0.2.48 + opt-in ported features (2026-12-31)

The features, their switches, credits and measured results are in [bench/pancake/README.md](bench/pancake/README.md).

**Every port runs the performance guard before it is merged:** `python tools/perf_guard.py check`, then `python tools/perf_guard.py run --model NAME --exe ENGINE`,
and it is merged on exit code 0 only. The guard, its baselines and the list of features that a port must not lose are in
[bench/guard/README.md](bench/guard/README.md).

The earlier fork (its engine kernels, tools/pancake, configs) is not in this tree. It is kept at tag `main-before-port-2026-12-24`.
README-PANCAKE.md, README-7900XTX.md, MOD_PLAN.md, LEADS.md and TEST_LEDGER.md below describe that earlier fork: their
switches and numbers apply to the tag, not to this tree.
