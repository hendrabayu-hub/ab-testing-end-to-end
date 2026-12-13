"""Bonus: profiling & optimasi bootstrap dan permutation test, serta bootstrap paralel.

    python -m src.benchmark
Output: results/tables/benchmark.json, results/logs/profile_*.txt
Catatan: versi berbeda memakai stream RNG berbeda, sehingga dibandingkan secara statistik
(CI / p-value dalam batas Monte Carlo error), bukan bit-per-bit.
"""
from __future__ import annotations

import cProfile
import io
import pstats
import statistics
import time

import numpy as np

from .data import make_user_level
from .resampling import (bootstrap_diff_prop, bootstrap_diff_prop_loop, bootstrap_parallel,
                         param_bootstrap_diff_prop, perm_test_diff_prop, perm_test_diff_prop_loop,
                         perm_test_exact, perm_test_hypergeom)
from .utils import ROOT, env_metadata, save_json

OUT = ROOT / "results"
SEED = 32
yA, nA, yB, nB = 72, 1200, 86, 1180


def timeit(fn, repeats=3):
    fn()                                            # warm-up
    ts, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return out, statistics.median(ts)


def profile_to_file(fn, path, k=10):
    pr = cProfile.Profile(); pr.enable(); fn(); pr.disable()
    s = io.StringIO()
    st = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative"); st.print_stats(k)
    path.write_text(s.getvalue(), encoding="utf-8")
    return st.total_calls


def main() -> None:
    (OUT / "logs").mkdir(parents=True, exist_ok=True); (OUT / "tables").mkdir(parents=True, exist_ok=True)
    a, b = make_user_level(yA, nA, yB, nB)
    rg = lambda: np.random.default_rng(SEED)        # noqa: E731

    calls_boot = profile_to_file(lambda: bootstrap_diff_prop_loop(a, b, 5000, rg()), OUT / "logs" / "profile_bootstrap_loop.txt")
    calls_perm = profile_to_file(lambda: perm_test_diff_prop_loop(a, b, 5000, rg()), OUT / "logs" / "profile_permutation_loop.txt")

    B = 20000
    boot_rows = []
    for label, fn, rep in [("loop (Listing 1)", lambda: bootstrap_diff_prop_loop(a, b, B, rg()), 2),
                           ("batch indeks (B x n)", lambda: bootstrap_diff_prop(a, b, B, rg()), 3),
                           ("sufficient stat: Binomial", lambda: param_bootstrap_diff_prop(yA, nA, yB, nB, B, rg()), 5)]:
        out, t = timeit(fn, rep)
        q = np.quantile(out, [0.025, 0.975])
        boot_rows.append({"variant": label, "B": B, "median_s": t, "ci_lo": float(q[0]), "ci_hi": float(q[1]),
                          "se": float(out.std(ddof=1))})

    Bp = 40000
    p_exact = perm_test_exact(yA, nA, yB, nB)
    perm_rows = []
    for label, fn, rep in [("loop (Listing 3)", lambda: perm_test_diff_prop_loop(a, b, Bp, rg()), 2),
                           ("batch permuted (k x n)", lambda: perm_test_diff_prop(a, b, Bp, rg())[0]["p_value"], 2),
                           ("sufficient stat: Hipergeometrik", lambda: perm_test_hypergeom(yA, nA, yB, nB, Bp, rg()), 5)]:
        p, t = timeit(fn, rep)
        perm_rows.append({"variant": label, "B": Bp, "median_s": t, "p_value": float(p),
                          "z_vs_exact": float((p - p_exact) / np.sqrt(p_exact * (1 - p_exact) / Bp))})

    ser, t_ser = timeit(lambda: bootstrap_parallel(a, b, 200000, SEED, n_workers=1), 5)
    par, t_par = timeit(lambda: bootstrap_parallel(a, b, 200000, SEED, n_workers=2), 5)

    for rows in (boot_rows, perm_rows):
        base = rows[0]["median_s"]
        for r in rows:
            r["speedup_vs_loop"] = base / r["median_s"]
    res = {"metadata": env_metadata(), "profile_total_calls": {"bootstrap_loop_B5000": calls_boot, "permutation_loop_B5000": calls_perm},
           "bootstrap": boot_rows, "permutation": {"p_exact": p_exact, "rows": perm_rows},
           "parallel_bootstrap": {"B": 200000, "chunks": 8, "serial_s": t_ser, "workers_2_s": t_par,
                                  "speedup": t_ser / t_par, "identical": bool(np.array_equal(ser, par))}}
    save_json(res, OUT / "tables" / "benchmark.json")
    for r in boot_rows:
        print(f"bootstrap {r['variant']:<28} {r['median_s']:8.4f}s  speedup {r['speedup_vs_loop']:8.1f}x  CI [{r['ci_lo']:.5f}, {r['ci_hi']:.5f}]")
    for r in perm_rows:
        print(f"perm      {r['variant']:<28} {r['median_s']:8.4f}s  speedup {r['speedup_vs_loop']:8.1f}x  p {r['p_value']:.4f} (z vs eksak {r['z_vs_exact']:+.2f})")
    print(f"paralel bootstrap B=200000: serial {t_ser:.2f}s, 2 worker {t_par:.2f}s -> {t_ser / t_par:.2f}x, identik={res['parallel_bootstrap']['identical']}")


if __name__ == "__main__":
    main()
