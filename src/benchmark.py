"""Bonus: profiling & optimasi bootstrap (loop vs batch) serta bootstrap paralel.

    python -m src.benchmark
Output: results/tables/benchmark.json, results/logs/profile_bootstrap_loop.txt
"""
from __future__ import annotations

import cProfile
import io
import pstats
import statistics
import time

import numpy as np

from .data import make_user_level
from .resampling import bootstrap_diff_prop, bootstrap_diff_prop_loop, bootstrap_parallel
from .utils import ROOT, env_metadata, save_json

OUT = ROOT / "results"
SEED = 32
yA, nA, yB, nB = 72, 1200, 86, 1180


def timeit(fn, repeats=3):
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return out, statistics.median(ts)


def main() -> None:
    a, b = make_user_level(yA, nA, yB, nB)
    d_hat = b.mean() - a.mean()

    # profiling versi loop (B = 5000)
    pr = cProfile.Profile(); pr.enable()
    bootstrap_diff_prop_loop(a, b, 5000, np.random.default_rng(SEED))
    pr.disable()
    s = io.StringIO()
    st = pstats.Stats(pr, stream=s).strip_dirs().sort_stats("cumulative"); st.print_stats(10)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / "profile_bootstrap_loop.txt").write_text(s.getvalue(), encoding="utf-8")

    B = 20000
    loop, t_loop = timeit(lambda: bootstrap_diff_prop_loop(a, b, B, np.random.default_rng(SEED)), 2)
    vec, t_vec = timeit(lambda: bootstrap_diff_prop(a, b, B, np.random.default_rng(SEED)), 5)
    q_loop, q_vec = np.quantile(loop, [0.025, 0.975]), np.quantile(vec, [0.025, 0.975])

    ser, t_ser = timeit(lambda: bootstrap_parallel(a, b, 200000, SEED, n_workers=1), 2)
    par, t_par = timeit(lambda: bootstrap_parallel(a, b, 200000, SEED, n_workers=2), 2)

    res = {
        "metadata": env_metadata(),
        "profile_loop_total_calls": st.total_calls,
        "optimization": {"B": B, "loop_s": t_loop, "batched_s": t_vec, "speedup": t_loop / t_vec,
                         "ci_loop": q_loop.tolist(), "ci_batched": q_vec.tolist(),
                         "se_loop": float(loop.std(ddof=1)), "se_batched": float(vec.std(ddof=1)),
                         "note": "stream RNG berbeda -> dibandingkan secara statistik, bukan bit-per-bit"},
        "parallel": {"B": 200000, "serial_s": t_ser, "parallel_2_workers_s": t_par, "speedup": t_ser / t_par,
                     "identical": bool(np.array_equal(ser, par))},
        "delta_hat": float(d_hat),
    }
    save_json(res, OUT / "tables" / "benchmark.json")
    print(f"loop {t_loop:.2f}s vs batched {t_vec:.3f}s -> {t_loop / t_vec:.0f}x; CI loop {np.round(q_loop, 5)} vs batched {np.round(q_vec, 5)}")
    print(f"parallel B=200000: serial {t_ser:.2f}s, 2 workers {t_par:.2f}s -> {t_ser / t_par:.2f}x, identik={res['parallel']['identical']}")


if __name__ == "__main__":
    main()
