"""Entry point: satu config -> seluruh artifact di results/.

    python -m src.run --config experiments/config_base.json

Seed: satu master seed di config dipecah dengan SeedSequence menjadi aliran terpisah untuk
bootstrap, permutation, Bayesian, dan studi konvergensi (tidak ada re-seeding di dalam loop).
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from .data import make_user_level, summarize_data
from .metrics import n_per_group, power_two_prop
from .models import bayes_prob_superiority, bayes_prob_superiority_exact, two_prop_ztest, wald_ci
from .plots import plot_ab_summary, plot_convergence, plot_prior_sensitivity
from .resampling import (bootstrap_cis, bootstrap_diff_prop, param_bootstrap_diff_prop,
                         perm_test_diff_prop, perm_test_exact)
from .utils import ROOT, env_metadata, get_logger, load_config, save_json

RESULTS = ROOT / "results"


def run(cfg: dict) -> dict:
    name = cfg["name"]
    for sub in ("tables", "figures", "logs"):
        (RESULTS / sub).mkdir(parents=True, exist_ok=True)
    log = get_logger(name, RESULTS / "logs" / f"run_{name}.log")
    meta = env_metadata()
    log.info("config %s | seed %d | git %s", cfg["_config_file"], cfg["seed"], meta["git_commit"])
    log.info("env: python %s, numpy %s, scipy %s", meta["python"], meta["numpy"], meta["scipy"])

    yA, nA, yB, nB = cfg["yA"], cfg["nA"], cfg["yB"], cfg["nB"]
    ss_boot, ss_perm, ss_bayes, ss_conv = np.random.SeedSequence(cfg["seed"]).spawn(4)
    timing = {}

    # ---- data
    a, b = make_user_level(yA, nA, yB, nB)
    desc = summarize_data(yA, nA, yB, nB)
    d_hat = desc["delta_hat"]
    log.info("data: pA=%d/%d=%.4f, pB=%d/%d=%.4f, delta_hat=%.5f", yA, nA, desc["pA_hat"], yB, nB, desc["pB_hat"], d_hat)

    # ---- referensi analitik (frequentist)
    w_lo, w_hi, w_se = wald_ci(yA, nA, yB, nB)
    z, p_z = two_prop_ztest(yA, nA, yB, nB)

    # ---- bootstrap (nonparametrik user-level) + pembanding parametrik
    t0 = time.perf_counter()
    rng = np.random.default_rng(ss_boot)
    boot = bootstrap_diff_prop(a, b, cfg["B_boot"], rng)
    boot_par = param_bootstrap_diff_prop(yA, nA, yB, nB, cfg["B_boot"], rng)
    timing["bootstrap_s"] = time.perf_counter() - t0
    ci = bootstrap_cis(boot, d_hat)
    ci_par = bootstrap_cis(boot_par, d_hat)
    log.info("bootstrap B=%d: CI95 persentil [%.5f, %.5f], SE=%.5f (%.2f s)", cfg["B_boot"], *ci["percentile"],
             ci["boot_se"], timing["bootstrap_s"])

    # ---- permutation test
    t0 = time.perf_counter()
    perm, T_perm = perm_test_diff_prop(a, b, cfg["B_perm"], np.random.default_rng(ss_perm))
    timing["permutation_s"] = time.perf_counter() - t0
    p_exact = perm_test_exact(yA, nA, yB, nB)
    log.info("permutation B=%d: p=%.4f (MCSE %.4f), p eksak=%.4f (%.2f s)", cfg["B_perm"], perm["p_value"],
             perm["p_value_mcse"], p_exact, timing["permutation_s"])

    # ---- Bayesian Beta-Binomial
    t0 = time.perf_counter()
    bayes, diff_post = bayes_prob_superiority(yA, nA, yB, nB, cfg["a0"], cfg["b0"], cfg["S_bayes"],
                                              np.random.default_rng(ss_bayes), deltas=cfg.get("deltas", (0.0, 0.005, 0.01)))
    timing["bayes_s"] = time.perf_counter() - t0
    bayes["prob_superiority_exact"] = bayes_prob_superiority_exact(yA, nA, yB, nB, cfg["a0"], cfg["b0"])
    log.info("bayes Beta(%.1f,%.1f) S=%d: P(pB>pA)=%.4f (eksak %.4f), CrI95 [%.5f, %.5f]", cfg["a0"], cfg["b0"],
             cfg["S_bayes"], bayes["prob_superiority"], bayes["prob_superiority_exact"], *bayes["credible_interval_95"])

    # ---- sensitivitas prior (opsional)
    prior_rows = []
    for pr in cfg.get("prior_grid", []):
        pa = bayes_prob_superiority_exact(yA, nA, yB, nB, pr["a0"], pr["b0"])
        prior_rows.append({"label": pr["label"], "a0": pr["a0"], "b0": pr["b0"], "prob_superiority": pa})

    # ---- desain studi: power & ukuran sampel
    design = {
        "power_observed_effect": power_two_prop(desc["pA_hat"], desc["pB_hat"], nA, nB),
        "n_per_group_80pct_power": n_per_group(desc["pA_hat"], desc["pB_hat"], power=0.8),
    }

    # ---- konvergensi terhadap B (opsional)
    conv = None
    if cfg.get("convergence_B"):
        rc = np.random.default_rng(ss_conv)
        conv = {"B": [], "ci_lo": [], "ci_hi": [], "p_perm": [], "p_mcse": [],
                "wald_lo": w_lo, "wald_hi": w_hi, "p_exact": p_exact}
        for Bk in cfg["convergence_B"]:
            bk = bootstrap_cis(bootstrap_diff_prop(a, b, Bk, rc), d_hat)["percentile"]
            pk, _ = perm_test_diff_prop(a, b, Bk, rc)
            conv["B"].append(Bk); conv["ci_lo"].append(bk[0]); conv["ci_hi"].append(bk[1])
            conv["p_perm"].append(pk["p_value"]); conv["p_mcse"].append(pk["p_value_mcse"])
        with open(RESULTS / "tables" / f"convergence_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["B", "boot_ci_lo", "boot_ci_hi", "perm_p", "perm_p_mcse"])
            for row in zip(conv["B"], conv["ci_lo"], conv["ci_hi"], conv["p_perm"], conv["p_mcse"]):
                w.writerow([row[0]] + [f"{v:.6f}" for v in row[1:]])
        plot_convergence(conv, RESULTS / "figures" / f"convergence_{name}.png")
        log.info("konvergensi: B = %s", cfg["convergence_B"])

    # ---- plot utama
    plot_ab_summary(boot, ci["percentile"], T_perm, perm["T_obs"], perm["p_value"], diff_post,
                    bayes["credible_interval_95"], bayes["prob_superiority"], d_hat,
                    f"A/B test [{name}]: A {yA}/{nA} vs B {yB}/{nB} | seed {cfg['seed']} | prior Beta({cfg['a0']:g},{cfg['b0']:g})",
                    RESULTS / "figures" / f"ab_summary_{name}.png")
    if prior_rows:
        plot_prior_sensitivity(prior_rows, RESULTS / "figures" / f"prior_sensitivity_{name}.png")

    payload = {
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "config_file": cfg["_config_file"],
        "data": desc,
        "results": {
            "delta_hat": d_hat,
            "frequentist_analytic": {"wald_ci95": [w_lo, w_hi], "wald_se": w_se, "z": z, "p_value_z": p_z},
            "bootstrap_nonparametric": ci,
            "bootstrap_parametric": ci_par,
            "permutation": {**perm, "p_value_exact": p_exact},
            "bayes": bayes,
            "prior_sensitivity": prior_rows,
            "design": design,
        },
        "runtime_s": {k: round(v, 4) for k, v in timing.items()},
        "metadata": meta,
    }
    save_json(payload, RESULTS / "tables" / f"ab_result_{name}.json")
    update_summary(payload)
    log.info("selesai: tables/ab_result_%s.json, figures/ab_summary_%s.png, logs/run_%s.log", name, name, name)
    return payload


def update_summary(payload: dict) -> None:
    """Satu baris per config di results/tables/summary.csv (diganti bila nama sama)."""
    path = RESULTS / "tables" / "summary.csv"
    cols = ["name", "seed", "B_boot", "B_perm", "S_bayes", "prior", "delta_hat", "boot_ci_lo", "boot_ci_hi",
            "wald_ci_lo", "wald_ci_hi", "perm_p", "perm_p_exact", "P_B_gt_A", "cred_lo", "cred_hi", "git_commit"]
    c, r = payload["config"], payload["results"]
    row = {"name": c["name"], "seed": c["seed"], "B_boot": c["B_boot"], "B_perm": c["B_perm"], "S_bayes": c["S_bayes"],
           "prior": f"Beta({c['a0']:g},{c['b0']:g})", "delta_hat": f"{r['delta_hat']:.6f}",
           "boot_ci_lo": f"{r['bootstrap_nonparametric']['percentile'][0]:.6f}",
           "boot_ci_hi": f"{r['bootstrap_nonparametric']['percentile'][1]:.6f}",
           "wald_ci_lo": f"{r['frequentist_analytic']['wald_ci95'][0]:.6f}",
           "wald_ci_hi": f"{r['frequentist_analytic']['wald_ci95'][1]:.6f}",
           "perm_p": f"{r['permutation']['p_value']:.5f}", "perm_p_exact": f"{r['permutation']['p_value_exact']:.5f}",
           "P_B_gt_A": f"{r['bayes']['prob_superiority']:.5f}",
           "cred_lo": f"{r['bayes']['credible_interval_95'][0]:.6f}", "cred_hi": f"{r['bayes']['credible_interval_95'][1]:.6f}",
           "git_commit": payload["metadata"]["git_commit"]}
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            rows = [x for x in csv.DictReader(f) if x["name"] != row["name"]]
    rows.append(row)
    rows.sort(key=lambda x: x["name"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="A/B testing end-to-end (bootstrap, permutation, Bayesian)")
    ap.add_argument("--config", required=True, help="path config JSON, mis. experiments/config_base.json")
    args = ap.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
