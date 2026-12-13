"""Plot artifact: distribusi bootstrap, distribusi permutasi, posterior Bayesian, konvergensi."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, RED, GREEN, PURPLE, GREY = "#2a6fb0", "#d1495b", "#3a9d5d", "#8a63b8", "#7a7a7a"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ab_summary(boot, ci_perc, T_perm, T_obs, p_perm, diff_post, cred, prob_sup, delta_hat,
                    title: str, path: Path) -> None:
    """Tiga panel: bootstrap delta*, distribusi permutasi T di bawah H0, posterior pB - pA."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    to_pp = 100.0                                   # tampilkan dalam poin persentase

    ax = axes[0]
    ax.hist(boot * to_pp, bins=35, density=True, color=BLUE, alpha=0.75)
    ax.axvline(delta_hat * to_pp, color=RED, lw=2, label=rf"$\hat\Delta$ = {delta_hat * to_pp:.2f} pp")
    for v in ci_perc:
        ax.axvline(v * to_pp, color="k", ls="--", lw=1)
    ax.axvline(0, color=GREY, lw=1, ls=":")
    ax.set_title(rf"Bootstrap $\Delta^*$ (B = {boot.size:,})" + "\n" + f"CI95 persentil [{ci_perc[0] * to_pp:.2f}, {ci_perc[1] * to_pp:.2f}] pp",
                 fontsize=10)
    ax.set_xlabel("Δ = pB − pA (poin persentase)"); ax.set_ylabel("densitas"); ax.legend(fontsize=8)

    ax = axes[1]
    ax.hist(T_perm * to_pp, bins=35, density=True, color=GREY, alpha=0.7, label="T di bawah H0")
    ax.axvline(T_obs * to_pp, color=RED, lw=2, label=f"T_obs = {T_obs * to_pp:.2f} pp")
    ax.axvline(-T_obs * to_pp, color=RED, lw=1, ls="--", label="−T_obs")
    ax.set_title(f"Permutation test (B = {T_perm.size:,})\np-value two-sided = {p_perm:.3f}", fontsize=10)
    ax.set_xlabel("T = mean(B) − mean(A) setelah label dipermutasi (pp)"); ax.legend(fontsize=8)

    ax = axes[2]
    ax.hist(diff_post * to_pp, bins=80, density=True, color=PURPLE, alpha=0.7)
    ax.axvline(0, color="k", lw=1.2)
    for v in cred:
        ax.axvline(v * to_pp, color="k", ls="--", lw=1)
    ax.set_title(f"Posterior pB − pA (S = {diff_post.size:,})\nP(pB > pA | data) = {prob_sup:.3f}", fontsize=10)
    ax.set_xlabel("pB − pA (poin persentase)")

    fig.suptitle(title, fontsize=11, y=1.02)
    _save(fig, path)


def plot_convergence(conv: dict, path: Path) -> None:
    """Stabilitas: batas CI bootstrap dan p-value permutasi terhadap jumlah resample B."""
    Bs = np.array(conv["B"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    ax = axes[0]
    lo, hi = np.array(conv["ci_lo"]) * 100, np.array(conv["ci_hi"]) * 100
    ax.plot(Bs, lo, "o-", color=BLUE, label="batas bawah CI95")
    ax.plot(Bs, hi, "s-", color=RED, label="batas atas CI95")
    ax.axhline(conv["wald_lo"] * 100, color=BLUE, ls=":", lw=1, label="Wald (analitik)")
    ax.axhline(conv["wald_hi"] * 100, color=RED, ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("B bootstrap"); ax.set_ylabel("pp")
    ax.set_title("Konvergensi CI bootstrap persentil", fontsize=10); ax.legend(fontsize=8)
    ax = axes[1]
    p, se = np.array(conv["p_perm"]), np.array(conv["p_mcse"])
    ax.errorbar(Bs, p, yerr=1.96 * se, fmt="o-", color=GREEN, capsize=3, label="p-value MC ± 1.96 MCSE")
    ax.axhline(conv["p_exact"], color="k", ls="--", lw=1, label=f"p-value eksak = {conv['p_exact']:.4f}")
    ax.set_xscale("log"); ax.set_xlabel("B permutasi"); ax.set_ylabel("p-value")
    ax.set_title("Konvergensi p-value permutasi", fontsize=10); ax.legend(fontsize=8)
    _save(fig, path)


def plot_prior_sensitivity(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = [r["label"] for r in rows]
    vals = [r["prob_superiority"] for r in rows]
    ax.barh(labels, vals, color=PURPLE, alpha=0.8)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0.5, 1.0); ax.set_xlabel("P(pB > pA | data)")
    ax.set_title("Sensitivitas terhadap prior Beta(a0, b0)", fontsize=10)
    _save(fig, path)
