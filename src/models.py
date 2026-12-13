"""Model analitik: Wald CI, uji z dua proporsi, Bayesian Beta-Binomial."""
from __future__ import annotations

import numpy as np
from scipy import integrate, stats


def wald_ci(yA: int, nA: int, yB: int, nB: int, level: float = 0.95) -> tuple[float, float, float]:
    """CI Wald (normal approximation) untuk delta = pB - pA. Mengembalikan (lo, hi, se)."""
    pA, pB = yA / nA, yB / nB
    se = np.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
    z = stats.norm.ppf(0.5 + level / 2)
    d = pB - pA
    return d - z * se, d + z * se, se


def two_prop_ztest(yA: int, nA: int, yB: int, nB: int) -> tuple[float, float]:
    """Uji z dua proporsi (pooled SE), two-sided. Mengembalikan (z, p-value)."""
    p = (yA + yB) / (nA + nB)
    se0 = np.sqrt(p * (1 - p) * (1 / nA + 1 / nB))
    z = (yB / nB - yA / nA) / se0
    return float(z), float(2 * stats.norm.sf(abs(z)))


def beta_posteriors(yA: int, nA: int, yB: int, nB: int, a0: float, b0: float):
    """Posterior Beta(a0 + y, b0 + n - y) untuk pA dan pB (prior independen)."""
    return stats.beta(a0 + yA, b0 + nA - yA), stats.beta(a0 + yB, b0 + nB - yB)


def bayes_prob_superiority(yA, nA, yB, nB, a0, b0, S, rng, deltas=(0.0, 0.005, 0.01)):
    """Monte Carlo posterior: P(pB > pA | data), E[pB - pA | data], 95% credible interval, P(delta > d)."""
    postA, postB = beta_posteriors(yA, nA, yB, nB, a0, b0)
    pA = rng.beta(postA.args[0], postA.args[1], size=S)
    pB = rng.beta(postB.args[0], postB.args[1], size=S)
    diff = pB - pA
    prob = float(np.mean(diff > 0))
    return {
        "prob_superiority": prob,
        "prob_superiority_mcse": float(np.sqrt(prob * (1 - prob) / S)),
        "diff_mean": float(diff.mean()),
        "credible_interval_95": [float(v) for v in np.quantile(diff, [0.025, 0.975])],
        "prob_delta_gt": {str(d): float(np.mean(diff > d)) for d in deltas},
        "expected_loss_choose_B": float(np.mean(np.maximum(pA - pB, 0.0))),
        "expected_loss_choose_A": float(np.mean(np.maximum(pB - pA, 0.0))),
    }, diff


def bayes_prob_superiority_exact(yA, nA, yB, nB, a0, b0) -> float:
    """P(pB > pA | data) dengan integrasi numerik: integral f_A(x) * P(pB > x) dx (untuk validasi)."""
    postA, postB = beta_posteriors(yA, nA, yB, nB, a0, b0)
    lo, hi = postA.ppf(1e-12), postA.ppf(1 - 1e-12)
    val, _ = integrate.quad(lambda x: postA.pdf(x) * postB.sf(x), lo, hi, limit=200, epsabs=1e-12)
    return float(val)
