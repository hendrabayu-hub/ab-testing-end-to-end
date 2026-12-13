"""Metrik desain studi: power dan ukuran sampel untuk uji dua proporsi."""
from __future__ import annotations

import numpy as np
from scipy import stats


def power_two_prop(pA: float, pB: float, nA: int, nB: int, alpha: float = 0.05) -> float:
    """Power aproksimasi normal uji z dua proporsi two-sided."""
    pbar = (pA * nA + pB * nB) / (nA + nB)
    se0 = np.sqrt(pbar * (1 - pbar) * (1 / nA + 1 / nB))
    se1 = np.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
    z = stats.norm.ppf(1 - alpha / 2)
    d = abs(pB - pA)
    return float(stats.norm.cdf((d - z * se0) / se1) + stats.norm.cdf((-d - z * se0) / se1))


def n_per_group(pA: float, pB: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Ukuran sampel per grup (sama besar) untuk mendeteksi pB - pA dengan power tertentu."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (pA + pB) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(pA * (1 - pA) + pB * (1 - pB))) ** 2
    return int(np.ceil(num / (pB - pA) ** 2))
