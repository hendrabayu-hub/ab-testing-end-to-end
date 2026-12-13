"""Resampling: bootstrap CI dan permutation test untuk selisih proporsi.

Setiap fungsi menerima `rng` (numpy Generator) — seed ditetapkan sekali di run.py,
tidak pernah di dalam loop. Versi "loop" mengikuti listing materi (baseline);
versi default memakai batch tervektorisasi (hasil statistik sama, jauh lebih cepat).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- bootstrap
def bootstrap_diff_prop(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator,
                        batch: int = 2000) -> np.ndarray:
    """Bootstrap nonparametrik user-level: resample A dan B (with replacement) secara terpisah.

    Dikerjakan per batch agar memori terbatas (batch x n indeks). Mengembalikan B nilai delta*.
    """
    nA, nB = a.size, b.size
    out = np.empty(B)
    for s in range(0, B, batch):
        k = min(batch, B - s)
        ia = rng.integers(0, nA, size=(k, nA))
        ib = rng.integers(0, nB, size=(k, nB))
        out[s:s + k] = b[ib].mean(axis=1) - a[ia].mean(axis=1)
    return out


def bootstrap_diff_prop_loop(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Baseline (Listing 1 materi): satu resample per iterasi loop Python."""
    out = np.empty(B)
    for i in range(B):
        out[i] = rng.choice(b, size=b.size, replace=True).mean() - rng.choice(a, size=a.size, replace=True).mean()
    return out


def param_bootstrap_diff_prop(yA: int, nA: int, yB: int, nB: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap parametrik (Listing 2 materi): yA* ~ Bin(nA, pA_hat), yB* ~ Bin(nB, pB_hat)."""
    return rng.binomial(nB, yB / nB, size=B) / nB - rng.binomial(nA, yA / nA, size=B) / nA


def bootstrap_cis(boot: np.ndarray, delta_hat: float, level: float = 0.95) -> dict:
    """CI percentile, basic, dan normal (SE bootstrap) dari distribusi bootstrap."""
    alpha = 1 - level
    q_lo, q_hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    se = boot.std(ddof=1)
    z = stats.norm.ppf(1 - alpha / 2)
    return {
        "percentile": [float(q_lo), float(q_hi)],
        "basic": [float(2 * delta_hat - q_hi), float(2 * delta_hat - q_lo)],
        "normal": [float(delta_hat - z * se), float(delta_hat + z * se)],
        "boot_se": float(se),
        "boot_bias": float(boot.mean() - delta_hat),
        "prop_boot_le_0": float(np.mean(boot <= 0)),
    }


# ---------------------------------------------------------------- permutation
def _perm_stats_batch(x: np.ndarray, nA: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k statistik permutasi T = mean(B) - mean(A) dari pelabelan acak (permutasi per baris)."""
    n = x.size
    perm = rng.permuted(np.broadcast_to(x, (k, n)), axis=1)   # setiap baris = satu permutasi label
    sumA = perm[:, :nA].sum(axis=1)
    total = x.sum()
    return (total - sumA) / (n - nA) - sumA / nA


def perm_test_diff_prop(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator,
                        batch: int = 2000) -> dict:
    """Permutation test two-sided untuk H0: pA = pB (label grup dapat ditukar).

    p-value Monte Carlo dengan koreksi (count + 1) / (B + 1) agar tidak pernah tepat 0.
    """
    x = np.concatenate([a, b])
    nA = a.size
    T_obs = b.mean() - a.mean()
    tol = 1e-12                                     # toleransi floating-point untuk |T_b| >= |T_obs|
    T = np.empty(B)
    for s in range(0, B, batch):
        k = min(batch, B - s)
        T[s:s + k] = _perm_stats_batch(x, nA, k, rng)
    count = int(np.sum(np.abs(T) >= abs(T_obs) - tol))
    p = (count + 1) / (B + 1)
    return {"T_obs": float(T_obs), "count_extreme": count, "B": B, "p_value": float(p),
            "p_value_mcse": float(np.sqrt(p * (1 - p) / B))}, T


def perm_test_diff_prop_loop(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator) -> float:
    """Baseline (Listing 3 materi): satu permutasi penuh per iterasi loop Python. Mengembalikan p-value."""
    x = np.concatenate([a, b]); n, nA = x.size, a.size
    T_obs = b.mean() - a.mean()
    count = 0
    for _ in range(B):
        perm = rng.permutation(n)
        T_b = x[perm[nA:]].mean() - x[perm[:nA]].mean()
        count += abs(T_b) >= abs(T_obs) - 1e-12
    return (count + 1) / (B + 1)


def perm_test_hypergeom(yA: int, nA: int, yB: int, nB: int, B: int, rng: np.random.Generator) -> float:
    """Optimasi sufficient statistic: setelah label dipermutasi, jumlah konversi di grup B
    ~ Hypergeometric(K = yA + yB sukses, N - K gagal, nB diambil). Distribusinya identik dengan
    permutation test user-level, tetapi tiap replikasi hanya satu bilangan acak."""
    K, N = yA + yB, nA + nB
    kB = rng.hypergeometric(K, N - K, nB, size=B)
    T = kB / nB - (K - kB) / nA
    T_obs = yB / nB - yA / nA
    return (int(np.sum(np.abs(T) >= abs(T_obs) - 1e-12)) + 1) / (B + 1)


def perm_test_exact(yA: int, nA: int, yB: int, nB: int) -> float:
    """p-value permutasi EKSAK. Di bawah H0, jumlah konversi yang jatuh ke grup B setelah label
    dipermutasi ~ Hypergeometric(N = nA + nB, K = yA + yB, n = nB). Dipakai untuk validasi."""
    N, K = nA + nB, yA + yB
    hg = stats.hypergeom(N, K, nB)
    k = np.arange(max(0, nB - (N - K)), min(K, nB) + 1)
    T = k / nB - (K - k) / nA
    T_obs = yB / nB - yA / nA
    return float(hg.pmf(k)[np.abs(T) >= abs(T_obs) - 1e-12].sum())


# ---------------------------------------------------------------- parallel (bonus)
def _boot_worker(args):
    a, b, B, seed_seq = args
    return bootstrap_diff_prop(a, b, B, np.random.default_rng(seed_seq))


def bootstrap_parallel(a: np.ndarray, b: np.ndarray, B: int, seed: int, n_workers: int = 2,
                       n_chunks: int = 8) -> np.ndarray:
    """Bootstrap paralel: B dibagi ke n_chunks; chunk ke-j memakai SeedSequence(seed).spawn(n_chunks)[j].
    Hasil hanya bergantung pada (seed, n_chunks), tidak pada jumlah worker."""
    sizes = [len(c) for c in np.array_split(np.arange(B), n_chunks)]
    seqs = np.random.SeedSequence(seed).spawn(n_chunks)
    jobs = [(a, b, s, q) for s, q in zip(sizes, seqs)]
    if n_workers <= 1:
        parts = [_boot_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            parts = list(ex.map(_boot_worker, jobs))
    return np.concatenate(parts)
