"""Validasi: implementasi Monte Carlo cocok dengan jawaban eksak/analitik, dan seed menentukan hasil.

    python -m pytest -q
"""
import numpy as np
from scipy import stats

from src.data import make_user_level
from src.models import bayes_prob_superiority, bayes_prob_superiority_exact, wald_ci
from src.resampling import (bootstrap_diff_prop, bootstrap_parallel, param_bootstrap_diff_prop,
                            perm_test_diff_prop, perm_test_exact)

yA, nA, yB, nB = 72, 1200, 86, 1180
a, b = make_user_level(yA, nA, yB, nB)


def test_user_level_data():
    assert a.sum() == yA and a.size == nA and b.sum() == yB and b.size == nB


def test_bootstrap_se_matches_analytic_and_parametric():
    boot = bootstrap_diff_prop(a, b, 20000, np.random.default_rng(1))
    par = param_bootstrap_diff_prop(yA, nA, yB, nB, 20000, np.random.default_rng(2))
    _, _, se = wald_ci(yA, nA, yB, nB)
    assert abs(boot.std() / se - 1) < 0.03 and abs(par.std() / se - 1) < 0.03


def test_permutation_pvalue_matches_exact_within_mc_error():
    res, _ = perm_test_diff_prop(a, b, 40000, np.random.default_rng(3))
    p_exact = perm_test_exact(yA, nA, yB, nB)
    assert abs(res["p_value"] - p_exact) < 4 * res["p_value_mcse"]


def test_permutation_exact_equals_fisher_two_sided_logic():
    # p-value eksak tidak boleh di luar (0, 1] dan simetris terhadap penukaran A/B
    assert 0 < perm_test_exact(yA, nA, yB, nB) <= 1
    assert np.isclose(perm_test_exact(yA, nA, yB, nB), perm_test_exact(yB, nB, yA, nA))


def test_bayes_mc_matches_exact():
    res, _ = bayes_prob_superiority(yA, nA, yB, nB, 1, 1, 300000, np.random.default_rng(4))
    exact = bayes_prob_superiority_exact(yA, nA, yB, nB, 1, 1)
    assert abs(res["prob_superiority"] - exact) < 4 * res["prob_superiority_mcse"]


def test_parallel_bootstrap_identical_for_any_worker_count():
    s = bootstrap_parallel(a, b, 4000, seed=32, n_workers=1)
    p = bootstrap_parallel(a, b, 4000, seed=32, n_workers=2)
    assert np.array_equal(s, p)


def test_same_seed_same_result_different_seed_differs():
    r1 = bootstrap_diff_prop(a, b, 2000, np.random.default_rng(32))
    r2 = bootstrap_diff_prop(a, b, 2000, np.random.default_rng(32))
    r3 = bootstrap_diff_prop(a, b, 2000, np.random.default_rng(33))
    assert np.array_equal(r1, r2) and not np.array_equal(r1, r3)


def test_sufficient_statistic_versions_agree_with_exact():
    from src.resampling import perm_test_hypergeom
    p_exact = perm_test_exact(yA, nA, yB, nB)
    p = perm_test_hypergeom(yA, nA, yB, nB, 200000, np.random.default_rng(5))
    assert abs(p - p_exact) < 4 * np.sqrt(p_exact * (1 - p_exact) / 200000)
