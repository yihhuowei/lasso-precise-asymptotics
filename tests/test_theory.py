import numpy as np

from lassotheory.simulate import lasso_nmse
from lassotheory.theory import l1_statistical_dimension, mse_and_active, predict_nmse, soft


def test_soft_threshold_closed_form_matches_monte_carlo():
    rng = np.random.default_rng(0)
    tau, theta, eps = 0.7, 0.9, 0.2
    x0 = (rng.random(2_000_000) < eps) * rng.standard_normal(2_000_000)
    v = x0 + tau * rng.standard_normal(x0.size)
    mse_mc = np.mean((soft(v, theta) - x0) ** 2)
    act_mc = np.mean(np.abs(v) > theta)
    mse, act = mse_and_active(tau, theta, eps)
    assert np.isclose(mse, mse_mc, rtol=5e-3)
    assert np.isclose(act, act_mc, rtol=5e-3)


def test_statistical_dimension_endpoints_and_monotone():
    vals = [l1_statistical_dimension(r) for r in [0.0, 0.05, 0.1, 0.3, 0.6, 1.0]]
    assert vals[0] == 0.0 and vals[-1] == 1.0
    assert all(a < b for a, b in zip(vals, vals[1:]))


def test_theory_matches_simulation_at_one_point():
    rng = np.random.default_rng(1)
    delta, eps, sigma2, lam = 0.5, 0.1, 0.01, 0.1
    sims = [lasso_nmse(1000, delta, eps, sigma2, lam, rng) for _ in range(5)]
    assert abs(np.mean(sims) - predict_nmse(lam, delta, eps, sigma2)) < 0.03
