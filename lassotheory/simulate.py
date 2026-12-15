"""Monte Carlo experiments that the theory is compared against."""
import numpy as np
from scipy.optimize import linprog
from sklearn.linear_model import Lasso


def bernoulli_gaussian(n, eps, rng):
    return (rng.random(n) < eps) * rng.standard_normal(n)


def design(m, n, rng, kind="gaussian"):
    if kind == "gaussian":
        return rng.standard_normal((m, n)) / np.sqrt(m)
    if kind == "rademacher":
        return rng.choice([-1.0, 1.0], size=(m, n)) / np.sqrt(m)
    if kind == "sparse":  # entries are 0 w.p. 2/3, else +-sqrt(3); still mean 0, variance 1
        return rng.choice([-np.sqrt(3), 0.0, 0.0, 0.0, 0.0, np.sqrt(3)], size=(m, n)) / np.sqrt(m)
    raise ValueError(kind)


def lasso_nmse(n, delta, eps, sigma2, lam, rng, kind="gaussian"):
    m = int(round(delta * n))
    A = design(m, n, rng, kind)
    x0 = bernoulli_gaussian(n, eps, rng)
    y = A @ x0 + np.sqrt(sigma2) * rng.standard_normal(m)
    # sklearn minimises (1/2m)||y - Ax||^2 + a ||x||_1, so a = lam / m
    est = Lasso(alpha=lam / m, fit_intercept=False, tol=1e-8, max_iter=100_000)
    xh = est.fit(A, y).coef_
    return float(np.sum((xh - x0) ** 2) / (n * eps))


def basis_pursuit_success(n, m, s, rng, tol=1e-4):
    """Solve min ||x||_1 s.t. Ax = y as an LP in (u, v) >= 0, x = u - v."""
    A = rng.standard_normal((m, n))
    x0 = np.zeros(n)
    idx = rng.choice(n, s, replace=False)
    x0[idx] = rng.standard_normal(s)
    y = A @ x0
    res = linprog(np.ones(2 * n), A_eq=np.hstack([A, -A]), b_eq=y, bounds=(0, None), method="highs")
    if res.status != 0:
        return False
    x = res.x[:n] - res.x[n:]
    return bool(np.linalg.norm(x - x0) <= tol * max(1.0, np.linalg.norm(x0)))


def lasso_path_nmse(n, delta, eps, sigma2, lams, rng, kind="gaussian"):
    """NMSE for one random problem instance at every lam, solved from the largest lam down
    with warm starts (much faster than independent solves when lam is small)."""
    m = int(round(delta * n))
    A = design(m, n, rng, kind)
    x0 = bernoulli_gaussian(n, eps, rng)
    y = A @ x0 + np.sqrt(sigma2) * rng.standard_normal(m)
    est = Lasso(alpha=1.0, fit_intercept=False, tol=1e-8, max_iter=50_000, warm_start=True)
    out = {}
    for lam in sorted(lams, reverse=True):
        est.set_params(alpha=lam / m)
        xh = est.fit(A, y).coef_
        out[lam] = float(np.sum((xh - x0) ** 2) / (n * eps))
    return [out[l] for l in lams]
