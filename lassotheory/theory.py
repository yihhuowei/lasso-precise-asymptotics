"""Asymptotic predictions for the LASSO under a Gaussian design.

Model: y = A x0 + w, A in R^{m x n} with iid N(0, 1/m) entries, w ~ N(0, sigma^2 I_m),
x0 iid from the Bernoulli-Gaussian prior  (1-eps) delta_0 + eps N(0, 1),  delta = m/n.
LASSO: x_hat = argmin 0.5 ||y - A x||^2 + lam ||x||_1.

As m, n -> infinity with delta fixed, x_hat behaves coordinate-wise like soft
thresholding of x0 + tau Z with threshold alpha*tau, where (tau, alpha) solve

    tau^2 = sigma^2 + (1/delta) E[(eta(X0 + tau Z; alpha tau) - X0)^2]          (1)
    lam   = alpha tau (1 - (1/delta) P(|X0 + tau Z| > alpha tau))               (2)

and  (1/n)||x_hat - x0||^2 -> E[(eta(X0 + tau Z; alpha tau) - X0)^2] = delta (tau^2 - sigma^2).

These equations come out of the Convex Gaussian Min-max Theorem (Thrampoulidis, Abbasi &
Hassibi, IEEE Trans. IT 2018) and coincide with the AMP state-evolution characterization
(Bayati & Montanari, IEEE Trans. IT 2012).

Expectations are computed with Gauss-Hermite quadrature. For the Gaussian part of the prior
we condition on W = X0 + tau Z ~ N(0, 1 + tau^2), where X0 | W is Gaussian with mean
W / (1 + tau^2) and variance tau^2 / (1 + tau^2).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(201)
_GH_W = _GH_W / _GH_W.sum()  # E[f(Z)] ~= sum w_i f(x_i), Z ~ N(0,1)


def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def _noise_risk(t):
    """Mean squared soft threshold of a standard normal at threshold t."""
    return 2 * ((1 + t**2) * norm.sf(t) - t * norm.pdf(t))


def mse_and_active(tau, theta, eps):
    """E[(eta(X0 + tau Z; theta) - X0)^2] and P(|X0 + tau Z| > theta) under Bernoulli-Gaussian."""
    # X0 = 0 part: closed form for soft thresholding of N(0, tau^2)
    t = theta / tau
    mse0 = tau**2 * _noise_risk(t)
    act0 = 2 * norm.sf(t)
    # X0 ~ N(0,1) part via conditioning on W
    s2 = 1 + tau**2
    W = np.sqrt(s2) * _GH_X
    cond = (soft(W, theta) - W / s2) ** 2 + tau**2 / s2
    mse1 = np.sum(_GH_W * cond)
    act1 = 2 * norm.sf(theta / np.sqrt(s2))
    return (1 - eps) * mse0 + eps * mse1, (1 - eps) * act0 + eps * act1


def fixed_point(alpha, delta, eps, sigma2, iters=2000, tol=1e-12):
    """Solve (1) for tau^2 at fixed alpha. Returns nan if the iteration diverges."""
    tau2 = sigma2 + eps / delta + 1.0
    for _ in range(iters):
        mse, _ = mse_and_active(np.sqrt(tau2), alpha * np.sqrt(tau2), eps)
        new = sigma2 + mse / delta
        if not np.isfinite(new) or new > 1e6:
            return np.nan
        if abs(new - tau2) < tol * max(1.0, tau2):
            return new
        tau2 = new
    return tau2


def alpha_min(delta, eps):
    """Lower boundary for finite state evolution at positive noise variance.

    As tau grows, X0/tau vanishes and MSE/tau**2 tends to the pure-noise
    risk. Keep eps in the public signature for existing callers.
    """
    if not delta > 0:
        raise ValueError("delta must be positive")
    if delta >= 1:
        return 0.0
    return brentq(lambda a: _noise_risk(a) - delta, 0.0, 10.0)


def lasso_curve(delta, eps, sigma2, alphas=None):
    """Return arrays (lam, nmse, tau, alpha) along the alpha parametrisation."""
    if alphas is None:
        alphas = np.linspace(alpha_min(delta, eps) + 1e-3, 5.0, 400)
    lam, nmse, taus = [], [], []
    for a in alphas:
        tau2 = fixed_point(a, delta, eps, sigma2)
        tau = np.sqrt(tau2)
        mse, act = mse_and_active(tau, a * tau, eps)
        lam.append(a * tau * (1 - act / delta))
        nmse.append(mse / eps)  # normalised by E||x0||^2 / n = eps
        taus.append(tau)
    lam, nmse = np.array(lam), np.array(nmse)
    keep = lam > 0
    return lam[keep], nmse[keep], np.array(taus)[keep], np.asarray(alphas)[keep]


def predict_nmse(lam_values, delta, eps, sigma2):
    lam, nmse, _, _ = lasso_curve(delta, eps, sigma2)
    order = np.argsort(lam)
    return np.interp(lam_values, lam[order], nmse[order])


def l1_statistical_dimension(rho):
    """Normalised statistical dimension of the l1 descent cone at a rho*n-sparse point
    (Amelunxen, Lotz, McCoy & Tropp 2014; Stojnic 2009). Basis pursuit succeeds w.h.p.
    when m/n exceeds this value and fails when m/n is below it."""
    if rho <= 0:
        return 0.0
    if rho >= 1:
        return 1.0

    def J(t):
        return rho * (1 + t**2) + (1 - rho) * _noise_risk(t)

    return float(minimize_scalar(J, bounds=(0, 10), method="bounded").fun)
