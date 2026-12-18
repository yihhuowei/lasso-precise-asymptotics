# Exact error of the LASSO in high dimensions: theory vs. simulation

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

For a Gaussian design, the error of the LASSO

$$\hat x=\arg\min_x \tfrac12\|y-Ax\|_2^2+\lambda\|x\|_1,\qquad y=Ax_0+w,$$

does not just obey an upper bound: as $m,n\to\infty$ with $m/n=\delta$ fixed, it converges to a deterministic value. The Convex Gaussian Min-max Theorem (CGMT) (Thrampoulidis, Abbasi & Hassibi 2018) reduces the high-dimensional problem to two scalar equations:

$$\tau^2=\sigma^2+\tfrac1\delta\,\mathbb E\big[(\eta(X_0+\tau Z;\alpha\tau)-X_0)^2\big],\qquad
\lambda=\alpha\tau\Big(1-\tfrac1\delta\,\mathbb P\big(|X_0+\tau Z|>\alpha\tau\big)\Big),$$

where $\eta$ is soft thresholding, and $\tfrac1n\|\hat x-x_0\|^2\to\delta(\tau^2-\sigma^2)$. (The same equations come out of AMP state evolution, Bayati & Montanari 2012.)

This repository solves these equations numerically for a Bernoulli–Gaussian signal and tests them against direct LASSO solves. It checks four things:

1. the predicted error curve over $\lambda$ and the optimal $\lambda^\star$, at three noise levels;
2. how quickly finite problems concentrate around the prediction;
3. whether the prediction still holds for **non-Gaussian** i.i.d. designs (universality);
4. the noiseless limit: the basis-pursuit phase transition predicted by the statistical dimension of the $\ell_1$ descent cone (Amelunxen, Lotz, McCoy & Tropp 2014; Stojnic 2009).

Setup: $\delta=m/n=0.5$; $x_0$ i.i.d. $(1-\epsilon)\delta_0+\epsilon\,\mathcal N(0,1)$ with $\epsilon=0.1$; $A_{ij}\sim\mathcal N(0,1/m)$; noise variance $\sigma^2$. NMSE is $\|\hat x-x_0\|^2$ divided by $\mathbb E\|x_0\|^2=\epsilon n$.

## Results

![theory vs simulation](figures/lasso_theory_vs_simulation.png)

**Left:** lines are the CGMT prediction, dots are mean ± std over 8 LASSO solves with n = 1500, and stars mark the predicted optimal $\lambda^\star$. The prediction tracks the simulations over three decades of $\lambda$ and two decades of noise.

| $\sigma^2$ | predicted $\lambda^\star$ | predicted min NMSE | simulated NMSE at nearest grid $\lambda$ |
|---|---|---|---|
| 0.001 | 0.023 | 0.0080 | 0.0083 ($\lambda$ = 0.019) |
| 0.01 | 0.078 | 0.068 | 0.075 ($\lambda$ = 0.072) |
| 0.1 | 0.380 | 0.366 | 0.400 ($\lambda$ = 0.271) |

**Right:** concentration at $\lambda^\star$, $\sigma^2=0.01$. The spread of a single trial shrinks roughly as $n^{-1/2}$: std 0.071 at n = 100, 0.023 at n = 400, 0.0067 at n = 3200. The mean approaches the prediction 0.0681: 0.082 at n = 100, 0.073 at n = 800, 0.0665 at n = 3200. At n = 1500 the simulated errors at $\sigma^2=0.01$ are 5–10% above the asymptotic curve, a finite-size effect that this panel shows shrinking.

![universality and phase transition](figures/universality_and_phase_transition.png)

**Left: universality.** Gaussian, Rademacher (±1) and sparse (two-thirds zeros, rescaled) designs with the same first two moments all give the same error, within noise, as the Gaussian-design formula. At $\lambda=0.1$: theory 0.070; Gaussian 0.078, Rademacher 0.076, sparse 0.073 (std about 0.01). The CGMT proof itself needs Gaussian $A$. The agreement here is consistent with universality results for i.i.d. designs; it is not a proof of them.

**Right: noiseless phase transition.** Basis pursuit ($\min\|x\|_1$ s.t. $Ax=y$, solved as a linear program) for n = 100, 10 trials per cell. The empirical 50%-success boundary sits on the statistical-dimension curve across the whole range, for example:

| s / n | 0.02 | 0.10 | 0.19 | 0.31 | 0.43 | 0.60 |
|---|---|---|---|---|---|---|
| empirical m/n at 50% success | 0.09 | 0.33 | 0.50 | 0.65 | 0.77 | 0.89 |
| statistical dimension / n | 0.10 | 0.34 | 0.49 | 0.66 | 0.78 | 0.89 |

## Code

```
lassotheory/theory.py      soft-threshold moments (closed form + Gauss-Hermite), fixed point, lambda(alpha) map,
                           l1 statistical dimension
lassotheory/simulate.py    designs, warm-started LASSO paths (scikit-learn), basis pursuit LP (HiGHS)
experiments/run_all.py     all four experiments, figures, results/summary.json (~11 min on a laptop)
tests/test_theory.py       moments vs Monte Carlo, statistical-dimension sanity, theory vs one simulation
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
```

The theory side is parameterised by the threshold ratio $\alpha$ rather than by $\lambda$. For $\alpha>\alpha_{\min}$, the solver iterates the first equation to estimate $\tau^2$. $\lambda(\alpha)$ is then read off the second equation and inverted by interpolation.

## Limitations and next steps

* Only the square loss with an $\ell_1$ penalty and i.i.d. designs are covered. The CGMT framework handles general convex losses and regularisers, such as robust regression with a Huber loss or box-constrained recovery. Adding one of those would test the general $M$-estimator formulas.
* Correlated designs ($A=GΣ^{1/2}$) change the predictions. That would show where i.i.d. theory stops being enough.
* For the phase transition, n = 100 with 10 trials per cell is coarse. A larger n would sharpen the transition width, which is predicted to scale as $O(\sqrt n)$.

## References

1. C. Thrampoulidis, E. Abbasi, B. Hassibi, *Precise error analysis of regularized M-estimators in high dimensions*, IEEE Trans. Inf. Theory 64, 5592–5628 (2018).
2. C. Thrampoulidis, S. Oymak, B. Hassibi, *Regularized linear regression: a precise analysis of the estimation error*, COLT (2015).
3. M. Bayati, A. Montanari, *The LASSO risk for Gaussian matrices*, IEEE Trans. Inf. Theory 58, 1997–2017 (2012).
4. D. Amelunxen, M. Lotz, M. B. McCoy, J. A. Tropp, *Living on the edge: phase transitions in convex programs with random data*, Inf. Inference 3, 224–294 (2014).
5. M. Stojnic, *Various thresholds for ℓ1-optimization in compressed sensing*, arXiv:0907.3666 (2009).
