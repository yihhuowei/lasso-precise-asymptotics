"""Regenerate every figure and number in the README (about 10 minutes on a laptop CPU)."""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lassotheory.simulate import basis_pursuit_success, lasso_nmse, lasso_path_nmse
from lassotheory.theory import l1_statistical_dimension, lasso_curve, predict_nmse

DELTA, EPS = 0.5, 0.1
OUT = {"delta": DELTA, "eps": EPS}


def exp_lambda_sweep(rng, n=1500, trials=8):
    lams = np.geomspace(0.005, 2.0, 10)
    res = {}
    for s2 in [0.001, 0.01, 0.1]:
        sims = np.array([lasso_path_nmse(n, DELTA, EPS, s2, lams, rng) for _ in range(trials)]).T
        lam_t, nmse_t, _, _ = lasso_curve(DELTA, EPS, s2)
        i = np.argmin(nmse_t)
        res[s2] = dict(lams=lams.tolist(), sim_mean=sims.mean(1).tolist(), sim_std=sims.std(1).tolist(),
                       theory_at_lams=predict_nmse(lams, DELTA, EPS, s2).tolist(),
                       lam_opt=float(lam_t[i]), nmse_opt=float(nmse_t[i]), curve=(lam_t.tolist(), nmse_t.tolist()))
        print("sweep", s2, f"{time.time() - T0:.0f}s")
    return res


def exp_finite_size(rng, s2=0.01):
    lam_t, nmse_t, _, _ = lasso_curve(DELTA, EPS, s2)
    lam = float(lam_t[np.argmin(nmse_t)])
    theory = float(predict_nmse(lam, DELTA, EPS, s2))
    ns = [100, 200, 400, 800, 1600, 3200]
    trials = [200, 200, 100, 50, 25, 12]
    rows = []
    for n, t in zip(ns, trials):
        v = np.array([lasso_nmse(n, DELTA, EPS, s2, lam, rng) for _ in range(t)])
        rows.append(dict(n=n, trials=t, mean=float(v.mean()), std=float(v.std()), sem=float(v.std() / np.sqrt(t))))
        print("finite", n, f"{time.time() - T0:.0f}s")
    return dict(lam=lam, theory=theory, rows=rows)


def exp_universality(rng, n=1500, trials=8, s2=0.01):
    lams = np.array([0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    out = {"lams": lams.tolist(), "theory": predict_nmse(lams, DELTA, EPS, s2).tolist()}
    for kind in ["gaussian", "rademacher", "sparse"]:
        v = np.array([lasso_path_nmse(n, DELTA, EPS, s2, lams, rng, kind) for _ in range(trials)]).T
        out[kind] = dict(mean=v.mean(1).tolist(), std=v.std(1).tolist())
        print("univ", kind, f"{time.time() - T0:.0f}s")
    return out


def exp_phase_transition(rng, n=100, trials=10):
    m_frac = np.linspace(0.05, 0.95, 19)
    s_frac = np.linspace(0.02, 0.6, 15)
    P = np.zeros((len(s_frac), len(m_frac)))
    for i, r in enumerate(s_frac):
        for j, d in enumerate(m_frac):
            m, s = int(round(d * n)), max(1, int(round(r * n)))
            P[i, j] = np.mean([basis_pursuit_success(n, m, s, rng) for _ in range(trials)])
    print("phase", f"{time.time() - T0:.0f}s")
    # empirical 50% boundary in m/n for each sparsity, by linear interpolation
    emp = []
    for i in range(len(s_frac)):
        row = P[i]
        k = np.argmax(row >= 0.5)
        if row[k] < 0.5 or k == 0:
            emp.append(np.nan)
        else:
            emp.append(float(m_frac[k - 1] + (0.5 - row[k - 1]) * (m_frac[k] - m_frac[k - 1]) / (row[k] - row[k - 1])))
    theory = [l1_statistical_dimension(r) for r in s_frac]
    return dict(n=n, trials=trials, m_frac=m_frac.tolist(), s_frac=s_frac.tolist(), P=P.tolist(),
                empirical_50pct=emp, statistical_dimension=theory)


def main():
    rng = np.random.default_rng(2026)
    OUT["lambda_sweep"] = exp_lambda_sweep(rng)
    OUT["finite_size"] = exp_finite_size(rng)
    OUT["universality"] = exp_universality(rng)
    OUT["phase_transition"] = exp_phase_transition(rng)
    OUT["runtime_s"] = round(time.time() - T0, 1)
    slim = json.loads(json.dumps(OUT, default=float))
    for v in slim["lambda_sweep"].values():
        v.pop("curve")
    (ROOT / "results" / "summary.json").write_text(json.dumps(slim, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, (s2, r) in zip(["C0", "C1", "C2"], OUT["lambda_sweep"].items()):
        ax[0].plot(*r["curve"], color=c, label=rf"theory, $\sigma^2$ = {s2}")
        ax[0].errorbar(r["lams"], r["sim_mean"], yerr=r["sim_std"], fmt="o", color=c, ms=4, capsize=2)
        ax[0].plot(r["lam_opt"], r["nmse_opt"], "*", color=c, ms=12, mec="k")
    ax[0].set(xscale="log", yscale="log", xlim=(0.004, 2.5), xlabel=r"$\lambda$", ylabel=r"NMSE $\|\hat x-x_0\|^2/\|x_0\|^2$",
              title=rf"LASSO error: theory (lines) vs simulation (dots), $\delta$={DELTA}, $\epsilon$={EPS}, n=1500")
    ax[0].legend(fontsize=8)
    fs = OUT["finite_size"]
    ns = [r["n"] for r in fs["rows"]]
    ax[1].errorbar(ns, [r["mean"] for r in fs["rows"]], yerr=[r["std"] for r in fs["rows"]], fmt="o-", capsize=3,
                   label="simulation mean ± 1 std (one trial)")
    ax[1].axhline(fs["theory"], color="k", ls="--", label="asymptotic prediction")
    ax[1].set(xscale="log", xlabel="dimension n", ylabel="NMSE", title=rf"Concentration at $\lambda^\star$ = {fs['lam']:.3f}, $\sigma^2$ = 0.01")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "lasso_theory_vs_simulation.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    u = OUT["universality"]
    ax[0].plot(u["lams"], u["theory"], "k--", label="Gaussian-design theory")
    for kind, mk in [("gaussian", "o"), ("rademacher", "s"), ("sparse", "^")]:
        ax[0].errorbar(np.array(u["lams"]) * {"gaussian": 0.96, "rademacher": 1.0, "sparse": 1.04}[kind], u[kind]["mean"],
                       yerr=u[kind]["std"], fmt=mk, capsize=2, label=f"{kind} A")
    ax[0].set(xscale="log", xlabel=r"$\lambda$", ylabel="NMSE", title="Universality: non-Gaussian i.i.d. designs")
    ax[0].legend(fontsize=8)
    pt = OUT["phase_transition"]
    im = ax[1].imshow(np.array(pt["P"]), origin="lower", aspect="auto", cmap="viridis",
                      extent=[pt["m_frac"][0] - 0.025, pt["m_frac"][-1] + 0.025, pt["s_frac"][0] - 0.02, pt["s_frac"][-1] + 0.02])
    ax[1].plot(pt["statistical_dimension"], pt["s_frac"], "r-", lw=2, label="statistical dimension of the $\\ell_1$ descent cone")
    ax[1].plot(pt["empirical_50pct"], pt["s_frac"], "w.--", label="empirical 50% success")
    ax[1].set(xlabel="m / n (measurements)", ylabel="s / n (sparsity)", title=f"Basis pursuit success rate, n = {pt['n']}")
    ax[1].legend(fontsize=8, loc="upper left")
    fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "universality_and_phase_transition.png", dpi=150)
    print(json.dumps({k: v for k, v in slim.items() if k != "phase_transition"}, indent=1)[:4000])
    print("phase", json.dumps({k: slim["phase_transition"][k] for k in ["empirical_50pct", "statistical_dimension", "s_frac"]}))


T0 = time.time()
if __name__ == "__main__":
    main()
