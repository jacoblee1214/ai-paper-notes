"""Time-distribution comparison on the EXACT Gaussian-mixture velocity field + an ASSUMED error model.  NO training.

Convention (SD3): z_t = (1-t) x0 + t eps, t=0 data, t=1 noise.  Data: 2D 3-component GMM replicated r times (as gmm_toy.py);
the block mean y = (1-t)c + t s eta (s = 1/sqrt(r)) is sufficient, so everything runs in 2D.  All quantities are PER COORDINATE.

  (a) sigma_v^2(t) = E||(eps-x0) - v*||^2 per coordinate = MMSE(c|y)/(2 t^2)  (irreducible), and the variance of the loss estimator per pi.
  (b) error sensitivity: v_hat = v* + amp*bump(t;t0,w)*g(y,t), g = smooth random field (random Fourier features, NOT fitted);
      Delta sliced-W1 of N-step Euler endpoints (N = 1,2,4,8).
  (c) allocation error model (ASSUMPTION): e(y,t) = k * sigma_v(t) * pi(t)^(-p) * g(y,t), p = 1/2 default (k = c/sqrt(N_samples)).
      p = 1/4 and 1 are sensitivity checks.  Under this model the error energy is ~ sigma_v^2/pi^(2p) -- see report text.
  R2: r = 1,4,16, shifted Euler grid t' = a t/(1+(a-1)t): does the optimal alpha scale as sqrt(r) under the error model?

Run single-threaded (OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1): BLAS threading made it ~10x slower.
Writes gmm_time_dist_results.json and ../.scratch/gmm_time_dist.npz (for plot_figures.py).  numpy/scipy only.
"""
import json
import pathlib
import time

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
_trap = getattr(np, "trapezoid", None) or np.trapz
T0 = time.time()

# ------------------------------------------------------------------ GMM (same mixture as gmm_toy.py)
K = 3
ang = 2 * np.pi * np.arange(K) / K + 0.3
MU = np.stack([np.cos(ang), np.sin(ang)], 1)
SC = 1 / np.sqrt((MU ** 2).mean() + 0.25 ** 2)
MU = MU * SC
S2 = (0.25 * SC) ** 2
W = np.ones(K) / K

def sample_c(rng, n):
    k = rng.integers(0, K, n)
    return MU[k] + np.sqrt(S2) * rng.normal(size=(n, 2))

def posterior(y, t, s):
    var = (1 - t) ** 2 * S2 + (t * s) ** 2
    d = y[:, None, :] - (1 - t) * MU[None]
    logp = -0.5 * (d ** 2).sum(-1) / var - np.log(var) + np.log(W)[None]
    logp -= logp.max(1, keepdims=True)
    r = np.exp(logp); r /= r.sum(1, keepdims=True)
    ec_k = MU[None] + ((1 - t) * S2 / var) * d
    ee_k = (t * s ** 2 / var) * d
    return (r[..., None] * ec_k).sum(1), (r[..., None] * ee_k).sum(1)

def u_star(y, t, s):
    ec, ee = posterior(y, t, s)
    return ee - ec

def shift(t, a):
    return a * t / (1 + (a - 1) * t)

# ------------------------------------------------------------------ time distributions (density in t; t=1 is noise)
class Dist:
    def __init__(self, name, pdf, sample):
        self.name, self.pdf, self.sample = name, pdf, sample

def f_mode(u, s):
    return 1 - u - s * (np.cos(np.pi / 2 * u) ** 2 - 1 + u)

def make_dists():
    uu = np.linspace(0, 1, 400001)
    s_m = 1.29
    fm = f_mode(uu, s_m); dm = 1 / np.abs(-1 - s_m * (1 - np.pi / 2 * np.sin(np.pi * uu)))
    o = np.argsort(fm)
    D = {}
    D["uniform"] = Dist("uniform", lambda t: np.ones_like(np.asarray(t, float)), lambda rng, n: rng.uniform(size=n))
    D["logit-normal(0,1)"] = Dist("logit-normal(0,1)",
        lambda t: (lambda tc: np.exp(-np.log(tc / (1 - tc)) ** 2 / 2) / (np.sqrt(2 * np.pi) * tc * (1 - tc)))(np.clip(t, 1e-12, 1 - 1e-12)),
        lambda rng, n: 1 / (1 + np.exp(-rng.normal(size=n))))
    D["mode(1.29)"] = Dist("mode(1.29)", lambda t: np.interp(t, fm[o], dm[o]), lambda rng, n: f_mode(rng.uniform(size=n), s_m))
    D["CosMap"] = Dist("CosMap", lambda t: 2 / (np.pi - 2 * np.pi * t + 2 * np.pi * t ** 2),
                       lambda rng, n: 1 - 1 / (np.tan(np.pi / 2 * rng.uniform(size=n)) + 1))
    # pi0 (Physical Intelligence): paper tau=0 noise, tau=1 data, p(tau)=Beta((s-tau)/s;1.5,1), s=0.999.  t = 1-tau (SD3 convention):
    # x=(s-tau)/s=(t-0.001)/0.999 ~ Beta(1.5,1)  =>  t = 0.001 + 0.999 x.   (pi0 paper App. B and its public code `pi0.py` line 197, checked by a KS test in an earlier analysis)
    D["pi0 Beta(1.5,1)"] = Dist("pi0 Beta(1.5,1)",
        lambda t: np.where((t >= 0.001) & (t <= 1), 1.5 * np.sqrt(np.clip((t - 0.001) / 0.999, 0, None)) / 0.999, 0.0),
        lambda rng, n: 0.001 + 0.999 * rng.uniform(size=n) ** (1 / 1.5))
    return D

DISTS = make_dists()
NAMES = list(DISTS)

# ------------------------------------------------------------------ smooth random error field (random Fourier features, not fitted)
class Field:
    def __init__(self, rng, M=64, ly=0.7, lt=0.15):
        self.W = rng.normal(size=(M, 3)) / np.array([ly, ly, lt])
        self.b = rng.uniform(0, 2 * np.pi, M)
        self.A = rng.normal(size=(2, M))
        self.M = M
    def __call__(self, y, t):
        arg = y @ self.W[:, :2].T + t * self.W[:, 2] + self.b
        return np.sqrt(2 / self.M) * np.cos(arg) @ self.A.T          # unit variance per coordinate

# ------------------------------------------------------------------ sigma_v(t), loss moments
TG = np.linspace(0.005, 0.995, 199)

def loss_moments(s, n=40000, seed=11):
    """E[l|t], E[l^2|t] with l = ||c - E[c|y]||^2/(2t^2) (per-coordinate squared residual of the velocity)."""
    rng = np.random.default_rng(seed)
    c0 = sample_c(rng, n); eta = rng.normal(size=(n, 2))
    m1, m2 = [], []
    for t in TG:
        y = (1 - t) * c0 + t * s * eta
        ec, _ = posterior(y, t, s)
        l = ((c0 - ec) ** 2).sum(1) / (2 * t ** 2)
        m1.append(l.mean()); m2.append((l ** 2).mean())
    return np.array(m1), np.array(m2)

MOM = {r: loss_moments(1 / np.sqrt(r)) for r in (1, 4, 16)}
sigv = {r: np.sqrt(MOM[r][0]) for r in MOM}
print(f"[{time.time()-T0:.0f}s] moments done; sigma_v(r=1) range {sigv[1].min():.3f}-{sigv[1].max():.3f}", flush=True)

out = {"assumptions": {
    "convention": "SD3: t=0 data, t=1 noise; per-coordinate quantities; block-mean (replicated pixel) GMM, exact velocity",
    "error_model": "e(y,t)=k*sigma_v(t)*pi(t)^(-p)*g(y,t); g=unit-variance smooth random Fourier field (64 features, length 0.7 in y, 0.15 in t), coherent over replicated pixels, one field per seed shared by all distributions (paired)",
    "pi_floor_in_amplitude": 0.02, "learned_model": False,
    "pi0_convention": "paper tau=0 noise/tau=1 data, p(tau)=Beta((s-tau)/s;1.5,1), s=0.999; code t=0.001+0.999*Beta(1.5,1) with t=1 noise (pi0 paper App. B, public code `pi0.py` line 197); this file uses t=1-tau",
}}

# ================================================================== (a) conditional variance and loss-estimator variance
A = {}
m1, m2 = MOM[1]
for nm in NAMES:
    pi = DISTS[nm].pdf(TG).astype(float)
    Z = _trap(pi, TG)                                     # mass on [0.005, 0.995] (should be ~1)
    pin = pi / Z
    L = _trap(pin * m1, TG)                               # irreducible loss floor under pi (per coordinate)
    EL2 = _trap(pin * m2, TG)
    var_unw = EL2 - L ** 2                                # per-sample variance of the (unweighted) loss estimator
    pi_g = np.maximum(pin, 1e-12)
    L_unif = _trap(m1, TG)                                # = integral of sigma_v^2 dt (the uniform-weighted objective)
    is_second = _trap(m2 / pi_g, TG)                      # IS estimator of the uniform objective, second moment (truncated to grid)
    A[nm] = {"mass_on_grid": float(Z), "loss_floor_per_coord": float(L), "per_sample_var": float(var_unw),
             "per_sample_sd": float(np.sqrt(var_unw)), "rel_sd": float(np.sqrt(var_unw) / L),
             "ess_ratio_vs_uniform_(var_ratio)": None, "IS_var_of_uniform_objective_truncated": float(is_second - L_unif ** 2),
             "pi_min_on_grid": float(pin.min())}
vu = A["uniform"]["per_sample_var"]
for nm in NAMES:
    A[nm]["ess_ratio_vs_uniform_(var_ratio)"] = float(A[nm]["per_sample_var"] / vu)
A["_sigma_v_r1"] = {"t": TG[::20].tolist(), "sigma_v": sigv[1][::20].tolist(), "sigma_v_peak_t": float(TG[np.argmax(sigv[1])]),
                    "sigma_v_peak": float(sigv[1].max()), "sigma_v_min": float(sigv[1].min())}
out["a_conditional_variance"] = A
print(f"[{time.time()-T0:.0f}s] (a) done", {k: round(v["loss_floor_per_coord"], 4) for k, v in A.items() if not k.startswith('_')}, flush=True)

# ================================================================== common sampling machinery
NS = 4000
rng0 = np.random.default_rng(2024)
DATA = sample_c(rng0, 60000)
DIRS = rng0.normal(size=(32, 2)); DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)
QL = (np.arange(NS) + 0.5) / NS
DQ = np.stack([np.quantile(DATA @ v, QL) for v in DIRS], 1)             # (NS, 32)

def sw1(gen):
    return float(np.abs(np.sort(gen @ DIRS.T, axis=0) - DQ).mean())

def euler(eta, s, nodes, field=None, amp_fn=None):
    y = s * eta
    for i in range(len(nodes) - 1):
        t = nodes[i]
        v = u_star(y, t, s)
        if field is not None:
            v = v + amp_fn(t) * field(y, t)
        y = y + (nodes[i + 1] - nodes[i]) * v
    return y

def sig_at(t, r):
    return np.interp(t, TG, sigv[r])

SEEDS = list(range(10))
NSTEP = [1, 2, 4, 8]

def seed_stuff(sd):
    rng = np.random.default_rng(1000 + sd)
    return rng.normal(size=(NS, 2)), Field(rng)

# ================================================================== (b) error-sensitivity curve (r=1)
t0s = np.round(np.arange(0.05, 0.96, 0.1), 2)
WB = 0.05
AMPS = [0.5, 1.0]
B = {"t0": t0s.tolist(), "bump_width": WB, "amps": AMPS, "delta_sw1": {}, "exact_sw1": {}}
for N in NSTEP:
    nodes = np.linspace(1, 0, N + 1)
    ex = []; dl = {a: np.zeros((len(SEEDS), len(t0s))) for a in AMPS}
    for si, sd in enumerate(SEEDS):
        eta, fld = seed_stuff(sd)
        e0 = sw1(euler(eta, 1.0, nodes)); ex.append(e0)
        for a in AMPS:
            for j, t0 in enumerate(t0s):
                amp_fn = lambda t, t0=t0, a=a: a * np.exp(-(t - t0) ** 2 / (2 * WB ** 2))
                dl[a][si, j] = sw1(euler(eta, 1.0, nodes, fld, amp_fn)) - e0
    B["exact_sw1"][str(N)] = {"mean": float(np.mean(ex)), "sd": float(np.std(ex, ddof=1))}
    B["delta_sw1"][str(N)] = {str(a): {"mean": dl[a].mean(0).tolist(), "sd": dl[a].std(0, ddof=1).tolist(),
                                       "ci95_halfwidth": (stats.t.ppf(0.975, len(SEEDS) - 1) * dl[a].std(0, ddof=1) / np.sqrt(len(SEEDS))).tolist()}
                              for a in AMPS}
    B["delta_sw1"][str(N)]["linearity_ratio_amp1.0_over_0.5_(sum over t0)"] = float(dl[1.0].mean(0).sum() / dl[0.5].mean(0).sum())
print(f"[{time.time()-T0:.0f}s] (b) done", flush=True)
out["b_sensitivity"] = B
sens = {N: np.array(B["delta_sw1"][str(N)]["1.0"]["mean"]) / 1.0 for N in NSTEP}   # per unit amplitude

# ================================================================== (c) allocation error model
def smooth_pdf(f, w, n=2001):
    """pi convolved with a Gaussian of width w (reflecting boundary): 'a network shares statistical strength over nearby t'."""
    g = np.linspace(0, 1, n); h = g[1] - g[0]
    v = f(g); pad = int(4 * w / h)
    vp = np.pad(v, pad, mode="reflect")
    ker = np.exp(-0.5 * (np.arange(-pad, pad + 1) * h / w) ** 2); ker /= ker.sum()
    sm = np.convolve(vp, ker, mode="valid")
    return lambda t: np.interp(t, g, sm)

def amp_model(nm, k, p, r=1, pi_fn=None, floor=0.02, sw=0.0):
    f = (pi_fn or DISTS[nm].pdf)
    if sw > 0: f = smooth_pdf(f, sw)
    return lambda t: k * sig_at(t, r) * np.maximum(f(t), floor) ** (-p)

KS = [0.05, 0.1, 0.2]
PS = [0.5, 0.25, 1.0]
SETTINGS = [(p, k, 0.02, 0.0) for p in PS for k in KS] + [(0.5, 0.1, 0.1, 0.0), (0.5, 0.1, 0.005, 0.0), (0.5, 0.4, 0.02, 0.0),
                                                       (0.5, 0.2, 0.02, 0.05), (0.5, 0.2, 0.02, 0.1), (0.5, 0.4, 0.02, 0.1)]   # (p, k, pi floor, smoothing width)
C = {}
raw = {}   # raw[(p,k,N)][nm] -> delta array over seeds
for N in NSTEP:
    nodes = np.linspace(1, 0, N + 1)
    for si, sd in enumerate(SEEDS):
        eta, fld = seed_stuff(sd)
        e0 = sw1(euler(eta, 1.0, nodes))
        for (p, k, fl, sm_) in SETTINGS:
            for nm in NAMES:
                g = sw1(euler(eta, 1.0, nodes, fld, amp_model(nm, k, p, floor=fl, sw=sm_))) - e0
                raw.setdefault((p, k, fl, sm_, N), {}).setdefault(nm, []).append(g)
print(f"[{time.time()-T0:.0f}s] (c) sampling done", flush=True)

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1, run)
    return adj

def boot_ci(x, nb=2000, seed=5):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(nb)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

PAIRS = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
for (p, k, fl, sm_) in SETTINGS:
    if True:
        key = f"p={p},k={k}" + ("" if fl == 0.02 else f",floor={fl}") + ("" if sm_ == 0 else f",smooth={sm_}")
        rec = {"N": {}}
        for N in NSTEP:
            d = {nm: np.array(raw[(p, k, fl, sm_, N)][nm]) for nm in NAMES}
            means = {nm: float(d[nm].mean()) for nm in NAMES}
            order = sorted(NAMES, key=lambda x: means[x])
            ranks = {nm: order.index(nm) + 1 for nm in NAMES}
            tests = []
            for a, b in PAIRS:
                diff = d[a] - d[b]
                tt = stats.ttest_rel(d[a], d[b])
                tests.append({"a": a, "b": b, "mean_diff_a_minus_b": float(diff.mean()), "p_raw": float(tt.pvalue)})
            adj = holm([t["p_raw"] for t in tests])
            for t, ad in zip(tests, adj): t["p_holm_within_N"] = float(ad)
            rec["N"][str(N)] = {"mean_delta_sw1": means, "ci95": {nm: boot_ci(d[nm]) for nm in NAMES}, "sd": {nm: float(d[nm].std(ddof=1)) for nm in NAMES},
                                "rank": ranks, "order": order, "tests": tests}
        rec["mean_rank_N2_4_8"] = {nm: float(np.mean([rec["N"][str(N)]["rank"][nm] for N in (2, 4, 8)])) for nm in NAMES}
        C[key] = rec
out["c_allocation_model"] = C
# Holm over ALL N x pairs for the headline setting
def headline(key):
    allt = [(N, t) for N in NSTEP for t in C[key]["N"][str(N)]["tests"]]
    adj = holm([t["p_raw"] for _, t in allt])
    for (N, t), ad in zip(allt, adj): t["p_holm_all_N"] = float(ad)
for key in C: headline(key)

# paper Table 1 ranks (03 sec 1.4): lognorm(0,1) 1.54, mode(1.29) 2.75, cosmap 4.13, rf uniform 5.67
PAPER = {"logit-normal(0,1)": 1.54, "mode(1.29)": 2.75, "CosMap": 4.13, "uniform": 5.67}
cmp_ = {}
for key in C:
    cmp_[key] = {}
    for N in NSTEP:
        mine = [C[key]["N"][str(N)]["mean_delta_sw1"][nm] for nm in PAPER]
        rho, pv = stats.spearmanr(list(PAPER.values()), mine)
        cmp_[key][str(N)] = {"spearman_rho_4_shared": float(rho), "p": float(pv)}
    mr = [C[key]["mean_rank_N2_4_8"][nm] for nm in PAPER]
    rho, pv = stats.spearmanr(list(PAPER.values()), mr)
    cmp_[key]["mean_rank_N2_4_8"] = {"spearman_rho_4_shared": float(rho), "p": float(pv)}
out["c_vs_paper_table1"] = {"paper_mean_rank": PAPER, "by_setting": cmp_}

# (b) -> (c) prediction: independent bins add in quadrature; compare with measured for p=0.5, k=0.1
pred = {}
for N in NSTEP:
    row = {}
    for nm in NAMES:
        a_j = np.array([amp_model(nm, 0.1, 0.5)(t) for t in t0s])
        row[nm] = float(np.sqrt(np.sum((sens[N] * a_j) ** 2)))
    meas = [C["p=0.5,k=0.1"]["N"][str(N)]["mean_delta_sw1"][nm] for nm in NAMES]
    rho = stats.spearmanr([row[nm] for nm in NAMES], meas)
    pred[str(N)] = {"pred_quadrature": row, "spearman_pred_vs_measured": float(rho.statistic), "p": float(rho.pvalue)}
out["b_predicts_c"] = pred
print(f"[{time.time()-T0:.0f}s] (c) stats done", flush=True)

# ================================================================== R2: optimal alpha vs sqrt(r)
ALPHAS = np.array([0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.6, 8, 11, 16])
SEEDS_R2 = SEEDS
RS = [1, 4, 16]
NR2 = [4, 8]
K_R2 = 0.1

def shifted_pdf(base, a):
    def f(t):
        u = t / (a - (a - 1) * t)
        return base(np.clip(u, 1e-9, 1 - 1e-9)) / (a / (1 + (a - 1) * u) ** 2)
    return f

def argmin_logparab(curve):
    i = int(np.argmin(curve)); i = min(max(i, 1), len(ALPHAS) - 2)
    x = np.log(ALPHAS[i - 1:i + 2]); y = curve[i - 1:i + 2]
    c = np.polyfit(x, y, 2)
    if c[0] <= 0: return float(ALPHAS[int(np.argmin(curve))])
    return float(np.exp(np.clip(-c[1] / (2 * c[0]), x[0], x[-1])))

R2 = {"alphas": ALPHAS.tolist(), "k": K_R2, "variants": {}}
variants = {"exact_field": None, "unshifted_training_uniform_pi": "uni", "matched_shift_uniform_base": "match_uni", "matched_shift_logit-normal_base": "match_ln"}
curves = {}   # variant -> (N, r) -> array(seeds, alphas) of total SW1
for vn, mode in variants.items():
    for N in NR2:
        for r in RS:
            s = 1 / np.sqrt(r); res = np.zeros((len(SEEDS_R2), len(ALPHAS)))
            for si, sd in enumerate(SEEDS_R2):
                eta, fld = seed_stuff(sd)
                for ai, a in enumerate(ALPHAS):
                    nodes = shift(np.linspace(1, 0, N + 1), a)
                    if mode is None:
                        res[si, ai] = sw1(euler(eta, s, nodes))
                    else:
                        if mode == "uni": pf = DISTS["uniform"].pdf
                        elif mode == "match_uni": pf = shifted_pdf(DISTS["uniform"].pdf, a)
                        else: pf = shifted_pdf(DISTS["logit-normal(0,1)"].pdf, a)
                        amp = lambda t, pf=pf, r=r: K_R2 * sig_at(t, r) * np.maximum(pf(t), 0.02) ** (-0.5)
                        res[si, ai] = sw1(euler(eta, s, nodes, fld, amp))
            curves[(vn, N, r)] = res
rng_b = np.random.default_rng(77)
for vn in variants:
    R2["variants"][vn] = {}
    for N in NR2:
        rec = {"curve_mean": {}, "alpha_star": {}, "alpha_star_ci95": {}, "alpha_star_over_sqrt_r": {}}
        boots = {r: [] for r in RS}
        for r in RS:
            res = curves[(vn, N, r)]
            rec["curve_mean"][str(r)] = res.mean(0).tolist()
            rec["alpha_star"][str(r)] = argmin_logparab(res.mean(0))
            for _ in range(500):
                idx = rng_b.integers(0, len(SEEDS_R2), len(SEEDS_R2))
                boots[r].append(argmin_logparab(res[idx].mean(0)))
            rec["alpha_star_ci95"][str(r)] = [float(np.percentile(boots[r], 2.5)), float(np.percentile(boots[r], 97.5))]
            rec["alpha_star_over_sqrt_r"][str(r)] = rec["alpha_star"][str(r)] / np.sqrt(r)
        sl = [np.polyfit(np.log(RS), np.log([boots[r][b] for r in RS]), 1)[0] for b in range(500)]
        rec["slope_log_alpha_vs_log_r"] = float(np.polyfit(np.log(RS), np.log([rec["alpha_star"][str(r)] for r in RS]), 1)[0])
        rec["slope_ci95"] = [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))]
        # excess of the sqrt(r)-rule: SW1 at alpha=sqrt(r) (nearest grid) relative to the best grid value
        rec["excess_at_sqrt_r_pct"] = {}
        for r in RS:
            m = curves[(vn, N, r)].mean(0); j = int(np.argmin(np.abs(np.log(ALPHAS) - np.log(np.sqrt(r)))))
            rec["excess_at_sqrt_r_pct"][str(r)] = float(100 * (m[j] / m.min() - 1))
        R2["variants"][vn][str(N)] = rec
out["R2_alpha_scaling"] = R2
print(f"[{time.time()-T0:.0f}s] R2 done", flush=True)

# ------------------------------------------------------------------ self-checks (assertions)
for nm in NAMES:
    assert abs(A[nm]["mass_on_grid"] - 1) < 0.011, (nm, A[nm]["mass_on_grid"])   # grid [0.005,0.995]: uniform loses 0.01
# exact-field symmetry E(r,a)=E(1,a/sqrt r) at one grid point (same eta)
eta, _ = seed_stuff(0)
e_a = sw1(euler(eta, 0.5, shift(np.linspace(1, 0, 9), 2.0)))
e_b = sw1(euler(eta, 1.0, shift(np.linspace(1, 0, 9), 1.0)))
out["selfcheck"] = {"sw1_E(r=4,a=2)_vs_E(r=1,a=1)_same_eta": [e_a, e_b],
                    "note": "03 sec 3.4 symmetry is stated for RMS vs the exact ODE solution; endpoint sliced-W1 equality is not asserted"}

(HERE / "gmm_time_dist_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
(HERE.parent / ".scratch").mkdir(exist_ok=True)
np.savez(HERE.parent / ".scratch" / "gmm_time_dist.npz", tg=TG, sigv1=sigv[1], sigv4=sigv[4], sigv16=sigv[16], m2_1=MOM[1][1], t0=t0s,
         **{f"sens_N{N}": sens[N] for N in NSTEP})
print("total", round(time.time() - T0), "s")
