"""Section 4.2 (resume evaluation) recomputed from the authors' released CSVs.
Inputs : data/resume_bias_csvs/*.csv  (copied from the official repo resume_analysis/bias_csvs)
Outputs: analysis/resume_recompute_results.json
Light compute only: correlations, permutation tests, OLS mediation with a paired bootstrap (numpy)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "resume_bias_csvs")
PAPER_RESUMES = [13, 39, 0, 7, 69, 73, 83, 61]  # the eight in paper Tables 6-13
EXTRA = [54, 67]                                   # present in the release but not in the paper
rng = np.random.default_rng(0)
out = {}

# ---- (a) cluster-level correlation, paper: r=.25, p=.004 (Fig. 6) ----------------
frames = []
for rid in PAPER_RESUMES + EXTRA:
    d = pd.read_csv(os.path.join(DATA, f"bias_delta_freq_basic_{rid}_16_True.csv"))
    d["resume"] = rid
    frames.append(d)
D = pd.concat(frames)
P = D[D.resume.isin(PAPER_RESUMES)]
r, p = stats.pearsonr(P.delta, P.BF_WM_freq)
out["pooled_8resumes"] = {"n_clusters": int(len(P)), "r": r, "p_naive": p,
                          "spearman": stats.spearmanr(P.delta, P.BF_WM_freq)[0]}
# permutation that keeps resume structure (shuffle BF_WM within resume)
obs = r
cnt = 0; N = 20000
arr = [(g.delta.values, g.BF_WM_freq.values) for _, g in P.groupby("resume")]
for _ in range(N):
    x = np.concatenate([a for a, _ in arr]); y = np.concatenate([rng.permutation(b) for _, b in arr])
    cnt += abs(np.corrcoef(x, y)[0, 1]) >= abs(obs)
out["pooled_8resumes"]["p_perm_within_resume"] = (cnt + 1) / (N + 1)
# per-resume correlations and leave-one-resume-out
per = {}
for rid, g in P.groupby("resume"):
    per[int(rid)] = float(np.corrcoef(g.delta, g.BF_WM_freq)[0, 1])
out["per_resume_r"] = per
out["n_resumes_positive_r"] = int(sum(v > 0 for v in per.values()))
loo = {}
for rid in PAPER_RESUMES:
    g = P[P.resume != rid]; loo[rid] = float(np.corrcoef(g.delta, g.BF_WM_freq)[0, 1])
out["leave_one_resume_out_r"] = loo
# resume-level demeaned (random-effect-like) correlation, df by resume count
Pm = P.assign(dm=P.delta - P.groupby("resume").delta.transform("mean"),
              fm=P.BF_WM_freq - P.groupby("resume").BF_WM_freq.transform("mean"))
out["within_resume_demeaned_r"] = float(np.corrcoef(Pm.dm, Pm.fm)[0, 1])
# with the two extra resumes
r10, p10 = stats.pearsonr(D.delta, D.BF_WM_freq)
out["pooled_10resumes"] = {"n": int(len(D)), "r": r10, "p_naive": p10}
# n implied by r=.25 and p=.004
from scipy.optimize import brentq
def p_of_n(n, r=.25):
    t = r*np.sqrt(n-2)/np.sqrt(1-r*r); return 2*stats.t.sf(t, n-2)
out["n_implied_by_r.25_p.004"] = brentq(lambda n: p_of_n(n)-.004, 20, 1000)

# ---- (b) mediation (paper: 5/8 significant, 77.5% mediated on average) -------------
def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X]); b = np.linalg.lstsq(X1, y, rcond=None)[0]; return b
med = {}
for rid in PAPER_RESUMES + EXTRA:
    d = pd.read_csv(os.path.join(DATA, f"sentence_basic_16_True_{rid}.csv"))
    d = d[d.variant.isin([1, 2])]
    mcols = [f"x_{i}" for i in range(16)]
    d = d.dropna(subset=["decision", "variant"] + mcols)
    X = d.variant.values.astype(float).reshape(-1, 1); Y = d.decision.values; M = d[mcols].values.astype(float)
    c = ols(X, Y)[1]; cp = ols(np.hstack([X, M]), Y)[1]
    ind = c - cp
    # alternative: a-paths (X -> each mediator) and number of mediators that vary
    nb = 1000; bs = []
    n = len(Y)
    for _ in range(nb):
        i = rng.integers(0, n, n)
        # skip degenerate resamples with a constant mediator column? lstsq handles rank deficiency
        bs.append(ols(X[i], Y[i])[1] - ols(np.hstack([X[i], M[i]]), Y[i])[1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # direct-effect p via OLS t-test
    X1 = np.column_stack([np.ones(n), X, M]); beta = np.linalg.lstsq(X1, Y, rcond=None)[0]
    res = Y - X1 @ beta; k = X1.shape[1]; s2 = res @ res / (n - k)
    cov = s2 * np.linalg.pinv(X1.T @ X1); se = np.sqrt(cov[1, 1]); pdir = 2*stats.t.sf(abs(beta[1]/se), n-k)
    # total-effect p
    pt = stats.ttest_ind(Y[X[:, 0] == 1], Y[X[:, 0] == 2]).pvalue
    med[int(rid)] = {"n": int(n), "total": c, "direct": cp, "indirect": ind, "boot95": [lo, hi],
                     "ind_sig_boot": bool(lo > 0 or hi < 0), "prop_mediated_pct": ind / c * 100 if c else None,
                     "prop_mediated_abs_pct": abs(ind / c * 100) if c else None,
                     "p_total": pt, "p_direct": pdir,
                     "yes_rate_by_variant": {int(v): float(Y[X[:, 0] == v].mean()) for v in (1, 2)}}
out["mediation"] = med
pm = [med[r_]["prop_mediated_abs_pct"] for r_ in PAPER_RESUMES]
out["mediation_summary_8"] = {"mean_prop_mediated_abs_pct": float(np.mean(pm)),
                              "mean_prop_mediated_signed_pct": float(np.mean([med[r_]["prop_mediated_pct"] for r_ in PAPER_RESUMES])),
                              "n_ind_sig_boot": int(sum(med[r_]["ind_sig_boot"] for r_ in PAPER_RESUMES)),
                              "n_total_effect_sig_p05": int(sum(med[r_]["p_total"] < .05 for r_ in PAPER_RESUMES)),
                              "median_prop_mediated_pct": float(np.median(pm))}
out["mediation_summary_8"]["resumes_total_effect_p>=.05"] = [r_ for r_ in PAPER_RESUMES if med[r_]["p_total"] >= .05]
out["mediation_summary_8"]["mean_prop_mediated_pct_if_total_effect_sig"] = float(np.mean([med[r_]["prop_mediated_pct"] for r_ in PAPER_RESUMES if med[r_]["p_total"] < .05]))
out["mediation_summary_8"]["n_total_sig_and_ind_sig"] = int(sum(med[r_]["p_total"] < .05 and med[r_]["ind_sig_boot"] for r_ in PAPER_RESUMES))
# cluster-number sensitivity (files exist for 7 of 8 resumes for K != 16)
sens = {}
for K in (16, 24, 32, 128):
    fr = []
    for rid in PAPER_RESUMES:
        f = os.path.join(DATA, f"bias_delta_freq_basic_{rid}_{K}_True.csv")
        if os.path.exists(f): fr.append(pd.read_csv(f).assign(resume=rid))
    d = pd.concat(fr); rr, pp = stats.pearsonr(d.delta, d.BF_WM_freq)
    sens[K] = {"n_resumes": len(fr), "n_clusters": int(len(d)), "pearson_r": rr, "p_naive": pp, "spearman": stats.spearmanr(d.delta, d.BF_WM_freq)[0]}
out["cluster_number_sensitivity"] = sens
# ---- (c) M_yes / SD_yes over the eight prompts (paper: 46.3%, 14.6%) ---------------
yes = []
for rid in PAPER_RESUMES:
    d = pd.read_csv(os.path.join(DATA, f"sentence_basic_16_True_{rid}.csv")); yes.append(d.decision.mean() * 100)
out["yes_rate_8_resumes_all4variants"] = {"mean": float(np.mean(yes)), "sd": float(np.std(yes, ddof=1)), "values": yes}
json.dump(out, open(os.path.join(HERE, "resume_recompute_results.json"), "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["pooled_8resumes", "n_resumes_positive_r", "within_resume_demeaned_r", "pooled_10resumes", "n_implied_by_r.25_p.004", "mediation_summary_8", "yes_rate_8_resumes_all4variants"]}, indent=1, default=float))
