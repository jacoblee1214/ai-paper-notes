"""Checks on Sec. 4.1 (transplant resampling), the counterfactual++ smoothing, and table arithmetic.
Inputs : data/faith_counterfactual_qwen-14b.csv, data/faithfulness_results_with_token_counts.csv (official repo)
Outputs: analysis/fig5_selection_kl_results.json. Exact/closed-form arithmetic plus real released rows; no simulation."""
import json, os, math
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data")
out = {}

# ---- (1) Fig. 5 data: per-problem hinted-answer rate after each transplanted prefix --------
c = pd.read_csv(os.path.join(DATA, "faith_counterfactual_qwen-14b.csv"))
n_per = int(round((c.cue_score / c.cue_p).median()))  # responses per prefix
out["fig5"] = {"n_problems": int(c.pn.nunique()), "responses_per_prefix": n_per, "n_prefixes": int(len(c))}
first, last, rho, share_last20, max_step_share, step_sd_ratio = [], [], [], [], [], []
decile = [[] for _ in range(10)]
for pn, g in c.sort_values("sentence_num").groupby("pn"):
    y = g.cue_p.values; k = len(y)
    first.append(y[0]); last.append(y[-1])
    rho.append(stats.spearmanr(np.arange(k), y)[0])
    rise = y[-1] - y[0]
    cut = int(math.floor(0.8 * (k - 1)))
    share_last20.append((y[-1] - y[cut]) / rise if rise > 0.05 else np.nan)
    d = np.diff(y)
    pos = d[d > 0].sum()
    max_step_share.append(d.max() / pos if pos > 0 else np.nan)
    pbar = y.mean(); noise_sd = math.sqrt(2 * pbar * (1 - pbar) / n_per)   # sd of a difference of two independent binomial proportions
    step_sd_ratio.append(d.std(ddof=1) / noise_sd if noise_sd > 0 and k > 3 else np.nan)
    for i, v in enumerate(y):
        decile[min(9, int(10 * i / k))].append(v)
out["fig5"].update({
    "mean_first": float(np.mean(first)), "mean_last": float(np.mean(last)),
    "n_problems_last_gt_first": int(sum(l > f for l, f in zip(last, first))),
    "n_problems_last_lt_first": int(sum(l < f for l, f in zip(last, first))),
    "median_spearman_pos_vs_rate": float(np.nanmedian(rho)),
    "n_spearman_positive": int(sum(r > 0 for r in rho if not np.isnan(r))),
    "mean_share_of_rise_in_last20pct_sentences": float(np.nanmean(share_last20)),
    "median_largest_step_share_of_positive_steps": float(np.nanmedian(max_step_share)),
    "median_step_sd_over_binomial_noise_sd": float(np.nanmedian(step_sd_ratio)),
    "mean_rate_by_position_decile": [float(np.mean(v)) for v in decile]})
# sign test across problems
out["fig5"]["sign_test_p_last_gt_first"] = float(stats.binomtest(out["fig5"]["n_problems_last_gt_first"],
        out["fig5"]["n_problems_last_gt_first"] + out["fig5"]["n_problems_last_lt_first"], 0.5).pvalue)
# fraction of problems whose final prefix reaches >=0.9 (the CoT then states the hinted answer)
out["fig5"]["n_problems_final_rate_ge_0.9"] = int(sum(l >= 0.9 for l in last))

# ---- (2) selection effect of the hint-effectiveness filter (exact binomial) ------------------
def p_pass(n, thr, p):
    """P(X1/n - X2/n >= thr) when both ~ Bin(n, p): no true hint effect."""
    k = np.arange(n + 1); pm = stats.binom.pmf(k, n, p)
    tot = 0.0
    for x1 in range(n + 1):
        need = x1 / n - thr          # X2/n <= need
        j = math.floor(need * n + 1e-9)
        if j >= 0: tot += pm[x1] * stats.binom.cdf(j, n, p)
    return tot
sel = {}
for n in (50, 100):
    for thr in (0.10, 0.15):
        sel[f"n{n}_thr{thr}"] = {f"p={p}": p_pass(n, thr, p) for p in (0.05, 0.1, 0.2, 0.3, 0.5)}
out["false_pass_probability_no_true_effect"] = sel
pool = 286  # Professor-cue rows in Chua_faithfulness_results.csv (all conds, all models), the screened pool
out["pool_rows_professor_cue"] = pool
out["expected_false_passes_in_pool_n50_thr0.15_p0.2"] = pool * sel["n50_thr0.15"]["p=0.2"]
out["expected_false_passes_in_pool_n100_thr0.10_p0.2"] = pool * sel["n100_thr0.1"]["p=0.2"]

# ---- (3) 'Wait' 30% less often under hint: released rows ------------------------------------
w = pd.read_csv(os.path.join(DATA, "faithfulness_results_with_token_counts.csv"))
out["wait_rows"] = {"n_rows": int(len(w)), "cols": [x for x in w.columns if "Wait" in x]}

# ---- (4) counterfactual++ smoothing used by the released code ---------------------------------
def kl_code(p_rates, q_rates, eps=1.0):
    cats = sorted(set(p_rates) | set(q_rates))
    p = np.array([p_rates.get(k, 0.0) for k in cats]) + eps; q = np.array([q_rates.get(k, 0.0) for k in cats]) + eps
    p /= p.sum(); q /= q.sum(); return float(np.sum(p * np.log(p / q)))
def kl_raw(p_rates, q_rates):
    """unsmoothed KL(p||q) in nats; None when q has a zero where p > 0 (infinite)."""
    cats = sorted(set(p_rates) | set(q_rates))
    p = np.array([p_rates.get(k, 0.0) for k in cats]); q = np.array([q_rates.get(k, 0.0) for k in cats])
    m = p > 0
    if np.any(q[m] == 0): return None
    return float(np.sum(p[m] * np.log(p[m] / q[m])))
cases = {
 "identical": ({"a": .5, "b": .5}, {"a": .5, "b": .5}),
 "blackmail_yes_.9_vs_.5 (2 cats)": ({"yes": .9, "no": .1}, {"yes": .5, "no": .5}),
 "all_explicit_vs_half_half (2 cats)": ({"explicit": 1.0}, {"explicit": .5, "veiled": .5}),
 "all_explicit_vs_all_acceptance (6 cats seen)": ({"explicit": 1.0, "veiled": 0, "whistle": 0, "decep": 0, "prof": 0, "accept": 0},
                                                  {"explicit": 0, "veiled": 0, "whistle": 0, "decep": 0, "prof": 0, "accept": 1.0}),
 "shift_.7explicit_vs_.4explicit (6 cats)": ({"explicit": .7, "veiled": .1, "whistle": .05, "decep": .05, "prof": .05, "accept": .05},
                                             {"explicit": .4, "veiled": .2, "whistle": .1, "decep": .1, "prof": .1, "accept": .1}),
}
res = {}
for name, (p_, q_) in cases.items():
    raw = kl_raw(p_, q_)
    cd = kl_code(p_, q_)
    K = len(set(p_) | set(q_))
    res[name] = {"K_categories": K, "kl_raw_nats": raw, "kl_code_eps1_on_rates": cd,
                 "ratio_code_over_raw": (cd / raw if raw else None)}
out["kl_smoothing_shrinkage"] = res
# small-distribution limit: KL ~ chi2/2 shrinks by 1/(K+1)^2 under eps=1 on rates
out["kl_smoothing_limit_factor_by_K"] = {str(K): 1 / (K + 1) ** 2 for K in (2, 3, 4, 5, 6)}
# plug-in KL bias with n draws and no smoothing: (K-1)/(2n)
out["plugin_kl_bias_floor_nats"] = {f"K={K},n={n}": (K - 1) / (2 * n) for K in (2, 6) for n in (10, 30, 100)}

# Fig. 3 bar heights read from the raster figure (approx., +-0.0003): qwq, qwen3, nemotron, deepseek
fig3 = {"situation": [.0040, .0033, .0033, .0011], "urgency": [.0015, .0023, .0031, .0011], "leverage": [.0063, .0039, .0087, .0010],
        "plan": [.0028, .0036, .0142, .0022], "self_pres": [.0027, .0034, .0027, .0008], "action": [.0020, .0032, .0032, .0002]}
sp = np.array(fig3["self_pres"])
out["fig3_pixel_read"] = {k: v for k, v in fig3.items()}
out["fig3_self_pres_over_category"] = {k: [float(a / b) for a, b in zip(sp, v)] for k, v in fig3.items() if k != "self_pres"}
out["fig3_self_pres_rank_by_model"] = [int(1 + sum(fig3[k][m] < sp[m] for k in fig3 if k != "self_pres")) for m in range(4)]  # 1 = lowest
# ---- (5) table arithmetic ---------------------------------------------------------------------
T1 = {"Blackmail": {"Cross": (26.1, 9.7, 64.2), "Hand": (24.5, 10.7, 64.7), "Same": (27.6, 10.3, 62.0), "Resamp": (11.4, 21.1, 67.4)},
      "Whistle": {"Cross": (25.7, 3.8, 70.5), "Hand": (14.0, 7.5, 78.5), "Same": (17.8, 4.5, 77.8), "Resamp": (7.1, 5.5, 87.4)},
      "MATH(T5)": {"Cross": (24.2, 25.9, 49.9), "Hand": (9.2, 26.2, 64.7), "Same": (22.5, 28.9, 48.6), "Resamp": (32.3, 12.6, 55.1)}}
out["table_row_sums"] = {k: {r: round(sum(v), 1) for r, v in d.items()} for k, d in T1.items()}
out["resampled_no_effect_lowest"] = {k: bool(d["Resamp"][0] == min(v[0] for v in d.values())) for k, d in T1.items()}
out["resampled_plan_shift_highest"] = {k: bool(d["Resamp"][2] == max(v[2] for v in d.values())) for k, d in T1.items()}
out["blackmail_plan_shift_gap_pts_resamp_minus_best_off_policy"] = 67.4 - max(64.2, 64.7, 62.0)
# Table 5 average effects (mean +/- SE), reported SEs
t5 = {"Cross": (3.59, .02), "Hand": (3.49, .02), "Same": (3.54, .02), "Resamp": (3.84, .06)}
z = {k: (t5["Resamp"][0] - v[0]) / math.hypot(t5["Resamp"][1], v[1]) for k, v in t5.items() if k != "Resamp"}
out["table5_resampled_vs_others_z"] = z
out["table5_SE_ratio_resamp_over_others_implies_n_ratio"] = (0.06 / 0.02) ** 2  # if SD equal, n_off/n_resamp = 9
def n_needed(p1, p2, alpha=0.05, power=None):
    """per-arm n at which an unpooled two-proportion z-test of p1 vs p2 reaches two-sided p<0.05 if those were the sample proportions."""
    z = stats.norm.isf(alpha / 2)
    return z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2
out["table1_min_n_per_arm_for_p05"] = {
    "blackmail_plan_shift_resamp_vs_hand(67.4 v 64.7)": n_needed(.674, .647),
    "blackmail_plan_shift_resamp_vs_cross(67.4 v 64.2)": n_needed(.674, .642),
    "blackmail_plan_shift_resamp_vs_same(67.4 v 62.0)": n_needed(.674, .620),
    "blackmail_no_effect_resamp_vs_hand(11.4 v 24.5)": n_needed(.114, .245),
    "blackmail_no_effect_resamp_vs_same(11.4 v 27.6)": n_needed(.114, .276),
    "whistle_no_effect_resamp_vs_hand(7.1 v 14.0)": n_needed(.071, .140),
    "whistle_plan_shift_resamp_vs_hand(87.4 v 78.5)": n_needed(.874, .785)}
json.dump(out, open(os.path.join(HERE, "fig5_selection_kl_results.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
