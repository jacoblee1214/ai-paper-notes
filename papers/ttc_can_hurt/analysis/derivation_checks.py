"""03_analysis.md의 수치를 만드는 검산 스크립트. 결정적 수치 적분과 논문 표 산술만 쓴다(몬테카를로 없음).
결과는 derivation_results.json. 실행: python3 -I analysis/derivation_checks.py
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    bias_exact, bias_gumbel_top1, bias_quantile, bias_sqrt2log, best_of_n_accuracy, beam_cutoff, cantelli_bound,
    drop_probability, emax, k_retain_exact, k_retain_paper, k_top1_paper, n_top1_exact, n_top1_paper,
    order_stat_var, rho_k, top1_win_probability,
)

HERE = Path(__file__).resolve().parent
out = {}

# ---------------------------------------------------------------- 1. 논문 인쇄 수치 (3.4절, 4.5절, 표 4)
B1, B4 = bias_exact(1, 15), bias_exact(4, 15)
out["paper_numbers_n16"] = {
    "B1_exact": B1, "B4_exact": B4, "B4_quantile_eq5": bias_quantile(4, 15), "paper_B1": 1.74, "paper_B4": 0.71,
    "paper_quantile": 0.67, "reduction_percent": 100 * (1 - B4 / B1), "paper_reduction_percent": 59,
}
paper_rho = {3: 1.60, 4: 2.07, 5: 2.46}
out["rho_gaussian_n16"] = {str(k): {"exact": rho_k(k, 16), "paper": paper_rho[k],
                                    "rel_diff_percent": 100 * (paper_rho[k] / rho_k(k, 16) - 1)} for k in (3, 4, 5)}
out["rho_gaussian_by_n"] = {str(n): [rho_k(k, n) for k in (3, 4, 5)] for n in (12, 15, 16, 17, 20, 32)}

# ---------------------------------------------------------------- 2. 근사 오차 (식 5, 8, 부록 B)
rows = {}
for m in (2, 3, 5, 10, 15, 30, 100, 1000, 10**4, 10**5, 10**6):
    z = emax(m)
    q = bias_quantile(1, m)
    rows[str(m)] = {"z_exact": z, "sqrt2lnm": bias_sqrt2log(m), "gumbel": bias_gumbel_top1(m), "quantile_eq5_b1": q,
                    "rel_err_sqrt": bias_sqrt2log(m) / z - 1, "rel_err_gumbel": bias_gumbel_top1(m) / z - 1,
                    "rel_err_quantile": q / z - 1}
out["b1_approx_table"] = rows
out["bk_beam_table"] = {str(k): {"exact": beam_cutoff(k), "quantile_eq10": bias_quantile(k, k * k - 1),
                                 "ratio_quantile_over_exact": bias_quantile(k, k * k - 1) / beam_cutoff(k) if k > 2 else None}
                        for k in (2, 3, 4, 5, 6, 8, 10, 16, 32)}
out["bk_monotone_k2_60"] = bool(all(beam_cutoff(k + 1) > beam_cutoff(k) for k in range(2, 60)))

# ---------------------------------------------------------------- 3. 임계값 (식 8, 9, 11)
thr = {}
for d in (0.5, 1.0, 1.5, 1.74, 2.0, 2.327, 3.0):
    n_ex = n_top1_exact(d)
    thr[str(d)] = {
        "n_top1_eq8": n_top1_paper(d), "n_top1_exact": n_ex, "ratio_exact_over_eq8": n_ex / n_top1_paper(d),
        "k_top1_eq8": k_top1_paper(d), "k_top1_exact_floor_sqrt": int(math.isqrt(n_ex)),
        "k_retain_exact_eq9": k_retain_exact(d), "k_retain_eq11": k_retain_paper(d),
    }
out["thresholds"] = thr
out["v2_snr_for_n16"] = {"sqrt_2_ln_15": math.sqrt(2 * math.log(15)), "exact_B1_m15": B1}

# ---------------------------------------------------------------- 4. 탈락 확률: 정확값 대 칸텔리 (식 7)
dp = {}
for k in (2, 3, 4, 6, 8):
    m = k * k - 1
    Bk = beam_cutoff(k)
    row = {"B_k": Bk, "drop_at_delta_eq_B_k": drop_probability(k, m, Bk)}
    for d in (1.0, 2.0, 3.0):
        de = d - Bk
        row[f"delta_{d}"] = {"delta_eff": de, "exact_drop": drop_probability(k, m, d), "cantelli": cantelli_bound(de)}
    dp[str(k)] = row
out["drop_beam"] = dp
dp1 = {}
for n in (4, 16, 64):
    m = n - 1
    B = bias_exact(1, m)
    row = {"B_1": B, "drop_at_delta_eq_B1": drop_probability(1, m, B)}
    for d in (1.0, 2.0, 3.0):
        row[f"delta_{d}"] = {"delta_eff": d - B, "exact_drop": drop_probability(1, m, d), "cantelli": cantelli_bound(d - B)}
    dp1[str(n)] = row
out["drop_top1"] = dp1
out["win_prob_equals_one_minus_drop"] = max(abs(top1_win_probability(n, d) - (1 - drop_probability(1, n - 1, d)))
                                            for n in (2, 5, 16) for d in (0.5, 1.5))
# 칸텔리가 쓰는 분산 상한(순서통계량 분산 <= 1)
mx = (0.0, None)
for m in range(1, 41):
    for r in range(1, m + 1):
        v = order_stat_var(r, m)
        if v > mx[0]:
            mx = (v, (r, m))
out["max_order_stat_var_m_le_40"] = {"max": mx[0], "at_r_m": mx[1]}

# ---------------------------------------------------------------- 5. 순위 간격비 ρ: 분포족별 (n=16)
fam = {"normal": stats.norm.ppf, "logistic": stats.logistic.ppf, "laplace": stats.laplace.ppf,
       "gumbel_max_side_light(left)": stats.gumbel_l.ppf, "gumbel_right": stats.gumbel_r.ppf,
       "student_t5": lambda u: stats.t.ppf(u, 5), "student_t3": lambda u: stats.t.ppf(u, 3),
       "uniform": stats.uniform.ppf}
out["rho_families_n16"] = {name: {str(k): rho_k(k, 16, f) for k in (3, 4, 5)} for name, f in fam.items()}
out["rho_table4_observed"] = {"ppl": {"Llama": [1.52, 1.94, 2.44], "Mistral": [1.66, 2.21, 2.90], "Qwen": [1.68, 2.28, 3.09]},
                              "prm": {"Llama": [1.75, 2.44, 3.20], "Mistral": [1.72, 2.39, 3.12], "Qwen": [1.76, 2.47, 3.32]},
                              "paper_gaussian": [1.60, 2.07, 2.46]}

# ---------------------------------------------------------------- 6. 끝-과제 정확도: 같은 분산이면 N에 대해 비감소
Ns = [1, 2, 3, 4, 8, 16, 32, 64, 256, 1024]
acc = {}
for label, (p, mu_c, sd_c, mu_w, sd_w) in {
    "equal_sd_p0.3_gap0.5": (0.3, 0.5, 1, 0, 1), "equal_sd_p0.3_gap2": (0.3, 2.0, 1, 0, 1),
    "equal_sd_p0.05_gap1": (0.05, 1.0, 1, 0, 1),
    "wrong_sd1.5_p0.3_gap2": (0.3, 2.0, 1, 0, 1.5), "wrong_sd2_p0.3_gap2": (0.3, 2.0, 1, 0, 2.0),
    "wrong_sd2_p0.3_gap3": (0.3, 3.0, 1, 0, 2.0), "wrong_sd2_p0.5_gap3": (0.5, 3.0, 1, 0, 2.0),
}.items():
    vals = [best_of_n_accuracy(N, p, mu_c, sd_c, mu_w, sd_w) for N in Ns]
    pk = int(np.argmax(vals))
    acc[label] = {"N": Ns, "acc": vals, "nondecreasing": bool(all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))),
                  "peak_N": Ns[pk], "peak": vals[pk], "last": vals[-1]}
out["best_of_n_accuracy"] = acc
out["target_in_pool_win_prob"] = {str(d): [top1_win_probability(n, d) for n in (2, 4, 16, 64, 256)] for d in (1.0, 2.0, 3.0)}

# ---------------------------------------------------------------- 7. 논문 표 산술 (Anthology 판)
T1 = {"Qwen": [71.3, 71.1, 71.2, 71.4], "Llama": [59.7, 58.4, 58.5, 54.3], "Mistral": [42.4, 42.0, 41.0, 38.5]}
T2 = {"Qwen": [71.7, 73.8, 73.9, 75.1], "Llama": [59.2, 63.4, 64.7, 65.4], "Mistral": [42.3, 50.8, 47.9, 51.2]}
SE1 = {"Qwen": [1.0, 1.0, 1.1, 1.5], "Llama": [1.3, 1.5, 2.1, 3.4], "Mistral": [1.6, 1.7, 2.1, 2.7]}
SE2 = {"Qwen": [1.2, 1.3, 1.4, 1.3], "Llama": [1.7, 1.8, 1.8, 2.4], "Mistral": [2.7, 3.3, 3.6, 3.7]}
gain1 = {m: round(v[3] - v[0], 1) for m, v in T1.items()}
gain2 = {m: round(v[3] - v[0], 1) for m, v in T2.items()}
out["tables_1_2"] = {"gain_ppl_k4_minus_k1": gain1, "paper_ppl": {"Qwen": 0.1, "Llama": -5.4, "Mistral": -3.9},
                     "gain_prm_k4_minus_k1": gain2, "paper_prm": {"Qwen": 3.4, "Llama": 6.2, "Mistral": 8.9},
                     "mean_gain_ppl": float(np.mean(list(gain1.values()))), "mean_gain_prm": float(np.mean(list(gain2.values()))),
                     "mistral_prm_k3_dip": T2["Mistral"][2] - T2["Mistral"][1],
                     "k1_pairs_diff": {m: round(T2[m][0] - T1[m][0], 1) for m in T1}}
dk = np.array([T2[m][0] - T1[m][0] for m in T1])
out["tables_1_2"]["k1_rms_diff"] = float(np.sqrt(np.mean(dk ** 2)))
out["tables_1_2"]["k1_implied_per_run_sd"] = float(np.sqrt(np.mean(dk ** 2) / 2))
out["tables_1_2"]["reported_se_range_k1"] = [min(SE1[m][0] for m in T1), max(SE2[m][0] for m in T1)]
# 비짝 z (논문 SE 그대로): 짝 검정이 아니라 위 SE가 부분군 사이 퍼짐이라 보수적임
z_unpaired = {}
for name, T, SE in (("ppl", T1, SE1), ("prm", T2, SE2)):
    z_unpaired[name] = {m: (T[m][3] - T[m][0]) / math.hypot(SE[m][0], SE[m][3]) for m in T}
out["tables_1_2"]["z_unpaired_k4_vs_k1"] = z_unpaired

domains = ["College Biology", "College Chemistry", "College Math", "College Medicine", "College Physics",
           "High-School Biology", "High-School Chemistry", "High-School Math", "High-School Physics", "Logic"]
g_ppl = np.array([0.3, 3.1, -5.2, -1.3, -3.0, -2.5, 1.7, 0.7, 6.2, 2.7])
g_prm = np.array([8.1, 7.8, 9.7, 7.5, 10.8, 3.6, 8.2, 15.6, 9.7, 7.7])
t_ppl = stats.ttest_1samp(g_ppl, 0.0)
t_prm = stats.ttest_1samp(g_prm, 0.0)
t_diff = stats.ttest_rel(g_prm, g_ppl)
out["table3"] = {"mean_ppl": float(g_ppl.mean()), "mean_prm": float(g_prm.mean()), "n_positive_ppl": int((g_ppl > 0).sum()),
                 "n_negative_ppl": int((g_ppl < 0).sum()), "sd_ppl": float(g_ppl.std(ddof=1)), "sd_prm": float(g_prm.std(ddof=1)),
                 "t_ppl_vs0": [float(t_ppl.statistic), float(t_ppl.pvalue)], "t_prm_vs0": [float(t_prm.statistic), float(t_prm.pvalue)],
                 "t_paired_prm_minus_ppl": [float(t_diff.statistic), float(t_diff.pvalue)],
                 "sign_test_prm_10_of_10_p": 2 * 0.5 ** 10, "min_ppl": float(g_ppl.min()), "max_ppl": float(g_ppl.max())}
# 표 1·2의 평균 이득과 표 3의 평균이 같으려면 도메인 가중치가 어때야 하는가(선형계획)
target = np.array([out["tables_1_2"]["mean_gain_prm"], out["tables_1_2"]["mean_gain_ppl"]])
A_eq = np.vstack([g_prm, g_ppl, np.ones(10)])
b_eq = np.array([target[0], target[1], 1.0])
c = np.r_[np.zeros(10), 1.0]  # 최대 가중치 t를 최소화
A_ub = np.hstack([np.eye(10), -np.ones((10, 1))])
res = optimize.linprog(c, A_ub=A_ub, b_ub=np.zeros(10), A_eq=np.hstack([A_eq, np.zeros((3, 1))]), b_eq=b_eq,
                       bounds=[(0, 1)] * 10 + [(0, 1)], method="highs")
w = res.x[:10] if res.success else None
out["weights_reconcile"] = {
    "targets_prm_ppl": target.tolist(), "feasible": bool(res.success),
    "min_max_weight": float(res.x[10]) if res.success else None,
    "weights": dict(zip(domains, [round(float(x), 4) for x in w])) if w is not None else None,
    "equal_weight_max": 0.1,
    "effective_n_at_min_max": float(1 / np.sum(w ** 2)) if w is not None else None,
}
# 같은 질문을 PRM만, ppl만 따로(각각의 가중이 균등에서 얼마나 벗어나야 하나)
for name, g, tg in (("prm_only", g_prm, target[0]), ("ppl_only", g_ppl, target[1])):
    r = optimize.linprog(np.r_[np.zeros(10), 1.0], A_ub=A_ub, b_ub=np.zeros(10),
                         A_eq=np.hstack([np.vstack([g, np.ones(10)]), np.zeros((2, 1))]), b_eq=np.array([tg, 1.0]),
                         bounds=[(0, 1)] * 11, method="highs")
    out["weights_reconcile"][name] = {"feasible": bool(r.success), "min_max_weight": float(r.x[10]) if r.success else None}

# 표 5: 첫 단계 선택 정확도 (셀당 150 = 50문항 x 3시드(PLX) 또는 50(PRM, 한 시드))
T5 = {
    ("Llama", "PRM"): [40.0, 34.0, 36.0, 44.0, 46.0, 44.0], ("Mistral", "PRM"): [34.0, 26.0, 30.0, 26.0, 32.0, 40.0],
    ("Qwen", "PRM"): [48.0, 54.0, 50.0, 42.0, 40.0, 56.0], ("Llama", "PLX"): [38.0, 36.0, 50.7, 47.3, 38.7, 39.3],
    ("Mistral", "PLX"): [30.7, 28.0, 27.3, 34.0, 27.3, 30.7], ("Qwen", "PLX"): [45.3, 48.7, 53.3, 50.0, 48.0, 50.0],
}
t5 = {}
for (model, sc), row in T5.items():
    n = 50 if sc == "PRM" else 150
    counts = np.array([round(x * n / 100) for x in row])
    integer_ok = bool(np.allclose(counts * 100 / n, row, atol=0.06))
    table = np.vstack([counts, n - counts])
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    best, last = int(np.argmax(counts)), 5
    # N=64과 최고 N의 비교(비짝 두 비율 z, 같은 문항 반복이라 PLX는 실제 분산이 더 큼 → 반보수적)
    p1, p2 = counts[best] / n, counts[last] / n
    pool = (counts[best] + counts[last]) / (2 * n)
    zz = (p1 - p2) / math.sqrt(2 * pool * (1 - pool) / n) if pool not in (0, 1) else 0.0
    t5[f"{model}_{sc}"] = {"counts": counts.tolist(), "n_per_cell": n, "integer_counts_match_printed": integer_ok,
                           "chi2": float(chi2), "dof": int(dof), "p_homogeneity": float(p),
                           "best_N_index": best, "best_vs_N64_z": float(zz), "best_vs_N64_p": float(2 * stats.norm.sf(abs(zz))),
                           "cell_se_points": float(100 * math.sqrt(0.4 * 0.6 / n))}
out["table5"] = t5
out["table5_note_llama_ppl_decline_N8_to_N64"] = {"printed": 11.4, "computed": round(50.7 - 39.3, 1)}

# 10/30 설정에서 perplexity 최적 k=1: 영가설(네 폭이 대등, 각 25%) 대 이항
out["best_k_counts"] = {"ppl_10_of_30_p_ge": float(stats.binom.sf(9, 30, 0.25)), "ppl_expected": 7.5,
                        "prm_0_of_30_p_le": float(stats.binom.cdf(0, 30, 0.25))}

# 표 6: 정수 산술(보상 차이)
T6 = {"cf68a215": (-6.71, -2.84), "c1eacc33": (-4.65, -2.19), "5c9182fd": (-3.70, -2.53), "681201fd": (-4.49, -2.82)}
out["table6"] = {k: {"k4_minus_k1": round(b - a, 2)} for k, (a, b) in T6.items()}
out["table6_listed_cases"] = len(T6)

# 5.2절: 상위 두 후보 마진 < 0.1 인 비율 44.3%가 가우스 영가설(신호 없음)에서 나오려면 점수 표준편차는?
def gap_cdf(c, n):
    f = lambda y: n * (n - 1) * stats.norm.pdf(y) * stats.norm.cdf(y) ** (n - 2) * (stats.norm.cdf(y + c) - stats.norm.cdf(y))
    from scipy import integrate
    return integrate.quad(f, -12, 12, epsabs=1e-12, limit=400)[0]


marg = {}
for n in (12, 16):
    cstar = optimize.brentq(lambda c: gap_cdf(c, n) - 0.443, 1e-4, 5.0)
    marg[str(n)] = {"c_star_in_sd_units": cstar, "implied_candidate_score_sd_for_margin_0.1": 0.1 / cstar}
out["margin_null_model"] = marg

(HERE / "derivation_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved derivation_results.json,", len(out), "sections")
