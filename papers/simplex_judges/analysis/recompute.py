"""논문 표 1, 3, 4, 5, 6과 본문 수치의 재계산·정합 점검 (인쇄된 표만 사용, numpy/scipy, 수 초).

실행: python3 -I analysis/recompute.py -> recompute_results.json
표 값은 arXiv v3 (= PMLR 300:1603) 에서 손으로 옮겼습니다. 원문과 대조해 쓰세요.
"""
import json
import os
import numpy as np
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json")
res = {}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0, c - h)), float(min(1, c + h))


# ------------------------------------------------------------------ 표 1 (v3)
# 각 칸: (Corr, Corr 구간, Cov, Cov 구간)
T1 = {
    "GPQA": {
        "Bayesian": (0.916, (0.87, 0.94), 0.889, (0.72, 0.94)),
        "Bootstrap": (0.922, (0.88, 0.93), 0.556, (0.51, 0.83)),
        "Bradley-Terry": (0.901, (0.88, 0.92), 0.389, (0.39, 0.67)),
        "Simple Average": (0.922, (0.88, 0.93), 0.130, (0.02, 0.28)),
        "Single Judge": (0.869, (0.81, 0.90), 0.130, (0.02, 0.28)),
    },
    "MMLU": {
        "Bayesian": (0.940, (0.85, 0.95), 1.000, (0.90, 1.00)),
        "Bootstrap": (0.884, (0.84, 0.90), 0.474, (0.49, 0.68)),
        "Bradley-Terry": (0.886, (0.84, 0.90), 0.474, (0.38, 0.58)),
        "Simple Average": (0.884, (0.84, 0.90), 0.211, (0.14, 0.28)),
        "Single Judge": (0.855, (0.81, 0.89), 0.211, (0.14, 0.28)),
    },
    "Omni-MATH": {
        "Bayesian": (0.791, (0.60, 0.83), 0.737, (0.37, 0.79)),
        "Bootstrap": (0.767, (0.71, 0.80), 0.368, (0.37, 0.47)),
        "Bradley-Terry": (0.767, (0.72, 0.79), 0.368, (0.37, 0.42)),
        "Simple Average": (0.767, (0.71, 0.80), 0.228, (0.18, 0.33)),
        "Single Judge": (0.725, (0.70, 0.75), 0.228, (0.18, 0.33)),
    },
    "SummEval": {
        "Bayesian": (0.888, (0.76, 0.91), 0.917, (0.67, 0.95)),
        "Bootstrap": (0.885, (0.78, 0.90), 0.729, (0.65, 0.96)),
        "Bradley-Terry": (0.902, (0.82, 0.91), 0.771, (0.61, 0.91)),
        "Simple Average": (0.885, (0.78, 0.90), 0.271, (0.09, 0.54)),
        "Single Judge": (0.787, (0.58, 0.86), 0.285, (0.06, 0.45)),
    },
    "MTBench": {
        "Bayesian": (1.000, (0.94, 1.00), 1.000, (1.00, 1.00)),
        "Bootstrap": (0.943, (0.94, 1.00), 1.000, (1.00, 1.00)),
        "Bradley-Terry": (0.943, (0.94, 1.00), 0.667, (0.67, 1.00)),
        "Simple Average": (0.943, (0.94, 1.00), 0.667, (0.67, 1.00)),
        "Single Judge": (0.971, (0.94, 1.00), 0.833, (0.67, 1.00)),
    },
}
# 후보 수 x 층 수 (본문 §6, 부록 D.3, 표 2, 저장소 sconscript 로 확인한 층 수)
CAND = {"GPQA": (18, 3), "MMLU": (19, 7), "Omni-MATH": (19, 3), "SummEval": (12, 4), "MTBench": (6, 1)}

# (a) 커버리지 = k/N 으로 복원 가능한가
integer_check = {}
for ds, rows in T1.items():
    C, S = CAND[ds]
    N = C * S
    per = {}
    for m, (_, _, cov, _) in rows.items():
        best = None
        for mult in (1, 2, 3):
            k = round(cov * N * mult)
            if abs(cov - k / (N * mult)) < 0.00051:  # 소수 셋째 자리 반올림 허용
                best = (mult, int(k))
                break
        per[m] = {"N": N, "cov": cov, "k_over_N": f"{best[1]}/{N * best[0]}" if best else None}
    integer_check[ds] = per
res["table1_coverage_as_counts"] = integer_check

# (b) 점추정이 자기 구간 안에 있는가
outside = []
for ds, rows in T1.items():
    for m, (cr, crci, cv, cvci) in rows.items():
        if not (crci[0] - 5e-3 <= cr <= crci[1] + 5e-3):
            outside.append((ds, m, "Corr", cr, crci))
        if not (cvci[0] - 5e-3 <= cv <= cvci[1] + 5e-3):
            outside.append((ds, m, "Cov", cv, cvci))
res["table1_point_outside_own_interval"] = outside

# (c) 베이즈 대 비교 방법: 커버리지 격차와 검정 (짝 정보가 없어 비짝)
cmp_rows = {}
for ds, rows in T1.items():
    C, S = CAND[ds]
    N = C * S
    kb = round(rows["Bayesian"][2] * N)
    out = {}
    for m in ("Bootstrap", "Bradley-Terry", "Simple Average"):
        k2 = round(rows[m][2] * N)
        p_unit = float(stats.fisher_exact([[kb, N - kb], [k2, N - k2]])[1])
        # 후보를 군집으로 본 보수적 유효 표본: 층 수 S 만큼 상관이 완전하다고 가정 (n_eff = C, 개수는 1/S)
        kbe, k2e = round(kb / S), round(k2 / S)
        p_clu = float(stats.fisher_exact([[kbe, C - kbe], [k2e, C - k2e]])[1])
        out[m] = {
            "bayes": f"{kb}/{N}", "other": f"{k2}/{N}", "diff_pp": round(100 * (kb - k2) / N, 1),
            "fisher_p_units": p_unit, "fisher_p_candidate_clusters_worst_case": p_clu,
            "wilson_bayes_units": wilson(kb, N), "wilson_other_units": wilson(k2, N),
            "wilson_bayes_clusters": wilson(kbe, C), "wilson_other_clusters": wilson(k2e, C),
        }
    cmp_rows[ds] = out
res["table1_coverage_gap_tests"] = cmp_rows

# (d) "일관되게 더 높은 상관"과 "20%p 넘게 개선"의 크기
lower = []
gaps = []
for ds, rows in T1.items():
    for m in ("Bootstrap", "Bradley-Terry", "Simple Average", "Single Judge"):
        d = rows["Bayesian"][0] - rows[m][0]
        if d < 0:
            lower.append((ds, m, round(d, 3)))
        gaps.append(d)
cov_gain = {ds: round(100 * (rows["Bayesian"][2] - max(rows[m][2] for m in ("Bootstrap", "Bradley-Terry", "Simple Average", "Single Judge"))), 1)
            for ds, rows in T1.items()}
res["claims_table1"] = {
    "bayes_corr_lower_than_comparator_cells": lower,
    "n_cells_corr_comparisons": len(gaps), "median_corr_gain": float(np.median(gaps)),
    "corr_gain_vs_bootstrap": {ds: round(rows["Bayesian"][0] - rows["Bootstrap"][0], 3) for ds, rows in T1.items()},
    "cov_gain_pp_vs_best_comparator": cov_gain,
    "datasets_with_gain_over_20pp": [ds for ds, v in cov_gain.items() if v > 20],
}

# (e) Spearman 구간 폭: 후보 수가 작아 상관 한 개의 불확실성이 크다 (피셔 z 근사, Spearman SE 1.06/sqrt(n-3))
sp = {}
for ds, rows in T1.items():
    C = CAND[ds][0]
    r = rows["Bayesian"][0]
    if C > 4 and r < 1:
        z = np.arctanh(r); se = 1.06 / np.sqrt(C - 3)
        sp[ds] = {"n_candidates": C, "rho": r, "fisher_z_ci": [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]}
res["spearman_fisher_ci_bayes_row"] = sp

# ------------------------------------------------------------------ 판본 간 변화 (v1, v2, v3 표 1 일부)
res["version_drift"] = {
    "note": "v1 표 5.1 은 판정자 3개 구성과 다른 열 이름, v2 표 1, v3 표 1 에서 같은 방법의 같은 칸을 옮김",
    "GPQA_cov": {"Bayesian": {"v1_adj_w0": 0.852, "v2": 0.778, "v3": 0.889}, "Bootstrap": {"v1": 0.722, "v2": 0.500, "v3": 0.556}},
    "GPQA_corr": {"Bayesian": {"v1_adj_w0": 0.818, "v2": 0.881, "v3": 0.916}, "Bootstrap": {"v1": 0.720, "v2": 0.847, "v3": 0.922}},
    "MMLU_cov": {"Bayesian": {"v1_adj_w0": 0.931, "v2": 0.947, "v3": 1.000}, "Bootstrap": {"v1": 0.898, "v2": 0.421, "v3": 0.474}},
    "Omni_cov": {"Bayesian": {"v1_adj_w0": 0.561, "v2": 0.526, "v3": 0.737}, "Bootstrap": {"v1": 0.544, "v2": 0.316, "v3": 0.368}},
    "Omni_corr": {"Bayesian": {"v1_adj_w0": 0.773, "v2": 0.696, "v3": 0.791}, "Bootstrap": {"v1": 0.758, "v2": 0.682, "v3": 0.767}},
    "SummEval_MTBench": "v2 와 v3 의 두 열은 소수 셋째 자리까지 같음 (v1 에서는 TLDR 0.885/0.917, MTBench 1.000/1.000)",
}
d = res["version_drift"]
d["same_method_cov_range_across_versions"] = {
    "Bootstrap_GPQA": [0.500, 0.722], "Bootstrap_MMLU": [0.421, 0.898], "Bootstrap_Omni": [0.316, 0.544],
    "Bayesian_Omni": [0.526, 0.737], "Bayesian_GPQA": [0.778, 0.889],
}

# ------------------------------------------------------------------ 표 4 (PPI), 표 5, 표 6
T4 = {"5%": {"GPQA": (0.773, (0.445, 0.889), 0.889, (0.778, 1.000)), "MMLU": (0.902, (0.691, 0.919), 0.947, (0.749, 1.000)), "Omni": (0.789, (0.486, 0.905), 0.895, (0.789, 1.000))},
      "10%": {"GPQA": (0.875, (0.529, 0.923), 0.944, (0.790, 1.000)), "MMLU": (0.922, (0.782, 0.929), 1.000, (0.737, 0.947)), "Omni": (0.737, (0.621, 0.929), 0.895, (0.801, 1.000))}}
T6 = {"GPQA": {"Weight-propagation": (0.920, (0.869, 0.946), 0.833, (0.722, 0.889)), "Diagonal-heavy": (-0.558, (-0.932, 0.920), 0.944, (0.013, 0.944)), "Mixing": (0.921, (-0.936, 0.896), 0.833, (0.056, 0.944))},
      "MMLU": {"Weight-propagation": (0.940, (0.840, 0.943), 0.895, (0.895, 1.000)), "Diagonal-heavy": (0.809, (-0.878, 0.939), 0.947, (0.749, 1.000)), "Mixing": (-0.886, (-0.906, 0.312), 0.842, (0.064, 0.947))},
      "Omni": {"Weight-propagation": (0.811, (0.730, 0.834), 0.737, (0.421, 0.789)), "Diagonal-heavy": (0.251, (-0.769, 0.783), 0.579, (0.486, 0.895)), "Mixing": (-0.758, (-0.817, 0.801), 0.737, (0.404, 0.895))}}
out4, out6 = [], []
for frac, dd in T4.items():
    for ds, (cr, crci, cv, cvci) in dd.items():
        if not (crci[0] <= cr <= crci[1]):
            out4.append((frac, ds, "Corr", cr, crci))
        if not (cvci[0] <= cv <= cvci[1]):
            out4.append((frac, ds, "Cov", cv, cvci))
for ds, dd in T6.items():
    for m, (cr, crci, cv, cvci) in dd.items():
        if not (crci[0] <= cr <= crci[1]):
            out6.append((ds, m, "Spearman", cr, crci))
        if not (cvci[0] <= cv <= cvci[1]):
            out6.append((ds, m, "Cov", cv, cvci))
res["tableE3_ppi_point_outside_interval"] = out4
res["tableE4_priors_point_outside_interval"] = out6
res["table1_vs_table6_weight_prop_row"] = {
    "GPQA": {"table1_bayes_cov": 0.889, "table6_weightprop_cov": 0.833, "table1_corr": 0.916, "table6_corr": 0.920},
    "MMLU": {"table1_bayes_cov": 1.000, "table6_weightprop_cov": 0.895, "table1_corr": 0.940, "table6_corr": 0.940},
    "Omni": {"table1_bayes_cov": 0.737, "table6_weightprop_cov": 0.737, "table1_corr": 0.791, "table6_corr": 0.811},
    "note": "표 1 은 ω, βmax 에 균등 초사전(ω in (0,4), βmax in (1,10): 저장소 sconscript), 표 6 의 설정은 본문에 없음",
}
res["ppi_vs_bayes_no_labels"] = {
    "GPQA": {"bayes_no_labels_corr": 0.916, "ppi5_corr": 0.773, "ppi10_corr": 0.875, "bayes_cov": 0.889, "ppi5_cov": 0.889, "ppi10_cov": 0.944},
    "MMLU": {"bayes_no_labels_corr": 0.940, "ppi5_corr": 0.902, "ppi10_corr": 0.922, "bayes_cov": 1.0, "ppi5_cov": 0.947, "ppi10_cov": 1.0},
    "Omni": {"bayes_no_labels_corr": 0.791, "ppi5_corr": 0.789, "ppi10_corr": 0.737, "bayes_cov": 0.737, "ppi5_cov": 0.895, "ppi10_cov": 0.895},
    "note": "PPI 열은 후보 18-19개 한 번의 분할(라벨 5%·10%)과 bootstrap 300 이라 분할 변동이 큼. 후보 수 때문에 Cov 의 단위는 1/54, 1/133, 1/57 (층 포함) 또는 1/18, 1/19.",
}

# ------------------------------------------------------------------ 표 5 (자기 선호 모사)
res["table5_self_pref_sim"] = {
    "bayes_adj": {"corr": 0.811, "cov": 0.852}, "bayes_noadj": {"corr": 0.701, "cov": 0.611},
    "bootstrap": {"corr": 0.680, "cov": 0.519}, "bt": {"corr": 0.673, "cov": 0.482}, "simple": {"corr": 0.680, "cov": 0.056}, "single": {"corr": 0.683, "cov": 0.148},
    "text_claims": "부록 E.3 은 'Bayesian method's correlation dropping from 0.881 to 0.701' 이라 쓰는데 v3 표 1 의 GPQA 베이즈 상관은 0.916 (0.881 은 v2 표 1 값)",
    "note": "표의 보정 행은 정답(자기 가족에게 점수를 올림)을 알고 만든 보정이라 '이미 아는 편향을 보정'하는 실험. 모사 편향을 주입한 대상이 정확히 모형이 상정한 형태(점수 상향)",
}

# ------------------------------------------------------------------ 표 3 (MTBench 2턴 점수 분포)
T3 = {
    "Llama 13B": ([29, 32, 11, 5, 0], [43, 24, 15, 0, 0]),
    "Alpaca 13B": ([3, 33, 33, 8, 3], [17, 25, 29, 10, 0]),
    "Vicuna 13B v1.2": ([1, 7, 24, 27, 19], [7, 12, 19, 25, 18]),
    "Claude v1": ([0, 3, 2, 21, 48], [1, 6, 6, 18, 50]),
    "GPT-3.5 Turbo": ([0, 2, 11, 38, 20], [1, 7, 14, 23, 37]),
    "GPT-4": ([0, 1, 6, 26, 40], [0, 4, 8, 20, 50]),
}
sc = np.arange(1, 6)
t3 = {}
for name, (a, b) in T3.items():
    a, b = np.array(a), np.array(b)
    t3[name] = {"n_claude_judge": int(a.sum()), "n_gpt4omini_judge": int(b.sum()),
                "mean_claude_judge": float((a * sc).sum() / a.sum()), "mean_gpt4omini_judge": float((b * sc).sum() / b.sum()),
                "share5_claude_judge": float(a[4] / a.sum()), "share5_gpt4omini_judge": float(b[4] / b.sum())}
a_c, a_g = np.array(T3["Claude v1"][0]), np.array(T3["GPT-4"][0])
b_c, b_g = np.array(T3["Claude v1"][1]), np.array(T3["GPT-4"][1])
# 두 후보의 5점 비율 차(Claude 판정자 시각)와 비짝 Fisher
p5 = stats.fisher_exact([[a_c[4], a_c.sum() - a_c[4]], [a_g[4], a_g.sum() - a_g[4]]])[1]
# 순서형 비교: 점수 분포 차이 (Mann-Whitney, 풀린 표에서 재구성)
def expand(c):
    return np.repeat(sc, c)
mw_claude = stats.mannwhitneyu(expand(a_c), expand(a_g), alternative="two-sided")
mw_gpt = stats.mannwhitneyu(expand(b_c), expand(b_g), alternative="two-sided")
# 차이의 차이: (Claude v1 평균 - GPT-4 평균)이 판정자 간에 다른가, 점수 단위 비모수 부트스트랩
rng = np.random.default_rng(1)
def boot_mean_diff(c1, c2, B=20000):
    x, y = expand(c1), expand(c2)
    return np.array([rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(B)])
dc = boot_mean_diff(a_c, a_g); dg = boot_mean_diff(b_c, b_g)
did = dc - dg
res["table3_mtbench_self_pref"] = {
    "rows": t3,
    "claude_judge_p5_claudev1_vs_gpt4": {"48/74": 48 / 74, "40/73": 40 / 73, "fisher_p": float(p5)},
    "mannwhitney_claude_judge_claudev1_vs_gpt4_p": float(mw_claude.pvalue),
    "mannwhitney_gpt4omini_judge_claudev1_vs_gpt4_p": float(mw_gpt.pvalue),
    "mean_diff_claudev1_minus_gpt4_claude_judge": float(a_c @ sc / a_c.sum() - a_g @ sc / a_g.sum()),
    "mean_diff_claudev1_minus_gpt4_gpt4omini_judge": float(b_c @ sc / b_c.sum() - b_g @ sc / b_g.sum()),
    "did_boot_ci95": [float(np.quantile(did, 0.025)), float(np.quantile(did, 0.975))],
    "note": "표의 합계(약 71-82)는 80문항 2턴 중 일부가 빠진 값으로 보이며 논문에 설명이 없다. 질문 단위 짝지음이 없어 비짝 검정이고, 판정자 두 모델의 질문 군집은 무시했다.",
}

# ------------------------------------------------------------------ ω 의 의미 산술
om = {}
for w in (0, 1, 2, 4, 8):
    EW = w / (1 + w)
    om[str(w)] = {"E_W": EW, "E_WR_product_if_J=K_equal": EW * EW}
res["omega_arithmetic"] = {"table": om, "note": "W ~ Beta(ωK,K) 평균 ω/(1+ω). 본문의 '기여 50%, 90%'는 E[W]이고 섭동 폭 W·R 의 평균은 그 제곱 (ω=1 이면 0.25, ω=8 이면 0.79). R_j ~ Beta(ωJ,J) 도 같은 평균."}

_c = lambda o: o.item() if hasattr(o, "item") else str(o)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=_c)
print(json.dumps(res, ensure_ascii=False, indent=1, default=_c))
