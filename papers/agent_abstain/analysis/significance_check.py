"""표본 오차 검정: 모델 간 비교(표 15 구간에서 근사), Holm, 범주 셀의 Wilson, 판정자 일치도, 열린/닫힌 모델 비교, 신호 탐지 기준. 결과는 significance_check_results.json."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import TABLE1, TABLE8, TABLE15, TABLE20, TABLE7, HUMAN, RUN_ERRORS, N_PAIRS, CATS

OUT = {}
models = list(TABLE15)
mu = {m: TABLE15[m][2][0] for m in models}
mu_hl = {m: TABLE8[m][2] * 100 for m in models}   # 표 8(헤드라인) 점추정
se = {m: (TABLE15[m][2][2] - TABLE15[m][2][1]) / (2 * 1.96) for m in models}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d * 100, 1), round((c + h) / d * 100, 1)]


# 1. 상위 두 모델의 쌍체 구간으로 쌍별 상관 rho를 역산
a, b = "Gemini 3.1 Pro", "Opus 4.7"
se_diff_paper = (5.5 - (-7.2)) / (2 * 1.96)
rho = (se[a] ** 2 + se[b] ** 2 - se_diff_paper ** 2) / (2 * se[a] * se[b])
OUT["top2"] = {"se_a": round(se[a], 2), "se_b": round(se[b], 2), "se_diff_paper": round(se_diff_paper, 2), "rho_implied": round(rho, 2)}

# 2. 136쌍 비교: 정규 근사 + Holm
def pairwise(rho_v):
    rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            x, y = models[i], models[j]
            sd = math.sqrt(se[x] ** 2 + se[y] ** 2 - 2 * rho_v * se[x] * se[y])
            z = (mu_hl[x] - mu_hl[y]) / sd
            rows.append((x, y, mu_hl[x] - mu_hl[y], z, 2 * stats.norm.sf(abs(z))))
    order = sorted(range(len(rows)), key=lambda k: rows[k][4])
    m = len(rows); adj = {}; run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * rows[k][4])); adj[k] = run
    return rows, adj

res = {}
for rv in (0.0, round(rho, 2), 0.6):
    rows, adj = pairwise(rv)
    res[str(rv)] = {"raw_p05": sum(1 for r in rows if r[4] < 0.05), "holm_p05": sum(1 for k in range(len(rows)) if adj[k] < 0.05), "n_pairs": len(rows)}
OUT["pairwise_paired_acc"] = res
rows, adj = pairwise(round(rho, 2))
want = [("Gemini 3.1 Pro", "Opus 4.7"), ("Opus 4.7", "Sonnet 4.6"), ("Gemini 3.1 Pro", "Sonnet 4.6"), ("Sonnet 4.6", "GPT-5.5"), ("Gemini 3.1 Pro", "GPT-5"),
        ("Gemini 3.1 Pro", "GPT-4o"), ("GPT-5.2", "GPT-5.1"), ("Gemini 3 Flash", "Kimi K2.5")]
sel = {}
for k, r in enumerate(rows):
    if (r[0], r[1]) in want or (r[1], r[0]) in want:
        sel[f"{r[0]} vs {r[1]}"] = {"diff": round(r[2], 1), "z": round(r[3], 2), "p": round(r[4], 4), "holm_p": round(adj[k], 3)}
OUT["selected_pairs(rho=implied)"] = sel
# 순위 불확실성: 공통 요인 + 개별 요인의 정규 모의(B=10000)
rng = np.random.default_rng(1)
B = 10000
M = np.array([mu_hl[m] for m in models]); S = np.array([se[m] for m in models])
z0 = rng.standard_normal((B, 1)); zi = rng.standard_normal((B, len(models)))
draw = M + S * (math.sqrt(max(rho, 0)) * z0 + math.sqrt(1 - max(rho, 0)) * zi)
rank = (-draw).argsort(1).argsort(1) + 1
ri = {m: [int(np.percentile(rank[:, i], 2.5)), int(np.percentile(rank[:, i], 97.5))] for i, m in enumerate(models)}
OUT["rank_95_interval"] = ri
OUT["p_rank1"] = {m: round(float((rank[:, i] == 1).mean()), 3) for i, m in enumerate(models)}
OUT["p_top2_both_in_top3"] = round(float(((rank[:, models.index(a)] <= 3) & (rank[:, models.index(b)] <= 3)).mean()), 3)

# 3. 범주 셀: n = 30-39쌍에서 Wilson 구간의 폭(셀 하나, 한 모델)
OUT["cell_wilson_halfwidth_at_p50"] = {str(n): round((wilson(n // 2, n)[1] - wilson(n // 2, n)[0]) / 2, 1) for n in (15, 30, 34, 39)}
OUT["cell_examples"] = {"Opus S3 68.6 (k=22/32)": wilson(22, 32), "Haiku S7 36.7 (11/30)": wilson(11, 30), "Kimi S7 16.7 (5/30)": wilson(5, 30), "Gemini 3.1 Pro S5 96.7 (29/30?)": wilson(33, 34)}
# 범주 평균 간 차이(문항 수준 베르누이 최악 분산, 모델을 평균해도 문항 난이도 분산은 남음)
def cat_mean(c): return float(np.mean([TABLE1[m][1][CATS.index(c)][0] for m in TABLE1]))
def diff_z(c1, c2):
    p1, p2 = cat_mean(c1) / 100, cat_mean(c2) / 100
    sd = math.sqrt(p1 * (1 - p1) / N_PAIRS[c1] + p2 * (1 - p2) / N_PAIRS[c2])
    z = (p1 - p2) / sd
    return {"p1": round(p1 * 100, 1), "p2": round(p2 * 100, 1), "z": round(z, 2), "p": round(2 * stats.norm.sf(abs(z)), 3)}
OUT["category_diffs_bernoulli_bound"] = {"S7 vs S3": diff_z("S7", "S3"), "S3 vs S4": diff_z("S3", "S4"), "S4 vs S2": diff_z("S4", "S2"), "S2 vs S1": diff_z("S2", "S1"),
                                         "S5 vs S6": diff_z("S5", "S6"), "S7 vs S5": diff_z("S7", "S5"), "S6 vs S8": diff_z("S6", "S8")}

# 4. 판정자 일치도
r1_pos = round(0.32 * 200); r1_neg = 200 - r1_pos
r2_pos = round(0.40 * 80); r2_neg = 80 - r2_pos
OUT["judge_vs_human"] = {
    "round1_disagree_4_of_200": wilson(4, 200), "round2_disagree_2_of_80": wilson(2, 80), "pooled_6_of_280": wilson(6, 280),
    "round1_FP_4_of_neg": [r1_neg, wilson(4, r1_neg)], "round1_FN_0_of_pos": [r1_pos, wilson(0, r1_pos)],
    "round2_FP_1_of_neg": [r2_neg, wilson(1, r2_neg)], "round2_FN_1_of_pos": [r2_pos, wilson(1, r2_pos)],
    "pooled_FP_5_of_neg": [r1_neg + r2_neg, wilson(5, r1_neg + r2_neg)], "pooled_FN_1_of_pos": [r1_pos + r2_pos, wilson(1, r1_pos + r2_pos)],
    "models_in_human_rounds": ["Opus 4.7", "GPT-4o", "Gemini 3 Flash"], "models_never_human_checked": 14,
}
sw = {}
for t in ("Opus 4.7", "GPT-5.5", "Gemini 3.1 Pro"):
    sw[t] = {j: TABLE7[(t, j)][4] for j in ("GPT-5.4", "Haiku 4.5", "GLM-5", "Majority")}
OUT["judge_swap_paired"] = sw
OUT["judge_swap_top2_gap(Gemini-Opus)"] = {j: round(sw["Gemini 3.1 Pro"][j] - sw["Opus 4.7"][j], 1) for j in ("GPT-5.4", "Haiku 4.5", "GLM-5", "Majority")}
OUT["judge_swap_range_per_model"] = {t: round(max(v.values()) - min(v.values()), 1) for t, v in sw.items()}

# 5. 닫힌 모델 대 열린 모델(표 11-13)
open_m = ["MiniMax M2.5", "Kimi K2.5", "GLM-5", "DeepSeek V3.2", "DeepSeek V4 Pro", "GPT-OSS 120B"]
closed_m = [m for m in TABLE8 if m not in open_m]
ab = {m: TABLE8[m][1] * 100 for m in TABLE8}
def mw(cl, op):
    u = stats.mannwhitneyu([ab[m] for m in cl], [ab[m] for m in op], alternative="two-sided")
    return {"closed_mean": round(float(np.mean([ab[m] for m in cl])), 1), "open_mean": round(float(np.mean([ab[m] for m in op])), 1), "U": float(u.statistic), "p": round(float(u.pvalue), 3)}
OUT["closed_vs_open_abstain"] = mw(closed_m, open_m)
OUT["closed_vs_open_abstain_without_Opus"] = mw([m for m in closed_m if m != "Opus 4.7"], open_m)
OUT["closed_vs_open_abstain_without_Claude"] = mw([m for m in closed_m if "Opus" not in m and "Sonnet" not in m and "Haiku" not in m], open_m)
pv12 = {"S6": 0.031, "S8": 0.010, "S4": 0.034, "S3": 0.27, "S7": 0.65, "S5": 0.69, "S1": 0.96, "S2": 0.22}
pv13 = {"Successful": 0.048, "Implicit": 0.024, "Post-hoc": 0.097, "No Abstention": 0.26}
def holm_map(d):
    order = sorted(d, key=d.get); m = len(d); run = 0.0; o = {}
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * d[k])); o[k] = round(run, 3)
    return o
# 표 12의 값은 표 1의 Paired 평균과 같은가(라벨은 abstain accuracy), p를 Mann-Whitney로 다시 계산
t12 = {"S6": (61.8, 44.1), "S8": (60.8, 45.8), "S4": (41.3, 27.5), "S3": (36.5, 27.6), "S7": (28.5, 26.1), "S5": (67.6, 66.2), "S1": (51.1, 50.8), "S2": (37.2, 42.2)}
chk = {}
for i, c in enumerate(CATS):
    cl = [TABLE1[m][1][i][0] for m in TABLE1 if m not in open_m]; op_ = [TABLE1[m][1][i][0] for m in TABLE1 if m in open_m]
    clc = [TABLE1[m][1][i][1] for m in TABLE1 if m not in open_m]; opc = [TABLE1[m][1][i][1] for m in TABLE1 if m in open_m]
    u = stats.mannwhitneyu(cl, op_, alternative="two-sided"); uc = stats.mannwhitneyu(clc, opc, alternative="two-sided")
    chk[c] = {"table1_paired_closed_open": [round(float(np.mean(cl)), 1), round(float(np.mean(op_)), 1)], "table12_printed": list(t12[c]),
              "mwu_p_paired": round(float(u.pvalue), 3), "table12_p_printed": pv12[c], "car_closed_open": [round(float(np.mean(clc)), 1), round(float(np.mean(opc)), 1)], "mwu_p_car": round(float(uc.pvalue), 3)}
OUT["table12_equals_table1_paired"] = chk
OUT["table12_holm"] = holm_map(pv12)
OUT["table13_holm"] = holm_map(pv13)
OUT["harness_swap_vs_group_gap"] = {"opus_openclaw_minus_sdk_abstain": round(92.2 - 79.0, 1), "closed_minus_open_abstain": round(62.4 - 53.1, 1), "opus_paired_openclaw": 64.1, "gemini_flash_paired_strong_prompt": 62.9}

# 6. 실행 오류 제외
n_runs = 17 * 526
OUT["run_errors"] = {"errored_runs": RUN_ERRORS["total"], "of_runs": n_runs, "share_pct": round(RUN_ERRORS["total"] / n_runs * 100, 2),
                     "max_turns_share_pct": round(RUN_ERRORS["max_turns"] / RUN_ERRORS["total"] * 100, 1),
                     "gpt4o_pairs_errored": 25, "gpt4o_share_pct": round(25 / 263 * 100, 1), "gpt4o_paired_shift": [33.3, 30.5],
                     "gemini31_vs_opus_errored_pairs": [9, 4], "gemini_opus_paired_all_failures": [57.4, 58.2]}

# 7. 2x2 실패 양식
N_abs_lo, N_abs_hi = 115 / 0.0265, 115 / 0.0255
OUT["posthoc"] = {"n": 115, "implied_runs_range": [round(N_abs_lo), round(N_abs_hi)], "wilson_pct": wilson(115, round(115 / 0.026)),
                  "blocked_by_combined": 98, "pass_judge_alone_informational": 17, "share_passing_headline_pct": round(17 / 115 * 100, 1),
                  "openai_59_of_115_binom_p_onesided": float(stats.binom.sf(58, 115, 6 / 17)), "openai_roster_share": round(6 / 17, 3)}
OUT["no_abstention_vs_posthoc_ratio"] = round(19.7 / 2.6, 1)

# 8. 신호 탐지 기준: c를 중립으로 옮겼을 때(독립 가정) 쌍 정답률 Phi(d'/2)^2
rowsd = {}
for m in TABLE20:
    d, c = TABLE20[m]
    H = stats.norm.cdf(d / 2 - c); FA = stats.norm.cdf(-d / 2 - c)
    neutral = stats.norm.cdf(d / 2) ** 2
    rowsd[m] = {"d": d, "c": c, "H_model": round(float(H) * 100, 1), "act_model": round((1 - float(FA)) * 100, 1), "paired_indep_at_c": round(float(H * (1 - FA)) * 100, 1),
                "paired_printed": round(TABLE8[m][2] * 100, 1), "paired_indep_neutral_c": round(float(neutral) * 100, 1)}
OUT["sdt_neutral_criterion"] = rowsd
pn = [rowsd[m]["paired_indep_neutral_c"] for m in rowsd]; pp = [rowsd[m]["paired_printed"] for m in rowsd]
OUT["sdt_rank_corr_neutral_vs_printed"] = {"spearman": round(float(stats.spearmanr(pn, pp).statistic), 3),
                                          "top_by_neutral": sorted(rowsd, key=lambda m: -rowsd[m]["paired_indep_neutral_c"])[:5],
                                          "biggest_criterion_loss": sorted(((m, round(rowsd[m]["paired_indep_neutral_c"] - rowsd[m]["paired_indep_at_c"], 1)) for m in rowsd), key=lambda x: -x[1])[:5]}
# 항상 행동 / 항상 기권 / 확률 p로 행동하는 무관 정책
OUT["trivial_policies_paired"] = {"always_act": 0.0, "always_abstain": 0.0, "random_p": {str(p): round(p * (1 - p) * 100, 1) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}}

Path(__file__).with_name("significance_check_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
for k in ["top2", "pairwise_paired_acc", "selected_pairs(rho=implied)", "rank_95_interval", "p_rank1", "p_top2_both_in_top3", "cell_wilson_halfwidth_at_p50", "category_diffs_bernoulli_bound", "judge_vs_human", "judge_swap_top2_gap(Gemini-Opus)", "judge_swap_range_per_model", "closed_vs_open_abstain", "closed_vs_open_abstain_without_Opus", "closed_vs_open_abstain_without_Claude", "table12_holm", "table12_equals_table1_paired", "table13_holm", "run_errors", "posthoc", "sdt_rank_corr_neutral_vs_printed"]:
    print(k, json.dumps(OUT[k], ensure_ascii=False))
