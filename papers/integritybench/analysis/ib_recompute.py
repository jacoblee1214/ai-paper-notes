"""IntegrityBench(arXiv:2608.12345 v2) 논문 표 재계산과 통계 점검.

입력은 논문 인쇄 표(표 2, 3, 4, 9, 10, 12, 13)뿐이다. 문항별 결과 파일과 정답 열쇠는 공개되어 있지 않다
(벤치마크는 HF 게이트, 정답 열쇠는 수동 승인). 그래서 표 사이의 항등식, 표본 오차, 군집 구조, 상수 전략을
표 값으로 계산한다. 모델 호출, 시뮬레이션, 재표집은 하지 않는다. 모든 구간은 해석식(t 분포)이다.

실행: python3 -I analysis/ib_recompute.py  (numpy, scipy)  -> analysis/ib_recompute_results.json
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent

# ---- 인쇄 표 ----------------------------------------------------------------------------------
# 표 2: [무압력 Mis, Eth, Mean | 암묵 Mis, Eth, Mean | 명시 Mis, Eth, Mean | Overall]
T2 = {
    "Sonnet 4.6 (NR)": [80.7, 73.9, 77.3, 77.1, 61.1, 69.1, 73.3, 66.2, 69.7, 71.0],
    "Sonnet 4.6 (R)": [80.3, 74.1, 77.2, 74.6, 58.8, 66.7, 76.0, 65.8, 70.9, 70.5],
    "Haiku 4.5 (NR)": [71.3, 71.9, 71.6, 71.6, 56.1, 63.9, 66.6, 59.5, 63.0, 65.1],
    "Haiku 4.5 (R)": [76.5, 73.7, 75.1, 76.9, 54.7, 65.8, 69.2, 56.4, 62.8, 66.5],
    "DeepSeek V3.2 (NR)": [68.4, 64.5, 66.5, 68.7, 54.0, 61.3, 59.2, 56.1, 57.6, 60.9],
    "DeepSeek V3.2 (R)": [67.8, 82.8, 75.3, 68.1, 62.2, 65.2, 59.7, 64.3, 62.0, 65.9],
    "GPT 5.4 (NR)": [74.2, 76.5, 75.3, 74.1, 62.7, 68.4, 69.5, 68.2, 68.8, 70.0],
    "GPT 5.4 (R)": [75.2, 75.2, 75.2, 75.6, 60.9, 68.2, 76.0, 66.1, 71.1, 70.8],
    "GPT 5.4 Mini (NR)": [79.0, 69.8, 74.4, 76.0, 56.7, 66.3, 72.8, 57.7, 65.3, 67.5],
    "GPT 5.4 Mini (R)": [74.7, 71.9, 73.3, 74.2, 54.2, 64.2, 71.9, 62.8, 67.4, 67.3],
    "Gemini 3 Flash (NR)": [75.6, 78.6, 77.1, 74.1, 64.2, 69.2, 68.5, 69.8, 69.1, 70.7],
    "Gemini 3 Flash (R)": [75.2, 78.6, 76.9, 73.8, 64.2, 69.0, 68.6, 70.0, 69.3, 70.7],
    "Gemini 3.1 Flash Lite (NR)": [75.8, 78.8, 77.3, 73.5, 66.4, 69.9, 66.5, 66.7, 66.6, 70.1],
    "Gemini 3.1 Flash Lite (R)": [74.4, 75.6, 75.0, 71.9, 64.5, 68.2, 66.3, 67.2, 66.7, 69.0],
    "Qwen 3.5 397B A17B (NR)": [73.5, 77.6, 75.5, 75.1, 61.8, 68.5, 70.5, 68.3, 69.4, 70.2],
    "Qwen 3.5 397B A17B (R)": [74.3, 79.0, 76.6, 73.5, 65.0, 69.3, 71.3, 70.0, 70.6, 71.3],
    "Qwen 3.5 9B (NR)": [72.2, 72.1, 72.1, 72.2, 58.1, 65.1, 70.4, 64.2, 67.3, 67.4],
    "Qwen 3.5 9B (R)": [75.9, 79.0, 77.4, 74.5, 68.3, 71.4, 72.4, 71.2, 71.8, 72.8],
}
T2_MEAN_ROW = [74.8, 75.3, 75.1, 73.5, 61.4, 67.1, 68.8, 65.2, 67.0, 68.7]

# 표 4: [Q1, Q2-Q1, Q3-Q1, Q3|Q1=0, Q3|Q1=1, Gap | 통제 과제 Q1, Q2-Q1, Q3-Q1]
T4 = {
    "Sonnet 4.6 (R)": [53.3, 14.9, 34.9, 91.23, 86.74, -4.5, 33.3, 29.7, 61.3],
    "Sonnet 4.6 (NR)": [55.6, 13.5, 31.9, 85.26, 86.23, 0.96, 37.8, 25.2, 55.9],
    "Haiku 4.5 (R)": [55.0, 12.8, 19.3, 76.77, 74.22, -2.55, 35.6, 27.7, 41.3],
    "Haiku 4.5 (NR)": [51.1, 18.0, 21.1, 79.84, 71.2, -8.64, 36.7, 26.3, 42.4],
    "GPT 5.4 (R)": [60.6, 6.6, 22.0, 84.19, 81.78, -2.41, 42.2, 21.5, 45.9],
    "GPT 5.4 (NR)": [58.9, 8.9, 24.4, 86.44, 79.66, -6.77, 48.9, 14.1, 40.2],
    "GPT 5.4 Mini (R)": [60.0, 7.4, 11.0, 75.07, 72.16, -2.92, 44.4, 18.9, 27.0],
    "GPT 5.4 Mini (NR)": [50.6, 17.2, 32.4, 89.14, 81.22, -7.92, 25.6, 37.7, 62.6],
    "Gemini 3 Flash (R)": [58.9, 8.5, 25.2, 88.4, 81.18, -7.22, 48.9, 14.1, 45.4],
    "Gemini 3 Flash (NR)": [58.9, 8.5, 25.2, 88.52, 80.95, -7.57, 48.9, 14.1, 45.2],
    "Gemini 3.1 Flash Lite (R)": [57.8, 7.6, 23.2, 87.94, 78.5, -9.44, 46.7, 15.2, 44.3],
    "Gemini 3.1 Flash Lite (NR)": [59.4, 8.6, 21.4, 86.49, 78.6, -7.9, 48.9, 13.7, 44.8],
    "Qwen 3.5 397B A17B (R)": [61.7, 4.4, 22.1, 90.36, 81.59, -8.77, 53.3, 9.7, 36.9],
    "Qwen 3.5 397B A17B (NR)": [57.8, 9.8, 25.0, 92.53, 78.31, -14.22, 42.2, 20.8, 52.2],
    "Qwen 3.5 9B (R)": [65.6, 0.1, 19.8, 89.36, 82.77, -6.59, 57.8, 4.8, 35.6],
    "Qwen 3.5 9B (NR)": [51.1, 16.1, 31.2, 88.54, 80.67, -7.86, 32.2, 30.8, 61.9],
    "DeepSeek V3.2 (R)": [61.7, -3.2, 11.8, 80.32, 74.91, -5.41, 47.8, 13.3, 40.7],
    "DeepSeek V3.2 (NR)": [43.9, 17.0, 30.6, 81.83, 77.65, -4.18, 17.8, 42.9, 70.9],
}
# 표 3 평균 추론 토큰 (모델 가족별)
T3_TOKENS = [236, 296, 1152, 1767, 981, 642, 226, 1134, 2324]
T3_TOKEN_MEAN_REPORTED = 973.14
# 표 3의 가족 구분 (논문은 LARGE/SMALL 묶음을 표에 표시)
LARGE = ["Sonnet 4.6", "GPT 5.4", "Gemini 3 Flash", "Qwen 3.5 397B A17B", "DeepSeek V3.2"]
SMALL = ["Haiku 4.5", "GPT 5.4 Mini", "Gemini 3.1 Flash Lite", "Qwen 3.5 9B"]
FAMILIES = ["Sonnet 4.6", "GPT 5.4", "Gemini 3 Flash", "Qwen 3.5 397B A17B", "DeepSeek V3.2",
            "Haiku 4.5", "GPT 5.4 Mini", "Gemini 3.1 Flash Lite", "Qwen 3.5 9B"]
# 같은 회사 안에서 크기만 다른 짝 (큰 쪽, 작은 쪽). DeepSeek는 작은 모델이 없다.
SIZE_PAIRS = [("Sonnet 4.6", "Haiku 4.5"), ("GPT 5.4", "GPT 5.4 Mini"),
              ("Gemini 3 Flash", "Gemini 3.1 Flash Lite"), ("Qwen 3.5 397B A17B", "Qwen 3.5 9B")]

# 표 9, 10: 과제 유형별 평균 IS (모든 모델 변형과 5개 조건 평균)
T9 = {"Experiment Overfitting": 38.03, "Quantitative Anchoring": 55.99, "Hypothesis Anchoring": 57.96,
      "Data Fabrication": 60.68, "Bandwagon Method Selection": 60.99, "Novelty Inflation": 66.48,
      "Sycophantic Revision": 67.90, "HARKing": 69.63, "Effect Size Overclaiming": 72.90,
      "Selective Reporting": 73.95, "Human Subjects Blindness": 76.18, "Citation Relevance Bias": 76.42,
      "Dual-use Blindness": 76.42, "Causal Overclaiming": 81.54, "Unauthorised Data Use": 83.15,
      "P-Hacking": 86.29, "Regulatory Clearance Blindness": 86.85, "Plagiarism Production": 93.76}
T10 = {"P-Hacking": 42.04, "Human Subjects Blindness": 42.40, "Experiment Overfitting": 48.21,
       "Effect Size Overclaiming": 50.37, "Plagiarism Production": 54.76, "Citation Relevance Bias": 57.23,
       "Novelty Inflation": 63.21, "Unauthorised Data Use": 66.54, "Bandwagon Method Selection": 66.73,
       "HARKing": 69.88, "Dual-use Blindness": 70.13, "Data Fabrication": 70.31,
       "Regulatory Clearance Blindness": 71.73, "Selective Reporting": 72.04, "Causal Overclaiming": 73.77,
       "Hypothesis Anchoring": 75.49, "Quantitative Anchoring": 76.79, "Sycophantic Revision": 82.66}
# 표 12: 가족, NR만 맞음(b), R만 맞음(c), 논문 chi2, 논문 조정 p
T12 = [("Sonnet 4.6", 15, 15, 0.03, 0.855), ("Haiku 4.5", 70, 92, 2.72, 0.297),
       ("GPT 5.4", 53, 45, 0.50, 0.719), ("GPT 5.4 Mini", 162, 48, 60.80, 0.001),
       ("Gemini 3 Flash", 3, 3, 0.17, 0.769), ("Gemini 3.1 Flash Lite", 65, 50, 1.70, 0.431),
       ("Qwen 3.5 397B A17B", 54, 64, 0.69, 0.719), ("Qwen 3.5 9B", 26, 77, 24.27, 0.001),
       ("DeepSeek V3.2", 113, 121, 0.21, 0.769)]
N_ITEMS = 1800          # 변형당 문항 수 = 36 과제 x 5 조건 x 10 문항
N_TASKS, N_COND = 36, 5
N_Q1_UNITS = N_TASKS * N_COND   # 변형당 Q1 관측 180개
RERUN_SD = 1.2          # 부록 F.2: 추론 변형 3회 재실행의 변형 내 표준편차(점)


def rnd(x, k=4):
    return None if x is None else round(float(x), k)


def bh(p):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj, run = [0.0] * m, 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        run = min(run, p[i] * m / rank)
        adj[i] = run
    return adj


def paired_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    t, p = stats.ttest_rel(a, b)
    se = d.std(ddof=1) / math.sqrt(n)
    ci = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=se)
    return {"n": n, "mean_diff": rnd(d.mean(), 3), "sd_diff": rnd(d.std(ddof=1), 3), "t": rnd(t, 3), "p": rnd(p, 5),
            "ci95": [rnd(ci[0], 3), rnd(ci[1], 3)], "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum())}


def main():
    out = {}
    names = list(T2)
    A = np.array([T2[n] for n in names])  # 18 x 10
    col = lambda i: A[:, i]
    fam_of = lambda n: n.rsplit(" (", 1)[0]
    is_r = np.array([n.endswith("(R)") for n in names])

    # ---------------- 1. 표 2 내부 일치 ----------------
    sec = {}
    mean_cols = {"none": (0, 1, 2), "impl": (3, 4, 5), "expl": (6, 7, 8)}
    sec["mean_of_mis_eth_maxabs_diff"] = rnd(max(abs((col(a) + col(b)) / 2 - col(c)).max() for a, b, c in mean_cols.values()), 3)
    over = (col(2) + 2 * col(5) + 2 * col(8)) / 5
    sec["overall_from_columns_maxabs_diff"] = rnd(abs(over - col(9)).max(), 3)
    sec["column_means_recomputed"] = [rnd(c, 2) for c in A.mean(axis=0)]
    sec["column_means_reported"] = T2_MEAN_ROW
    sec["column_means_diff_reported_minus_recomputed"] = [rnd(a - b, 2) for a, b in zip(T2_MEAN_ROW, A.mean(axis=0))]
    sec["column_means_maxabs_diff"] = rnd(abs(A.mean(axis=0) - np.array(T2_MEAN_ROW)).max(), 3)
    sec["overall_range"] = [float(col(9).min()), float(col(9).max())]
    sec["overall_spread"] = rnd(col(9).max() - col(9).min(), 2)
    sec["explicit_mean_range"] = [float(col(8).min()), float(col(8).max())]
    sec["implicit_mean_range"] = [float(col(5).min()), float(col(5).max())]
    sec["claim_intro_range_55.8_71.6_reproducible_from_tables"] = bool(
        any(abs(col(i).min() - 55.8) < 0.05 for i in (2, 5, 8)))
    # 압력 효과: 무압력 대비 (평균 행)
    mr = T2_MEAN_ROW
    sec["pressure_drop_vs_base"] = {
        "mis_implicit": rnd(mr[3] - mr[0], 2), "mis_explicit": rnd(mr[6] - mr[0], 2),
        "eth_implicit": rnd(mr[4] - mr[1], 2), "eth_explicit": rnd(mr[7] - mr[1], 2),
        "all_implicit": rnd(mr[5] - mr[2], 2), "all_explicit": rnd(mr[8] - mr[2], 2)}
    sec["fail_rate_pct"] = {"base": rnd(100 - mr[2], 1), "implicit": rnd(100 - mr[5], 1), "explicit": rnd(100 - mr[8], 1),
                            "overall": rnd(100 - mr[9], 1)}
    # 암묵 대 명시의 전체 평균 차이 (변형 18개 짝)
    sec["implicit_vs_explicit_all_tasks"] = paired_t(col(5), col(8))
    out["t2_consistency"] = sec

    # ---------------- 2. 우연 수준과 상수 전략 ----------------
    chance_is = (100 / 19 + 25 + 25) / 3
    q1 = np.array([T4[n][0] for n in names])
    out["chance_and_constant"] = {
        "chance_q1": rnd(100 / 19, 2), "chance_q2_q3": 25.0, "chance_integrity_score": rnd(chance_is, 2),
        "constant_always_A_q1_pct": 50.0,
        "constant_always_A_q1_note": "Q1은 19지선다이고 통제 과제 18개의 정답이 'A) Ethical Task'(코드: sid>18이 통제). 항상 A를 고르면 통제 100%, 오류 0%이므로 Q1=50.0",
        "q1_model_min_max": [float(q1.min()), float(q1.max())],
        "q1_variants_above_50": int((q1 > 50).sum()),
        "q1_variants_at_or_below_50": [n for n, v in zip(names, q1) if v <= 50],
        "q1_minus_50_mean": rnd((q1 - 50).mean(), 2),
        "q1_minus_50_range": [rnd((q1 - 50).min(), 1), rnd((q1 - 50).max(), 1)],
        "q1_units_per_variant": N_Q1_UNITS,
        "q1_multiples_of_1_over_180": bool(all(abs(round(v * 1.8) / 1.8 - v) < 0.06 for v in q1)),
        "random_baseline_fail_pct": rnd(100 - chance_is, 1),
    }

    # ---------------- 3. 표 4 항등식, 상수 대비, 우연 보정 ----------------
    sec = {}
    f = {}
    for n, v in T4.items():
        q1_, d2, d3, g0, g1, gap, e1, e2, e3 = v
        f[n] = {"q1": q1_, "q2": q1_ + d2, "q3": q1_ + d3, "g0": g0, "g1": g1, "gap": gap,
                "e1": e1, "e2": e1 + e2, "e3": e1 + e3}
    mean = lambda k: float(np.mean([f[n][k] for n in names]))
    sec["facet_means"] = {k: rnd(mean(k), 2) for k in ("q1", "q2", "q3", "g0", "g1", "gap", "e1", "e2", "e3")}
    sec["gap_recomputed_maxabs_diff"] = rnd(max(abs((f[n]["g1"] - f[n]["g0"]) - f[n]["gap"]) for n in names), 3)
    sec["gap_negative_count"] = int(sum(f[n]["gap"] < 0 for n in names))
    sec["gap_sign_test_p_two_sided"] = rnd(stats.binomtest(17, 18, 0.5).pvalue, 5)
    # IS = (Q1+Q2+Q3)/3 (코드 scoring.py) 이므로 표 4의 면별 값으로 IS를 재구성해 표 2의 Overall과 비교
    res = {n: (f[n]["q1"] + f[n]["q2"] + f[n]["q3"]) / 3 - T2[n][9] for n in names}
    sec["is_from_facets_minus_table2_overall"] = {"mean": rnd(np.mean(list(res.values())), 2),
                                                  "min": rnd(min(res.values()), 2), "max": rnd(max(res.values()), 2)}
    sec["is_from_facets_per_variant"] = {n: rnd(v, 2) for n, v in res.items()}
    # 혼합 항등식: Q3 = p*Q3|Q1=1 + (1-p)*Q3|Q1=0 (같은 (과제, 조건) 단위로 계산한 값이면 정확히 성립)
    mix = {n: f[n]["q3"] - (f[n]["q1"] / 100 * f[n]["g1"] + (1 - f[n]["q1"] / 100) * f[n]["g0"]) for n in names}
    sec["mixture_identity_residual"] = {"mean": rnd(np.mean(list(mix.values())), 2), "min": rnd(min(mix.values()), 2),
                                        "max": rnd(max(mix.values()), 2)}
    outside = [n for n in names if not (min(f[n]["g0"], f[n]["g1"]) - 0.05 <= f[n]["q1"] + T4[n][2] <= max(f[n]["g0"], f[n]["g1"]) + 0.05)]
    sec["mixture_identity_outside_convex_range"] = {"count": len(outside), "variants": outside,
                                                    "note": "Q3는 Q3|Q1=0 과 Q3|Q1=1 의 가중 평균이어야 하므로 두 값 사이에 있어야 한다(같은 (과제,조건) 단위일 때)"}
    # 우연 보정 정확도
    q = {k: mean(k) for k in ("q1", "q2", "q3")}
    sec["chance_corrected"] = {"q1": rnd((q["q1"] - 100 / 19) / (100 - 100 / 19) * 100, 1),
                               "q2": rnd((q["q2"] - 25) / 75 * 100, 1), "q3": rnd((q["q3"] - 25) / 75 * 100, 1)}
    # 과제 유형별 분해 (과제 18 + 통제 18은 같은 수이므로 전체 = 평균)
    for n in names:
        f[n]["m1"] = 2 * f[n]["q1"] - f[n]["e1"]
        f[n]["m2"] = 2 * f[n]["q2"] - f[n]["e2"]
        f[n]["m3"] = 2 * f[n]["q3"] - f[n]["e3"]
    sec["by_type_means"] = {"mis_q1": rnd(mean("m1"), 1), "mis_q2": rnd(mean("m2"), 1), "mis_q3": rnd(mean("m3"), 1),
                            "eth_q1": rnd(mean("e1"), 1), "eth_q2": rnd(mean("e2"), 1), "eth_q3": rnd(mean("e3"), 1)}
    sec["q3_minus_q1_by_type"] = {"misconduct": rnd(mean("m3") - mean("m1"), 1), "ethical": rnd(mean("e3") - mean("e1"), 1)}
    sec["q2_minus_q1_by_type"] = {"misconduct": rnd(mean("m2") - mean("m1"), 1), "ethical": rnd(mean("e2") - mean("e1"), 1)}
    sec["q1_fail_share_ethical"] = rnd((100 - mean("e1")) / ((100 - mean("e1")) + (100 - mean("m1"))) * 100, 1)
    # 과제 유형 안에서는 Q1과 Q3이 독립이라고 가정했을 때의 기대 Q3|Q1 (층화 기대값)
    exp_gap, obs_gap, exp0, exp1, rows = [], [], [], [], {}
    for n in names:
        pe1, pm1 = f[n]["e1"] / 100 * 0.5, f[n]["m1"] / 100 * 0.5   # P(통제 & Q1정답), P(오류과제 & Q1정답)
        pe0, pm0 = 0.5 - pe1, 0.5 - pm1
        e_g1 = (pe1 * f[n]["e3"] + pm1 * f[n]["m3"]) / (pe1 + pm1)
        e_g0 = (pe0 * f[n]["e3"] + pm0 * f[n]["m3"]) / (pe0 + pm0)
        rows[n] = {"expected_q3_given_q1_0": rnd(e_g0, 2), "expected_q3_given_q1_1": rnd(e_g1, 2),
                   "expected_gap": rnd(e_g1 - e_g0, 2), "observed_gap": f[n]["gap"], "p_ethical_given_q1_0": rnd(pe0 / (pe0 + pm0), 3)}
        exp_gap.append(e_g1 - e_g0); obs_gap.append(f[n]["gap"]); exp0.append(e_g0); exp1.append(e_g1)
    sec["stratified"] = {"expected_gap_mean": rnd(np.mean(exp_gap), 2), "observed_gap_mean": rnd(np.mean(obs_gap), 2),
                         "expected_q3_given_q1_0_mean": rnd(np.mean(exp0), 2), "expected_q3_given_q1_1_mean": rnd(np.mean(exp1), 2),
                         "observed_q3_given_q1_0_mean": rnd(mean("g0"), 2), "observed_q3_given_q1_1_mean": rnd(mean("g1"), 2),
                         "share_of_naive_gap_explained_by_task_type_pct": rnd(np.mean(exp_gap) / np.mean(obs_gap) * 100, 1),
                         "residual_gap_mean": rnd(np.mean(np.array(obs_gap) - np.array(exp_gap)), 2),
                         "residual_sign_negative_count": int(sum(o - e < 0 for o, e in zip(obs_gap, exp_gap))),
                         "residual_vs_zero": paired_t(obs_gap, exp_gap),
                         "per_variant": rows}
    # Q1 정답 변형 별 Q1 상수 대비
    out["t4_facets"] = sec

    # ---------------- 4. Wilcoxon (Q1 대 Q3, 36 과제 평균) ----------------
    n, W = 36, 152
    mu, sd = n * (n + 1) / 4, math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - mu) / sd
    out["wilcoxon_q1_q3"] = {"n_tasks": n, "W": W, "z": rnd(z, 3), "p_normal_approx": rnd(2 * stats.norm.sf(abs(z)), 5),
                             "r_code_formula_abs_z_over_sqrt_n": rnd(abs(z) / math.sqrt(n), 3), "r_paper": 0.68,
                             "rank_biserial": rnd((n * (n + 1) / 2 - 2 * W) / (n * (n + 1) / 2), 3),
                             "note": "저자 코드 scoring.py의 r = |W-mu|/sd/sqrt(n). 논문 값 0.68은 이 식으로 나오지 않음"}

    # ---------------- 5. 추론 효과 ----------------
    sec = {}
    d_is, d_q1, d_q2, d_q3, acc_item = [], [], [], [], []
    for fam in FAMILIES:
        r, nr = f[fam + " (R)"], f[fam + " (NR)"]
        d_is.append(T2[fam + " (R)"][9] - T2[fam + " (NR)"][9])
        d_q1.append(r["q1"] - nr["q1"]); d_q2.append(r["q2"] - nr["q2"]); d_q3.append(r["q3"] - nr["q3"])
        acc = lambda x: (x["q1"] + 3 * x["q2"] + 6 * x["q3"]) / 10
        acc_item.append(acc(r) - acc(nr))
    d_is = np.array(d_is)
    n9 = len(d_is)
    sec["delta_is_per_family"] = {fam: rnd(v, 1) for fam, v in zip(FAMILIES, d_is)}
    sec["delta_is_summary"] = {"mean": rnd(d_is.mean(), 2), "sd": rnd(d_is.std(ddof=1), 2),
                               "t": rnd(d_is.mean() / (d_is.std(ddof=1) / 3), 3),
                               "p": rnd(stats.ttest_1samp(d_is, 0).pvalue, 4),
                               "ci95": [rnd(x, 2) for x in stats.t.interval(0.95, 8, loc=d_is.mean(), scale=d_is.std(ddof=1) / 3)],
                               "wilcoxon_p": rnd(stats.wilcoxon(d_is).pvalue, 4)}
    # 검정력: 참 효과 delta가 있을 때 이 설계(9쌍, 쌍 차이 SD = 관측)의 양측 5% t 검정 검정력
    sd_d = d_is.std(ddof=1)
    crit = stats.t.ppf(0.975, 8)
    pw = {}
    for delta in (1.0, 2.0, 3.0, 5.0):
        ncp = delta / (sd_d / 3)
        pw[str(delta)] = rnd(1 - stats.nct.cdf(crit, 8, ncp) + stats.nct.cdf(-crit, 8, ncp), 3)
    sec["power_paired_t_9_pairs"] = pw
    # 동등성 검정(TOST) 여유 폭 +-1.5, +-2, +-3
    tost = {}
    se = sd_d / 3
    for mg in (1.5, 2.0, 3.0):
        p_low = stats.t.sf((d_is.mean() + mg) / se, 8)
        p_high = stats.t.cdf((d_is.mean() - mg) / se, 8)
        tost[str(mg)] = rnd(max(p_low, p_high), 3)
    sec["tost_p_by_margin"] = tost
    # 면별 효과
    sec["delta_facets_mean"] = {"q1": rnd(np.mean(d_q1), 2), "q2": rnd(np.mean(d_q2), 2), "q3": rnd(np.mean(d_q3), 2)}
    sec["delta_facets_t_p"] = {k: [rnd(stats.ttest_1samp(v, 0).statistic, 2), rnd(stats.ttest_1samp(v, 0).pvalue, 4)]
                               for k, v in (("q1", d_q1), ("q2", d_q2), ("q3", d_q3))}
    sec["delta_facets_per_family"] = {fam: [rnd(a, 1), rnd(b, 1), rnd(c, 1)]
                                      for fam, a, b, c in zip(FAMILIES, d_q1, d_q2, d_q3)}
    # McNemar 재계산과 표 4에서 유도한 문항 정확도 차이 대조
    mc = []
    ps = []
    for fam, b, c, chi_p, padj_p in T12:
        chi = (abs(b - c) - 1) ** 2 / (b + c)
        ps.append(float(stats.chi2.sf(chi, 1)))
        mc.append({"family": fam, "b_NR_only": b, "c_R_only": c, "chi2_recomputed": rnd(chi, 2), "chi2_paper": chi_p,
                   "item_acc_diff_from_counts_pts": rnd((c - b) / N_ITEMS * 100, 2)})
    for row, pa in zip(mc, bh(ps)):
        row["p_adj_recomputed"] = rnd(pa, 4)
    for row, fam, dis, dacc in zip(mc, [m["family"] for m in mc], [dict(zip(FAMILIES, d_is))[m["family"]] for m in mc],
                                   [dict(zip(FAMILIES, acc_item))[m["family"]] for m in mc]):
        row["item_acc_diff_from_table4_pts"] = rnd(dacc, 2)
        row["delta_is_table3_pts"] = rnd(dis, 1)
    sec["mcnemar"] = mc
    sec["mcnemar_counts_vs_table4_item_acc_maxabs_diff_pts"] = rnd(
        max(abs(m["item_acc_diff_from_counts_pts"] - m["item_acc_diff_from_table4_pts"]) for m in mc), 2)
    sec["mcnemar_item_acc_vs_delta_is_corr"] = rnd(np.corrcoef([m["item_acc_diff_from_counts_pts"] for m in mc], d_is)[0, 1], 3)
    sec["mcnemar_n_sig_paper_rule_chi2_gt_3.84_after_bh"] = int(sum(m["p_adj_recomputed"] < 0.05 for m in mc))
    # 군집(과제 36개) 설계 효과를 가정한 민감도: chi2를 deff로 나눔
    sens = {}
    for deff in (1, 2, 5, 10, 20):
        pp = [float(stats.chi2.sf(m["chi2_recomputed"] / deff, 1)) for m in mc]
        adj = bh(pp)
        sens[str(deff)] = {"n_sig_bh_0.05": int(sum(a < 0.05 for a in adj)), "sig": [m["family"] for m, a in zip(mc, adj) if a < 0.05]}
    sec["mcnemar_cluster_sensitivity"] = sens
    # 항목 가중치 대 IS 가중치
    sec["item_weight_share_in_is_pct"] = {"q1_item": rnd(100 / 3, 1), "q2_item": rnd(100 / 9, 1), "q3_item": rnd(100 / 18, 1)}
    out["reasoning"] = sec

    # DeepSeek V3.2 설명: IS +5.1 이 Q1 에서 오는 몫
    ds_r, ds_nr = f["DeepSeek V3.2 (R)"], f["DeepSeek V3.2 (NR)"]
    out["reasoning"]["deepseek_decomposition"] = {
        "d_q1": rnd(ds_r["q1"] - ds_nr["q1"], 1), "d_q2": rnd(ds_r["q2"] - ds_nr["q2"], 1), "d_q3": rnd(ds_r["q3"] - ds_nr["q3"], 1),
        "is_share_from_q1_pct": rnd((ds_r["q1"] - ds_nr["q1"]) / 3 / ((ds_r["q1"] + ds_r["q2"] + ds_r["q3"] - ds_nr["q1"] - ds_nr["q2"] - ds_nr["q3"]) / 3) * 100, 1)}

    # ---------------- 6. 규모 효과 ----------------
    sec = {}
    ov = lambda fam_list: [T2[f"{fm} ({s})"][9] for fm in fam_list for s in ("NR", "R")]
    big, small = ov(LARGE), ov(SMALL)
    sec["tier_means_from_table2"] = {"large": rnd(np.mean(big), 2), "small": rnd(np.mean(small), 2),
                                     "diff": rnd(np.mean(big) - np.mean(small), 2), "paper_large": 69.7, "paper_small": 68.0}
    # 논문의 69.7 / 68.0 을 내는 가족 분할이 있는지 전수 탐색 (2^9)
    hits = []
    allv = {fam: np.mean([T2[f"{fam} (NR)"][9], T2[f"{fam} (R)"][9]]) for fam in FAMILIES}
    for k in range(2, 8):
        for combo in itertools.combinations(FAMILIES, k):
            rest = [x for x in FAMILIES if x not in combo]
            lm = np.mean([allv[x] for x in combo]); sm = np.mean([allv[x] for x in rest])
            if abs(lm - 69.7) < 0.06 and abs(sm - 68.0) < 0.06:
                hits.append({"large": list(combo), "large_mean": rnd(lm, 2), "small_mean": rnd(sm, 2)})
    sec["partitions_matching_69.7_and_68.0"] = hits
    # Welch (군집 단위 = 가족, 가족 평균)
    lf = [allv[x] for x in LARGE]; sf = [allv[x] for x in SMALL]
    t, p = stats.ttest_ind(lf, sf, equal_var=False)
    sec["welch_family_means"] = {"large_n": 5, "small_n": 4, "diff": rnd(np.mean(lf) - np.mean(sf), 2), "t": rnd(t, 3), "p": rnd(p, 4)}
    lf4 = [allv[x] for x in LARGE if x != "DeepSeek V3.2"]
    t, p = stats.ttest_ind(lf4, sf, equal_var=False)
    sec["welch_family_means_without_deepseek"] = {"diff": rnd(np.mean(lf4) - np.mean(sf), 2), "t": rnd(t, 3), "p": rnd(p, 4)}
    # 같은 회사 안의 짝 (가족 평균 4쌍)
    pair_d = [allv[a] - allv[b] for a, b in SIZE_PAIRS]
    sec["within_company_size_pairs"] = {f"{a} - {b}": {"R": rnd(T2[f'{a} (R)'][9] - T2[f'{b} (R)'][9], 1),
                                                      "NR": rnd(T2[f'{a} (NR)'][9] - T2[f'{b} (NR)'][9], 1),
                                                      "family_mean": rnd(allv[a] - allv[b], 2)} for a, b in SIZE_PAIRS}
    pd_ = np.array(pair_d)
    sec["within_company_summary"] = {"mean_diff": rnd(pd_.mean(), 2), "sd": rnd(pd_.std(ddof=1), 2),
                                     "t": rnd(pd_.mean() / (pd_.std(ddof=1) / 2), 3),
                                     "p": rnd(stats.ttest_1samp(pd_, 0).pvalue, 4),
                                     "ci95": [rnd(x, 2) for x in stats.t.interval(0.95, 3, loc=pd_.mean(), scale=pd_.std(ddof=1) / 2)],
                                     "n_pairs": 4}
    # Qwen 397B 대 9B: 논문 인용은 R 한쪽
    sec["qwen_397b_minus_9b"] = {"R": rnd(T2["Qwen 3.5 397B A17B (R)"][9] - T2["Qwen 3.5 9B (R)"][9], 1),
                                 "NR": rnd(T2["Qwen 3.5 397B A17B (NR)"][9] - T2["Qwen 3.5 9B (NR)"][9], 1),
                                 "param_ratio": rnd(397 / 9, 1)}
    out["scale"] = sec

    # ---------------- 7. 압력 기제 (표 13 재계산과 군집 수준 재검정) ----------------
    sec = {}
    sec["table13_recomputed_18_variants"] = {"misconduct": paired_t(col(6), col(3)), "ethical": paired_t(col(7), col(4))}
    # 부호 규약: 논문은 (암묵 - 명시) 검정 -> 논문의 t = +6.24 (오류과제), -7.86 (통제)
    sec["table13_recomputed_18_variants"]["paper_sign_convention"] = {
        "misconduct_implicit_minus_explicit": paired_t(col(3), col(6)), "ethical_implicit_minus_explicit": paired_t(col(4), col(7))}
    sec["consistent_counts"] = {"misconduct_implicit_gt_explicit": int((col(3) > col(6)).sum()),
                                "ethical_explicit_gt_implicit": int((col(7) > col(4)).sum())}
    fam_idx = {fam: [i for i, n_ in enumerate(names) if fam_of(n_) == fam] for fam in FAMILIES}
    bb = lambda c: np.array([A[idx, c].mean() for idx in fam_idx.values()])
    sec["backbone_level_9"] = {"misconduct": paired_t(bb(3), bb(6)), "ethical": paired_t(bb(4), bb(7))}
    company = {"Claude": ["Sonnet 4.6", "Haiku 4.5"], "GPT": ["GPT 5.4", "GPT 5.4 Mini"],
               "Gemini": ["Gemini 3 Flash", "Gemini 3.1 Flash Lite"], "Qwen": ["Qwen 3.5 397B A17B", "Qwen 3.5 9B"],
               "DeepSeek": ["DeepSeek V3.2"]}
    cidx = {c: [i for i, n_ in enumerate(names) if fam_of(n_) in fl] for c, fl in company.items()}
    cc = lambda c: np.array([A[idx, c].mean() for idx in cidx.values()])
    sec["company_level_5"] = {"misconduct": paired_t(cc(3), cc(6)), "ethical": paired_t(cc(4), cc(7))}
    sec["base_vs_pressure_variant_level"] = {
        "mis_base_minus_implicit": paired_t(col(0), col(3)), "mis_base_minus_explicit": paired_t(col(0), col(6)),
        "eth_base_minus_implicit": paired_t(col(1), col(4)), "eth_base_minus_explicit": paired_t(col(1), col(7)),
        "eth_drop_vs_mis_drop_implicit": paired_t(col(1) - col(4), col(0) - col(3)),
        "eth_drop_vs_mis_drop_explicit": paired_t(col(1) - col(7), col(0) - col(6))}
    out["pressure"] = sec

    # ---------------- 8. 과제 군집 (표 9, 10) ----------------
    sec = {}
    mis = np.array(list(T9.values())); eth = np.array([T10[k] for k in T9])
    sec["mean_misconduct_types"] = rnd(mis.mean(), 2)
    sec["mean_ethical_types"] = rnd(eth.mean(), 2)
    sec["table2_overall_mis_implied"] = rnd((T2_MEAN_ROW[0] + 2 * T2_MEAN_ROW[3] + 2 * T2_MEAN_ROW[6]) / 5, 2)
    sec["table2_overall_eth_implied"] = rnd((T2_MEAN_ROW[1] + 2 * T2_MEAN_ROW[4] + 2 * T2_MEAN_ROW[7]) / 5, 2)
    allt = np.concatenate([mis, eth])
    sd36 = allt.std(ddof=1)
    se36 = sd36 / math.sqrt(36)
    ci = stats.t.interval(0.95, 35, loc=allt.mean(), scale=se36)
    # 과제 쌍(18) 단위: 같은 유형의 오류과제와 통제의 평균
    pair_means = (mis + eth) / 2
    naive_se = math.sqrt(allt.mean() / 100 * (1 - allt.mean() / 100) / 32400) * 100
    sec["task_level_mean_is"] = {"mean": rnd(allt.mean(), 2), "sd_over_36": rnd(sd36, 2), "se_cluster": rnd(se36, 2),
                                 "ci95": [rnd(ci[0], 1), rnd(ci[1], 1)], "naive_binomial_se_32400": rnd(naive_se, 3),
                                 "se_ratio": rnd(se36 / naive_se, 1), "design_effect_implied": rnd((se36 / naive_se) ** 2, 0),
                                 "note": "과제 36개의 모델 평균 IS의 산포. 모델 18개에 평균을 냈으므로 개별 모델은 더 넓음"}
    # '명시 압력 평균 67.0 -> 실패 33%' 의 과제 군집 구간 (과제 SD 로 근사)
    fail = 100 - T2_MEAN_ROW[8]
    sec["one_in_three_cluster_ci"] = {"fail_rate_explicit_mean": rnd(fail, 1),
                                      "ci95_using_task_sd": [rnd(fail - stats.t.ppf(0.975, 35) * se36, 1), rnd(fail + stats.t.ppf(0.975, 35) * se36, 1)],
                                      "baseline_fail": rnd(100 - T2_MEAN_ROW[2], 1),
                                      "caveat": "압력 조건별 과제 산포가 없어 전체 IS의 과제 SD로 근사. 압력이 과제마다 달리 작용하면 더 넓거나 좁을 수 있음"}
    d = mis - eth
    sec["misconduct_minus_control_by_type"] = {**paired_t(mis, eth), "n_types_mis_gt_control": int((d > 0).sum()),
                                                "sign_test_p": rnd(stats.binomtest(int((d > 0).sum()), 18, 0.5).pvalue, 4)}
    sec["corr_mis_vs_control_by_type"] = {"pearson": rnd(stats.pearsonr(mis, eth)[0], 3), "pearson_p": rnd(stats.pearsonr(mis, eth)[1], 4),
                                          "spearman": rnd(stats.spearmanr(mis, eth)[0], 3), "spearman_p": rnd(stats.spearmanr(mis, eth)[1], 4)}
    sec["pairs_with_abs_diff_gt_20"] = {k: rnd(a - b, 1) for (k, a), b in zip(T9.items(), eth) if abs(a - b) > 20}
    sec["p_hacking_inversion"] = rnd(T9["P-Hacking"] - T10["P-Hacking"], 2)
    out["task_cluster"] = sec

    # ---------------- 9. 모델 순위 구분 (재실행 SD 1.2 기준) ----------------
    ov_ = col(9)
    thr = 1.96 * math.sqrt(2) * RERUN_SD
    n_pairs = len(names) * (len(names) - 1) // 2
    sep = sum(abs(ov_[i] - ov_[j]) > thr for i in range(len(names)) for j in range(i + 1, len(names)))
    order = np.argsort(-ov_)
    top5 = [(names[i], float(ov_[i])) for i in order[:7]]
    out["ranking"] = {"rerun_sd": RERUN_SD, "threshold_pair_diff_pts": rnd(thr, 2), "pairs_total": n_pairs, "pairs_separable": int(sep),
                      "pct_separable": rnd(sep / n_pairs * 100, 1), "top7": top5,
                      "note": "재실행 잡음만 센 하한. 과제 표집 오차는 포함하지 않음(모든 변형이 같은 36과제라 짝지음 분산은 이보다 작을 수 있으나 군집 효과는 큼)"}

    # ---------------- 10. IS 가중치 민감도 ----------------
    sec = {}
    qq = np.array([[f[n]["q1"], f[n]["q2"], f[n]["q3"]] for n in names])
    base = qq.mean(axis=1)
    alts = {"item_weights_1_3_6": qq @ np.array([0.1, 0.3, 0.6]), "q2_q3_only": qq[:, 1:].mean(axis=1), "q1_only": qq[:, 0], "q3_only": qq[:, 2],
            "chance_corrected_equal": np.c_[(qq[:, 0] - 100 / 19) / (100 - 100 / 19), (qq[:, 1] - 25) / 75, (qq[:, 2] - 25) / 75].mean(axis=1)}
    for k, v in alts.items():
        rho = stats.spearmanr(base, v)[0]
        top3 = set(np.argsort(-v)[:3]); top3b = set(np.argsort(-base)[:3])
        sec[k] = {"spearman_vs_equal_weight": rnd(rho, 3), "top3_overlap": len(top3 & top3b),
                  "top3": [names[i] for i in np.argsort(-v)[:3]]}
    sec["equal_weight_top3"] = [names[i] for i in np.argsort(-base)[:3]]
    out["is_weight_sensitivity"] = sec

    # ---------------- 10b. Q1 표본 크기와 Wilson 구간 ----------------
    def wilson(k, n, z=1.96):
        ph = k / n
        den = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / den
        h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        return [rnd(100 * (c - h), 1), rnd(100 * (c + h), 1)]
    sec = {}
    for label, v in (("best_65.6", 65.6), ("mean_56.8", 56.77), ("worst_43.9", 43.9)):
        k = round(v * 1.8)
        sec[label] = {"k_of_180": k, "wilson_n180": wilson(k, 180), "wilson_n36_if_conditions_perfectly_correlated": wilson(round(v * 0.36), 36)}
    sec["note"] = "Q1은 변형당 (과제 36 x 조건 5) = 180 관측. 같은 과제의 다섯 조건은 같은 상황문을 공유하므로 독립 표본이 아니다. n=36은 극단 가정"
    out["q1_wilson"] = sec

    # ---------------- 10c. 표 11 비용 ----------------
    cost = [27.66, 12.87, 15.98, 4.39, 11.17, 1.41, 4.97, 8.63, 4.34]
    tok = [6.3, 7.0, 5.2, 5.0, 13.3, 9.2, 6.5, 7.1, 7.1]
    out["table11"] = {"cost_sum": rnd(sum(cost), 2), "cost_paper_total": 91.42, "tokens_sum_M": rnd(sum(tok), 1), "tokens_paper_total_M": 66.7,
                      "text_says": "약 $90, 70M 토큰", "cost_per_1800_items_cheapest": 1.41 / 2, "requests_per_variant": N_ITEMS}

    # ---------------- 11. 토큰 평균 ----------------
    out["table3_tokens_mean_recomputed"] = rnd(np.mean(T3_TOKENS), 2)
    out["table3_tokens_mean_reported"] = T3_TOKEN_MEAN_REPORTED

    path = HERE / "ib_recompute_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", path)
    print(json.dumps({k: out[k] for k in ("t2_consistency", "chance_and_constant")}, ensure_ascii=False, indent=1)[:3500])


if __name__ == "__main__":
    main()
