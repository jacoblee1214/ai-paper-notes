"""FuRA 인쇄된 표의 재계산과 통계 점검 (표 수치만 사용, 학습·추론 없음).

출력: recompute_results.json
  A. 평균열 재계산 (Table 3, 5, 14, 16, 17, 18)과 본문 증분 문장 대조
  B. 표 사이 일치 (Table 4=15, Table 8 = Table 14 시드 43 = Table 18 ...)
  C. GRIM류 점검: 3 시드 평균·표준편차가 정수 격자에서 가능한가 (Table 15)
  D. Table 15 Welch t 검정 (n=3 시드) + Holm
  E. 상용 상식 8과제: 시험 표본 오차로 본 차이의 z 값 (시험 크기는 공개 벤치마크 관례값, 가정)
  F. SVD FT 대 Full FT (Fig 3c, Fig 10c) 최소 검출 가능 차이
"""
import itertools
import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}

TASKS = ["BoolQ", "PIQA", "SIQA", "HellaSwag", "Wino", "ARC-e", "ARC-c", "OBQA"]
# ---- Table 3 (논문 인쇄값): 이름 -> (보고 평균, [8과제]) --------------------------------------
T3 = {
    "L2/Full FT": (83.53, [73.8, 84.2, 81.0, 94.7, 85.2, 88.9, 75.6, 84.8]),
    "L2/LoRA": (81.25, [70.8, 82.8, 79.4, 92.9, 83.4, 86.3, 71.6, 82.8]),
    "L2/DoRA": (81.80, [71.3, 83.4, 80.1, 92.3, 84.0, 86.1, 71.4, 85.8]),
    "L2/PiSSA": (82.36, [72.5, 85.3, 80.8, 87.2, 86.1, 87.1, 74.3, 85.6]),
    "L2/FuRA": (84.41, [74.6, 86.7, 82.5, 95.2, 86.3, 89.0, 75.6, 85.4]),
    "L3/Full FT": (86.64, [75.4, 88.0, 81.8, 96.5, 89.3, 93.1, 83.0, 86.0]),
    "L3/LoRA": (83.46, [71.8, 85.3, 80.9, 93.4, 84.5, 90.0, 77.0, 84.8]),
    "L3/DoRA": (85.04, [74.6, 87.4, 81.2, 94.7, 87.1, 89.4, 79.5, 86.4]),
    "L3/PiSSA": (85.90, [74.9, 87.7, 82.3, 95.3, 87.7, 92.9, 81.4, 87.0]),
    "L3/MiLoRA": (84.96, [73.7, 87.3, 80.7, 94.3, 87.2, 91.2, 78.9, 86.4]),
    "L3/RandLoRA": (83.28, [73.1, 85.5, 79.4, 93.1, 85.9, 87.9, 75.9, 85.4]),
    "L3/FuRA": (88.01, [76.5, 90.4, 83.0, 96.8, 89.9, 93.7, 84.5, 89.3]),
    # Table 16 (QFuRA 부록)
    "Q/QLoRA": (83.89, [72.7, 86.6, 80.8, 93.7, 85.4, 89.9, 76.2, 85.8]),
    "Q/QDoRA": (86.34, [75.5, 88.0, 81.1, 95.9, 88.4, 91.8, 82.0, 88.0]),
    "Q/QFuRA": (87.30, [73.0, 89.9, 82.7, 96.6, 89.1, 93.1, 83.4, 90.6]),
}
A = {}
for k, (rep, v) in T3.items():
    A[k] = {"reported": rep, "recomputed": round(float(np.mean(v)), 3), "diff": round(float(np.mean(v)) - rep, 3)}
R["A_table3_16_avg"] = A
R["A_table3_16_max_abs_diff"] = max(abs(x["diff"]) for x in A.values())

# ---- Table 17 (VLM) ------------------------------------------------------------------------
T17 = {
    "Full FT": (66.5, [78.5, 61.9, 50.0, 66.8, 58.2, 85.9, 64.3]),
    "LoRA": (66.9, [79.1, 62.9, 47.8, 68.4, 58.2, 86.4, 66.1]),
    "DoRA": (67.6, [78.6, 62.9, 52.2, 69.9, 57.0, 87.2, 66.1]),
    "FuRA": (67.6, [78.7, 62.7, 54.4, 67.3, 58.1, 86.6, 64.5]),
}
R["A_table17_avg"] = {k: {"reported": rep, "recomputed": round(float(np.mean(v)), 3),
                          "diff": round(float(np.mean(v)) - rep, 3),
                          "outside_rounding(+-0.05)": abs(float(np.mean(v)) - rep) > 0.05 + 1e-9}
                      for k, (rep, v) in T17.items()}
R["A_table17_FuRA_minus_FullFT_recomputed"] = round(float(np.mean(T17["FuRA"][1]) - np.mean(T17["Full FT"][1])), 3)
R["A_table17_FuRA_minus_DoRA_recomputed"] = round(float(np.mean(T17["FuRA"][1]) - np.mean(T17["DoRA"][1])), 3)
R["A_table17_per_task_FuRA_minus_DoRA"] = [round(a - b, 1) for a, b in zip(T17["FuRA"][1], T17["DoRA"][1])]

# ---- Table 14 (시드 스윕) --------------------------------------------------------------------
T14 = {42: [76.30, 90.60, 83.00, 96.80, 90.10, 93.80, 85.40, 89.00],
       43: [76.60, 89.90, 83.20, 96.80, 89.70, 93.60, 84.10, 89.40],
       44: [76.50, 90.80, 82.80, 96.90, 89.80, 93.60, 84.00, 89.60]}
rep14 = {42: 88.13, 43: 87.91, 44: 88.00}
seed_avgs = {s: float(np.mean(v)) for s, v in T14.items()}
R["A_table14"] = {
    "per_seed_avg_recomputed": {s: round(x, 3) for s, x in seed_avgs.items()},
    "per_seed_avg_reported": rep14,
    "mean_of_seed_avgs": round(float(np.mean(list(seed_avgs.values()))), 3),
    "std_of_seed_avgs_ddof1": round(float(np.std(list(seed_avgs.values()), ddof=1)), 3),
    "task_mean": [round(float(np.mean([T14[s][i] for s in T14])), 2) for i in range(8)],
    "task_std_ddof1": [round(float(np.std([T14[s][i] for s in T14], ddof=1)), 2) for i in range(8)],
    "task_std_ddof0": [round(float(np.std([T14[s][i] for s in T14], ddof=0)), 2) for i in range(8)],
    "avg_std_ddof0": round(float(np.std(list(seed_avgs.values()), ddof=0)), 3),
    "paper_Table14_std_row": [0.12, 0.39, 0.16, 0.05, 0.17, 0.09, 0.64, 0.25, 0.09],
    "paper_Table3_FuRA_row": T3["L3/FuRA"][1],
}

# ---- 본문 증분 문장 ---------------------------------------------------------------------------
fu = 88.01
claims = {
    "+4.55 over LoRA": (4.55, fu - 83.46),
    "+2.87 over DoRA": (2.87, fu - 85.04),
    "+1.37 over Full FT": (1.37, fu - 86.64),
    "PiSSA +2.44 over LoRA": (2.44, 85.90 - 83.46),
    "MiLoRA +1.50 over LoRA": (1.50, 84.96 - 83.46),
    "QFuRA +3.41 over QLoRA": (3.41, 87.30 - 83.89),
    "QFuRA +0.96 over QDoRA": (0.96, 87.30 - 86.34),
    "70B QFuRA +2.51 over QLoRA": (2.51, 83.78 - 81.27),
    "VLM +1.1 over Full FT": (1.1, 67.6 - 66.5),
    "VLM 3.4x fewer params": (3.4, 4.63 / 1.37),
    "step 4.3x": (4.3, 0.201 / 0.046),
    "memory 3.4x": (3.4, 76.9 / 22.7),
    "DoRA 41% faster (21h11m vs 35h46m)": (41, 100 * (1 - (21 + 11 / 60) / (35 + 46 / 60))),
}
R["A_text_claims"] = {k: {"paper": p, "recomputed": round(c, 3), "match": abs(p - c) < 0.051 if p < 10 else abs(p - c) < 0.5}
                      for k, (p, c) in claims.items()}

# ---- B. 표 사이 일치 -------------------------------------------------------------------------
T18 = {  # 평균열 (보고)
    "Full FT": (86.64, [75.40, 88.00, 81.80, 96.50, 89.30, 93.10, 83.00, 86.00]),
    "FuRA Full LSR": (88.04, [76.10, 90.80, 82.90, 96.80, 89.30, 94.40, 85.20, 88.80]),
    "LSR default": (87.91, [76.6, 89.9, 83.2, 96.8, 89.7, 93.6, 84.1, 89.4]),
    "(LS)R m=1": (87.12, [74.0, 90.8, 81.9, 95.9, 89.4, 93.4, 84.0, 87.6]),
    "L(SR) m=1": (84.09, [74.8, 76.6, 82.2, 95.4, 86.4, 90.9, 81.6, 84.8]),
    "LS R m=1 (S in frozen L)": (86.79, [75.0, 89.5, 81.9, 96.2, 88.1, 93.2, 83.0, 87.4]),
    "(LS)R n=1": (83.30, [67.0, 85.6, 80.6, 93.5, 86.3, 90.2, 78.4, 84.8]),
    "L(SR) n=1": (83.75, [66.3, 85.6, 79.5, 94.7, 86.1, 90.5, 80.5, 86.8]),
}
R["B_table18_avg"] = {k: {"reported": r, "recomputed": round(float(np.mean(v)), 3)} for k, (r, v) in T18.items()}
R["B_table18_max_abs_diff"] = max(abs(round(float(np.mean(v)), 2) - r) for r, v in T18.values())
R["B_default_row_equals_seed43_row"] = (T18["LSR default"][1] == [round(x, 1) for x in T14[43]])
R["B_FuRA_L3_Table3_equals_mean_of_3_seeds"] = abs(np.mean(list(seed_avgs.values())) - 88.01) < 0.006
R["B_notes"] = ("Table 8 기본 행(87.91, MATH-500 63.6, AMC23 57.5)은 Table 14의 시드 43 행과 동일하므로 단일 시드다. "
                "Table 3의 88.01은 3시드 평균이다. 두 표의 FuRA 값은 다른 집계를 쓴다.")

# ---- Table 4 / 15 ----------------------------------------------------------------------------
T4 = {  # (model, method): [MATH500, AMC23, AIME24, AIME25]
    ("Q3-1.7B", "Base"): [52.2, 30.0, 5.8, 7.5],
    ("Q3-1.7B", "Full FT"): [61.5, 46.7, 13.2, 14.6],
    ("Q3-1.7B", "LoRA"): [59.6, 48.3, 9.2, 11.1],
    ("Q3-1.7B", "DoRA"): [62.3, 45.0, 13.6, 14.7],
    ("Q3-1.7B", "PiSSA"): [49.1, 30.8, 2.2, 4.7],
    ("Q3-1.7B", "MiLoRA"): [58.5, 41.7, 7.6, 11.7],
    ("Q3-1.7B", "RandLoRA"): [62.2, 55.0, 13.8, 18.3],
    ("Q3-1.7B", "FuRA"): [62.5, 55.8, 13.8, 13.8],
    ("Q2.5-7B", "Base"): [48.4, 40.0, 5.0, 2.9],
    ("Q2.5-7B", "Full FT"): [58.5, 49.2, 11.0, 4.9],
    ("Q2.5-7B", "LoRA"): [58.5, 49.2, 11.5, 4.3],
    ("Q2.5-7B", "DoRA"): [59.3, 47.5, 12.3, 7.5],
    ("Q2.5-7B", "FuRA"): [59.7, 49.0, 11.8, 7.5],
}
T15 = {  # (mean, std) x 4
    ("Q3-1.7B", "Full FT"): [(61.53, 2.10), (46.67, 3.82), (13.21, 0.66), (14.58, 1.10)],
    ("Q3-1.7B", "LoRA"): [(59.60, 0.92), (48.33, 7.64), (9.15, 2.90), (11.10, 0.63)],
    ("Q3-1.7B", "DoRA"): [(62.33, 2.58), (45.00, 10.90), (13.60, 4.42), (14.73, 0.24)],
    ("Q3-1.7B", "PiSSA"): [(49.07, 5.56), (30.83, 10.10), (2.22, 1.27), (4.71, 4.34)],
    ("Q3-1.7B", "MiLoRA"): [(58.53, 0.50), (41.67, 3.82), (7.63, 0.86), (11.67, 1.81)],
    ("Q3-1.7B", "RandLoRA"): [(62.23, 0.58), (55.00, 2.50), (13.83, 1.03), (18.30, 1.46)],
    ("Q3-1.7B", "FuRA"): [(62.47, 1.33), (55.83, 1.44), (13.75, 1.10), (13.75, 1.50)],
    ("Q2.5-7B", "Full FT"): [(58.47, 2.53), (49.17, 5.77), (10.97, 2.69), (4.87, 1.96)],
    ("Q2.5-7B", "LoRA"): [(58.47, 0.23), (49.17, 10.10), (11.52, 1.22), (4.30, 1.47)],
    ("Q2.5-7B", "DoRA"): [(59.30, 0.42), (47.50, 3.54), (12.29, 2.67), (7.49, 1.16)],
    ("Q2.5-7B", "FuRA"): [(59.73, 0.99), (49.00, 2.50), (11.81, 1.20), (7.50, 2.54)],
}
BENCH = ["MATH-500", "AMC23", "AIME-24", "AIME-25"]
mism = []
for key, v in T15.items():
    for j, (m_, s_) in enumerate(v):
        if abs(round(m_, 1) - T4[key][j]) > 0.051:
            mism.append((key, BENCH[j], m_, T4[key][j]))
R["B_table4_vs_table15_mean_mismatch"] = mism

# ---- C. GRIM류: 3 시드 평균·표준편차가 정수 격자에서 가능한가 -----------------------------------
# 벤치마크별 시드 하나의 점수 격자: 값 = 100*k/N, k=0..N
GRID = {"MATH-500": 500, "AMC23": 40, "AIME-24": 240, "AIME-25": 240}   # AIME: 30문항 x 8표본 = 240
TOL = 0.0051


def feasible(mean, sd, N):
    """정수 k1,k2,k3 in [0,N]이 있어 평균과 표본표준편차(ddof=1)가 소수 둘째 자리 보고값과 맞는가."""
    unit = 100.0 / N
    Smin = int(math.floor(3 * mean / unit - 0.5 * 3 * TOL / unit)) - 1
    Smax = int(math.ceil(3 * mean / unit + 0.5 * 3 * TOL / unit)) + 1
    mean_ok_sums = [S for S in range(max(Smin, 0), min(Smax, 3 * N) + 1) if abs(S * unit / 3 - mean) <= TOL]
    if not mean_ok_sums:
        return "mean_impossible", None
    for S in mean_ok_sums:
        for k1 in range(0, N + 1):
            for k2 in range(k1, N + 1):
                k3 = S - k1 - k2
                if k3 < k2 or k3 > N:
                    continue
                vals = np.array([k1, k2, k3]) * unit
                if abs(vals.std(ddof=1) - sd) <= TOL:
                    return "ok", [round(float(x), 3) for x in vals]
    return "std_impossible_given_mean", None


def feasible_n2(mean, sd, N):
    """시드가 2개였다면(표본 표준편차 ddof=1) 가능한가."""
    unit = 100.0 / N
    for k1 in range(N + 1):
        for k2 in range(k1, N + 1):
            v = np.array([k1, k2]) * unit
            if abs(v.mean() - mean) <= TOL and abs(v.std(ddof=1) - sd) <= TOL:
                return [round(float(x), 3) for x in v]
    return None


C = {}
bad = []
for key, v in T15.items():
    for j, (m_, s_) in enumerate(v):
        st, sol = feasible(m_, s_, GRID[BENCH[j]])
        C[f"{key[0]}/{key[1]}/{BENCH[j]}"] = {"mean": m_, "std": s_, "status": st, "example": sol}
        if st != "ok" and BENCH[j] in ("MATH-500", "AMC23"):
            C[f"{key[0]}/{key[1]}/{BENCH[j]}"]["two_seed_example"] = feasible_n2(m_, s_, GRID[BENCH[j]])
        if st != "ok":
            bad.append(f"{key[0]}/{key[1]}/{BENCH[j]}={m_}±{s_} ({st})")
R["C_grim"] = C
R["C_grim_failures"] = bad
R["C_grim_counts"] = {"cells": len(C), "failures": len(bad),
                      "failures_by_bench": {b: sum(1 for x in bad if b in x) for b in BENCH}}
R["C_grim_note"] = ("격자 가정: MATH-500 500문항 탐욕, AMC23 40문항 탐욕, AIME 30문항 x avg@8 = 240표본. "
                    "AIME 격자가 실제와 다르면 AIME 항목 실패는 가정 탓일 수 있다. MATH-500과 AMC23는 문항 수가 확정이다.")

# ---- D. Welch t 검정 (n=3) + Holm ---------------------------------------------------------
n = 3


def welch(m1, s1, m2, s2):
    se2 = s1 ** 2 / n + s2 ** 2 / n
    t = (m1 - m2) / math.sqrt(se2)
    df = se2 ** 2 / ((s1 ** 2 / n) ** 2 / (n - 1) + (s2 ** 2 / n) ** 2 / (n - 1))
    p = 2 * (1 - stats.t.cdf(abs(t), df))
    welch.last_ci = (m1 - m2 - stats.t.ppf(0.975, df) * math.sqrt(se2), m1 - m2 + stats.t.ppf(0.975, df) * math.sqrt(se2))
    return t, df, p


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.zeros(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * ps[idx])
        adj[idx] = min(1.0, run)
    return adj


rows = []
for model in ("Q3-1.7B", "Q2.5-7B"):
    for base in [m_ for (mm, m_) in T15 if mm == model and m_ != "FuRA"]:
        for j, bn in enumerate(BENCH):
            (m1, s1), (m2, s2) = T15[(model, "FuRA")][j], T15[(model, base)][j]
            t, df, p = welch(m1, s1, m2, s2)
            rows.append({"model": model, "baseline": base, "bench": bn, "diff": round(m1 - m2, 2), "t": round(t, 2),
                         "df": round(df, 1), "p": round(p, 4),
                         "ci95": [round(welch.last_ci[0], 2), round(welch.last_ci[1], 2)]})
ps = np.array([r_["p"] for r_ in rows])
adj = holm(ps)
for r_, a_ in zip(rows, adj):
    r_["p_holm_all"] = round(float(a_), 4)
R["D_welch_all"] = rows
R["D_summary"] = {
    "tests": len(rows),
    "raw_p_lt_0.05": [f'{r_["model"]}/{r_["baseline"]}/{r_["bench"]} diff={r_["diff"]} p={r_["p"]}' for r_ in rows if r_["p"] < 0.05],
    "holm_p_lt_0.05": [f'{r_["model"]}/{r_["baseline"]}/{r_["bench"]}' for r_ in rows if r_["p_holm_all"] < 0.05],
}
# 주 비교(FuRA 대 Full FT) 8 검정만 Holm
main = [r_ for r_ in rows if r_["baseline"] == "Full FT"]
pm = np.array([r_["p"] for r_ in main])
am = holm(pm)
R["D_FuRA_vs_FullFT"] = [{**r_, "p_holm_8": round(float(a_), 4)} for r_, a_ in zip(main, am)]
R["D_FuRA_vs_FullFT_wins_count"] = {"point_estimate_higher": sum(1 for r_ in main if r_["diff"] > 0), "of": len(main),
                                      "raw_p_lt_0.05": sum(1 for r_ in main if r_["p"] < 0.05),
                                      "holm_p_lt_0.05": sum(1 for x in am if x < 0.05)}
# FuRA가 최고(점추정)인 칸 수
best = {}
for model in ("Q3-1.7B", "Q2.5-7B"):
    for j, bn in enumerate(BENCH):
        vals = {mth: T15[(mm, mth)][j][0] for (mm, mth) in T15 if mm == model}
        best[f"{model}/{bn}"] = max(vals, key=vals.get)
R["D_best_method_per_cell"] = best

# 표 4 본문 문장 점검
R["D_text_claim_check"] = {
    "Q3-1.7B: 'FuRA outperforms Full FT and other PEFT on MATH-500, AMC23, AIME-24'": {
        b: {m_: T15[("Q3-1.7B", m_)][j][0] for m_ in ["FuRA", "Full FT", "DoRA", "RandLoRA", "LoRA"]}
        for j, b in enumerate(BENCH[:3])},
    "AIME-25 Q3-1.7B FuRA vs Full FT": [13.75, 14.58],
}

# ---- E. 상식 8과제: 시험 표본 오차 ----------------------------------------------------------
# 시험 크기: LLM-Adapters 8과제 공개 test 관례값(저장소의 dataset/ 폴더가 비어 있어 직접 확인 못함) -> 가정
NTEST = {"BoolQ": 3270, "PIQA": 1838, "SIQA": 1954, "HellaSwag": 10042, "Wino": 1267, "ARC-e": 2376, "ARC-c": 1172, "OBQA": 500}
nt = np.array([NTEST[t] for t in TASKS], float)


def avg_se(vec):
    p = np.array(vec) / 100
    return float(np.sqrt(np.sum(p * (1 - p) / nt)) / 8 * 100)


E = {}
fu_v = T3["L3/FuRA"][1]
for other in ["L3/Full FT", "L3/LoRA", "L3/DoRA", "L3/PiSSA", "L3/MiLoRA", "L3/RandLoRA"]:
    d = float(np.mean(fu_v) - np.mean(T3[other][1]))
    se = math.sqrt(avg_se(fu_v) ** 2 + avg_se(T3[other][1]) ** 2)     # 독립 가정: 보수적(같은 문항이므로 짝지으면 더 작다)
    E[other] = {"diff": round(d, 2), "se_diff_indep": round(se, 3), "z": round(d / se, 2),
                "two_sided_p": round(2 * (1 - stats.norm.cdf(abs(d / se))), 4)}
E["LIFT(87.88, 논문 Table 1)"] = {"diff": round(88.01 - 87.88, 2),
                                  "se_diff_indep": round(math.sqrt(2) * avg_se(fu_v), 3),
                                  "z": round(0.13 / (math.sqrt(2) * avg_se(fu_v)), 2)}
R["E_commonsense_test_sampling"] = E
R["E_avg_se_FuRA_pp"] = round(avg_se(fu_v), 3)
R["E_assumed_test_sizes"] = NTEST
R["E_FuRA_seed_std_vs_test_se"] = {"seed_std_of_avg": R["A_table14"]["std_of_seed_avgs_ddof1"], "test_sampling_se_of_avg": round(avg_se(fu_v), 3)}
# 비교 대상 기준선의 시드 변동은 보고되지 않음 -> FuRA 시드 표준편차 0.09 를 기준선에도 가정했을 때 합산 SE
d_full = 88.01 - 86.64
tot = math.sqrt(2 * avg_se(fu_v) ** 2 + 0.09 ** 2 + 0.09 ** 2)
R["E_FullFT_gap_with_assumed_seed_noise"] = {"diff": round(d_full, 2), "se_total": round(tot, 3), "z": round(d_full / tot, 2)}

# VLM (Table 17): 시험 크기 가정
NV = {"VQAv2": 107394, "GQA": 12578, "VisWiz": 8000, "SQA": 4241, "TextVQA": 5000, "POPE": 9000, "MMBench": 4377}
nv = np.array(list(NV.values()), float)


def avg_se_v(vec):
    p = np.array(vec) / 100
    return float(np.sqrt(np.sum(p * (1 - p) / nv)) / 7 * 100)


se_v = math.sqrt(2) * avg_se_v(T17["FuRA"][1])
R["E_vlm"] = {"assumed_sizes": NV, "avg_se_pp": round(avg_se_v(T17["FuRA"][1]), 3),
              "FuRA-FullFT": {"diff_recomputed": R["A_table17_FuRA_minus_FullFT_recomputed"], "z_indep": round(R["A_table17_FuRA_minus_FullFT_recomputed"] / se_v, 2)},
              "FuRA-DoRA": {"diff_recomputed": R["A_table17_FuRA_minus_DoRA_recomputed"], "z_indep": round(R["A_table17_FuRA_minus_DoRA_recomputed"] / se_v, 2)},
              "note": "FuRA는 학습 시드 1개, Full FT/LoRA/DoRA는 DoRA 논문 수치를 인용. 학습 시드 분산은 표에 없다."}

# ---- F. SVD FT 대 Full FT: 최소 검출 가능 차이(독립 이항, 80% 검정력, 양측 5%) -------------------
F = {}
for name, n_items, p, diff in [("GSM8K(Fig3c target, n=1319)", 1319, 0.715, 72.0 - 71.2),
                               ("MATH-500(Fig10c target, n=500)", 500, 0.638, 64.0 - 63.6)]:
    se = math.sqrt(2 * p * (1 - p) / n_items) * 100
    F[name] = {"observed_diff_pp": round(diff, 2), "se_diff_pp": round(se, 2), "z": round(diff / se, 2),
               "mde_80pct_power_pp": round(2.8 * se, 2), "items_flipped": round(diff / 100 * n_items, 1)}
R["F_svdft_vs_fullft"] = F
R["F_note"] = ("Fig 3c·10c 값은 그림에 인쇄된 숫자(단일 실행, 시드·구간 없음). 독립 이항 가정이므로 짝지은 검정보다 보수적이다. "
               "source 영역(상식 평균)의 SVD FT 47.7 대 Full FT 40.6은 7.1pp 차이로 표본 오차보다 훨씬 크지만 단일 실행·학습률 1개에 대한 값이다.")

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(R, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# 요약 출력
print("A max |avg diff| (Table 3,16):", R["A_table3_16_max_abs_diff"])
print("A Table17:", json.dumps(R["A_table17_avg"], ensure_ascii=False))
print("A text claims mismatches:", [k for k, v in R["A_text_claims"].items() if not v["match"]])
print("A Table14:", R["A_table14"]["per_seed_avg_recomputed"], R["A_table14"]["mean_of_seed_avgs"], R["A_table14"]["std_of_seed_avgs_ddof1"])
print("B T18 max diff:", R["B_table18_max_abs_diff"], "| default==seed43:", R["B_default_row_equals_seed43_row"])
print("B T4 vs T15 mismatches:", R["B_table4_vs_table15_mean_mismatch"])
print("C GRIM:", R["C_grim_counts"], R["C_grim_failures"])
print("D summary:", json.dumps(R["D_summary"], ensure_ascii=False))
print("D FuRA vs FullFT:", json.dumps(R["D_FuRA_vs_FullFT"], ensure_ascii=False))
print("D wins:", R["D_FuRA_vs_FullFT_wins_count"])
print("D best:", best)
print("E:", json.dumps(E, ensure_ascii=False), R["E_avg_se_FuRA_pp"], R["E_FullFT_gap_with_assumed_seed_noise"])
print("E vlm:", json.dumps(R["E_vlm"], ensure_ascii=False))
print("F:", json.dumps(F, ensure_ascii=False))
