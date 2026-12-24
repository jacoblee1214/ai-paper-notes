"""NOPO(arXiv:2611.17287) 표 재계산과 작은 통계 검정. 입력은 논문에 인쇄된 표 값(아래 상수, 논문에서 옮김).

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py  -> analysis/recompute_results.json
numpy, scipy 만 쓴다. 결정적이다(부트스트랩 없음, 정확 검정과 닫힌 식만).
"""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}

# ---- 인쇄된 표 값 ----------------------------------------------------------
BENCH = ["TACO", "CodeContests", "LCB", "ZebraLogic", "Olympiad"]
T2 = {  # 표 2, pass@16 (%)
    "4B": {"Base": [13.62, 41.18, 34.44, 71.25, 73.78, 46.85], "GRPO": [15.89, 43.75, 36.17, 74.38, 74.44, 48.93],
           "EM-RL": [15.44, 40.91, 35.26, 69.37, 74.89, 47.17], "w-Reinforce": [18.62, 47.63, 38.52, 75.00, 73.70, 50.69],
           "NOPO": [19.52, 50.47, 39.61, 79.37, 75.33, 52.86]},
    "8B": {"Base": [16.12, 43.10, 34.86, 56.25, 74.37, 44.94], "GRPO": [17.03, 49.58, 37.14, 60.62, 76.97, 48.27],
           "EM-RL": [16.23, 44.96, 34.86, 53.75, 74.74, 44.91], "w-Reinforce": [18.50, 50.42, 41.14, 59.38, 74.74, 48.84],
           "NOPO": [19.98, 55.04, 42.86, 66.25, 76.52, 52.13]},
}
KS = [1, 4, 8, 16, 32, 64, 128, 256, 512]
T3 = {  # 표 3, Qwen3-4B
    "CodeContests": {"Base": [25.04, 33.51, 37.50, 41.18, 44.55, 47.35, 49.21, 50.29, 51.05],
                     "GRPO": [37.23, 40.74, 42.35, 43.75, 44.92, 45.92, 46.82, 47.72, 48.54],
                     "EM-RL": [25.08, 33.36, 37.30, 40.91, 44.23, 47.09, 49.15, 50.34, 51.46],
                     "w-Reinforce": [22.39, 37.01, 42.80, 47.63, 52.08, 56.16, 59.61, 62.08, 63.60],
                     "NOPO": [26.87, 40.58, 45.84, 50.47, 54.48, 57.89, 61.03, 64.11, 66.95]},
    "LCB": {"Base": [26.03, 31.11, 32.89, 34.44, 35.93, 37.30, 38.58, 40.07, 42.29],
            "GRPO": [29.40, 33.07, 34.58, 36.17, 37.66, 38.96, 40.13, 41.03, 41.71],
            "EM-RL": [25.74, 31.41, 33.39, 35.26, 37.04, 38.61, 40.05, 41.56, 43.43],
            "w-Reinforce": [26.21, 33.45, 36.21, 38.52, 40.55, 42.64, 44.74, 46.75, 48.57],
            "NOPO": [25.33, 33.72, 36.75, 39.61, 42.34, 44.89, 47.04, 48.88, 50.86]},
}
N_PROB = {"CodeContests": 239, "LCB": 175, "ZebraLogic": 160}  # 표 8, 부록 C.1(ZebraLogic 4 격자 x 40)
T4 = {  # 표 4, 열 순서 Base GRPO EM-RL w-Reinforce NOPO
    "CodeContests": {"TACO": [13.62, 12.71, 13.28, 14.42, 15.78], "LCB": [34.44, 32.57, 34.29, 38.86, 40.57],
                     "CodeForces": [22.91, 24.63, 23.13, 29.76, 32.12], "Avg": [23.66, 23.30, 23.57, 27.68, 29.49]},
    "LCB": {"TACO": [13.62, 12.49, 13.62, 15.55, 16.00], "CodeContests": [41.18, 39.75, 43.10, 47.70, 49.37],
            "CodeForces": [22.91, 22.48, 24.84, 29.34, 30.41], "Avg": [25.90, 24.91, 27.19, 30.86, 31.93]},
}
T6 = {"NSR": [18.39, 37.71, 48.95, 29.34, 38.67], "NPO": [17.82, 37.71, 47.70, 30.19, 38.53],
      "NOPO g0.5": [19.30, 38.86, 48.54, 31.26, 39.55], "NOPO g1.0": [19.52, 39.43, 51.05, 33.83, 41.44],
      "NOPO g2.0": [18.73, 38.86, 48.95, 30.84, 39.55]}
T10 = {"GRPO": [17.03, 49.58, 37.14, 60.62, 76.97, 48.27], "NPO": [18.16, 52.52, 38.86, 61.88, 75.33, 49.35],
       "NOPO": [19.98, 55.04, 42.86, 66.25, 76.52, 52.13]}
T1 = {  # (pass@16, qneg, qpos, rneg)
    "4B": {"TACO": (13.62, 100.0, 64.5, 87.9), "LCB": (34.44, 100.0, 24.0, 89.2), "CodeContests": (41.18, 100.0, 20.7, 91.3),
           "ZebraLogic": (71.25, 100.0, 73.0, 34.8), "Olympiad": (73.78, 95.8, 46.3, 12.5)},
    "8B": {"TACO": (16.12, 100.0, 66.8, 82.5), "LCB": (34.86, 100.0, 25.9, 88.0), "CodeContests": (43.10, 100.0, 19.7, 91.4),
           "ZebraLogic": (56.25, 100.0, 77.5, 56.2), "Olympiad": (74.37, 97.4, 44.4, 8.8)},
}
T7 = {"Base": (100.0, 20.7, 91.3, 41.18, 23.66), "GRPO": (100.0, 25.2, 79.8, 43.75, 23.30),
      "w-Reinforce": (100.0, 18.1, 93.4, 47.63, 27.68), "NOPO": (100.0, 16.6, 92.4, 50.47, 29.49)}
T8 = {"CodeContests": dict(total=239, base=122, nopo=160, both=120, neither=77, base_only=2, nopo_only=40),
      "LCB": dict(total=175, base=74, nopo=89, both=73, neither=85, base_only=1, nopo_only=16)}
T9 = [("CodeContests", "4B", 20.7, 91.3, 43.75, 50.47, 6.72, 15.4), ("CodeContests", "8B", 19.7, 91.4, 49.58, 55.04, 5.46, 11.0),
      ("LCB", "4B", 24.0, 89.2, 36.17, 39.61, 3.44, 9.5), ("LCB", "8B", 25.9, 88.0, 37.14, 42.86, 5.72, 15.4),
      ("TACO", "4B", 64.5, 87.9, 15.89, 19.52, 3.63, 22.8), ("TACO", "8B", 66.8, 82.5, 17.03, 19.98, 2.95, 17.3),
      ("ZebraLogic", "4B", 73.0, 34.8, 74.38, 79.37, 4.99, 6.7), ("ZebraLogic", "8B", 77.5, 56.2, 60.62, 66.25, 5.63, 9.3),
      ("OlympiadBench", "4B", 46.3, 12.5, 74.44, 75.33, 0.89, 1.2), ("OlympiadBench", "8B", 44.4, 8.8, 76.97, 76.52, -0.45, -0.6)]


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe(k1, n1, k2, n2):
    """두 독립 비율 차 p1-p2 의 Newcombe(Wilson 기반) 95% 구간(독립 가정, 짝지음이면 더 좁다)."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    return (p1 - p2 - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), p1 - p2 + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


# ---- R1. 표 2 평균 ---------------------------------------------------------
r1 = {}
for bb in T2:
    for m, row in T2[bb].items():
        r1[f"{bb}/{m}"] = {"printed_avg": row[5], "recomputed_avg": round(float(np.mean(row[:5])), 3),
                           "diff": round(float(np.mean(row[:5])) - row[5], 3)}
OUT["R1_table2_avg"] = r1
OUT["R1_max_abs_diff"] = max(abs(v["diff"]) for v in r1.values())

# 표 2 "9/10 칸 1위", 평균 1위
firsts = {}
for bb in T2:
    for j, b in enumerate(BENCH):
        vals = {m: T2[bb][m][j] for m in T2[bb] if m != "Base"}
        firsts[f"{bb}/{b}"] = max(vals, key=vals.get)
OUT["R1_first_place"] = firsts
OUT["R1_nopo_first_count"] = sum(1 for v in firsts.values() if v == "NOPO")

# NOPO-w-Reinforce, NOPO-GRPO 평균 차이
OUT["R1_avg_gaps"] = {bb: {"NOPO-GRPO": round(T2[bb]["NOPO"][5] - T2[bb]["GRPO"][5], 2),
                          "NOPO-wReinforce": round(T2[bb]["NOPO"][5] - T2[bb]["w-Reinforce"][5], 2),
                          "NOPO-Base": round(T2[bb]["NOPO"][5] - T2[bb]["Base"][5], 2)} for bb in T2}

# ---- R2. 정수 격자 확인: 문제 수 추론 -------------------------------------------
r2 = {}
for bench, n in N_PROB.items():
    if bench in T3:
        k512 = {m: T3[bench][m][-1] for m in T3[bench]}
        r2[bench] = {m: {"value": v, "count_if_n": round(v * n / 100, 3), "integer": abs(v * n / 100 - round(v * n / 100)) < 0.006}
                     for m, v in k512.items()}
# ZebraLogic: pass@16 가 any-of-16 이면 160 의 배수여야 함
zl = {}
for bb in T2:
    for m in T2[bb]:
        v = T2[bb][m][3]
        zl[f"{bb}/{m}"] = {"value": v, "count": round(v * 1.6, 3), "integer": abs(v * 1.6 - round(v * 1.6)) < 0.011}
r2["ZebraLogic_pass16"] = zl
# CodeContests/LCB pass@16 (표 2): 정수 격자가 아니면 n=512 불편 추정량
cc = {}
for bench in ["CodeContests", "LCB"]:
    n = N_PROB[bench]
    for m in T3[bench]:
        v = T3[bench][m][3]
        cc[f"{bench}/{m}@16"] = {"value": v, "count_if_n": round(v * n / 100, 3),
                                "integer": abs(v * n / 100 - round(v * n / 100)) < 0.006}
r2["pass16_integer_grid"] = cc
OUT["R2_integer_grid"] = r2
# 표 3 k=16 열 == 표 2 (4B)
t3_vs_t2 = {}
for bench, j in [("CodeContests", 1), ("LCB", 2)]:
    for m in T3[bench]:
        t3_vs_t2[f"{bench}/{m}"] = T3[bench][m][3] - T2["4B"][m][j]
OUT["R2_table3_k16_minus_table2"] = t3_vs_t2

# ---- R3. 표 8 정합과 정확 부호 검정, k=512 비교 -----------------------------------
r3 = {}
for b, d in T8.items():
    n = d["total"]
    ok = (d["both"] + d["base_only"] == d["base"], d["both"] + d["nopo_only"] == d["nopo"],
          d["both"] + d["neither"] + d["base_only"] + d["nopo_only"] == n)
    p = stats.binomtest(d["nopo_only"], d["nopo_only"] + d["base_only"], 0.5).pvalue
    # 짝지음 차이 (nopo-base)/n 의 95% 구간: 불일치 쌍 기반 Wilson on 불일치 비율 -> 차이 = (b - c)/n 의 정확 구간(Clopper-Pearson on b/(b+c))
    bnum, cnum = d["nopo_only"], d["base_only"]
    lo, hi = stats.beta.ppf(0.025, bnum, cnum + 1), stats.beta.ppf(0.975, bnum + 1, cnum)
    r3[b] = {"consistent": ok, "mcnemar_exact_p": p, "nopo_minus_base_pts": round(100 * (bnum - cnum) / n, 2),
             "frac_of_base_kept": round(d["both"] / d["base"], 4),
             "discordant_nopo_share_CP95": [round(float(lo), 3), round(float(hi), 3)]}
    for m in ["GRPO", "EM-RL", "w-Reinforce", "NOPO", "Base"]:
        r3[b][f"count_k512_{m}"] = round(T3[b][m][-1] * n / 100)
OUT["R3_table8"] = r3
# k=512 두 방법 비교(독립 가정 Newcombe, 짝지음 자료 없음 -> 보수적)
cmp = {}
for b in ["CodeContests", "LCB"]:
    n = N_PROB[b]
    cnt = {m: round(T3[b][m][-1] * n / 100) for m in T3[b]}
    for a, c in [("NOPO", "w-Reinforce"), ("GRPO", "Base"), ("NOPO", "Base"), ("EM-RL", "Base")]:
        lo, hi = newcombe(cnt[a], n, cnt[c], n)
        cmp[f"{b}: {a} - {c} @512"] = {"diff_count": cnt[a] - cnt[c], "diff_pts": round(100 * (cnt[a] - cnt[c]) / n, 2),
                                       "newcombe95_pts": [round(100 * lo, 2), round(100 * hi, 2)]}
OUT["R3_k512_unpaired"] = cmp

# ---- R4. 표 3: k에 따른 격차 ------------------------------------------------------
gap = {}
for b in T3:
    gap[b] = {"NOPO-wReinforce": [round(x - y, 2) for x, y in zip(T3[b]["NOPO"], T3[b]["w-Reinforce"])],
              "NOPO-Base": [round(x - y, 2) for x, y in zip(T3[b]["NOPO"], T3[b]["Base"])],
              "NOPO-GRPO": [round(x - y, 2) for x, y in zip(T3[b]["NOPO"], T3[b]["GRPO"])],
              "GRPO-Base": [round(x - y, 2) for x, y in zip(T3[b]["GRPO"], T3[b]["Base"])]}
    # NOPO 와 GRPO 의 교차 k
    d = np.array(gap[b]["NOPO-GRPO"])
    gap[b]["first_k_NOPO_ahead_of_GRPO"] = next(k for k, x in zip(KS, d) if x > 0)
    gap[b]["GRPO_below_Base_ks"] = [k for k, x in zip(KS, gap[b]["GRPO-Base"]) if x < 0]
OUT["R4_gaps_by_k"] = gap
OUT["R4_ks"] = KS

# ---- R5. 표 4, 표 6, 표 10 평균 -----------------------------------------------------
r5 = {}
for src, d in T4.items():
    tg = [k for k in d if k != "Avg"]
    avg = np.mean([d[k] for k in tg], axis=0)
    r5[src] = {"printed_avg": d["Avg"], "recomputed_avg": [round(float(x), 2) for x in avg],
               "nopo_best_every_target": all(d[k][4] == max(d[k][1:]) for k in tg),
               "grpo_below_base_targets": [k for k in tg if d[k][1] < d[k][0]]}
OUT["R5_table4"] = r5
OUT["R5_table6_unseen_avg"] = {m: {"printed": v[4], "recomputed": round(float(np.mean(v[1:4])), 2)} for m, v in T6.items()}
OUT["R5_table6_nopo_g1_minus_others"] = {m: [round(a - b, 2) for a, b in zip(T6["NOPO g1.0"], v)] for m, v in T6.items() if m != "NOPO g1.0"}
OUT["R5_table10"] = {m: {"printed_avg": v[5], "recomputed_avg": round(float(np.mean(v[:5])), 2)} for m, v in T10.items()}
OUT["R5_table10_nopo_minus_npo"] = [round(a - b, 2) for a, b in zip(T10["NOPO"][:5], T10["NPO"][:5])]

# ---- R6. 표 1 / 표 7 / 표 3 정합: 표본 수준 정확도 a 와 (rneg, qpos) 의 항등식 ------------------
# qneg=1 이면 P(r=0)=rneg*(1-a), P(r=1)=1-rneg*(1-a), qpos=(1-rneg)(1-a)/P(r=1).  a=표본 수준 정답률(표 3 의 k=1 열).
def qpos_from(a, rneg):
    p0 = 1 - a
    pr1 = 1 - rneg * p0
    return (1 - rneg) * p0 / pr1, pr1


r6 = {}
pass1 = {"Base": T3["CodeContests"]["Base"][0], "GRPO": T3["CodeContests"]["GRPO"][0],
         "w-Reinforce": T3["CodeContests"]["w-Reinforce"][0], "NOPO": T3["CodeContests"]["NOPO"][0]}
for m, (qn, qp, rn, p16, tr) in T7.items():
    a = pass1[m] / 100
    qhat, pr1 = qpos_from(a, rn / 100)
    r6[m] = {"pass1_oracle": pass1[m], "rneg": rn, "qpos_printed": qp, "qpos_implied": round(100 * qhat, 2),
             "diff_pts": round(100 * qhat - qp, 2), "verifier_pass_rate": round(100 * pr1, 2),
             "false_pass_rate": round(100 * (pr1 - a), 2), "implied_precision_of_pass": round(100 * a / pr1, 2)}
OUT["R6_table7_identity_CodeContests_4B"] = r6
# LCB 4B Base (표 1): a = 26.03
q, pr1 = qpos_from(T3["LCB"]["Base"][0] / 100, 0.892)
OUT["R6_table1_LCB_4B_base"] = {"qpos_printed": 24.0, "qpos_implied": round(100 * q, 2), "verifier_pass_rate": round(100 * pr1, 2)}
# rneg 반올림 영향: rneg ±0.05 일 때 qpos_implied 범위
sens = {}
for m, (qn, qp, rn, p16, tr) in T7.items():
    a = pass1[m] / 100
    lo = qpos_from(a, (rn + 0.05) / 100)[0] * 100
    hi = qpos_from(a, (rn - 0.05) / 100)[0] * 100
    sens[m] = [round(lo, 2), round(hi, 2)]
OUT["R6_rounding_range_qpos_implied"] = sens

# 표 7 에서 NOPO 가 GRPO 보다 pass@1 이 낮다는 점
OUT["R6_pass1_gap_GRPO_minus_NOPO_CodeContests"] = round(pass1["GRPO"] - pass1["NOPO"], 2)
OUT["R6_pass1_LCB_NOPO_minus_Base"] = round(T3["LCB"]["NOPO"][0] - T3["LCB"]["Base"][0], 2)

# ---- R7. 표 9: 상대 개선과 상관 -------------------------------------------------------
rows = []
for b, bb, qp, rn, g, n, d, rel in T9:
    rows.append({"bench": b, "backbone": bb, "qpos": qp, "rneg": rn, "gap": d, "gap_recomputed": round(n - g, 2),
                 "rel_printed": rel, "rel_recomputed": round(100 * (n - g) / g, 1)})
OUT["R7_table9"] = rows
rn = np.array([r[3] for r in T9])
qp = np.array([r[2] for r in T9])
gp = np.array([r[6] for r in T9])
rel = np.array([r[7] for r in T9])
OUT["R7_corr"] = {
    "spearman_rneg_gap": [float(x) for x in stats.spearmanr(rn, gp)],
    "kendall_rneg_gap_exact": [float(x) for x in stats.kendalltau(rn, gp, method="exact")],
    "spearman_qpos_gap": [float(x) for x in stats.spearmanr(qp, gp)],
    "kendall_qpos_gap_exact": [float(x) for x in stats.kendalltau(qp, gp, method="exact")],
    "n_settings": 10,
}
# 8개 코드·논리 칸만(논문 주장: 2.95–6.72)
m8 = np.array([i for i in range(10) if T9[i][0] != "OlympiadBench"])
OUT["R7_corr"]["spearman_rneg_gap_8code_logic"] = [float(x) for x in stats.spearmanr(rn[m8], gp[m8])]
OUT["R7_corr"]["kendall_rneg_gap_8code_logic_exact"] = [float(x) for x in stats.kendalltau(rn[m8], gp[m8], method="exact")]
# 평균 차이: Olympiad 2칸 vs 나머지 8칸 (순열 정확검정 C(10,2)=45)
import itertools
vals = list(gp)
obs = np.mean([vals[8], vals[9]])
perm = [np.mean([vals[i], vals[j]]) for i, j in itertools.combinations(range(10), 2)]
OUT["R7_olympiad_two_cells_mean_gap"] = {"observed": round(float(obs), 3),
                                          "exact_perm_p_two_cells_as_low": float(np.mean([x <= obs + 1e-12 for x in perm]))}

# ---- R8. 표 2 의 칸 단위 구간 (독립 Newcombe, n 이 알려진 칸만) --------------------------
cells = {}
for bb in T2:
    for b, j, n in [("CodeContests", 1, 239), ("LCB", 2, 175), ("ZebraLogic", 3, 160)]:
        for a, c in [("NOPO", "GRPO"), ("NOPO", "w-Reinforce"), ("NOPO", "Base"), ("w-Reinforce", "GRPO")]:
            ka, kc = round(T2[bb][a][j] * n / 100), round(T2[bb][c][j] * n / 100)
            lo, hi = newcombe(ka, n, kc, n)
            cells[f"{bb}/{b}: {a}-{c}"] = {"pts": round(T2[bb][a][j] - T2[bb][c][j], 2), "n": n,
                                           "newcombe95_pts": [round(100 * lo, 1), round(100 * hi, 1)],
                                           "excludes_0": bool(lo > 0 or hi < 0),
                                           "note": "정수 격자 아님(불편 추정량)이면 근사" if b != "ZebraLogic" else "any-of-16 정수 격자"}
OUT["R8_cell_intervals_unpaired"] = cells
# Holm: 위 NOPO-GRPO 6칸에 대한 z 근사 p 값
ps = []
labels = []
for key, v in cells.items():
    if ": NOPO-GRPO" in key:
        lo, hi = v["newcombe95_pts"]
        se = (hi - lo) / (2 * 1.959964)
        z = v["pts"] / se
        ps.append(2 * (1 - stats.norm.cdf(abs(z))))
        labels.append(key)
order = np.argsort(ps)
holm = {}
m = len(ps)
run = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, (m - rank) * ps[idx])
    run = max(run, adj)
    holm[labels[idx]] = {"p_z_approx": round(float(ps[idx]), 4), "holm_adj": round(float(run), 4)}
OUT["R8_holm_NOPO_vs_GRPO_unpaired"] = holm

# ---- R9. 학습 규모: 에폭 수 ---------------------------------------------------------
steps, prompts = 150, 16
OUT["R9_train_budget"] = {"prompts_seen": steps * prompts, "rollouts": steps * prompts * 16,
                          "epochs_over_CodeContests_239": round(steps * prompts / 239, 1),
                          "epochs_over_LCB_175": round(steps * prompts / 175, 1),
                          "epochs_over_ZebraLogic_160": round(steps * prompts / 160, 1)}

# ---- R10. 검증기 통과 상계: 문제 단위 ------------------------------------------------
# r >= r* 이므로 검증기 pass@16 >= 오라클 pass@16  =>  모든 16개가 검증기를 못 통과하는 프롬프트의 비율(c=0 그룹)
#   <= 1 - 오라클 pass@16 (Base).  NOPO 가 쓰는 그룹의 하한.
OUT["R10_active_group_lower_bound_base"] = {f"{bb}/{b}": round(T1[bb][b][0], 2) for bb in T1 for b in T1[bb]}

# ---- R11. 부록 H: 가중치 -------------------------------------------------------------
G = 16
h = {}
for c in [0, 1, 2, 4, 8, 12, 15, 16]:
    p = (G - c) / G
    h[str(c)] = {"p_neg": p, "NPO_total_weight(pG)": round(p * G, 3), "NOPO_total_weight(p(1-p)G)": round(p * (1 - p) * G, 3),
                 "NOPO_over_NPO": None if p == 0 else round(1 - p, 3)}
OUT["R11_appendixH_weights_G16"] = h
OUT["R11_80_vs_20"] = {"NPO_ratio_80_over_20": 0.8 / 0.2, "NOPO_ratio_80_over_20": (0.8 * 0.2) / (0.2 * 0.8)}


# ---- R12. 10칸 부호 검정(칸은 독립이 아니라 기술용) ------------------------------------
signs = {}
for other in ["GRPO", "w-Reinforce", "EM-RL", "Base"]:
    wins = sum(1 for bb in T2 for j in range(5) if T2[bb]["NOPO"][j] > T2[bb][other][j])
    signs[other] = {"nopo_wins_of_10": wins, "two_sided_exact_p": float(stats.binomtest(wins, 10, 0.5).pvalue)}
OUT["R12_sign_tests_10_cells"] = signs

json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1, default=float)
print("ok; avg max abs diff", OUT["R1_max_abs_diff"])
