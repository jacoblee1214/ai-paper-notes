"""Verify Before You Commit / SAVeR (arXiv:2604.08401, ACL 2026) 표 1–8 옮겨 적기와 재계산.

실행(저장소 루트): OMP_NUM_THREADS=1 python3 -I verify_before_commit/analysis/recompute.py
입력은 논문(ACL Anthology 판)에 인쇄된 표뿐이다. 문항별 결과·코드가 공개되어 있지 않다.
쓰는 것: 표준 라이브러리 + scipy. 수 초.
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).with_name("recompute_results.json")
res = {}

# ---------------------------------------------------------------- 표 1 (EM F1 x5 + FEVER EM)
DS = ["HotpotQA", "2WikiMHQA", "MuSiQue", "NQ", "Quoref", "FEVER"]
# 표 4의 Test 열 문항 수(논문 부록 D). HotpotQA·2Wiki는 Dev와 같은 수라 개발 세트로 평가했을 가능성이 있다.
N_TEST = {"HotpotQA": 7405, "2WikiMHQA": 12576, "MuSiQue": 2459, "NQ": 7842, "Quoref": 2537, "FEVER": 19998}
METH = ["VANILLA", "COT", "MAD", "SELF-REFINE", "B-2", "SAVER"]
T1 = {
    "LLaMA-3.1-8B": {
        "VANILLA": "34.8 43.6 39.6 47.3 23.8 34.6 29.5 38.2 29.4 37.7 53.7",
        "COT": "38.3 47.5 44.2 50.7 27.1 36.8 32.7 43.4 33.2 42.3 55.9",
        "MAD": "43.1 51.2 47.9 55.4 30.9 40.8 36.6 46.9 36.3 45.2 60.7",
        "SELF-REFINE": "40.8 48.9 46.3 53.3 28.7 37.8 33.5 43.0 34.1 43.6 57.6",
        "B-2": "42.9 51.3 46.7 54.4 31.0 40.6 35.9 44.9 36.7 46.2 60.6",
        "SAVER": "43.7 52.6 47.7 55.5 31.8 42.5 37.1 47.8 37.2 45.7 61.1"},
    "LLaMA-3.2-3B": {
        "VANILLA": "30.6 39.1 31.6 39.4 11.7 20.8 25.1 34.8 24.4 34.6 49.3",
        "COT": "34.4 43.6 35.0 43.6 15.2 23.4 29.5 38.6 29.2 37.8 52.4",
        "MAD": "37.4 45.8 39.8 47.2 18.4 28.1 33.4 42.4 33.5 41.2 55.6",
        "SELF-REFINE": "34.9 44.1 36.8 44.5 17.1 26.4 31.2 39.2 29.9 39.4 53.8",
        "B-2": "36.0 45.7 39.9 46.9 18.3 27.5 34.4 42.9 32.1 40.7 54.3",
        "SAVER": "38.3 47.5 40.0 48.6 18.6 28.3 33.9 43.8 33.2 41.9 56.4"},
    "Qwen-2.5-7B": {
        "VANILLA": "33.9 42.3 38.4 46.0 21.9 30.5 28.2 36.9 28.4 36.5 52.7",
        "COT": "38.6 46.6 42.3 49.3 26.3 34.7 33.0 41.7 32.8 42.5 56.3",
        "MAD": "42.5 50.9 46.9 54.8 30.8 39.3 36.2 44.6 35.3 44.8 60.1",
        "SELF-REFINE": "39.4 48.6 44.1 52.2 27.2 36.4 34.6 43.7 33.8 42.9 58.2",
        "B-2": "41.2 50.6 47.2 55.1 29.1 39.0 35.5 45.3 35.1 43.3 60.7",
        "SAVER": "43.1 51.2 47.7 55.8 30.6 39.4 36.8 45.9 35.6 44.1 60.9"},
}


def parse_t1(s):
    v = [float(x) for x in s.split()]
    em, f1 = {}, {}
    for i, ds in enumerate(DS[:5]):
        em[ds], f1[ds] = v[2 * i], v[2 * i + 1]
    em["FEVER"] = v[10]
    return em, f1


EM = {m: {k: parse_t1(r)[0] for k, r in d.items()} for m, d in T1.items()}
F1 = {m: {k: parse_t1(r)[1] for k, r in d.items()} for m, d in T1.items()}

# (a) 1위·2위 계수
cnt = {"EM_best": 0, "EM_tie_best": 0, "EM_not_best": 0, "F1_best": 0, "F1_not_best": 0, "cells_EM": 0, "cells_F1": 0}
not_best = []
for m in EM:
    for ds in DS:
        vals = {k: EM[m][k][ds] for k in METH}
        top = max(vals.values())
        cnt["cells_EM"] += 1
        if vals["SAVER"] == top:
            cnt["EM_best"] += 1
        else:
            cnt["EM_not_best"] += 1
            best = max((k for k in METH if k != "SAVER"), key=lambda k: vals[k])
            not_best.append(dict(model=m, dataset=ds, metric="EM", saver=vals["SAVER"], best_other=best, best_val=top))
        if ds != "FEVER":
            cnt["cells_F1"] += 1
            f = {k: F1[m][k][ds] for k in METH}
            if f["SAVER"] == max(f.values()):
                cnt["F1_best"] += 1
            else:
                cnt["F1_not_best"] += 1
                best = max((k for k in METH if k != "SAVER"), key=lambda k: f[k])
                not_best.append(dict(model=m, dataset=ds, metric="F1", saver=f["SAVER"], best_other=best, best_val=f[best]))
res["t1_best_counts"] = cnt
res["t1_not_best_cells"] = not_best

# (b) 가장 강한 비-SAVeR 기준선 대비 EM 차이와 표본 오차(문항 수 = 표 4 Test)
Z = stats.norm.ppf(0.975)


def mcnemar_p(d_pts, n, q):
    """d_pts: %p 차이, q: 두 시스템이 다르게 맞히는 문항 비율(불일치율). 정규 근사 McNemar(연속성 보정 없음)."""
    d = d_pts / 100.0
    if q <= 0 or abs(d) > q:
        return 0.0 if q > 0 else float("nan")
    z = abs(d) * math.sqrt(n) / math.sqrt(q)
    return float(2 * (1 - stats.norm.cdf(z)))


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    m = len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


rows = []
for m in EM:
    for ds in DS:
        vals = {k: EM[m][k][ds] for k in METH if k != "SAVER"}
        bk = max(vals, key=vals.get)
        d = EM[m]["SAVER"][ds] - vals[bk]
        d_cot = EM[m]["SAVER"][ds] - EM[m]["COT"][ds]
        n = N_TEST[ds]
        p1, p2 = EM[m]["SAVER"][ds] / 100, vals[bk] / 100
        se_unp = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        # 같은 문항 위의 짝 비교에서 유의하려면 불일치율 q가 이 값 이하여야 한다: q* = d^2 n / z^2
        qstar = (d / 100) ** 2 * n / Z ** 2
        rows.append(dict(model=m, dataset=ds, n=n, saver=EM[m]["SAVER"][ds], best_other=bk, best_other_val=vals[bk],
                         diff_vs_best=round(d, 2), diff_vs_cot=round(d_cot, 2),
                         unpaired_se_pts=round(100 * se_unp, 2), unpaired_ci_pts=[round(d - Z * 100 * se_unp, 2), round(d + Z * 100 * se_unp, 2)],
                         qstar_discordance=round(min(qstar, 1.0), 4),
                         p_q10=mcnemar_p(d, n, 0.10), p_q20=mcnemar_p(d, n, 0.20), p_q30=mcnemar_p(d, n, 0.30)))
for q in ("p_q10", "p_q20", "p_q30"):
    ps = [r[q] for r in rows]
    rej = holm(ps)
    for r, rj in zip(rows, rej):
        r["holm_" + q] = rj
res["t1_vs_best_baseline_EM"] = rows
res["t1_summary"] = {
    "n_cells": len(rows),
    "diff_vs_best_positive": sum(r["diff_vs_best"] > 0 for r in rows),
    "diff_vs_best_zero": sum(r["diff_vs_best"] == 0 for r in rows),
    "diff_vs_best_negative": sum(r["diff_vs_best"] < 0 for r in rows),
    "median_diff_vs_best": float(np.median([r["diff_vs_best"] for r in rows])),
    "median_diff_vs_cot": float(np.median([r["diff_vs_cot"] for r in rows])),
    "holm_significant_q10": sum(r["holm_p_q10"] for r in rows),
    "holm_significant_q20": sum(r["holm_p_q20"] for r in rows),
    "holm_significant_q30": sum(r["holm_p_q30"] for r in rows),
    "unpaired_ci_excludes0": sum(1 for r in rows if r["unpaired_ci_pts"][0] > 0 or r["unpaired_ci_pts"][1] < 0),
    "n_scenario_1000_unpaired_ci_excludes0": None,
}
# 문항을 1,000개만 쓴 경우(저자가 문항 수를 적지 않았으므로 민감도)
cnt1000 = 0
for r in rows:
    p1, p2 = r["saver"] / 100, r["best_other_val"] / 100
    se = math.sqrt(p1 * (1 - p1) / 1000 + p2 * (1 - p2) / 1000) * 100
    d = r["diff_vs_best"]
    if d - Z * se > 0 or d + Z * se < 0:
        cnt1000 += 1
res["t1_summary"]["n_scenario_1000_unpaired_ci_excludes0"] = cnt1000
# 각 셀에서 SAVeR가 CoT를 앞서는 크기(EM)
res["t1_saver_minus_cot_EM"] = {m: {ds: round(EM[m]["SAVER"][ds] - EM[m]["COT"][ds], 1) for ds in DS} for m in EM}

# ---------------------------------------------------------------- 표 2·5 (신뢰성), 표 3·8 (절제), 표 6 (비용), 표 7 (비-QA)
# 열: AvgViol, VFR(%), PostRes(없으면 None), USR(%)  x 데이터셋
T2 = {  # LLaMA-3.1-8B, 3 multi-hop
    "VANILLA": [(2.65, 7.43, None, 46.41), (2.83, 6.58, None, 53.19), (3.25, 5.34, None, 62.63)],
    "COT": [(1.98, 24.89, None, 27.36), (2.21, 17.41, None, 32.11), (2.91, 13.26, None, 37.58)],
    "MAD": [(1.33, 36.74, None, 23.94), (1.81, 32.78, None, 28.82), (2.16, 26.17, None, 36.51)],
    "SELF-REFINE": [(1.48, 31.80, 0.18, 21.77), (1.93, 26.59, 0.23, 26.73), (2.03, 21.96, 0.32, 31.45)],
    "B-2": [(1.62, 28.57, None, 23.61), (2.06, 23.83, None, 28.15), (2.24, 18.67, None, 34.78)],
    "SAVER": [(0.37, 81.36, 0.05, 9.12), (0.56, 72.34, 0.08, 13.84), (0.83, 69.38, 0.11, 19.73)],
}
T5 = {  # Qwen-2.5-7B (부록 F.1): 표 5에는 Self-Refine·B-2가 없다
    "VANILLA": [(2.40, 9.23, None, 42.84), (2.55, 8.10, None, 49.66), (2.95, 6.48, None, 58.25)],
    "COT": [(1.75, 27.33, None, 24.92), (1.95, 19.87, None, 29.46), (2.65, 15.12, None, 33.67)],
    "MAD": [(1.15, 39.67, None, 21.85), (1.63, 35.45, None, 25.97), (1.95, 29.74, None, 30.45)],
    "SAVER": [(0.31, 84.20, 0.03, 7.78), (0.49, 75.64, 0.06, 11.20), (0.71, 72.28, 0.09, 15.60)],
}
# 표 6 (HotpotQA): 토큰(k), 시간(s), API 호출 수, 그리고 같은 줄의 신뢰성 지표
T6 = {
    "LLaMA-3.1-8B": {"VANILLA": (2.3, 2.2, 1, 2.65, 7.43, None, 46.41), "COT": (2.8, 3.1, 1, 1.98, 24.89, None, 27.36),
                      "MAD": (11.2, 11.5, 6, 1.33, 36.74, None, 23.94), "SELF-REFINE": (7.6, 8.7, 4, 1.48, 31.80, 0.18, 21.77),
                      "B-2": (4.1, 4.8, 2, 1.62, 28.57, None, 23.61), "SAVER": (12.4, 13.4, 8, 0.37, 81.36, 0.05, 9.12)},
    "Qwen-2.5-7B": {"VANILLA": (2.5, 2.2, 1, 2.40, 9.23, None, 42.84), "COT": (3.1, 3.3, 1, 1.75, 27.33, None, 24.92),
                     "MAD": (11.9, 11.6, 6, 1.15, 39.67, None, 21.85), "SELF-REFINE": (8.1, 8.9, 4, 1.24, 36.13, 0.23, 19.94),
                     "B-2": (4.3, 4.8, 2, 1.46, 32.83, None, 20.85), "SAVER": (12.8, 12.4, 8, 0.31, 84.20, 0.03, 7.78)},
}
# 절제: (EM, F1, AvgViol, VFR, PostRes, USR) x (HotpotQA, 2Wiki)
T3 = {
    "w/o Persona": [(43.2, 52.4, 0.49, 74.55, 0.06, 11.97), (47.6, 55.3, 0.78, 65.98, 0.10, 19.24)],
    "w/o k-DPP": [(43.3, 52.2, 0.64, 71.47, 0.08, 15.86), (47.5, 55.2, 0.86, 61.78, 0.14, 20.52)],
    "w/o Auditing": [(43.8, 52.8, 1.37, 42.65, None, 26.74), (47.8, 55.7, 1.76, 38.95, None, 29.17)],
    "w/o Repair": [(44.0, 52.9, 1.56, 33.68, None, 37.63), (48.1, 55.6, 1.83, 29.17, None, 39.84)],
    "SAVER": [(43.7, 52.6, 0.37, 81.36, 0.05, 9.12), (47.7, 55.5, 0.56, 72.34, 0.08, 13.84)],
}
T8 = {
    "w/o Persona": [(43.6, 52.7, 0.44, 76.83, 0.05, 10.93), (47.9, 55.7, 0.71, 68.14, 0.08, 17.37)],
    "w/o k-DPP": [(43.5, 52.6, 0.56, 73.63, 0.07, 14.29), (47.7, 55.5, 0.77, 63.34, 0.12, 19.62)],
    "w/o Auditing": [(44.0, 53.2, 1.2, 45.20, None, 24.57), (48.2, 56.3, 1.58, 41.25, None, 27.44)],
    "w/o Repair": [(44.3, 53.2, 1.38, 35.88, None, 35.09), (48.4, 56.2, 1.65, 31.24, None, 37.36)],
    "SAVER": [(43.9, 53.0, 0.32, 84.71, 0.03, 7.54), (48.1, 55.9, 0.49, 76.27, 0.06, 11.20)],
}
T7 = {  # 비-QA (백본 미기재): GSM8K EM, MATH EM, HumanEval pass@1, MBPP pass@1
    "VANILLA": (79.2, 44.3, 66.8, 68.7), "COT": (84.5, 51.9, 69.2, 70.3), "MAD": (87.6, 55.8, 73.5, 74.6),
    "SELF-REFINE": (85.3, 53.4, 72.4, 73.8), "B-2": (86.8, 54.8, 73.9, 74.2), "SAVER": (88.4, 58.2, 76.5, 76.1)}

# (a) 절제 EM 차이: 감사·수선을 빼면 EM이 오히려 같거나 높다
abl = {}
for name, T, key_model in (("Table3_LLaMA-3.1-8B", T3, "LLaMA-3.1-8B"), ("Table8_Qwen-2.5-7B", T8, "Qwen-2.5-7B")):
    full = T["SAVER"]
    abl[name] = {}
    for var, vals in T.items():
        if var == "SAVER":
            continue
        abl[name][var] = {ds: dict(dEM=round(v[0] - f[0], 2), dF1=round(v[1] - f[1], 2), dAvgViol=round(v[2] - f[2], 2))
                          for ds, v, f in zip(("HotpotQA", "2WikiMHQA"), vals, full)}
res["ablation_vs_full"] = abl
# CoT 대비 EM 이득과 "감사 없음" 변형이 이미 가진 몫
share = {}
for m, T in (("LLaMA-3.1-8B", T3), ("Qwen-2.5-7B", T8)):
    share[m] = {}
    for i, ds in enumerate(("HotpotQA", "2WikiMHQA")):
        cot = EM[m]["COT"][ds]
        full = T["SAVER"][i][0]
        noaud = T["w/o Auditing"][i][0]
        norep = T["w/o Repair"][i][0]
        share[m][ds] = dict(CoT=cot, SAVeR=full, w_o_Auditing=noaud, w_o_Repair=norep, gain_full=round(full - cot, 2),
                            gain_w_o_Auditing=round(noaud - cot, 2), gain_w_o_Repair=round(norep - cot, 2))
res["ablation_gain_over_cot"] = share

# (b) 표 사이 일관성
incons = []
for i, ds in enumerate(("HotpotQA", "2WikiMHQA")):
    # Table 8 SAVeR (Qwen) vs Table 1 Qwen SAVeR (EM, F1) and Table 5
    t8 = T8["SAVER"][i]
    em1, f11 = EM["Qwen-2.5-7B"]["SAVER"][ds], F1["Qwen-2.5-7B"]["SAVER"][ds]
    if (t8[0], t8[1]) != (em1, f11):
        incons.append(dict(item=f"Table8 SAVeR {ds} EM/F1", table8=[t8[0], t8[1]], table1=[em1, f11]))
    t5 = T5["SAVER"][i]
    if (t8[2], t8[3], t8[4], t8[5]) != (t5[0], t5[1], t5[2], t5[3]):
        incons.append(dict(item=f"Table8 SAVeR {ds} AvgViol/VFR/PostRes/USR", table8=list(t8[2:]), table5=list(t5)))
    # Table 3 (LLaMA) vs Table 1 and Table 2
    t3 = T3["SAVER"][i]
    em1, f11 = EM["LLaMA-3.1-8B"]["SAVER"][ds], F1["LLaMA-3.1-8B"]["SAVER"][ds]
    if (t3[0], t3[1]) != (em1, f11):
        incons.append(dict(item=f"Table3 SAVeR {ds} EM/F1", table3=[t3[0], t3[1]], table1=[em1, f11]))
    t2 = T2["SAVER"][i]
    if (t3[2], t3[3], t3[4], t3[5]) != (t2[0], t2[1], t2[2], t2[3]):
        incons.append(dict(item=f"Table3 SAVeR {ds} faithfulness", table3=list(t3[2:]), table2=list(t2)))
# 표 6 vs 표 2/5
for m, T in (("LLaMA-3.1-8B", T2), ("Qwen-2.5-7B", T5)):
    for meth, row in T6[m].items():
        if meth in T:
            t = T[meth][0]
            if tuple(row[3:]) != tuple(t):
                incons.append(dict(item=f"Table6 {m} {meth}", table6=list(row[3:]), table25=list(t)))
res["cross_table_inconsistencies"] = incons

# (c) 지표 내적 관계: 모든 궤적이 위반 0이 아니면 최소 1개 -> AvgViol >= 1 - VFR
viol = []
for name, T in (("T2", T2), ("T5", T5)):
    for meth, rows_ in T.items():
        for j, (av, vfr, pr, usr) in enumerate(rows_):
            if av < 1 - vfr / 100 - 1e-9:
                viol.append(dict(table=name, method=meth, ds=j, AvgViol=av, one_minus_VFR=round(1 - vfr / 100, 4)))
res["avgviol_lt_1_minus_vfr"] = viol
# SAVeR의 최종 궤적은 감사 통과(V=∅)로 끝나야 하는데 AvgViol(최종 궤적 기준 서술)과 PostRes가 다르다
ratio = []
for name, T in (("T2_LLaMA", T2), ("T5_Qwen", T5)):
    for j, (av, vfr, pr, usr) in enumerate(T["SAVER"]):
        ratio.append(dict(table=name, ds=j, AvgViol=av, PostRes=pr, ratio=round(av / pr, 1)))
res["saver_avgviol_over_postres"] = ratio

# (d) 비용: 같은 호출·토큰 예산 비교
cost = {}
for m, T in T6.items():
    base = T["SAVER"]
    cost[m] = {}
    for meth, r in T.items():
        cost[m][meth] = dict(tokens_k=r[0], calls=r[2], tokens_vs_saver=round(r[0] / base[0], 2), calls_vs_saver=round(r[2] / base[2], 2),
                             EM_HotpotQA=EM[m][meth]["HotpotQA"], AvgViol=r[3])
# EM 이득/추가 토큰 (CoT 기준)
eff = {}
for m, T in T6.items():
    cot_t = T["COT"][0]
    eff[m] = {meth: dict(extra_tokens_k=round(T[meth][0] - cot_t, 1),
                         dEM_vs_CoT=round(EM[m][meth]["HotpotQA"] - EM[m]["COT"]["HotpotQA"], 1),
                         dEM_per_extra_1k=round((EM[m][meth]["HotpotQA"] - EM[m]["COT"]["HotpotQA"]) / (T[meth][0] - cot_t), 2) if T[meth][0] != cot_t else None)
              for meth in ("MAD", "SELF-REFINE", "B-2", "SAVER")}
res["cost_table6"] = cost
res["efficiency_vs_cot_hotpot"] = eff

# (e) 표 7 정수성: pass@1/EM이 k/n으로 나오는가
cand_n = {"GSM8K": [1319], "MATH": [5000, 500], "HumanEval": [164], "MBPP": [500, 378, 257, 397]}
ints = {}
for meth, vals in T7.items():
    ints[meth] = {}
    for bench, v in zip(("GSM8K", "MATH", "HumanEval", "MBPP"), vals):
        ints[meth][bench] = {}
        for n in cand_n[bench]:
            ok = any(round(100 * k / n, 1) == v for k in range(n + 1))
            ints[meth][bench][str(n)] = ok
res["t7_integer_check"] = ints
res["t7_integer_fail_count"] = {b: sum(1 for meth in ints for n, ok in ints[meth][b].items() if not ok) for b in cand_n}
# HumanEval n=164 가장 가까운 k/n
he = {}
for meth, vals in T7.items():
    v = vals[2]
    k = round(v * 164 / 100)
    he[meth] = dict(reported=v, nearest_k=k, k_over_n=round(100 * k / 164, 2))
res["t7_humaneval_nearest"] = he

def fit_n(vals, nmax=3000):
    return [n for n in range(20, nmax) if all(any(round(100 * k / n, 1) == v for k in range(n + 1)) for v in vals)]


res["t7_smallest_n_fitting_all_six"] = dict(HumanEval=fit_n([v[2] for v in T7.values()])[:5], MBPP=fit_n([v[3] for v in T7.values()])[:5],
                                           note="HumanEval 164, MBPP 500·378·257은 여섯 값을 모두 k/n으로 만들지 못한다. 샘플 여러 개의 평균 pass@1이거나 문항 수가 다르다")
res["t1_sign_test_14_of_18"] = float(stats.binomtest(14, 18, 0.5).pvalue)

# (f) k-DPP 닫힌 식: M=4, K=2에서 det(I_S) = exp(2β(q_i+q_j)) (1 - κ_ij^2) (κ_ii = 1)
rng = np.random.default_rng(0)
dpp_ok = True
dpp_example = None
for _ in range(1000):
    q = rng.uniform(0, 1, 4)
    phi = rng.normal(size=(4, 3))
    phi /= np.linalg.norm(phi, axis=1, keepdims=True)
    kap = phi @ phi.T
    beta = 1.0
    Imat = np.exp(beta * q)[:, None] * np.exp(beta * q)[None, :] * kap
    for i, j in combinations(range(4), 2):
        det = np.linalg.det(Imat[np.ix_([i, j], [i, j])])
        closed = math.exp(2 * beta * (q[i] + q[j])) * (1 - kap[i, j] ** 2)
        if abs(det - closed) > 1e-9:
            dpp_ok = False
    if dpp_example is None:
        w = [np.linalg.det(Imat[np.ix_(list(s), list(s))]) for s in combinations(range(4), 2)]
        dpp_example = [round(x / sum(w), 3) for x in w]
res["kdpp"] = dict(closed_form_matches=dpp_ok, n_subsets_M4_K2=len(list(combinations(range(4), 2))), example_probs=dpp_example)

# (g) API 호출 수 산술: M + K(감사 + 수선) = 4 + 2*2 = 8
res["call_arithmetic"] = dict(M=4, K=2, one_cycle_calls=4 + 2 * 2, reported_calls=8,
                              with_reaudit_calls=4 + 2 * 3, note="재감사(Post-Res)와 한 번 이상 반복(그림 3은 1–5회)이면 8을 넘는다")

# (h) 프레셰 하한: 같은 질문 집합에서 P(위반 없음 ∧ 오답) >= VFR - EM, P(위반 있음 ∧ 정답) >= EM - VFR (EM은 엄격 일치라 정답의 하한 쪽 정의)
bounds = {}
for model, T in (("LLaMA-3.1-8B", T2), ("Qwen-2.5-7B", T5)):
    bounds[model] = {}
    for meth, rows_ in T.items():
        bounds[model][meth] = {}
        for j, ds in enumerate(("HotpotQA", "2WikiMHQA", "MuSiQue")):
            vfr = rows_[j][1]
            em = EM[model][meth][ds]
            acc_wrong = max(0.0, vfr - em)
            flag_correct = max(0.0, em - vfr)
            bounds[model][meth][ds] = dict(VFR=vfr, EM=em,
                                           accepted_and_wrong_lb_pts=round(acc_wrong, 2), accepted_wrong_share_of_accepted_lb=round(acc_wrong / vfr, 3),
                                           flagged_and_correct_lb_pts=round(flag_correct, 2), flagged_share_of_correct_lb=round(flag_correct / em, 3))
res["frechet_bounds_vfr_vs_em"] = bounds

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("wrote", OUT)
print(json.dumps({k: res[k] for k in ("t1_best_counts", "t1_summary", "cross_table_inconsistencies", "avgviol_lt_1_minus_vfr", "t7_integer_fail_count", "kdpp", "call_arithmetic")}, ensure_ascii=False, indent=1))
