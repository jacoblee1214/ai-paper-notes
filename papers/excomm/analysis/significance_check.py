"""표 수치의 표본 오차 민감도 분석. 문항별 결과가 공개되어 있지 않아 짝지은 검정을 직접 할 수 없다.
대신 "문항별 짝 차이의 표준편차 s"를 가정하고(또는 유의해지는 한계 s*를 구해) z를 계산한다.

  d      = 두 방법의 정확도 차(비율), n = 과제 수 (3회 평균은 문항 안 분산을 줄일 뿐 문항 표본 오차는 그대로)
  se     = s / sqrt(n),  z = d / se
  s*     = d * sqrt(n) / 1.96  (이 값보다 실제 s가 크면 양측 5%에서 유의하지 않다)

s는 단일 실행 이진 결과에서 sqrt(불일치 비율)이고 3회 평균으로 줄어든다. 0.2, 0.3, 0.4를 시나리오로 쓴다(가정).
실행: python3 -I significance_check.py -> significance_check_results.json
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import table_data as T

S_GRID = [0.2, 0.3, 0.4]
n_arr = np.array(T.N_TASKS, float)
out = {}


def z_p(d, n, s):
    se = s / math.sqrt(n)
    z = d / se
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * ps[i]
        run = max(run, v)
        adj[i] = min(1.0, run)
    return adj


# 1) 벤치마크별: ExComm - 가장 강한 병렬 기준선(그 벤치마크에서)
rows = []
for model, tab in T.TABLE2.items():
    base = {m: r for m, r in tab.items() if m in T.PARALLEL and m != "ExComm"}
    cells = []
    for j, b in enumerate(T.BENCH):
        top = max(base, key=lambda m: base[m][j])
        d = (tab["ExComm"][j] - base[top][j]) / 100
        n = T.N_TASKS[j]
        cell = {"bench": b, "n": n, "vs": top, "d_pp": round(100 * d, 1), "s_star": round(d * math.sqrt(n) / 1.96, 3)}
        for s in S_GRID:
            z, p = z_p(d, n, s)
            cell[f"z@{s}"] = round(z, 2)
            cell[f"p@{s}"] = round(p, 4)
        cells.append(cell)
    for s in S_GRID:
        adj = holm(np.array([c[f"p@{s}"] for c in cells]))
        for c, a in zip(cells, adj):
            c[f"holm@{s}"] = round(float(a), 4)
    rows.append({"model": model, "cells": cells,
                 "n_sig_holm": {str(s): int(sum(c[f"holm@{s}"] < 0.05 for c in cells)) for s in S_GRID}})
out["per_benchmark_vs_strongest_parallel"] = rows

# 2) 합산: 187문항 가중 평균 이득(최고 평균 기준선 대비)
pool = {}
for model, tab in T.TABLE2.items():
    base = {m: r for m, r in tab.items() if m in T.PARALLEL and m != "ExComm"}
    best = max(base, key=lambda m: base[m][5])
    d = float(np.sum((np.array(tab["ExComm"][:5]) - np.array(base[best][:5])) * n_arr) / n_arr.sum()) / 100
    N = n_arr.sum()
    e = {"vs": best, "n_items": int(N), "d_pp": round(100 * d, 2), "s_star": round(d * math.sqrt(N) / 1.96, 3)}
    for s in S_GRID:
        z, p = z_p(d, N, s)
        e[f"z@{s}"] = round(z, 2)
        e[f"p@{s}"] = float(f"{p:.3g}")
    pool[model] = e
out["pooled_187_items"] = pool

# 3) 부호 검정: ExComm이 4개 병렬 방법 중 최고인 칸 수(표 2, 10칸)
sign = {}
for k_eff in (10, 6, 4, 2):
    sign[str(k_eff)] = f"{(1/4)**k_eff:.2e}"
out["sign_test_all_wins_prob_if_null_1_of_4"] = {"wins": "10/10", "effective_independent_cells_to_prob": sign}

# 4) 비용 맞춤 비교(AIME 2024, Gemini, 그림 2에서 읽은 값). Independent의 N=4와 N=8 점을 잇는 현으로 ExComm N=4의 비용에서 보간.
f = T.FIG2
c_ex, a_ex = f["ExComm"][4]
(c4, a4), (c8, a8) = f["Independent"][4], f["Independent"][8]
lin = a4 + (a8 - a4) * (c_ex - c4) / (c8 - c4)
cost_matched = {"excomm_N4": [c_ex, a_ex], "independent_N4": [c4, a4], "independent_N8": [c8, a8],
                "indep_acc_at_excomm_cost_linear": round(lin, 1), "indep_acc_upper_bound": a8,
                "advantage_pp_range": [round(a_ex - a8, 1), round(a_ex - lin, 1)],
                "cost_ratio_excomm_over_indep_same_N": {"4": round(f['ExComm'][4][0] / f['Independent'][4][0], 2),
                                                       "8": round(f['ExComm'][8][0] / f['Independent'][8][0], 2)}}
for s in S_GRID:
    zl, pl = z_p((a_ex - lin) / 100, 30, s)
    zu, pu = z_p((a_ex - a8) / 100, 30, s)
    cost_matched[f"z_range@{s}"] = [round(zu, 2), round(zl, 2)]
# N=4 -> N=8의 한계 이득
cost_matched["independent_N4_to_N8_gain_pp"] = round(a8 - a4, 1)
cost_matched["excomm_N4_to_N8_gain_pp"] = round(f["ExComm"][8][1] - a_ex, 1)
cost_matched["excomm_over_indep_gain_at_N8_pp"] = round(f["ExComm"][8][1] - a8, 1)
out["cost_matched_aime24_gemini"] = cost_matched

# 5) 표 7: ExComm N=4 대 N=8 기준선
t7 = {}
n_aime, n_gaia = 60, 127
for name, (N, lat, a_aime, a_gaia) in T.TABLE7.items():
    if name.startswith("ExComm"):
        continue
    ex = T.TABLE7["ExComm (N=4)"]
    r = {"AIME_diff_pp": round(ex[2] - a_aime, 1), "GAIA_diff_pp": round(ex[3] - a_gaia, 1),
         "latency_ratio": round(ex[1] / lat, 2)}
    for s in S_GRID:
        r[f"z_AIME@{s}"] = round(z_p((ex[2] - a_aime) / 100, n_aime, s)[0], 2)
        r[f"z_GAIA@{s}"] = round(z_p((ex[3] - a_gaia) / 100, n_gaia, s)[0], 2)
    t7[name] = r
out["table7_N4_vs_N8"] = t7

# 6) 절제 증분(표 6): AIME 2024 n=30, GAIA L3 n=27
inc = []
names = list(T.TABLE6["acc"])
for a, b in zip(names[:-1], names[1:]):
    for k, (n, label) in enumerate(((30, "AIME24"), (27, "GAIA-L3"))):
        d = (T.TABLE6["acc"][b][k] - T.TABLE6["acc"][a][k]) / 100
        row = {"step": f"{a} -> {b}", "bench": label, "d_pp": round(100 * d, 1), "problems_equiv": round(d * n, 2),
               "s_star": round(abs(d) * math.sqrt(n) / 1.96, 3)}
        for s in S_GRID:
            row[f"z@{s}"] = round(z_p(d, n, s)[0], 2)
        inc.append(row)
out["ablation_increments"] = inc
# 전체 ExComm - Independent (AIME24 +7.2, L3 +5.8)
out["ablation_total"] = {
    "AIME24": {"d_pp": round(T.TABLE6["acc"]["+ Diversification Module"][0] - T.TABLE6["acc"]["Independent"][0], 1),
               "s_star": round(0.072 * math.sqrt(30) / 1.96, 3)},
    "GAIA-L3": {"d_pp": round(T.TABLE6["acc"]["+ Diversification Module"][1] - T.TABLE6["acc"]["Independent"][1], 1),
                "s_star": round(0.058 * math.sqrt(27) / 1.96, 3)},
}

# 7) 한 문항의 크기
out["one_task_pp"] = {b: round(100 / n, 2) for b, n in zip(T.BENCH, T.N_TASKS)}
out["one_task_run_pp"] = {b: round(100 / (n * 3), 2) for b, n in zip(T.BENCH, T.N_TASKS)}

# 8) 표 5의 diversity와 N=1 baseline: MoA 대조(다양성 4.2인데 정확도는 MAD보다 높음)
out["moa_vs_mad_vs_indep_avg_acc"] = {"Independent": T.TABLE2["Gemini-2.5-Flash-Lite"]["Independent"][5],
                                      "MAD": T.TABLE5_ACC["Multi-Agent Debate"][5],
                                      "MoA": T.TABLE5_ACC["Mixture-of-Agents"][5], "ExComm": T.TABLE5_ACC["ExComm"][5]}

(HERE / "significance_check_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for r in rows:
    print(r["model"], r["n_sig_holm"])
    for c in r["cells"]:
        print("  ", c["bench"], c["n"], c["vs"], c["d_pp"], "s*", c["s_star"], "z@.3", c["z@0.3"], "holm@.3", c["holm@0.3"])
print("pool", json.dumps(pool, ensure_ascii=False))
print("cost", json.dumps(cost_matched, ensure_ascii=False))
print("t7", json.dumps(t7, ensure_ascii=False))
for r in inc: print(r["step"], r["bench"], r["d_pp"], r["z@0.3"], r["s_star"])
print(out["ablation_total"], out["one_task_pp"])
