"""표 산술 정합 검사: 평균 열, 이득, 승수, 표 사이 교차 일치, 점수 입도(granularity).

실행: python3 -I recount_tables.py  -> recount_tables_results.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import table_data as T

out = {}
n = np.array(T.N_TASKS, float)


def avg5(row):
    return round(float(np.mean(row[:5])), 2)


# 1) Avg 열 = 5개 벤치마크의 단순 평균인가, 문항 가중 평균인가
rows = []
bad = []
for tag, tab in [("T2-Gemini", T.TABLE2["Gemini-2.5-Flash-Lite"]), ("T2-Qwen4B", T.TABLE2["Qwen3.5-4B"]),
                 ("T3-Gemini", T.TABLE3["Gemini-2.5-Flash-Lite"]), ("T3-Qwen4B", T.TABLE3["Qwen3.5-4B"]),
                 ("T4a", T.TABLE4A), ("T4b", T.TABLE4B), ("T5acc", T.TABLE5_ACC),
                 ("T5divT", T.TABLE5_DIV_TRAJ), ("T5divS", T.TABLE5_DIV_STEP)]:
    for m, r in tab.items():
        a = float(np.mean(r[:5]))
        w = float(np.sum(np.array(r[:5]) * n) / n.sum())
        ok = abs(round(a, 1) - r[5]) <= 0.051
        rows.append({"table": tag, "method": m, "printed": r[5], "mean5": round(a, 2), "item_weighted": round(w, 2), "ok": ok})
        if not ok:
            bad.append((tag, m, r[5], round(a, 2)))
out["avg_column"] = {"rows": rows, "mismatch": bad,
                     "n_checked": len(rows), "n_ok": sum(r["ok"] for r in rows)}

# 2) 헤드라인 이득: ExComm - 최고 평균 기준선(절대 %p와 상대 %)
gain = {}
for model, tab in T.TABLE2.items():
    base = {m: r for m, r in tab.items() if m != "ExComm"}
    best_m = max(base, key=lambda m: base[m][5])
    g = tab["ExComm"][5] - base[best_m][5]
    gain[model] = {"best_baseline": best_m, "best_avg": base[best_m][5], "excomm_avg": tab["ExComm"][5],
                   "abs_pp": round(g, 2), "rel_pct": round(100 * g / base[best_m][5], 1)}
    # 벤치마크마다 가장 강한 기준선(선택 편향이 있는 상한)
    per = []
    for j, b in enumerate(T.BENCH):
        bb = max(base, key=lambda m: base[m][j])
        per.append({"bench": b, "strongest": bb, "strongest_val": base[bb][j], "excomm": tab["ExComm"][j],
                    "gap_pp": round(tab["ExComm"][j] - base[bb][j], 1)})
    gain[model]["per_bench_vs_strongest"] = per
    # 문항 가중 평균 이득(Independent+SR 또는 Tree Search 대비)
    wb = float(np.sum(np.array(base[best_m][:5]) * n) / n.sum())
    we = float(np.sum(np.array(tab["ExComm"][:5]) * n) / n.sum())
    gain[model]["item_weighted_gain_pp"] = round(we - wb, 2)
out["headline_gain"] = gain

# 3) 승수: ExComm이 해당 칸의 최고인가
wins = {}
def wincount(tab, name_ex="ExComm"):
    w = 0
    losses = []
    for j, b in enumerate(T.BENCH):
        others = {m: r[j] for m, r in tab.items() if m != name_ex}
        top = max(others, key=others.get)
        if tab[name_ex][j] > others[top]:
            w += 1
        else:
            losses.append({"bench": b, "excomm": tab[name_ex][j], "best_other": top, "val": others[top]})
    return w, losses
for tag, tab in [("T2-Gemini", T.TABLE2["Gemini-2.5-Flash-Lite"]), ("T2-Qwen4B", T.TABLE2["Qwen3.5-4B"]),
                 ("T4a", T.TABLE4A), ("T4b", T.TABLE4B), ("T5acc", T.TABLE5_ACC)]:
    w, l = wincount(tab)
    wins[tag] = {"wins_of_5": w, "losses": l}
out["wins"] = wins

# 4) 교차 표 일치: 표 6/표 5/표 7 값이 표 2/3/4와 맞는가
chk = []
g = T.TABLE2["Gemini-2.5-Flash-Lite"]
g3 = T.TABLE3["Gemini-2.5-Flash-Lite"]
chk.append(("T6 Independent AIME24 acc == T2", T.TABLE6["acc"]["Independent"][0] == g["Independent"][0]))
chk.append(("T6 Independent L3 acc == T2", T.TABLE6["acc"]["Independent"][1] == g["Independent"][4]))
chk.append(("T6 full AIME24 acc == T2 ExComm", T.TABLE6["acc"]["+ Diversification Module"][0] == g["ExComm"][0]))
chk.append(("T6 full L3 acc == T2 ExComm", T.TABLE6["acc"]["+ Diversification Module"][1] == g["ExComm"][4]))
chk.append(("T6 Independent AIME24 rec == T3", T.TABLE6["rec"]["Independent"][0] == g3["Independent"][0]))
chk.append(("T6 Independent L3 rec == T3", T.TABLE6["rec"]["Independent"][1] == g3["Independent"][4]))
chk.append(("T6 full AIME24 rec == T3 ExComm", T.TABLE6["rec"]["+ Diversification Module"][0] == g3["ExComm"][0]))
chk.append(("T6 full L3 rec == T3 ExComm", T.TABLE6["rec"]["+ Diversification Module"][1] == g3["ExComm"][4]))
chk.append(("T5 ExComm acc row == T2 ExComm", T.TABLE5_ACC["ExComm"] == g["ExComm"]))
# 표 7: 평균열
t7 = []
for name, (N, lat, a_aime, a_gaia) in T.TABLE7.items():
    tab = T.TABLE4B if "N=8" in name else g
    key = name.split(" (")[0]
    r = tab[key]
    aime = round(float(np.mean(r[:2])), 2)
    gaia = round(float(np.mean(r[2:5])), 2)
    t7.append({"row": name, "printed": [a_aime, a_gaia], "from_T2_T4b": [aime, gaia],
               "ok": abs(aime - a_aime) <= 0.051 and abs(gaia - a_gaia) <= 0.051})
out["cross_checks"] = [{"check": c, "ok": bool(v)} for c, v in chk]
out["table7_vs_tables"] = t7
# 반복된 값(같은 소수 첫째 자리가 다른 칸에 그대로): 복사 오류 후보
dups = []
if T.TABLE2["Qwen3.5-4B"]["Base Agent"][2] == T.TABLE4A["Base Agent"][2]:
    dups.append("T2 Qwen3.5-4B Base GAIA L1 = T4a Qwen3-235B Base GAIA L1 = 53.7")
if g["Tree Search"][1] == T.TABLE4B["Tree Search"][1]:
    dups.append("T2 Gemini Tree Search(N=4) AIME25 = T4b Tree Search(N=8) AIME25 = 53.9")
if g["Independent"][0] == g["Independent + SR"][0]:
    dups.append("T2 Gemini Independent AIME24 = Independent+SR AIME24 = 65.3")
out["duplicate_values"] = dups

# 5) 표 1 합계, 표 3 평균 이득, 표 6 증분
out["table1_sum"] = {k: sum(v[i] for v in T.TABLE1.values()) for k, i in (("AIME", 0), ("GAIA", 1))}
for k, i in (("AIME", 0), ("GAIA", 1)):
    out["table1_sum"][k] = round(sum(v[i] for v in T.TABLE1.values()), 2)
inc = {}
for kind in ("acc", "rec"):
    names = list(T.TABLE6[kind])
    inc[kind] = []
    for a, b in zip(names[:-1], names[1:]):
        inc[kind].append({"step": f"{a} -> {b}",
                          "d_AIME24": round(T.TABLE6[kind][b][0] - T.TABLE6[kind][a][0], 1),
                          "d_L3": round(T.TABLE6[kind][b][1] - T.TABLE6[kind][a][1], 1)})
out["ablation_increments"] = inc
# 표 3 개선폭
r3 = {}
for model, tab in T.TABLE3.items():
    best = max((m for m in tab if m != "ExComm"), key=lambda m: tab[m][5])
    r3[model] = {"best_baseline": best, "gap_pp": round(tab["ExComm"][5] - tab[best][5], 1)}
out["recovery_gap"] = r3

# 6) 회복률과 정확도의 결합: (모델, 벤치마크) 칸 안에서 4개 병렬 방법의 순위 상관(Spearman)
from itertools import product
def rank(x):
    return np.argsort(np.argsort(x)).astype(float)
cor = []
for model in T.TABLE3:
    for j, b in enumerate(T.BENCH):
        acc = [T.TABLE2[model][m][j] for m in T.PARALLEL]
        rec = [T.TABLE3[model][m][j] for m in T.PARALLEL]
        ra, rr = rank(acc), rank(rec)
        rho = float(np.corrcoef(ra, rr)[0, 1])
        cor.append({"model": model, "bench": b, "spearman": round(rho, 2)})
out["acc_vs_recovery_rank_corr"] = {"cells": cor, "mean_rho": round(float(np.mean([c["spearman"] for c in cor])), 2)}

# 7) 점수 입도: 단일 에이전트(N=1) 행은 과제당 정수 점수이므로 (과제 수 x 반복 수)의 정수 k/T여야 한다
def feasible_T(vals, ns, runs_list):
    res = []
    for runs in runs_list:
        ok_all = True
        for v, nn in zip(vals, ns):
            Tt = nn * runs
            k = round(v * Tt / 100)
            if abs(100 * k / Tt - v) > 0.051:
                ok_all = False
                break
        res.append((runs, ok_all))
    return res
gran = {}
for model, tab in (("Gemini", T.TABLE2["Gemini-2.5-Flash-Lite"]), ("Qwen4B", T.TABLE2["Qwen3.5-4B"]), ("Qwen235B", {"Base Agent": T.TABLE4A["Base Agent"], "Sequential Revision": T.TABLE4A["Seq. Revision"]})):
    for m in ("Base Agent", "Sequential Revision"):
        r = tab[m]
        per_cell = []
        for j, b in enumerate(T.BENCH):
            Tt = T.N_TASKS[j] * T.N_RUNS
            k = r[j] * Tt / 100
            per_cell.append({"bench": b, "value": r[j], "k_if_30x3_or_n_x3": round(k, 2),
                             "integer_ok": abs(100 * round(k) / Tt - r[j]) <= 0.051})
        gran[f"{model}/{m}"] = per_cell
tot = sum(c["integer_ok"] for v in gran.values() for c in v)
cnt = sum(len(v) for v in gran.values())
# 무작위 우연 일치 기대 비율: 반올림 폭 0.1 / 격자 간격
exp = float(np.mean([0.1 / (100 / (nn * T.N_RUNS)) for nn in T.N_TASKS]))
# 다른 반복 수(예: 4개 에이전트 x 3회 = 12)에서 일치?
alt = {}
for runs in (3, 4, 5, 6, 9, 12):
    c = 0
    for v in gran.values():
        for cell in v:
            j = T.BENCH.index(cell["bench"])
            Tt = T.N_TASKS[j] * runs
            k = cell["value"] * Tt / 100
            c += abs(100 * round(k) / Tt - cell["value"]) <= 0.051
    alt[str(runs)] = f"{c}/{cnt}"
# T=12n에서 30칸이 모두 맞을 우연 확률(각 칸이 독립이고 값이 격자와 무관하다고 가정)
pc = 1.0
for v in gran.values():
    for cell in v:
        j = T.BENCH.index(cell["bench"])
        step = 100 / (T.N_TASKS[j] * 12)
        pc *= min(1.0, 0.1 / step)
out["granularity_N1"] = {"chance_all30_at_T12n": pc, "cells": gran, "integer_consistent_with_3_runs": f"{tot}/{cnt}",
                         "chance_expectation_per_cell": round(exp, 3), "by_runs": alt}

# 8) N=4 -> N=8 확장 기울기(Gemini): 평균 열과 AIME24
g4 = T.TABLE2["Gemini-2.5-Flash-Lite"]
sc = {}
for m in ("Independent", "Independent + SR", "Tree Search", "ExComm"):
    sc[m] = {"avg_N4": g4[m][5], "avg_N8": T.TABLE4B[m][5], "gain_avg_pp": round(T.TABLE4B[m][5] - g4[m][5], 1),
             "gain_AIME24_pp": round(T.TABLE4B[m][0] - g4[m][0], 1), "gain_L1_pp": round(T.TABLE4B[m][2] - g4[m][2], 1)}
sc["excomm_minus_indep_at_N4_avg"] = round(g4["ExComm"][5] - g4["Independent"][5], 1)
sc["excomm_minus_indep_at_N8_avg"] = round(T.TABLE4B["ExComm"][5] - T.TABLE4B["Independent"][5], 1)
out["scaling_N4_to_N8"] = sc

(HERE / "recount_tables_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("avg_column",)}, ensure_ascii=False)[:600])
print("headline", json.dumps({m: {k: v for k, v in x.items() if k != "per_bench_vs_strongest"} for m, x in out["headline_gain"].items()}, ensure_ascii=False))
print("wins", json.dumps(out["wins"], ensure_ascii=False))
print("cross", out["cross_checks"], out["table7_vs_tables"])
print("dups", out["duplicate_values"])
print("t1", out["table1_sum"], "inc", json.dumps(out["ablation_increments"]))
print("recgap", out["recovery_gap"], "rho", out["acc_vs_recovery_rank_corr"]["mean_rho"])
print("scaling", json.dumps(out["scaling_N4_to_N8"])); print("pc", out["granularity_N1"]["chance_all30_at_T12n"]); print("gran", out["granularity_N1"]["integer_consistent_with_3_runs"], out["granularity_N1"]["chance_expectation_per_cell"], out["granularity_N1"]["by_runs"])
