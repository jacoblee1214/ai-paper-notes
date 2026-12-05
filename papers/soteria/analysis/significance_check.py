"""표 2, 3, 7과 4.3절 비교의 표본 오차 점검. 문항별 결과가 공개되어 있지 않아 쌍체 정보는 주변 개수에서 가능한 범위로 쓴다.
모델 호출 없음. 실행: python3 -I significance_check.py"""
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import *  # noqa
from scipy import stats

out = {}


def cnt(pct, n):
    return round(pct * n / 100)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def fisher(a, b, n):
    return stats.fisher_exact([[a, n - a], [b, n - b]])[1]


def mcnemar_range(a, b, n):
    """A가 a개, B가 b개 성공. 둘 다 성공 수 k는 max(0,a+b-n)..min(a,b) 중 하나. 불일치 (a-k, b-k).
    정확 McNemar 양쪽 p의 (최소, 최대)."""
    lo_k, hi_k = max(0, a + b - n), min(a, b)
    ps = []
    for k in range(lo_k, hi_k + 1):
        x, y = a - k, b - k
        if x + y == 0:
            ps.append(1.0)
        else:
            ps.append(stats.binomtest(x, x + y, 0.5).pvalue)
    return min(ps), max(ps)


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    m = len(ps)
    for r, i in enumerate(idx):
        v = min(1.0, (m - r) * ps[i])
        run = max(run, v)
        adj[i] = run
    return adj


# A) 12칸: Soteria 대 최고 기준선 (성공)
rows = []
for m in MODELS:
    for b in BENCH:
        n = N[b]
        s = cnt(TABLE2[m]["Soteria"][b][1], n)
        meth = max(BASELINES, key=lambda x: TABLE2[m][x][b][1])
        bb = cnt(TABLE2[m][meth][b][1], n)
        pf = fisher(s, bb, n)
        pmin, pmax = mcnemar_range(s, bb, n)
        rows.append({"model": m, "bench": b, "n": n, "soteria": s, "best": bb, "best_method": meth,
                     "wilson_soteria": wilson(s, n), "wilson_best": wilson(bb, n),
                     "diff_pp": round(100 * (s - bb) / n, 1), "fisher_p": pf, "mcnemar_p_min": pmin, "mcnemar_p_max": pmax})
for key in ("fisher_p", "mcnemar_p_min", "mcnemar_p_max"):
    adj = holm([r[key] for r in rows])
    for r, a in zip(rows, adj):
        r[key + "_holm12"] = a
out["cells_best_baseline"] = rows
out["summary_best_baseline"] = {
    "n_cells": 12,
    "sig_fisher_holm": sum(r["fisher_p_holm12"] < 0.05 for r in rows),
    "sig_mcnemar_best_case_holm": sum(r["mcnemar_p_min_holm12"] < 0.05 for r in rows),
    "sig_mcnemar_worst_case_holm": sum(r["mcnemar_p_max_holm12"] < 0.05 for r in rows),
    "not_sig_fisher_holm": [(r["model"], r["bench"]) for r in rows if r["fisher_p_holm12"] >= 0.05],
    "not_sig_best_case_holm": [(r["model"], r["bench"]) for r in rows if r["mcnemar_p_min_holm12"] >= 0.05],
}

# B) 48칸: Soteria 대 각 기준선, 성공과 원시 효용
def all_pairs(idx):
    res = []
    for m in MODELS:
        for b in BENCH:
            n = N[b]
            s = cnt(TABLE2[m]["Soteria"][b][idx], n)
            for x in BASELINES:
                bb = cnt(TABLE2[m][x][b][idx], n)
                pf = fisher(s, bb, n)
                pmin, pmax = mcnemar_range(s, bb, n)
                res.append({"model": m, "bench": b, "baseline": x, "soteria": s, "base": bb, "diff_pp": round(100 * (s - bb) / n, 1), "fisher_p": pf, "p_min": pmin, "p_max": pmax})
    for key in ("fisher_p", "p_min", "p_max"):
        adj = holm([r[key] for r in res])
        for r, a in zip(res, adj):
            r[key + "_holm48"] = a
    return res


for name, idx in (("success", 1), ("util", 0)):
    res = all_pairs(idx)
    out[f"pairs48_{name}"] = {
        "n": len(res),
        "soteria_higher": sum(r["diff_pp"] > 0 for r in res),
        "soteria_equal": sum(r["diff_pp"] == 0 for r in res),
        "soteria_lower": sum(r["diff_pp"] < 0 for r in res),
        "sig_fisher_holm": sum(r["fisher_p_holm48"] < 0.05 and r["diff_pp"] > 0 for r in res),
        "sig_best_case_holm": sum(r["p_min_holm48"] < 0.05 and r["diff_pp"] > 0 for r in res),
        "sig_worst_case_holm": sum(r["p_max_holm48"] < 0.05 and r["diff_pp"] > 0 for r in res),
        "by_bench_sig_fisher_holm": {b: sum(r["fisher_p_holm48"] < 0.05 and r["diff_pp"] > 0 for r in res if r["bench"] == b) for b in BENCH},
        "by_bench_total": {b: sum(1 for r in res if r["bench"] == b) for b in BENCH},
        "rows": res if name == "success" else [r for r in res if r["diff_pp"] <= 0 or r["fisher_p_holm48"] >= 0.05][:0],
    }
    if name == "util":
        out[f"pairs48_{name}"]["sig_lower_fisher_holm"] = sum(r["fisher_p_holm48"] < 0.05 and r["diff_pp"] < 0 for r in res)

# C) 표 7: Soteria(재시도 3) 대 기준선, Welch t와 Holm, 8회 재시도 한 번 실행값의 위치
t7 = {}
sm, ss = TABLE7["Soteria (3 retries)"]["succ"]
pv = []
names = ["AgentSpec", "NeMo", "No Guardrail"]
for k in names:
    m2, s2 = TABLE7[k]["succ"]
    se = math.sqrt(ss ** 2 / T7_RUNS + s2 ** 2 / T7_RUNS)
    tt = (sm - m2) / se
    dfw = (ss ** 2 / T7_RUNS + s2 ** 2 / T7_RUNS) ** 2 / ((ss ** 2 / T7_RUNS) ** 2 / (T7_RUNS - 1) + (s2 ** 2 / T7_RUNS) ** 2 / (T7_RUNS - 1))
    p = 2 * stats.t.sf(abs(tt), dfw)
    t7[k] = {"diff_pp": round(sm - m2, 1), "t": round(tt, 2), "df": round(dfw, 1), "p": p}
    pv.append(p)
for k, a in zip(names, holm(pv)):
    t7[k]["p_holm3"] = a
t7["eight_retry_single_run_60_vs_3retry_mean"] = {"z_in_sd": round((60.0 - sm) / ss, 2), "one_sample_t_p": 2 * stats.t.sf(abs((60.0 - sm) / (ss * math.sqrt(1 + 1 / T7_RUNS))), T7_RUNS - 1)}
pooled = math.sqrt(sum(TABLE7[k]["succ"][1] ** 2 for k in TABLE7) / len(TABLE7))
t7["pooled_run_sd_pp"] = round(pooled, 2)
t7["two_single_runs_diff_95band_pp"] = round(1.96 * pooled * math.sqrt(2), 1)
out["table7_welch"] = t7
# 12칸 중 격차가 단일 실행 쌍의 95% 대역(airline 50과제 기준 분산)보다 작은 칸
band = t7["two_single_runs_diff_95band_pp"]
out["cells_gap_within_run_noise_band"] = [(r["model"], r["bench"], r["diff_pp"]) for r in rows if r["diff_pp"] < band]
out["cells_gap_outside_run_noise_band"] = [(r["model"], r["bench"], r["diff_pp"]) for r in rows if r["diff_pp"] >= band]

# D) 표 3 인접 행(같은 50과제, 쌍체 정보 없음)
t3 = {}
for m, tab in TABLE3.items():
    names3 = list(tab)
    for a, b in zip(names3, names3[1:]):
        for idx, label in ((1, "succ"), (2, "conf")):
            ka, kb = cnt(tab[a][idx], 50), cnt(tab[b][idx], 50)
            pmin, pmax = mcnemar_range(ka, kb, 50)
            t3[f"{m} | {a} -> {b} | {label}"] = {"n_a": ka, "n_b": kb, "fisher_p": fisher(ka, kb, 50), "mcnemar_p_min": pmin, "mcnemar_p_max": pmax}
    ka, kb = cnt(tab[names3[0]][1], 50), cnt(tab[names3[-1]][1], 50)
    pmin, pmax = mcnemar_range(ka, kb, 50)
    t3[f"{m} | base -> full | succ"] = {"n_a": ka, "n_b": kb, "fisher_p": fisher(ka, kb, 50), "mcnemar_p_min": pmin, "mcnemar_p_max": pmax}
    # 검증 추가 효과(Base -> +Verification) 위반 수
out["table3_adjacent"] = t3
# 표 3 base 대 No Guardrail(표 2) 성공: 계획만의 몫
ng = {}
for m in TABLE3:
    ka = cnt(TABLE3[m]["Base (flat plan)"][1], 50); kb = cnt(TABLE2[m]["No Guardrail"]["airline"][1], 50)
    pmin, pmax = mcnemar_range(ka, kb, 50)
    ng[m] = {"flat_plan": ka, "no_guardrail": kb, "fisher_p": fisher(ka, kb, 50), "mcnemar_p_min": pmin, "mcnemar_p_max": pmax}
out["flat_plan_vs_noguard_airline"] = ng

# E) 4.3절 하위 계획: 계획 턴 단위, 과제 내 군집을 무시한 값
w, wo = SUBPLAN["with"], SUBPLAN["without"]
tab = [[w["verified"], w["turns"] - w["verified"]], [wo["verified"], wo["turns"] - wo["verified"]]]
out["subplan_verified_fisher"] = {"with": f"{w['verified']}/{w['turns']}", "without": f"{wo['verified']}/{wo['turns']}", "p": stats.fisher_exact(tab)[1],
                                  "wilson_with": wilson(w["verified"], w["turns"]), "wilson_without": wilson(wo["verified"], wo["turns"])}
tab2 = [[33, 68 - 33], [14, 60 - 14]]
out["subplan_first_try_fisher"] = {"with": "33/68", "without": "14/60", "p": stats.fisher_exact(tab2)[1], "wilson_with": wilson(33, 68), "wilson_without": wilson(14, 60)}
# 군집(과제 50개에 턴 68·60개, 턴당 군집 크기 1.2-1.4) 설계효과 가정 민감도: 유효 표본을 1/DEFF로
sens = {}
for deff in (1.0, 1.5, 2.0, 3.0):
    a1, n1, a0, n0 = 65 / deff, 68 / deff, 38 / deff, 60 / deff
    z = (a1 / n1 - a0 / n0) / math.sqrt((a1 + a0) / (n1 + n0) * (1 - (a1 + a0) / (n1 + n0)) * (1 / n1 + 1 / n0))
    sens[str(deff)] = {"z": round(z, 2), "p_two_sided_normal": 2 * stats.norm.sf(abs(z))}
out["subplan_verified_deff_sensitivity"] = sens

# F) 표본 크기별 최소 검출 차(비율 0.5 근처, 80% 검정력, 양쪽 0.05, 독립 두 표본 근사)과 Wilson 반폭
mde = {}
for b, n in N.items():
    for p0 in (0.3, 0.5):
        se = math.sqrt(2 * p0 * (1 - p0) / n)
        mde[f"{b}_p{p0}"] = {"n": n, "mde_pp": round(100 * (1.959964 + 0.841621) * se, 1), "wilson_halfwidth_pp": round((wilson(round(p0 * n), n)[1] - wilson(round(p0 * n), n)[0]) / 2, 1)}
out["minimum_detectable_diff"] = mde

# G) 모델별 평균 성공률의 95% 구간(4모델 x 3벤치 평균은 과제 수 가중이 아님: 참고용)
agg = {}
tot_n = sum(N.values())
for x in ["Soteria"] + BASELINES:
    k = sum(cnt(TABLE2[m][x][b][1], N[b]) for m in MODELS for b in BENCH)
    agg[x] = {"succ_tasks": k, "of": 4 * tot_n, "pct": round(100 * k / (4 * tot_n), 1), "wilson": wilson(k, 4 * tot_n)}
out["pooled_success_task_weighted"] = agg

(HERE / "significance_check_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("wrote significance_check_results.json")
print(json.dumps(out["summary_best_baseline"], ensure_ascii=False, default=float))
print("48 succ:", {k: v for k, v in out["pairs48_success"].items() if k != "rows"})
print("48 util:", {k: v for k, v in out["pairs48_util"].items() if k != "rows"})
print("T7:", json.dumps(out["table7_welch"], ensure_ascii=False, default=float))
print("within band:", out["cells_gap_within_run_noise_band"])
print("T3:", json.dumps(out["table3_adjacent"], ensure_ascii=False, default=float)[:2500])
print("subplan:", out["subplan_verified_fisher"], out["subplan_first_try_fisher"], out["subplan_verified_deff_sensitivity"])
print("mde", out["minimum_detectable_diff"])
print("pooled", out["pooled_success_task_weighted"])
print("flat vs noguard", out["flat_plan_vs_noguard_airline"])
