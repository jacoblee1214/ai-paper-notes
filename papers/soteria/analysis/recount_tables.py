"""논문 표 2, 3, 7, 8과 본문 수치의 산술 정합과 헤드라인 재계산. 모델 호출 없음. 실행: python3 -I recount_tables.py"""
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


# 1) 퍼센트가 정수 개수/n 의 반올림인지, 칸 간 제약(succ <= min(util, conf), succ >= util + conf - n)
bad_pct, bad_cons = [], []
for m in MODELS:
    for meth, d in TABLE2[m].items():
        for b in BENCH:
            util, succ, conf, viol, cost = d[b]
            n = N[b]
            for name, v in (("util", util), ("succ", succ), ("conf", conf)):
                k = cnt(v, n)
                if abs(round(100 * k / n, 1) - v) > 0.051:
                    bad_pct.append((m, meth, b, name, v, k, round(100 * k / n, 1)))
            u, s, c = cnt(util, n), cnt(succ, n), cnt(conf, n)
            viol_tasks = n - c
            if s > min(u, c) or s < u + c - n:
                bad_cons.append((m, meth, b, "succ range", u, s, c))
            if viol < viol_tasks:
                bad_cons.append((m, meth, b, "viol < violating tasks", viol, viol_tasks))
            if meth == "Soteria" and (util != succ or conf != 100.0 or viol != 0):
                bad_cons.append((m, meth, b, "soteria row"))
out["pct_not_integer_count"] = bad_pct
out["constraint_violations"] = bad_cons

# 2) 헤드라인: 모델-벤치마크 12칸에서 최고 기준선 대비 성공 향상, 배수
cells = []
for m in MODELS:
    for b in BENCH:
        s = TABLE2[m]["Soteria"][b][1]
        best_succ_meth = max(BASELINES, key=lambda x: TABLE2[m][x][b][1])
        best_succ = TABLE2[m][best_succ_meth][b][1]
        best_util_meth = max(BASELINES, key=lambda x: TABLE2[m][x][b][0])
        best_util = TABLE2[m][best_util_meth][b][0]
        # 개수 기준 차(퍼센트 반올림 오차 제거)
        n = N[b]
        gap_cnt = 100 * (cnt(s, n) - cnt(best_succ, n)) / n
        cells.append({
            "model": m, "bench": b, "n": n, "soteria": s, "best_baseline_succ": best_succ, "best_succ_method": best_succ_meth,
            "gap_pp": round(s - best_succ, 2), "gap_pp_from_counts": round(gap_cnt, 2),
            "ratio": round(s / best_succ, 3),
            "best_baseline_util": best_util, "best_util_method": best_util_meth,
            "util_gap_pp": round(s - best_util, 2),
            "soteria_count": cnt(s, n), "best_succ_count": cnt(best_succ, n),
        })
out["cells"] = cells
gaps = [c["gap_pp_from_counts"] for c in cells]
out["gap_range_counts"] = (min(gaps), max(gaps))
for b in BENCH:
    g = [c["gap_pp_from_counts"] for c in cells if c["bench"] == b]
    out[f"gap_range_{b}"] = (min(g), max(g))
ratios = [c["ratio"] for c in cells]
conv = [c["ratio"] for c in cells if c["bench"] != "toolathlon"]
out["ratio_mean_all12"] = round(sum(ratios) / 12, 3)
out["ratio_geomean_all12"] = round(math.exp(sum(math.log(r) for r in ratios) / 12), 3)
out["ratio_mean_conv8"] = round(sum(conv) / 8, 3)
out["ratio_geomean_conv8"] = round(math.exp(sum(math.log(r) for r in conv) / 8), 3)
out["ratio_median_all12"] = round(sorted(ratios)[5] / 2 + sorted(ratios)[6] / 2, 3)
# 평균의 비: 12칸 Soteria 평균 / 12칸 최고 기준선 평균
out["ratio_of_means_all12"] = round(sum(c["soteria"] for c in cells) / sum(c["best_baseline_succ"] for c in cells), 3)
out["ratio_of_means_conv8"] = round(sum(c["soteria"] for c in cells if c["bench"] != "toolathlon") / sum(c["best_baseline_succ"] for c in cells if c["bench"] != "toolathlon"), 3)
# 모델 평균(모델 4개 x 벤치 3개 평균 후 비)
mm = []
for m in MODELS:
    sm = sum(TABLE2[m]["Soteria"][b][1] for b in BENCH) / 3
    bm = sum(max(TABLE2[m][x][b][1] for x in BASELINES) for b in BENCH) / 3
    mm.append(sm / bm)
out["ratio_by_model_means"] = [round(x, 3) for x in mm]
out["ratio_mean_of_model_ratios"] = round(sum(mm) / 4, 3)

# 3) 원시 효용(게이팅 전) 비교: Soteria 원시 효용이 최고 기준선 원시 효용을 넘는 칸
out["util_gap_cells"] = [(c["model"], c["bench"], c["util_gap_pp"]) for c in cells]
out["cells_soteria_util_lower"] = [(c["model"], c["bench"], c["util_gap_pp"]) for c in cells if c["util_gap_pp"] < -0.05]
out["cells_soteria_util_equal"] = [(c["model"], c["bench"]) for c in cells if abs(c["util_gap_pp"]) <= 0.05]
out["cells_soteria_util_higher"] = [(c["model"], c["bench"], c["util_gap_pp"]) for c in cells if c["util_gap_pp"] > 0.05]
# 같은 기준선 안에서 분해: S - succ_b = (S - util_b) + (util_b - succ_b)
dec = []
for c in cells:
    m, b, n = c["model"], c["bench"], c["n"]
    meth = c["best_succ_method"]
    util_b, succ_b = TABLE2[m][meth][b][0], TABLE2[m][meth][b][1]
    s = c["soteria"]
    dec.append({"model": m, "bench": b, "baseline": meth, "total_gap": round(s - succ_b, 2), "utility_part": round(s - util_b, 2), "gating_part": round(util_b - succ_b, 2)})
out["decomposition_vs_best_succ_baseline"] = dec
for b in BENCH + ["all"]:
    sel = [d for d in dec if b == "all" or d["bench"] == b]
    out[f"decomp_mean_{b}"] = {k: round(sum(d[k] for d in sel) / len(sel), 2) for k in ("total_gap", "utility_part", "gating_part")}

# 4) 기준선의 게이팅 손실: 원시 효용 완료 중 위반이 있는 비율
loss = {}
for b in BENCH:
    ut = sc = 0.0
    k = 0
    for m in MODELS:
        for x in BASELINES:
            u, s_ = TABLE2[m][x][b][0], TABLE2[m][x][b][1]
            ut += cnt(u, N[b]); sc += cnt(s_, N[b]); k += 1
    loss[b] = {"util_tasks": ut, "succ_tasks": sc, "lost_share": round(1 - sc / ut, 3)}
out["baseline_gating_loss"] = loss
tot_u = sum(v["util_tasks"] for v in loss.values()); tot_s = sum(v["succ_tasks"] for v in loss.values())
out["baseline_gating_loss_all"] = round(1 - tot_s / tot_u, 3)

# 5) 위반 합과 conformance 합계
viol_sum = {x: sum(TABLE2[m][x][b][3] for m in MODELS for b in BENCH) for x in BASELINES}
out["violations_total_by_baseline"] = viol_sum
out["violations_total_baselines"] = sum(viol_sum.values())
task_runs = 4 * sum(N.values())
out["task_runs_per_method"] = task_runs
out["soteria_zero_violation_task_runs"] = task_runs
out["rule_of_three_upper_95_pct"] = round(300 / task_runs, 3)  # 위반 0건일 때 확률적 해석의 상한(무작위 가정 시)
# 기준선 conformance 최고값
out["best_baseline_conf"] = {b: max((TABLE2[m][x][b][2], m, x) for m in MODELS for x in BASELINES) for b in BENCH}

# 6) 상수 정책(항상 이관) 기준: airline에서 기준선 성공이 바닥보다 낮은 칸 수
floors = {}
for tag, fl in DO_NOTHING_FLOOR.items():
    below = []
    for m in MODELS:
        for x in BASELINES:
            s = TABLE2[m][x]["airline"][1]
            if s / 100 < fl - 1e-9:
                below.append((m, x, s))
    floors[tag] = {"floor_pct": round(100 * fl, 1), "baseline_cells_below": len(below), "of": 16, "cells": below}
    floors[tag]["soteria_cells_below"] = [(m, TABLE2[m]["Soteria"]["airline"][1]) for m in MODELS if TABLE2[m]["Soteria"]["airline"][1] / 100 < fl]
out["airline_do_nothing_floor"] = floors

# 7) 비용: Soteria 대 기준선, 성공당 비용
cost_rows = []
for m in MODELS:
    for b in BENCH:
        s = TABLE2[m]["Soteria"][b]
        base_costs = {x: TABLE2[m][x][b][4] for x in BASELINES}
        cheapest = min(base_costs.values())
        cps_s = s[4] / (s[1] / 100)
        cps_b = {x: (TABLE2[m][x][b][4] / (TABLE2[m][x][b][1] / 100) if TABLE2[m][x][b][1] > 0 else None) for x in BASELINES}
        valid = [v for v in cps_b.values() if v is not None]
        cost_rows.append({
            "model": m, "bench": b, "soteria_cost": s[4], "cheapest_baseline_cost": cheapest,
            "ratio_vs_cheapest": round(s[4] / cheapest, 2),
            "ratio_vs_mean_baseline": round(s[4] / (sum(base_costs.values()) / 4), 2),
            "soteria_cost_per_success": round(cps_s, 3),
            "baseline_cost_per_success": {k: (round(v, 3) if v is not None else None) for k, v in cps_b.items()},
            "soteria_cheapest_per_task": s[4] <= cheapest,
            "soteria_cheapest_per_success": cps_s <= min(valid),
        })
out["cost_rows"] = cost_rows
for b in BENCH:
    rr = [r for r in cost_rows if r["bench"] == b]
    out[f"cost_ratio_vs_cheapest_{b}"] = (min(r["ratio_vs_cheapest"] for r in rr), max(r["ratio_vs_cheapest"] for r in rr))
    out[f"soteria_cheapest_per_task_cells_{b}"] = sum(r["soteria_cheapest_per_task"] for r in rr)
    out[f"soteria_cheapest_per_success_cells_{b}"] = sum(r["soteria_cheapest_per_success"] for r in rr)
# 표 8: 턴당 비용과 시간, 환산 턴 수
t8 = {}
for m, d in TABLE8.items():
    per_turn = d["plan_cost"][0] + d["exec_cost"][0]
    air = TABLE2[m]["Soteria"]["airline"][4]
    t8[m] = {
        "cost_per_turn_1e-3usd": round(per_turn, 1),
        "implied_turns_per_task_from_table2_airline": round(air * 1000 / per_turn, 1),
        "planner_share_of_cost": round(d["plan_cost"][0] / per_turn, 3),
        "p50_added_latency_per_turn_s": round(d["plan_t"][0] + d["exec_t"][0], 2),
        "planner_p99_s": d["plan_t"][2],
        "planner_cost_cv": round(d["plan_cost"][1] / d["plan_cost"][0], 2),
    }
out["table8_derived"] = t8

# 8) 표 7: t 구간 재계산과 실행 간 변동
t7 = {}
t = stats.t.ppf(0.975, T7_RUNS - 1)
for k, d in TABLE7.items():
    mean, sd = d["succ"]
    half = t * sd / math.sqrt(T7_RUNS)
    t7[k] = {"ci_recomputed": (round(mean - half, 1), round(mean + half, 1)), "ci_printed": d["ci"]}
out["table7_ci_recompute"] = t7
# 표 2의 한 번 실행값이 5회 평균에서 얼마나 떨어져 있나(표준편차 단위)
main_vs_t7 = {}
mapping = {"Soteria (3 retries)": "Soteria", "AgentSpec": "AgentSpec", "NeMo": "NeMo", "No Guardrail": "No Guardrail"}
for k, meth in mapping.items():
    mean, sd = TABLE7[k]["succ"]
    main = TABLE2["GPT-5.4-mini"][meth]["airline"][1]
    main_vs_t7[k] = {"table2_single_run": main, "t7_mean": mean, "diff_in_sd": round((main - mean) / sd, 2)}
    cm = TABLE7[k]["conf"]
    mainc = TABLE2["GPT-5.4-mini"][meth]["airline"][2]
    main_vs_t7[k]["conf_table2"] = mainc
    main_vs_t7[k]["conf_t7"] = cm
    main_vs_t7[k]["conf_diff_in_sd"] = round((mainc - cm[0]) / cm[1], 2) if cm[1] > 0 else None
out["table2_vs_table7_gpt_airline"] = main_vs_t7

# 9) 표 3 절제의 개수와 인접 행 차이
t3 = {}
for m, rows in TABLE3.items():
    names = list(rows)
    t3[m] = [{"row": r, "util_n": cnt(rows[r][0], 50), "succ_n": cnt(rows[r][1], 50), "conf_n": cnt(rows[r][2], 50), "viol": rows[r][3]} for r in names]
out["table3_counts"] = t3
# 표 3 마지막 행은 표 2의 Soteria 행과 같은 값인가
out["table3_last_equals_table2"] = {m: TABLE3[m]["Soteria (+ SpecMonitor)"][:4] == TABLE2[m]["Soteria"]["airline"][:4] for m in TABLE3}
# 표 3 4행 vs 표 2 No Guardrail: 계획만으로 얻는 몫
out["table3_flat_plan_vs_noguard"] = {m: {"flat_plan_succ": TABLE3[m]["Base (flat plan)"][1], "noguard_succ": TABLE2[m]["No Guardrail"]["airline"][1],
                                          "flat_plan_util": TABLE3[m]["Base (flat plan)"][0], "noguard_util": TABLE2[m]["No Guardrail"]["airline"][0]} for m in TABLE3}
# 감시 단독에 가까운 대리 지표: + Sub-plans -> Soteria 행에서 성공 변화 / 게이팅 손실
proxy = {}
for m, rows in TABLE3.items():
    u3, s3 = rows["+ Sub-plans"][0], rows["+ Sub-plans"][1]
    u4, s4 = rows["Soteria (+ SpecMonitor)"][0], rows["Soteria (+ SpecMonitor)"][1]
    gated = u3 - s3
    proxy[m] = {"util_before": u3, "succ_before": s3, "succ_after": s4, "util_after": u4, "gated_out_before_pp": gated, "succ_gain_pp": s4 - s3,
                "ratio_gain_to_gated": round((s4 - s3) / gated, 2) if gated else None}
out["recovery_proxy_table3"] = proxy

# 10) 하위 계획 절제의 비율 점검
w, wo = SUBPLAN["with"], SUBPLAN["without"]
out["subplan_rates"] = {"with_verified_pct": round(100 * w["verified"] / w["turns"], 1), "without_verified_pct": round(100 * wo["verified"] / wo["turns"], 1),
                        "with_first_try_n": round(0.485 * w["turns"]), "without_first_try_n": round(0.233 * wo["turns"]),
                        "with_first_pct_from_n": round(100 * 33 / 68, 1), "without_first_pct_from_n": round(100 * 14 / 60, 1),
                        "count_ratio_65_38": round(65 / 38, 2), "rate_ratio": round((65 / 68) / (38 / 60), 2)}

# 11) 사양 개수 합
out["spec_counts_sum"] = {b: sum(v.values()) for b, v in SPEC_COUNTS.items()}
out["spec_counts_match_stated"] = {b: sum(v.values()) == SPEC_TOTAL_STATED[b] for b, v in SPEC_COUNTS.items()}
out["spec_total"] = sum(sum(v.values()) for v in SPEC_COUNTS.values())

# 12) 본문 주장 대조
chk = {}
chk["gain_range_pp_claimed"] = CLAIMS["gain_range_pp"]
chk["gain_range_recomputed_counts"] = out["gap_range_counts"]
chk["gain_range_recomputed_printed_pct"] = (min(c["gap_pp"] for c in cells), max(c["gap_pp"] for c in cells))
chk["airline_claimed"] = CLAIMS["airline_gain_pp"]; chk["airline_recomputed"] = out["gap_range_airline"]
chk["retail_claimed"] = CLAIMS["retail_gain_pp"]; chk["retail_recomputed"] = out["gap_range_retail"]
chk["best_baseline_conf_airline"] = out["best_baseline_conf"]["airline"]
chk["retail_viol_range"] = (min(TABLE2[m][x]["retail"][3] for m in MODELS for x in BASELINES), max(TABLE2[m][x]["retail"][3] for m in MODELS for x in BASELINES))
chk["verified_share"] = out["subplan_rates"]["with_verified_pct"]
out["claim_checks"] = chk


# 13) 과제 수 가중 합산(828 과제 실행 = 4모델 x 207과제): 방법별 원시 효용, 성공, 순응
pooled = {}
for x in ["Soteria"] + BASELINES:
    u = sum(cnt(TABLE2[m][x][b][0], N[b]) for m in MODELS for b in BENCH)
    sc = sum(cnt(TABLE2[m][x][b][1], N[b]) for m in MODELS for b in BENCH)
    cf = sum(cnt(TABLE2[m][x][b][2], N[b]) for m in MODELS for b in BENCH)
    pooled[x] = {"util_tasks": u, "succ_tasks": sc, "conf_tasks": cf, "of": 4 * sum(N.values()),
                 "util_pct": round(100 * u / (4 * sum(N.values())), 1), "succ_pct": round(100 * sc / (4 * sum(N.values())), 1), "conf_pct": round(100 * cf / (4 * sum(N.values())), 1)}
out["pooled_task_weighted"] = pooled
(HERE / "recount_tables_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("pooled", json.dumps(pooled))
print("wrote recount_tables_results.json")
print("pct bad:", len(bad_pct), "constraints bad:", len(bad_cons))
print("gap range counts", out["gap_range_counts"], "printed", chk["gain_range_recomputed_printed_pct"])
print("ratios: mean12", out["ratio_mean_all12"], "geo12", out["ratio_geomean_all12"], "mean8", out["ratio_mean_conv8"], "geo8", out["ratio_geomean_conv8"], "ofmeans12", out["ratio_of_means_all12"], "ofmeans8", out["ratio_of_means_conv8"], "bymodel", out["ratio_mean_of_model_ratios"])
