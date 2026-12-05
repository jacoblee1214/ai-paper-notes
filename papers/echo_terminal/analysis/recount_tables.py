"""표 1-4의 산술 재계산. 실행: python3 -I recount_tables.py -> recount_tables_results.json"""
import itertools
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table_data import COLS, EVAL, FIG3_TEXT, TABLE1, TABLE2, TABLE3, TABLE4

HERE = Path(__file__).resolve().parent
res = {}

# 1) TB2 pass@1은 k/445, pass@5는 m/89 정수인가
tasks, att = EVAL["TB2"]
N = tasks * att
integ = {}
for m, rows in TABLE1.items():
    for s, v in rows.items():
        p1, p3, p5 = v[3], v[4], v[5]
        k1, k5 = p1 / 100 * N, p5 / 100 * tasks
        integ[f"{m}|{s}"] = {"p1_k": round(k1, 3), "p1_k_int": round(k1), "p1_dev_pp": round(abs(k1 - round(k1)) / N * 100, 4),
                             "p5_k": round(k5, 3), "p5_k_int": round(k5), "p5_dev_pp": round(abs(k5 - round(k5)) / tasks * 100, 4)}
res["tb2_integrality"] = integ

# 2) 내부 평가의 정수성: val100 800, ITD 568, TBLite 800 시행 중 k = p*N 이 정수인가
internal = {}
for m, rows in TABLE1.items():
    for s, v in rows.items():
        for j, c in enumerate(COLS[:3]):
            t, a = EVAL[c]
            n = t * a
            k = v[j] / 100 * n
            internal[f"{m}|{s}|{c}"] = {"N": n, "k": round(k, 2), "nearest_int_dev": round(abs(k - round(k)), 2), "half_width_of_rounding_k": round(0.05 / 100 * n, 2)}
res["internal_integrality"] = {k: v for k, v in internal.items()}
res["internal_nonint_count_beyond_rounding"] = sum(1 for v in internal.values() if v["nearest_int_dev"] > v["half_width_of_rounding_k"] + 1e-9)
res["internal_total_cells"] = len(internal)

# 3) pass@3 가 pass@1, pass@5 와 정합하는 과제별 성공 횟수 분포가 있는가 (n=5 시도, 불편추정 pass@3)
f3 = {0: 0.0}
for c in range(1, 6):
    f3[c] = 1 - comb(5 - c, 3) / comb(5, 3)
feas = {}
for m, rows in TABLE1.items():
    for s, v in rows.items():
        c_tot = round(v[3] / 100 * N)
        m5 = round(v[5] / 100 * tasks)
        tgt = v[4] / 100 * tasks
        tol = 0.005 / 100 * 100 * tasks * 1.0  # 소수 둘째 자리 반올림: p3(%) +-0.005
        tol = 0.005 / 100 * tasks
        sols = []
        for n in itertools.product(range(m5 + 1), repeat=5):
            if sum(n) != m5 or sum((i + 1) * x for i, x in enumerate(n)) != c_tot:
                continue
            s3 = sum(f3[i + 1] * x for i, x in enumerate(n))
            if abs(s3 - tgt) <= tol + 1e-9:
                sols.append(n)
        feas[f"{m}|{s}"] = {"c_total": c_tot, "tasks_solved_once_or_more": m5, "p3_target_tasks": round(tgt, 3), "n_feasible": len(sols),
                            "example(n1..n5 = 과제 수, 성공 k회)": sols[0] if sols else None,
                            "tasks_with_exactly_1_success_range": [min(x[0] for x in sols), max(x[0] for x in sols)] if sols else None}
res["pass3_feasibility"] = feas

# 4) 표 4 (SFT 격차) 재계산
gap = [round(b - a, 2) for a, b in zip(TABLE4["GRPO"], TABLE4["SFT+GRPO"])]
lift = [round(b - a, 2) for a, b in zip(TABLE4["GRPO"], TABLE4["ECHO"])]
closed = [round(l / g * 100, 1) for l, g in zip(lift, gap)]
res["table4"] = {"gap": gap, "gap_printed": TABLE4["gap_printed"], "lift": lift, "lift_printed": TABLE4["lift_printed"], "closed": closed, "closed_printed": TABLE4["closed_printed"],
                 "closed_from_unrounded_printed_inputs": [round(TABLE4["lift_printed"][i] / TABLE4["gap_printed"][i] * 100, 1) for i in range(6)]}
# 표 4 와 표 1 의 일치 (표 1 은 소수 한 자리, 표 4 는 둘째 자리)
t1_vs_t4 = {}
for j, c in enumerate(COLS):
    for nm, key in (("GRPO", "GRPO"), ("ECHO", "ECHO"), ("SFT+GRPO", "GRPO")):
        pass
t1_vs_t4["8B GRPO"] = [round(abs(a - b), 2) for a, b in zip(TABLE1["Qwen3-8B"]["GRPO"], TABLE4["GRPO"])]
t1_vs_t4["8B ECHO"] = [round(abs(a - b), 2) for a, b in zip(TABLE1["Qwen3-8B"]["ECHO"], TABLE4["ECHO"])]
t1_vs_t4["OT-SFT GRPO"] = [round(abs(a - b), 2) for a, b in zip(TABLE1["OT-SFT"]["GRPO"], TABLE4["SFT+GRPO"])]
res["table1_vs_table4_abs_diff"] = t1_vs_t4

# 5) 표 2 speedup, 표 3 상대 변화, 표 3 시행 수
t2 = {}
for m, d in TABLE2.items():
    for k, (g, e, sp) in d.items():
        t2[f"{m}|{k}"] = {"printed": sp, "recomputed": round(g / e, 2)}
res["table2_speedup"] = t2
t3 = {}
for m, d in TABLE3.items():
    for k, (g, e) in d.items():
        t3[f"{m}|{k}"] = {"GRPO": g, "ECHO": e, "rel_change_pct": round((e - g) / g * 100, 1)}
    t3[f"{m}|timeout_trials_of_445"] = [round(d["timeout"][0] / 100 * N, 1), round(d["timeout"][1] / 100 * N, 1)]
res["table3"] = t3

# 6) 그림 3 본문 수치: 상대 감소와 perplexity
f3r = {}
for m, d in FIG3_TEXT.items():
    for ds, (a, b) in d.items():
        f3r[f"{m}|{ds}"] = {"start": a, "echo": b, "rel_drop_pct": round((a - b) / a * 100, 1), "ppl_start": round(2.718281828 ** a, 3), "ppl_echo": round(2.718281828 ** b, 3)}
res["fig3_text"] = f3r

# 7) 본문 문장 점검: "ECHO improves every starting policy on every benchmark"
viol = []
for m, rows in TABLE1.items():
    base = rows["GRPO"]
    for j, c in enumerate(COLS):
        e = rows["ECHO"][j]
        if e <= base[j]:
            viol.append(f"{m} {c}: ECHO {e} <= GRPO {base[j]}")
res["claim_every_benchmark_violations"] = viol
res["claim_8b_vs_14b_grpo_vs_base_tb2_p1"] = {"Qwen3-14B base": TABLE1["Qwen3-14B"]["Base"][3], "GRPO": TABLE1["Qwen3-14B"]["GRPO"][3], "diff_pp": round(TABLE1["Qwen3-14B"]["GRPO"][3] - TABLE1["Qwen3-14B"]["Base"][3], 2)}

(HERE / "recount_tables_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("internal_nonint_count_beyond_rounding", "internal_total_cells", "table4", "table2_speedup", "claim_every_benchmark_violations")}, ensure_ascii=False, indent=1))
print({k: (v["n_feasible"], v["example(n1..n5 = 과제 수, 성공 k회)"], v["tasks_with_exactly_1_success_range"]) for k, v in feas.items()})
print({k: (v["p1_dev_pp"], v["p5_dev_pp"]) for k, v in integ.items()})
