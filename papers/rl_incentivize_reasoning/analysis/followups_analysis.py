"""후속 3편(ProRL, CoT-Pass@K, Invisible Leash)의 공개 값으로 같은 검산을 한다(digitize_followups_results.json이 입력). 난수 없음, 모델 추론 없음.

  P1  ProRL(arXiv:2505.24864): 그림 9·11 곡선 위 인쇄 값으로 기반(DeepSeek-R1-Distill-Qwen-1.5B) 대 최종 모델의 k = 256 끝 격차를 문항 수로 환산하고,
      끝값이 1/N의 정수배인지(표본 수 n = k 이면 정수배여야 함), 그림의 pass@1(n = 256)이 표 1·2의 pass@1(n = 16)과 맞는지 본다.
  P2  CoT-Pass@K(arXiv:2506.14245): 그림 2의 AIME 곡선 끝 격차(RL - 기반)를 문항 수(N = 30)로 바꾸고 정확 검정의 최선 p를 본다.
      같은 모델 쌍(Qwen2.5-32B 대 DAPO-Qwen-32B)의 AIME24를 Yue 외 그림 11(digitize_extra_results.json)과 대조한다.
  P3  Invisible Leash(arXiv:2507.14843): 표 1·3·4·6–10의 문항별 짝지은 개수(P, E, S, O)로 정확 McNemar 검정(양측 이항), 표 안의 산술(합계, 백분율) 재계산.
결과는 followups_analysis_results.json. 실행: python -I analysis/followups_analysis.py (numpy, scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).parent
D = json.load(open(HERE / "digitize_followups_results.json"))
EX = json.load(open(HERE / "digitize_extra_results.json"))


def mcnemar(e, s):
    n = e + s
    return 1.0 if n == 0 else float(binomtest(min(e, s), n, 0.5).pvalue)


out = {}

# ---- P1 ProRL
PR = D["prorl_passk"]
N_PR = {"aime": 30, "aime_2025": 30, "amc": 83, "math": 500, "minerva": 272, "olympiad_bench": 675}  # AMC = AMC2022 + AMC2023(본문 5쪽), 나머지는 표준 크기
T1 = {  # 표 1(pass@1, 16 표본): 기반, 최종
    "aime": (28.54, 48.13), "aime_2025": (22.71, 33.33), "amc": (62.58, 79.29), "math": (82.90, 91.89), "minerva": (26.38, 47.98), "olympiad_bench": (43.58, 60.22),
    # 표 2
    "apps": (20.95, 41.99), "codecontests": (16.79, 31.80), "codeforces": (14.13, 34.50), "taco": (8.03, 20.81), "deepcoder_humanevalplus": (61.77, 72.05), "deepcoder_livecodebench": (16.80, 23.81),
}
p1 = []
for name, (b1, f1) in T1.items():
    v = PR[name]
    rec = {"task": name, "pass1_fig_base": round(v["base"][0] * 100, 1), "pass1_fig_final": round(v["final"][0] * 100, 1), "pass1_table_base": b1, "pass1_table_final": f1,
           "diff_base_fig_minus_table": round(v["base"][0] * 100 - b1, 1), "diff_final_fig_minus_table": round(v["final"][0] * 100 - f1, 1),
           "pass256_base": v["base"][-1], "pass256_final": v["final"][-1], "gap_base_minus_final_points": round((v["base"][-1] - v["final"][-1]) * 100, 1)}
    # k 별 교차: 기반이 처음 최종 이상이 되는 k
    cross = next((k for k, b, f in zip(v["k"], v["base"], v["final"]) if b >= f), None)
    rec["first_k_base_ge_final"] = cross
    if name in N_PR:
        N = N_PR[name]
        rec["N"] = N
        rec["end_snap_resid_problems"] = [round(abs(x * N - round(x * N)), 3) for x in (v["base"][-1], v["final"][-1])]
        gp = round(v["base"][-1] * N) - round(v["final"][-1] * N)
        rec["gap_problems_rounded"] = gp
        if gp != 0:
            rec["exact_p_best"] = float(f"{mcnemar(abs(gp), 0):.3g}")
    p1.append(rec)
out["P1_prorl"] = p1
gaps = [(r["task"], r["gap_base_minus_final_points"]) for r in p1]
out["P1_summary"] = {
    "n_tasks_base_gt_final_at_256": sum(1 for r in p1 if r["gap_base_minus_final_points"] > 0),
    "n_tasks": len(p1),
    "n_all_panels": len(PR),
    "n_panels_base_end_le_0.05": sum(1 for v in PR.values() if v["base"][-1] <= 0.05),
    "n_panels_base_end_eq_0": sum(1 for v in PR.values() if v["base"][-1] == 0.0),
    "n_panels_final_lt_base_at_256": sum(1 for v in PR.values() if v["final"][-1] < v["base"][-1]),
    "max_abs_pass1_diff_fig_vs_table_points": max(max(abs(r["diff_base_fig_minus_table"]), abs(r["diff_final_fig_minus_table"])) for r in p1),
    "pass1_diff_gt_3_points": [(r["task"], r["diff_base_fig_minus_table"], r["diff_final_fig_minus_table"]) for r in p1 if max(abs(r["diff_base_fig_minus_table"]), abs(r["diff_final_fig_minus_table"])) > 3],
}

# ---- P2 CoT-Pass@K
C = D["cotpassk_fig2"]
N_C = {"AIME2025": 30, "AIME2024": 30, "MATH500": 500, "AMC23": 40, "Minerva": 272}
p2 = []
for pn, N in N_C.items():
    pk = C[f"{pn}|passk"]
    ct = C[f"{pn}|cotpassk"]
    rec = {"panel": pn, "N": N, "k_max": pk["rl_line"]["k"][-1]}
    rec["passk"] = {"base_end": pk["base_line"]["v"][-1], "rl_end": pk["rl_line"]["v"][-1], "base_problems": round(pk["base_line"]["v"][-1] * N, 2), "rl_problems": round(pk["rl_line"]["v"][-1] * N, 2),
                    "gap_rl_minus_base_problems": round(pk["rl_line"]["v"][-1] * N) - round(pk["base_line"]["v"][-1] * N)}
    for mode in ("any", "middle", "all"):
        b, r = ct[f"base_{mode}"]["v"], ct[f"rl_{mode}"]["v"]
        g = [round((rv - bv) * N, 1) for bv, rv in zip(b, r)]
        rec[f"cot_{mode}"] = {"base_end_problems": round(b[-1] * N, 2), "rl_end_problems": round(r[-1] * N, 2), "gap_rl_minus_base_problems_at_kmax": round(r[-1] * N) - round(b[-1] * N),
                              "gap_problems_by_k": g}
        d = abs(round(r[-1] * N) - round(b[-1] * N))
        rec[f"cot_{mode}"]["exact_p_best_at_kmax"] = None if d == 0 else float(f"{mcnemar(d, 0):.3g}")
    # 인증으로 잘려 나가는 비율: pass@1(K=1)에서 CoT 검증을 통과하지 못한 비율
    rec["k1"] = {"base_pass": pk["base_line"]["v"][0], "base_cot_any": ct["base_any"]["v"][0], "base_cot_all": ct["base_all"]["v"][0],
                 "rl_pass": pk["rl_line"]["v"][0], "rl_cot_any": ct["rl_any"]["v"][0], "rl_cot_all": ct["rl_all"]["v"][0]}
    rec["kmax_drop_base_passk_to_cot_all_problems"] = round((pk["base_line"]["v"][-1] - ct["base_all"]["v"][-1]) * N, 1)
    rec["kmax_drop_rl_passk_to_cot_all_problems"] = round((pk["rl_line"]["v"][-1] - ct["rl_all"]["v"][-1]) * N, 1)
    p2.append(rec)
out["P2_cotpassk"] = p2
# Yue 외 그림 11 (DAPO-32B AIME24)와 대조
y = EX["Fig11 DAPO-32B AIME24"]
c24 = C["AIME2024|passk"]
out["P2_vs_yue_fig11_dapo32b_aime24"] = {
    "yue_base_end_problems": round(y["base"]["v"][-1] * 30, 2), "yue_rl_end_problems": round(y["rl"]["v"][-1] * 30, 2),
    "wen_base_end_problems": round(c24["base_line"]["v"][-1] * 30, 2), "wen_rl_end_problems": round(c24["rl_line"]["v"][-1] * 30, 2),
    "yue_gap_base_minus_rl": round(y["base"]["v"][-1] * 30) - round(y["rl"]["v"][-1] * 30),
    "wen_gap_base_minus_rl": round(c24["base_line"]["v"][-1] * 30) - round(c24["rl_line"]["v"][-1] * 30),
    "yue_k1_base_rl": [round(y["base"]["v"][0], 3), round(y["rl"]["v"][0], 3)], "wen_k1_base_rl": [round(c24["base_line"]["v"][0], 3), round(c24["rl_line"]["v"][0], 3)],
    "yue_k_max": y["base"]["k"][-1], "wen_k_max": c24["base_line"]["k"][-1],
}

# ---- P3 Invisible Leash
L = D["leash"]
p3 = []
for tname, tab in L.items():
    if not tname.startswith("table") or "rows" not in tab:
        continue
    for r in tab["rows"]:
        N = r["P"] + r["E"] + r["S"] + r["O"]
        rec = {"table": tname, "rl": tab.get("rl"), "base": tab.get("base"), "name": r["name"] + (f" {r['train']}" if "train" in r else ""), "N": N, "P": r["P"], "E": r["E"], "S": r["S"], "O": r["O"],
               "exact_p_two_sided": float(f"{mcnemar(r['E'], r['S']):.3g}"),
               "base_pct_recomputed": round((r["P"] + r["S"]) / N * 100, 1), "rl_pct_recomputed": round((r["P"] + r["E"]) / N * 100, 1), "base_pct_table": r["base_pct"], "rl_pct_table": r["rl_pct"]}
        rec["pct_mismatch"] = abs(rec["base_pct_recomputed"] - r["base_pct"]) > 0.11 or abs(rec["rl_pct_recomputed"] - r["rl_pct"]) > 0.11
        p3.append(rec)
out["P3_leash_rows"] = p3
# 표 1의 Math 합계 = 표 6–10의 Math 6행 합계?
MATHB = ("AIME2024", "AIME2025", "AMC23", "MATH500", "Minerva", "Olympiad")
chk = []
tab_map = {"PRORL-1.5B-V1": "table6", "NEMOTRON-1-7B": "table7", "SKYWORK-OR1-7B": "table8", "NEMOTRON-1-14B": "table9", "PHI4-REASON-PLUS-14B": "table10"}
for t1 in L["table1_rows"]:
    tn = tab_map.get(t1["model"])
    if not tn:
        continue
    rows = [r for r in L[tn]["rows"] if r["name"] in MATHB]
    s = [sum(r[k] for r in rows) for k in ("P", "E", "S", "O")]
    chk.append({"model": t1["model"], "table1_math": t1["math"], "sum_of_rows": s, "match": s == t1["math"], "n_math_rows": len(rows)})
out["P3_table1_sum_check"] = chk
# 수학 6벤치마크 합계의 정확 검정(모델별)
agg = []
for c in chk:
    P, E, S, O = c["sum_of_rows"]
    agg.append({"model": c["model"], "N": P + E + S + O, "P": P, "E": E, "S": S, "O": O, "exact_p_two_sided": float(f"{mcnemar(E, S):.3g}")})
out["P3_math_aggregate"] = agg

json.dump(out, open(HERE / "followups_analysis_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out["P1_summary"], ensure_ascii=False))
for r in p1:
    print(r["task"], "pass1 fig/table base", r["pass1_fig_base"], r["pass1_table_base"], "final", r["pass1_fig_final"], r["pass1_table_final"], "| p256", r["pass256_base"], r["pass256_final"], "gap", r["gap_base_minus_final_points"], "N", r.get("N"), r.get("end_snap_resid_problems"), r.get("gap_problems_rounded"), r.get("exact_p_best"), "firstk", r["first_k_base_ge_final"])
for r in p2:
    print(r["panel"], json.dumps(r["passk"]), {m: (r[f"cot_{m}"]["gap_rl_minus_base_problems_at_kmax"], r[f"cot_{m}"]["exact_p_best_at_kmax"]) for m in ("any", "middle", "all")}, r["k1"], r["kmax_drop_base_passk_to_cot_all_problems"], r["kmax_drop_rl_passk_to_cot_all_problems"])
print(json.dumps(out["P2_vs_yue_fig11_dapo32b_aime24"]))
print(json.dumps(chk))
for a in agg:
    print(a)
for r in p3:
    if r["table"] in ("table3", "table6") or r["pct_mismatch"]:
        print(r["table"], r["name"], r["N"], r["P"], r["E"], r["S"], r["O"], r["exact_p_two_sided"], "mismatch" if r["pct_mismatch"] else "")
