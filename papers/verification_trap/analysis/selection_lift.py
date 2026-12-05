"""표 1에서 선택기가 '무작위 선택'(첫 표본 = 풀에서 균등 추출 한 개의 기댓값)보다 얼마나 나은지, 그 격차가 거짓 전제에서 줄어드는지.
정의: lift = Selected@64 - Pass@1, headroom = Oracle@64 - Pass@1, closure = lift / headroom.
주의: Pass@1 분모가 Selected와 일치하지 않아(recount_tables.py) 단일 첫 표본이 아닐 수 있고, 문항별 결과가 없어 쌍체 구간은 못 구한다.
표준 라이브러리만."""
import json, os, sys, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_data import T1
rows = []
for r in T1:
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    row = {"cell": f"{ds}/{mo}",
           "lift_b": round(sb - pb, 2), "lift_f": round(sf - pf, 2),
           "head_b": round(ob - pb, 2), "head_f": round(of - pf, 2)}
    row["closure_b"] = round(row["lift_b"] / row["head_b"], 3)
    row["closure_f"] = round(row["lift_f"] / row["head_f"], 3)
    row["d_lift"] = round(row["lift_f"] - row["lift_b"], 2)
    row["d_closure"] = round(row["closure_f"] - row["closure_b"], 3)
    # 선택 이후 남은 격차(= Trap)가 headroom에서 차지하는 몫
    rows.append(row)
# 22칸에서 lift > 0
pos = sum(1 for x in rows if x["lift_b"] > 0) + sum(1 for x in rows if x["lift_f"] > 0)
mean = lambda xs: sum(xs) / len(xs)
summary = {
    "cells": len(rows), "lift_positive_of_22": pos,
    "mean_lift_base": round(mean([x["lift_b"] for x in rows]), 2),
    "mean_lift_false": round(mean([x["lift_f"] for x in rows]), 2),
    "mean_closure_base": round(mean([x["closure_b"] for x in rows]), 3),
    "mean_closure_false": round(mean([x["closure_f"] for x in rows]), 3),
    "cells_lift_false_gt_base": sum(1 for x in rows if x["d_lift"] > 0),
    "cells_closure_false_gt_base": sum(1 for x in rows if x["d_closure"] > 0),
}
# 정확 부호 순위(윌콕슨) 검정: 셀 간 d_closure (같은 과제를 공유하는 셀이 있어 독립 가정은 낙관적)
def exact_signed_rank_p(diffs):
    d = [x for x in diffs if x != 0]
    n = len(d)
    ranks = sorted(range(n), key=lambda i: abs(d[i]))
    # 동순위 평균
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[ranks[j + 1]]) == abs(d[ranks[i]]): j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1): r[ranks[k]] = avg
        i = j + 1
    w_obs = sum(r[i] for i in range(n) if d[i] > 0)
    tot = sum(r)
    # 2^n 열거 (n<=11)
    cnt = 0
    dist = []
    for mask in range(1 << n):
        w = sum(r[i] for i in range(n) if mask >> i & 1)
        dist.append(w)
    lo = sum(1 for w in dist if w <= w_obs + 1e-9) / len(dist)
    hi = sum(1 for w in dist if w >= w_obs - 1e-9) / len(dist)
    return min(1, 2 * min(lo, hi)), w_obs, tot
for key in ("d_lift", "d_closure"):
    p, w, tot = exact_signed_rank_p([x[key] for x in rows])
    summary[f"wilcoxon_{key}_p_two_sided"] = round(p, 4)
    summary[f"wilcoxon_{key}_W_plus"] = w
# 부호 검정
k = summary["cells_closure_false_gt_base"]
def binom_two_sided(k, n):
    p = sum(math.comb(n, i) for i in range(n + 1) if math.comb(n, i) <= math.comb(n, k)) / 2 ** n
    return p
summary["sign_test_closure_p"] = round(binom_two_sided(k, 11), 4)
summary["sign_test_lift_p"] = round(binom_two_sided(summary["cells_lift_false_gt_base"], 11), 4)
# Pass@1 하락 대 Selected 하락: 선택이 하락을 얼마나 흡수하나
absorb = [round((x_f_s - x_b_s) - (x_f_p - x_b_p), 2) for (x_b_p, x_f_p, x_b_s, x_f_s) in [(r[2], r[3], r[4], r[5]) for r in T1]]
summary["selected_drop_minus_pass_drop_per_cell"] = absorb  # 양수면 선택이 하락을 줄인 것
summary["cells_selection_absorbs_part_of_drop"] = sum(1 for a in absorb if a > 0)
# ΔSelected 분해: ΔSelected = ΔOracle - ΔTrap  (항등식)
dec = []
for r in T1:
    ds, mo, pb, pf, sb, sf, ob, of, tb, tf = r[0], r[1], *r[2:]
    dsel, dorc, dtrap = sf - sb, of - ob, tf - tb
    dec.append({"cell": f"{ds}/{mo}", "dSel": round(dsel, 2), "dOracle": round(dorc, 2), "dTrap": round(dtrap, 2),
                "share_of_selected_loss_from_pool_loss": round(dorc / dsel, 3) if dsel else None})
summary["decomp_mean_dSel"] = round(mean([d["dSel"] for d in dec]), 2)
summary["decomp_mean_dOracle"] = round(mean([d["dOracle"] for d in dec]), 2)
summary["decomp_mean_dTrap"] = round(mean([d["dTrap"] for d in dec]), 2)
summary["share_pool_loss_in_selected_loss_mean_cells"] = round(summary["decomp_mean_dOracle"] / summary["decomp_mean_dSel"], 3)
json.dump({"rows": rows, "summary": summary, "decomposition": dec}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selection_lift_results.json"), "w"), ensure_ascii=False, indent=1)
for x in rows: print(x)
print(json.dumps(summary, ensure_ascii=False, indent=1))
for d in dec: print(d)
