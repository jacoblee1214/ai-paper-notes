"""논문 표 1, 2, 7, 8, 10, 11(tables.json)에서 본문 주장을 다시 계산한다. 결정적이고 1초 안에 끝난다.

실행: python3 analysis/recompute.py   ->  analysis/recompute_results.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "tables.json").read_text(encoding="utf-8"))
T1, T2, T7, T8, T10, T11 = (T[k] for k in ["T1_CV_rho", "T2_thetaratio_DW", "T7_omega", "T8_pearson", "T10_bootstrap", "T11_KW_H"])
JUDGES = list(next(iter(T1.values())))
NLP = [k for k in T1 if not k.startswith("VIEScore")]
VIS = [k for k in T1 if k.startswith("VIEScore")]


def rank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):  # 동순위는 평균 순위
        idx = x == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def cells(keys, table, i):
    return [table[k][j][i] if isinstance(table[k][j], list) else table[k][j] for k in keys for j in JUDGES]


out = {}

# 1. 표 1: 기준을 만족하는 칸
ok = {(k, j): T1[k][j][0] <= 0.10 and T1[k][j][1] >= 0.70 for k in T1 for j in JUDGES}
out["phase1_pass_cells"] = {
    "total_cells": len(ok),
    "pass": sum(ok.values()),
    "by_judge": {j: sum(ok[(k, j)] for k in T1) for j in JUDGES},
    "vision_pass": sum(ok[(k, j)] for k in VIS for j in JUDGES),
    "judges_passing_all_20": [j for j in JUDGES if all(ok[(k, j)] for k in T1)],
    "cv_only_pass": sum(T1[k][j][0] <= 0.10 for k in T1 for j in JUDGES),
    "rho_only_pass": sum(T1[k][j][1] >= 0.70 for k in T1 for j in JUDGES),
}

# 2. 5.1절 "NLP judges generally maintain CV < 0.30"
nlp_cv = cells(NLP, T1, 0)
out["nlp_cv"] = {
    "n": len(nlp_cv),
    "below_0.30": int(sum(c < 0.30 for c in nlp_cv)),
    "share_below_0.30": round(float(np.mean([c < 0.30 for c in nlp_cv])), 3),
    "at_or_above_0.30": sorted([(k, j, T1[k][j][0]) for k in NLP for j in JUDGES if T1[k][j][0] >= 0.30], key=lambda x: -x[2])[:8],
    "n_at_or_above_0.30": int(sum(c >= 0.30 for c in nlp_cv)),
    "max": max(nlp_cv),
}

# 3. "더 큰 모델이 일관되게 CV가 낮고 rho가 높다"
pairs = {"Qwen3-235b_vs_30b": ("Qwen3-235b", "Qwen3-30b"), "GPT-4o_vs_mini": ("GPT-4o", "GPT-4o-mini")}
scale = {}
for name, (big, small) in pairs.items():
    cv_lower = [k for k in NLP if T1[k][big][0] < T1[k][small][0]]
    rho_higher = [k for k in NLP if T1[k][big][1] > T1[k][small][1]]
    scale[name] = {"criteria": len(NLP), "cv_lower": len(cv_lower), "rho_higher": len(rho_higher),
                   "cv_not_lower": [k for k in NLP if k not in cv_lower]}
out["scale_effect_nlp"] = scale
vis_scale = {}
for name, (big, small) in pairs.items():
    vis_scale[name] = {"criteria": len(VIS), "cv_lower": sum(T1[k][big][0] < T1[k][small][0] for k in VIS),
                       "rho_higher": sum(T1[k][big][1] > T1[k][small][1] for k in VIS)}
out["scale_effect_vision"] = vis_scale

# 4. 범위 인용 점검
rho_vis = cells(VIS, T1, 1)
cv_vis = cells(VIS, T1, 0)
und = [T1["TopicalChat|Understandability"][j][1] for j in JUDGES]
sum_r = [T1[k][j][1] for k in T1 if k.startswith("SummEval") for j in JUDGES]
sum_r_nocons = [T1[k][j][1] for k in T1 if k.startswith("SummEval") and "Consistency" not in k for j in JUDGES]
tc3 = [T1[f"TopicalChat|{c}"][j][1] for c in ("Naturalness", "Coherence", "Engagingness") for j in JUDGES]
out["quoted_ranges"] = {
    "viescore_cv": [min(cv_vis), max(cv_vis)], "viescore_cv_text": [0.16, 1.32],
    "viescore_rho": [min(rho_vis), max(rho_vis)], "viescore_rho_text": [0.80, 0.96],
    "understandability_rho": [min(und), max(und)], "understandability_rho_text": [0.34, 0.53],
    "summeval_rho_all": [min(sum_r), max(sum_r)], "summeval_rho_without_consistency": [min(sum_r_nocons), max(sum_r_nocons)],
    "summeval_rho_text": [0.81, 0.94],
    "topicalchat_3criteria_rho": [min(tc3), max(tc3)], "topicalchat_3criteria_rho_text": [0.70, 0.87],
}

# 5. 표 2
ratio = {k: [T2[k][j][0] for j in JUDGES] for k in T2}
dw = {k: [T2[k][j][1] for j in JUDGES] for k in T2}
all_ratio = [v for r in ratio.values() for v in r]
pq_rows = ["VIEScore|CIG-PQ", "VIEScore|MIE-PQ", "VIEScore|TIE-PQ"]
out["phase2"] = {
    "theta_ratio_gt_1_cells": int(sum(v > 1 for v in all_ratio)), "cells": len(all_ratio),
    "theta_ratio_le_1": sorted([(k, j, T2[k][j][0]) for k in T2 for j in JUDGES if T2[k][j][0] <= 1]),
    "pq_theta_ratio_by_row": {k: [min(ratio[k]), max(ratio[k])] for k in pq_rows},
    "pq_theta_ratio_text": [2.03, 4.40],
    "dw_all": [min(v for r in dw.values() for v in r), max(v for r in dw.values() for v in r)],
    "dw_nlp": [min(v for k in NLP for v in dw[k]), max(v for k in NLP for v in dw[k])],
    "dw_vision": [min(v for k in VIS for v in dw[k]), max(v for k in VIS for v in dw[k])],
    "dw_tie_pq": [min(dw["VIEScore|TIE-PQ"]), max(dw["VIEScore|TIE-PQ"]), "text 0.51-0.61"],
    "dw_helpsteer_coherence": [min(dw["HelpSteer-2|Coherence"]), max(dw["HelpSteer-2|Coherence"]), "text 0.15-0.29"],
    "dw_within_criterion_range_median": float(np.median([max(v) - min(v) for v in dw.values()])),
    "dw_between_criteria_range_of_means": [min(np.mean(v) for v in dw.values()), max(np.mean(v) for v in dw.values())],
}
# 6. Phase 2 관문: Phase 1을 통과한 칸에서만 해석한다고 했지만 표 2는 140칸을 모두 보고
passed = [(k, j) for (k, j), v in ok.items() if v]
out["phase2_gating"] = {
    "cells_reported_in_table2": len(all_ratio),
    "cells_passing_phase1": len(passed),
    "passing_cells_are_all_nlp": all(not k.startswith("VIEScore") for k, _ in passed),
    "theta_ratio_of_passing_cells": sorted(T2[k][j][0] for k, j in passed),
    "dw_of_passing_cells": sorted(T2[k][j][1] for k, j in passed),
}

# 7. rho와 사람 상관(표 8), CV와 사람 상관, omega
def pairs_xy(keys, tx, ix, ty):
    x = [tx[k][j][ix] if isinstance(tx[k][j], list) else tx[k][j] for k in keys for j in JUDGES]
    y = [ty[k][j] for k in keys for j in JUDGES]
    return x, y


rho_x, r_y = pairs_xy(list(T1), T1, 1, T8)
cv_x, _ = pairs_xy(list(T1), T1, 0, T8)
om_x = [T7[k][j] for k in T1 for j in JUDGES]
rho_n, r_n = pairs_xy(NLP, T1, 1, T8)
rho_v, r_v = pairs_xy(VIS, T1, 1, T8)
out["rho_vs_human_pearson"] = {
    "spearman_all_140": spearman(rho_x, r_y),
    "spearman_nlp_98": spearman(rho_n, r_n),
    "spearman_vision_42": spearman(rho_v, r_v),
    "mean_rho_nlp": float(np.mean(rho_n)), "mean_rho_vision": float(np.mean(rho_v)),
    "mean_r_nlp": float(np.mean(r_n)), "mean_r_vision": float(np.mean(r_v)),
    "spearman_cv_vs_r_all": spearman(cv_x, r_y),
    "omega_range": [min(om_x), max(om_x)], "omega_below_0.90": int(sum(v < 0.90 for v in om_x)),
    "spearman_omega_vs_cv": spearman(om_x, cv_x),
}

# 8. 표 10, 11
se_rho = [c["rho_se"] for row in T10.values() for c in row.values()]
se_cv = [c["CV_se"] for row in T10.values() for c in row.values()]
rel_se_cv = [c["CV_se"] / c["CV"] for row in T10.values() for c in row.values()]
n, g = 1000, 7
N = n * g
ranks = [np.arange(i * n + 1, (i + 1) * n + 1).sum() for i in range(g)]
h_sep = 12 / (N * (N + 1)) * sum(r**2 / n for r in ranks) - 3 * (N + 1)
hs = [v for row in T11.values() for v in row.values()]
out["bootstrap_and_kruskal"] = {
    "rho_se_max": max(se_rho), "rho_se_median": float(np.median(se_rho)),
    "cv_se_max": max(se_cv), "cv_relative_se_median": float(np.median(rel_se_cv)),
    "kw_H_perfect_separation_N7000": float(h_sep),
    "kw_H_min": min(hs), "kw_H_median": float(np.median(hs)), "kw_H_max": max(hs),
    "kw_share_of_max_median": float(np.median(hs) / h_sep),
}

# 8b. 변형이 하나인 GRM에서 rho의 이론 상한(2/pi)과 표 1의 이진 기준(Groundedness)
out["binary_ceiling"] = {"ceiling_2_over_pi": 2 / np.pi,
                         "groundedness_rho": [T1["TopicalChat|Groundedness"][j][1] for j in JUDGES],
                         "cells_above_ceiling": int(sum(T1["TopicalChat|Groundedness"][j][1] > 2 / np.pi for j in JUDGES))}

# 8c. 표 3 절제(TopicalChat): 기준선은 표 1의 같은 기준
T3 = T["T3_ablation"]


def abl(cond, ref=None):
    keys = [k for k in T3 if k.startswith(cond + "|")]
    cv = np.array([T3[k][j][0] for k in keys for j in JUDGES])
    rho = np.array([T3[k][j][1] for k in keys for j in JUDGES])
    if ref is None:
        base = [T1["TopicalChat|" + k.split("|")[1]][j] for k in keys for j in JUDGES]
    else:
        base = [T3[ref + "|" + k.split("|")[1]][j] for k in keys for j in JUDGES]
    bcv, brho = np.array([b[0] for b in base]), np.array([b[1] for b in base])
    return {"cells": int(cv.size), "cv_mean": round(float(cv.mean()), 4), "ref_cv_mean": round(float(bcv.mean()), 4),
            "cv_lower_cells": int((cv < bcv).sum()), "rho_mean": round(float(rho.mean()), 4), "ref_rho_mean": round(float(brho.mean()), 4),
            "rho_higher_cells": int((rho > brho).sum())}


out["ablation_table3"] = {
    "detail_vs_table1": abl("detail"), "detail_cot_vs_table1": abl("detail_cot"),
    "detail_cot_vs_detail": abl("detail_cot", "detail"),
    "likert5_vs_table1": abl("likert5"), "likert7_vs_table1": abl("likert7"), "likert7_vs_likert5": abl("likert7", "likert5"),
    "detail_cot_likert5_vs_table1": abl("detail_cot_likert5"),
}

# 9. 표 1과 표 10의 불일치
bad = [(k, j) for k in T1 for j in JUDGES if max(abs(T1[k][j][0] - T10[k][j]["CV"]), abs(T1[k][j][1] - T10[k][j]["rho"])) > 0.011]
out["table1_vs_table10"] = {
    "cells_differing_beyond_rounding": len(bad),
    "by_row": {k: sum(1 for kk, _ in bad if kk == k) for k in sorted({k for k, _ in bad})},
}
(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
