"""R6: read_figs.py가 읽은 그림 3, 4, 12, 13의 막대로 RQ1, RQ2, RQ5, RQ6 주장을 다시 점검한다.
입력 analysis/fig_reads.json, 출력 analysis/wrap_fig_rq_results.json. CPU 1초 미만.
실행(폴더 안): python3 analysis/wrap_fig_rq.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())
DOM = [k for k in R["fig3_ppl"]["T5-base"] if k != "Average"]  # 21개 영역
out = {}


def vec(fig, nm):
    return np.array([R[fig][nm][d] for d in DOM])


def avg_check(fig):
    return {nm: {"bar_Average": R[fig][nm]["Average"], "mean_of_21": round(float(vec(fig, nm).mean()), 2)} for nm in R[fig]}


out["average_bar_vs_mean_of_21_domains"] = {f: avg_check(f) for f in ["fig3_ppl", "fig4_ppl", "fig12_ppl", "fig13_ppl"]}

# 그림 3(RQ1)
f3 = "fig3_ppl"
q, m, v, t = (vec(f3, n) for n in ["Qwen-1.8B", "Mistral-7B", "Vicuna-13B", "T5-base"])
A = {n: R[f3][n]["Average"] for n in R[f3]}
out["RQ1_fig3"] = {
    "average_bars": A,
    "mistral_vs_vicuna_pct": round(100 * (A["Vicuna-13B"] - A["Mistral-7B"]) / A["Vicuna-13B"], 2),
    "qwen_vs_mistral_pct_qwen_lower_is_positive": round(100 * (A["Mistral-7B"] - A["Qwen-1.8B"]) / A["Mistral-7B"], 2),
    "t5_vs_mistral_pct_worse": round(100 * (A["T5-base"] - A["Mistral-7B"]) / A["Mistral-7B"], 1),
    "domains_qwen_lower_than_mistral": int((q < m).sum()),
    "domains_qwen_lower_than_vicuna": int((q < v).sum()),
    "domains_mistral_lower_than_vicuna": int((m < v).sum()),
    "domains_t5_worst": int(((t > q) & (t > m) & (t > v)).sum()),
    "max_abs_diff_qwen_mistral_ppl": round(float(np.abs(q - m).max()), 2),
    "max_domain_qwen_minus_mistral": DOM[int(np.argmax(np.abs(q - m)))],
    "n_domains": len(DOM),
}
# 그림 12의 Med+C4는 그림 3의 Mistral-7B 막대와 같은 값인가
mc = vec("fig12_ppl", "Med+C4")
out["fig3_mistral_equals_fig12_med_c4"] = {"max_abs_diff": round(float(np.abs(mc - m).max()), 3),
                                          "fig3_caption": "350M, 30B tokens (§7 RQ1)", "fig12_caption": "350M, 15B tokens (부록 G.2 RQ5)"}

# 그림 4(RQ2)
f4 = "fig4_ppl"
cq, cm, sq, sm = (vec(f4, n) for n in ["C4+QA-35B", "C4+Med-35B", "QA-35B", "Med-35B"])
A4 = {n: R[f4][n]["Average"] for n in R[f4]}
worse = lambda s, c: [DOM[i] for i in np.argsort(-(s - c)) if s[i] > c[i]]
out["RQ2_fig4"] = {
    "average_bars": A4,
    "qa_only_vs_c4_plus_qa_avg_pct_worse": round(100 * (A4["QA-35B"] - A4["C4+QA-35B"]) / A4["C4+QA-35B"], 1),
    "med_only_vs_c4_plus_med_avg_pct_worse": round(100 * (A4["Med-35B"] - A4["C4+Med-35B"]) / A4["C4+Med-35B"], 1),
    "domains_qa_only_worse_than_c4_plus_qa": int((sq > cq).sum()),
    "domains_med_only_worse_than_c4_plus_med": int((sm > cm).sum()),
    "domains_synthetic_only_better": {"QA": [DOM[i] for i in range(len(DOM)) if sq[i] <= cq[i]], "Med": [DOM[i] for i in range(len(DOM)) if sm[i] <= cm[i]]},
    "largest_degradation_qa": {d: round(float(sq[DOM.index(d)] - cq[DOM.index(d)]), 1) for d in worse(sq, cq)[:5]},
    "largest_degradation_qa_pct": {d: round(100 * float((sq[DOM.index(d)] - cq[DOM.index(d)]) / cq[DOM.index(d)]), 0) for d in worse(sq, cq)[:5]},
    "has_c4_only_bar": False,
    "n_domains": len(DOM),
}

# 그림 12(RQ5)
f12 = "fig12_ppl"
A12 = {n: R[f12][n]["Average"] for n in R[f12]}
c4, de, su, me = (vec(f12, n) for n in ["C4", "Del+C4", "Sub+C4", "Med+C4"])
out["RQ5_fig12"] = {
    "average_bars": A12,
    "improvement_over_c4_pct": {n: round(100 * (A12["C4"] - A12[n]) / A12["C4"], 1) for n in ["Med+C4", "Del+C4", "Sub+C4"]},
    "domains_better_than_c4": {n: int((vec(f12, n) < c4).sum()) for n in ["Med+C4", "Del+C4", "Sub+C4"]},
    "domains_med_beats_both_augmentations": int(((me < de) & (me < su)).sum()),
    "domains_augmentation_worse_than_c4": {"Del+C4": [DOM[i] for i in range(len(DOM)) if de[i] > c4[i]], "Sub+C4": [DOM[i] for i in range(len(DOM)) if su[i] > c4[i]]},
    "med_gain_share_ratio_vs_best_aug": round((A12["C4"] - A12["Med+C4"]) / (A12["C4"] - min(A12["Del+C4"], A12["Sub+C4"])), 1),
}

# 그림 13(RQ6): 오라클 16%
f13 = "fig13_ppl"
sty = ["Easy+C4", "Med+C4", "Hard+C4", "QA+C4"]
S = np.stack([vec(f13, n) for n in sty])  # 4 x 21
Sall = np.stack([vec(f13, n) for n in sty + ["Combined+C4"]])
C4v = vec(f13, "C4")
A13 = {n: R[f13][n]["Average"] for n in R[f13]}
mean_single = {n: float(vec(f13, n).mean()) for n in R[f13]}
orc4, orc5 = S.min(0), Sall.min(0)
best_single = min(sty, key=lambda n: mean_single[n])
out["RQ6_fig13"] = {
    "average_bars": A13,
    "mean_of_21": {n: round(x, 2) for n, x in mean_single.items()},
    "oracle_4_styles_mean": round(float(orc4.mean()), 2),
    "oracle_5_styles_mean": round(float(orc5.mean()), 2),
    "best_single_style_by_mean_of_21": best_single,
    "oracle_gain_vs_best_single_pct_4": round(100 * (mean_single[best_single] - orc4.mean()) / mean_single[best_single], 1),
    "oracle_gain_vs_best_single_pct_5": round(100 * (mean_single[best_single] - orc5.mean()) / mean_single[best_single], 1),
    "oracle_gain_vs_mean_of_4_styles_pct": round(100 * (S.mean() - orc4.mean()) / S.mean(), 1),
    "oracle_gain_vs_c4_pct_4": round(100 * (C4v.mean() - orc4.mean()) / C4v.mean(), 1),
    "best_single_gain_vs_c4_pct": round(100 * (C4v.mean() - mean_single[best_single]) / C4v.mean(), 1),
    "oracle_gain_vs_best_single_per_domain_mean_pct_4": round(float(100 * ((S[S.mean(1).argmin()] - orc4) / S[S.mean(1).argmin()]).mean()), 1),
    "winner_counts_4_styles": {n: int((S.argmin(0) == i).sum()) for i, n in enumerate(sty)},
    "domains_style_beats_c4_all_4": int((S < C4v).all(0).sum()),
    "domains_where_some_style_worse_than_c4": [DOM[i] for i in range(len(DOM)) if (S[:, i] > C4v[i]).any()],
    "spread_of_averages_among_4_styles_pct": round(100 * (max(mean_single[n] for n in sty) - min(mean_single[n] for n in sty)) / min(mean_single[n] for n in sty), 1),
    "n_domains": len(DOM),
}
(ROOT / "analysis" / "wrap_fig_rq_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
