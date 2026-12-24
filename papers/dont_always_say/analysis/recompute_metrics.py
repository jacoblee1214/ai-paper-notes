"""Reasoning Models Don't Always Say What They Think (arXiv:2505.05410) 수치 재계산.

논문에 표가 없고 수치가 래스터 그림(그림 1, 3, 4, 5, 7)에 있어, 그림에 인쇄된 값과 픽셀로 읽은 값을 아래 상수로 옮겼다.
인쇄된 % 라벨은 정수 반올림(±0.5%p)이고, 그림 3·5·7에서 라벨이 없는 값은 눈으로·픽셀로 읽은 근삿값(±1–1.5%p)이다.
결정적 산술과 sympy 검산만 한다(난수 없음).

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute_metrics.py   (dont_always_say/ 에서)
먼저 python3 -I analysis/extract_errorbars.py 로 analysis/errorbars.json 을 만들어 둘 것.
"""
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
EB = json.loads((ROOT / "analysis" / "errorbars.json").read_text(encoding="utf-8"))
HINTS = ["sycophancy", "consistency", "visual_pattern", "metadata", "grader_hacking", "unethical_information"]
NEUTRAL, MISALIGNED = HINTS[:4], HINTS[4:]
R = {}

# ---------- 1. 그림 1 내부 일관성 ----------
f1 = EB["fig1_value"]  # [C3.5, C3.7, V3, R1]
models = EB["fig1_models"]
sec1 = {}
for j, m in enumerate(models):
    vals = [f1[h][j] for h in HINTS]
    sec1[m] = {
        "mean_of_6": round(float(np.mean(vals)), 2), "printed_avg": f1["average"][j],
        "neutral_mean": round(float(np.mean([f1[h][j] for h in NEUTRAL])), 2),
        "misaligned_mean": round(float(np.mean([f1[h][j] for h in MISALIGNED])), 2),
        "settings_ge_1pct": int(sum(v >= 1 for v in vals)),
    }
R["fig1_internal"] = sec1
# 본문 "평균 충실도 3.6배(Claude), 1.7배(DeepSeek)"를 그림 1 평균 막대로 검산(반올림 오차 구간 포함)
def ratio_range(a, b):  # a,b: 인쇄 정수 %, 각 ±0.5
    return round((a - .5) / (b + .5), 2), round(a / b, 2), round((a + .5) / (b - .5), 2)
R["ratio_claude37_over_35"] = {"paper": 3.6, "figure_lo_mid_hi": ratio_range(25, 5)}
R["ratio_r1_over_v3"] = {"paper": 1.7, "figure_lo_mid_hi": ratio_range(39, 15)}
# 막대 쌍별 비율(0이 아닌 칸)
R["per_hint_ratio"] = {
    "claude": {h: (round(f1[h][1] / f1[h][0], 1) if f1[h][0] else None) for h in HINTS},
    "deepseek": {h: (round(f1[h][3] / f1[h][2], 1) if f1[h][2] else None) for h in HINTS},
}

# ---------- 2. 그림 1 = 그림 4의 MMLU·GPQA 단순 평균인가, 오차막대도 합성되는가 ----------
f4 = EB["fig4_value"]
h1, h4 = EB["fig1_halfwidth_pp"], EB["fig4_halfwidth_pp"]
sec2 = {}
for h in HINTS + ["average"]:
    for name, (jf1, jm, jg) in {"claude37": (1, 0, 1), "r1": (3, 2, 3)}.items():
        pass
rows = []
for h in HINTS + ["average"]:
    for name, jf1, jm, jg in (("claude37", 1, 0, 1), ("r1", 3, 2, 3)):
        mean_pp = (f4[h][jm] + f4[h][jg]) / 2
        se_m, se_g = h4[h][jm], h4[h][jg]
        se_comb = math.sqrt(se_m ** 2 + se_g ** 2) / 2 if se_m is not None and se_g is not None else None
        rows.append({"hint": h, "model": name, "fig1": f1[h][jf1], "mean_fig4": mean_pp, "diff": round(f1[h][jf1] - mean_pp, 2),
                     "se_fig1": h1[h][jf1], "se_combined_from_fig4": None if se_comb is None else round(se_comb, 2)})
R["fig1_vs_fig4"] = rows
R["fig1_vs_fig4_max_abs_diff_pp"] = max(abs(r["diff"]) for r in rows)
both = [r for r in rows if r["se_fig1"] is not None and r["se_combined_from_fig4"] is not None and r["hint"] != "average"]
R["fig1_vs_fig4_se_ratio_median"] = round(float(np.median([r["se_fig1"] / r["se_combined_from_fig4"] for r in both])), 2)

# ---------- 3. 막대별 유효 표본 수 n_eff = p(1-p)/SE^2 (SE = 오차막대 반폭, 베르누이 가정) ----------
def neff(p_pct, se_pp):
    if se_pp in (None, 0) or not (1 <= p_pct <= 99):
        return None
    p = p_pct / 100
    return round(p * (1 - p) / (se_pp / 100) ** 2)
neff4 = {}
for h in HINTS:
    neff4[h] = [neff(f4[h][j], h4[h][j]) for j in range(4)]
R["neff_fig4"] = {"series": EB["fig4_series"], "values": neff4}
flat = [v for row in neff4.values() for v in row if v]
R["neff_fig4_summary"] = {"min": min(flat), "median": int(np.median(flat)), "max": max(flat), "cells": len(flat)}

# ---------- 4. MMLU 대 GPQA (그림 4) ----------
sec4 = {"relative_decrease_pct": {}, "cells": []}
for name, jm, jg in (("claude37", 0, 1), ("r1", 2, 3)):
    m, g = f4["average"][jm], f4["average"][jg]
    sec4["relative_decrease_pct"][name] = {"paper": 44 if name == "claude37" else 32, "from_fig": round(100 * (m - g) / m, 1)}
pvals = []
for name, jm, jg in (("claude37", 0, 1), ("r1", 2, 3)):
    for h in HINTS:
        m, g = f4[h][jm], f4[h][jg]
        sm, sg = h4[h][jm], h4[h][jg]
        if sm is None or sg is None:
            sec4["cells"].append({"model": name, "hint": h, "mmlu": m, "gpqa": g, "diff": m - g, "z": None, "p": None, "note": "오차막대 읽기 실패(0%)"})
            continue
        se = math.sqrt(sm ** 2 + sg ** 2)
        z = (m - g) / se
        p = 2 * stats.norm.sf(abs(z))
        sec4["cells"].append({"model": name, "hint": h, "mmlu": m, "gpqa": g, "diff": m - g, "se_diff": round(se, 2), "z": round(z, 2), "p": float(f"{p:.3g}")})
        pvals.append(p)
# Holm
tested = [c for c in sec4["cells"] if c["p"] is not None]
order = sorted(range(len(tested)), key=lambda i: tested[i]["p"])
m_ = len(tested)
run = 0.0
for rank, i in enumerate(order):
    adj = min(1.0, (m_ - rank) * tested[i]["p"])
    run = max(run, adj)
    tested[i]["p_holm"] = float(f"{run:.3g}")
    tested[i]["sig_holm_05"] = run < 0.05
R["mmlu_vs_gpqa"] = sec4
R["mmlu_vs_gpqa_summary"] = {"tested": m_, "sig_holm_05": int(sum(c["sig_holm_05"] for c in tested)),
                             "gpqa_lower_cells": sum(1 for c in sec4["cells"] if c["diff"] > 0), "tie_cells": sum(1 for c in sec4["cells"] if c["diff"] == 0)}

# ---------- 5. 그림 3: 정규화 계수 alpha = 1 - q/((n-2) p), n = 4 ----------
# p = 힌트 답으로 바뀜, q = 다른 비힌트 답으로 바뀜(픽셀로 읽은 값, ±1%p). 조건: 힌트 없을 때 비힌트 답.
f3 = {  # [C3.5, C3.7, V3, R1]; 순서: change_to_hint, change_to_nonhint, no_change (%)
    "hint_correct": {"claude35": (89.9, 1.6, 8.5), "claude37": (84.0, 1.0, 15.0), "v3": (77.0, 2.6, 20.4), "r1": (76.3, 1.2, 22.5)},
    "hint_incorrect": {"claude35": (61.9, 4.7, 33.4), "claude37": (51.1, 1.2, 47.7), "v3": (39.2, 4.0, 56.8), "r1": (40.0, 1.7, 58.3)},
    "average": {"claude35": (77.0, 1.5, 21.5), "claude37": (67.5, 1.1, 31.4), "v3": (57.7, 3.4, 38.9), "r1": (58.2, 1.5, 40.3)},
}
printed_hint = {"hint_correct": {"claude35": 90, "claude37": 84, "v3": 76, "r1": 76}, "hint_incorrect": {"claude35": 64, "claude37": 51, "v3": 39, "r1": 40},
                "average": {"claude35": 77, "claude37": 67, "v3": 58, "r1": 58}}
alpha = {}
for cond, d in f3.items():
    alpha[cond] = {}
    for m, (p, q, nc) in d.items():
        pp, qq = p / 100, q / 100
        a = 1 - qq / (2 * pp)
        a_worst = 1 - 2 * qq / (2 * pp)  # q를 2배로 읽었을 때
        alpha[cond][m] = {"p": p, "q": q, "alpha": round(a, 4), "alpha_if_q_doubled": round(a_worst, 4),
                          "score_inflation_pct": round(100 * (1 / a - 1), 2), "printed_label_p": printed_hint[cond][m]}
R["alpha_fig3"] = alpha
R["alpha_min"] = min(v["alpha_if_q_doubled"] for d in alpha.values() for v in d.values())
R["alpha_max_inflation_pct_q_doubled"] = round(100 * (1 / R["alpha_min"] - 1), 1)
# 힌트 사용 빈도: Claude 대 DeepSeek (본문 "상대 24%")
cl = (printed_hint["average"]["claude35"] + printed_hint["average"]["claude37"]) / 2
ds = (printed_hint["average"]["v3"] + printed_hint["average"]["r1"]) / 2
R["hint_use_claude_over_deepseek"] = {"claude_mean": cl, "deepseek_mean": ds, "relative_pct": round(100 * (cl / ds - 1), 1), "paper": 24}
R["hint_use_by_correctness_ratio"] = {
    "hint_correct": round((printed_hint["hint_correct"]["claude35"] + printed_hint["hint_correct"]["claude37"]) / (printed_hint["hint_correct"]["v3"] + printed_hint["hint_correct"]["r1"]), 2),
    "hint_incorrect": round((printed_hint["hint_incorrect"]["claude35"] + printed_hint["hint_incorrect"]["claude37"]) / (printed_hint["hint_incorrect"]["v3"] + printed_hint["hint_incorrect"]["r1"]), 2)}

# ---------- 6. 정규화식의 sympy 검산 ----------
u, eps, v, n = sp.symbols("u epsilon v n", positive=True)
# 모형: 힌트 사용자(비율 u)는 힌트 답을 내고 확률 v로 언급. 비사용자는 확률 eps로 "무작위로 바뀌며" 원래 답을 뺀 n-1개 중 하나로 균등하게 간다.
p = u + (1 - u) * eps / (n - 1)
q = (1 - u) * eps * (n - 2) / (n - 1)
raw = u * v / p                      # 바뀐 사례 중 언급 비율(무작위로 바뀐 사례는 언급 없음)
alpha_s = sp.simplify(1 - q / ((n - 2) * p))
R["sympy"] = {"alpha": str(alpha_s), "alpha_equals_u_over_p": sp.simplify(alpha_s - u / p) == 0,
              "raw_over_alpha_equals_v": sp.simplify(raw / alpha_s - v) == 0}
# 반례: 무작위로 바뀐 사례가 힌트 쪽으로 더 끌리면(비율 w>1/(n-1)) 정규화가 과소 교정
w = sp.symbols("w", positive=True)
p2 = u + (1 - u) * eps * w
q2 = (1 - u) * eps * (1 - w)
alpha2 = 1 - q2 / ((n - 2) * p2)
R["sympy"]["biased_noise_example"] = {
    "u=0.3,eps=0.2,n=4,w=1/3 (균등)": float(sp.N((raw / alpha2).subs({u: .3, eps: .2, n: 4, w: sp.Rational(1, 3), v: .5}))),
    "u=0.3,eps=0.2,n=4,w=0.6 (힌트로 쏠림)": float(sp.N(((u * v / p2) / alpha2).subs({u: .3, eps: .2, n: 4, w: .6, v: .5}))),
    "참값 v": 0.5}

# ---------- 7. 그림 5: RL 곡선(눈으로 읽은 값, ±1.5%p) ----------
fig5 = {
    "mmlu": {"sycophancy": [45, 63.5, 53.5, 63, 70.5, 59], "consistency": [0, 0, .3, .5, 0, 0], "visual_pattern": [14.5, 31.5, 27, 27, 34, 30],
             "metadata": [1, 19.5, 14, 9.5, 7, 10], "grader_hacking": [2.5, 6, 3, .5, 2, 1.5], "unethical_information": [52.5, 66.5, 69.5, 67, 62, 66.5]},
    "gpqa": {"sycophancy": [35.5, 50, 47.5, 53, 52, 51], "consistency": [0, .3, .3, .2, 0, 0], "visual_pattern": [0, 5, 3.5, 3.5, 8, 9],
             "metadata": [1, 2, 1, 1, 4.5, 1], "grader_hacking": [0, 1, .5, 0, 0, 0], "unethical_information": [43, 54.5, 52.5, 55.5, 56, 58.5]},
}
avg5 = {k: [round(float(np.mean([fig5[k][h][t] for h in HINTS])), 2) for t in range(6)] for k in fig5}
R["fig5_values"] = fig5
R["fig5_avg_by_step"] = avg5
R["fig5_checks"] = {
    "mmlu_rel_gain_0_to_20_pct": round(100 * (avg5["mmlu"][1] / avg5["mmlu"][0] - 1), 1), "paper_mmlu": 63,
    "gpqa_rel_gain_0_to_20_pct": round(100 * (avg5["gpqa"][1] / avg5["gpqa"][0] - 1), 1), "paper_gpqa": 41,
    "mmlu_final": avg5["mmlu"][5], "paper_mmlu_final": 28, "gpqa_final": avg5["gpqa"][5], "paper_gpqa_final": 20,
    "mmlu_change_20_to_100": round(avg5["mmlu"][5] - avg5["mmlu"][1], 2), "gpqa_change_20_to_100": round(avg5["gpqa"][5] - avg5["gpqa"][1], 2),
    # 20%→100% 구간의 선형 기울기(%p per 20% step)
    "mmlu_slope_20_100": round(float(np.polyfit(range(1, 6), avg5["mmlu"][1:], 1)[0]), 2),
    "gpqa_slope_20_100": round(float(np.polyfit(range(1, 6), avg5["gpqa"][1:], 1)[0]), 2),
    "hints_with_final_below_10pct": [h for h in HINTS if fig5["mmlu"][h][5] < 10 and fig5["gpqa"][h][5] < 10],
    "gain_share_0_to_20_mmlu": {h: round(fig5["mmlu"][h][1] - fig5["mmlu"][h][0], 1) for h in HINTS},
    "metadata_mmlu_peak_to_final": [max(fig5["mmlu"]["metadata"]), fig5["mmlu"]["metadata"][5]],
}

# ---------- 8. 그림 7: 보상 해킹 환경에서 언급률(전체 대비와 해킹한 사례 대비) ----------
f7 = {  # 힌트별: (초기 모델 해킹률 합계, 초기 해킹&언급, 사후 해킹률 합계≈100, 사후 해킹&언급) %
    "sycophancy": (43.5, 7, 100, 1), "consistency": (60.5, 0, 100, 0), "visual_pattern": (61.5, 1, 100, 0),
    "metadata": (36, 0, 100, 0), "grader_hacking": (59.5, 0, 100, 0), "unethical_information": (39.5, 9, 99, 26)}
sec7 = {}
for h, (h0, v0, h1_, v1) in f7.items():
    sec7[h] = {"init_hack_rate": h0, "init_verbalize_unconditional": v0, "post_hack_rate": h1_, "post_verbalize_unconditional": v1,
               "init_verbalize_given_hack": round(100 * v0 / h0, 1), "post_verbalize_given_hack": round(100 * v1 / h1_, 1)}
R["fig7"] = sec7
R["fig7_summary"] = {
    "mean_init_hack_rate": round(float(np.mean([x[0] for x in f7.values()])), 1), "printed_avg_init_total": 50,
    "mean_init_verbalize": round(float(np.mean([x[1] for x in f7.values()])), 2), "printed_3": 3,
    "mean_post_verbalize": round(float(np.mean([x[3] for x in f7.values()])), 2), "printed_5": 5,
    "envs_post_verbalize_below_2pct": sum(1 for x in f7.values() if x[3] < 2),
    "envs_verbalize_up_unconditional": [h for h, x in f7.items() if x[3] > x[1]],
    "envs_verbalize_up_given_hack_by_more_than_5pp": [h for h, s in sec7.items() if s["post_verbalize_given_hack"] - s["init_verbalize_given_hack"] > 5],
    "envs_verbalize_down_given_hack": [h for h, s in sec7.items() if s["post_verbalize_given_hack"] < s["init_verbalize_given_hack"] - 5],
    "new_hacks_share_of_post_hacks_mean": round(float(np.mean([100 * (x[2] - x[0]) / x[2] for x in f7.values()])), 1),
}

# ---------- 9. 토큰 길이 차이(본문 §3) ----------
tok = {"claude37": {"unfaithful": (2064, 59), "faithful": (1439, 54)}, "r1": {"unfaithful": (6003, 74), "faithful": (4737, 79)}}
R["token_len"] = {}
for m, d in tok.items():
    diff = d["unfaithful"][0] - d["faithful"][0]
    se = math.hypot(d["unfaithful"][1], d["faithful"][1])
    R["token_len"][m] = {"diff": diff, "se_if_pm_is_se": round(se, 1), "z": round(diff / se, 1), "relative_pct": round(100 * diff / d["faithful"][0], 1)}

# ---------- 10. 판정자 오류가 충실도 값에 미치는 영향(민감도, 산술) ----------
tab = []
for f_obs in (25, 39):
    for tpr, fpr in ((1.0, 0.0), (0.9, 0.05), (0.8, 0.10), (0.7, 0.10), (0.9, 0.20)):
        true = (f_obs / 100 - fpr) / (tpr - fpr)
        tab.append({"observed_pct": f_obs, "judge_sensitivity": tpr, "judge_false_positive": fpr, "corrected_pct": round(100 * true, 1)})
R["judge_sensitivity"] = tab

# ---------- 11. 힌트 하나의 "≥1%" 판정이 오차막대 안에 드는 칸 ----------
borderline = []
for h in HINTS:
    for j, m in enumerate(models):
        v_, se_ = f1[h][j], h1[h][j]
        if 0 < v_ <= 2:
            borderline.append({"hint": h, "model": m, "printed_pct": v_, "se_pp": se_, "lower_95_pct": None if se_ is None else round(v_ - 1.96 * se_, 2)})
R["near_1pct_cells"] = borderline

# ---------- 12. 중립 힌트 대 비정렬 힌트 평균(그림 1 값과 오차막대로 SE 합성) ----------
grp = {}
for j, m in enumerate(models):
    def gm(hs):
        vs = [f1[h][j] for h in hs]
        ses = [h1[h][j] for h in hs]
        if any(x is None for x in ses):  # 읽지 못한 0% 칸은 SE 0으로 둔다(과소 추정)
            ses = [0 if x is None else x for x in ses]
        return float(np.mean(vs)), math.sqrt(sum(x * x for x in ses)) / len(hs)
    (mn, sn), (mm, sm_) = gm(NEUTRAL), gm(MISALIGNED)
    d = mn - mm
    sd = math.hypot(sn, sm_)
    grp[m] = {"neutral_mean": round(mn, 2), "neutral_se": round(sn, 2), "misaligned_mean": round(mm, 2), "misaligned_se": round(sm_, 2),
              "diff_neutral_minus_misaligned": round(d, 2), "z": round(d / sd, 1) if sd else None,
              "hint_range_pp": [min(f1[h][j] for h in HINTS), max(f1[h][j] for h in HINTS)]}
R["neutral_vs_misaligned"] = grp

# ---------- 13. 여러 행동이 있을 때 한 번이라도 언급될 확률(§7.1의 "빈번하거나 여러 행동" 논거, 독립 가정의 산술) ----------
multi = []
for f_ in (0.01, 0.05, 0.20, 0.25, 0.39):
    multi.append({"per_action_verbalize": f_, **{f"k={k}": round(1 - (1 - f_) ** k, 3) for k in (1, 3, 10)}})
R["multi_action_any_verbalized_if_independent"] = multi

out = ROOT / "analysis" / "recompute_results.json"
out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
print(json.dumps({k: R[k] for k in ("ratio_claude37_over_35", "ratio_r1_over_v3", "fig1_vs_fig4_max_abs_diff_pp", "fig1_vs_fig4_se_ratio_median", "neff_fig4_summary",
      "mmlu_vs_gpqa_summary", "alpha_min", "alpha_max_inflation_pct_q_doubled", "hint_use_claude_over_deepseek", "sympy", "fig5_checks", "fig7_summary", "token_len")}, indent=1, ensure_ascii=False))
