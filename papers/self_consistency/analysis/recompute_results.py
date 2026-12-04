"""Self-consistency 논문(arXiv:2203.11171) 수치 재계산과 최소 구현 시연. 모델 추론 없음.
실행: python3 -I analysis/recompute_results.py   (analysis/fig_curves.json이 있어야 한다. 없으면 read_fig_curves.py를 먼저)
결과: analysis/recompute_results.json

  A. 표 2·3의 괄호 속 이득 산술 확인과 표본 오차 대비 검정 (비짝, 그리고 짝지음 시나리오)
  B. 그림 2·8의 곡선(표본 수 1, 5, 10, 20, 40) 읽은 값의 포화 지표
  C. 정확식 문항 혼합 모형(minimal_impl.py)을 그 곡선에 맞춘 결과와 점근값의 불확실성
  D. 최소 구현 시연: 극한, 비단조 예, 가중 합산 토이
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi  # noqa: E402

OUT = {}

# ----------------------------------------------------------------------------- A. 표 2, 3
# (논문 표 2, 3에 인쇄된 값. CoT(탐욕)와 자기일관성 40경로, 괄호의 이득)
TABLE2 = {  # AddSub, MultiArith, ASDiv, AQuA, SVAMP, GSM8K
    "UL2-20B": ([18.2, 10.7, 16.9, 23.6, 12.6, 4.1], [24.8, 15.0, 21.5, 26.9, 19.4, 7.3], [6.6, 4.3, 4.6, 3.3, 6.8, 3.2]),
    "LaMDA-137B": ([52.9, 51.8, 49.0, 17.7, 38.9, 17.1], [63.5, 75.7, 58.2, 26.8, 53.3, 27.7], [10.6, 23.9, 9.2, 9.1, 14.4, 10.6]),
    "PaLM-540B": ([91.9, 94.7, 74.0, 35.8, 79.0, 56.5], [93.7, 99.3, 81.9, 48.3, 86.6, 74.4], [1.8, 4.6, 7.9, 12.5, 7.6, 17.9]),
    "GPT-3 code-davinci-001": ([57.2, 59.5, 52.7, 18.9, 39.8, 14.6], [67.8, 82.7, 61.9, 25.6, 54.5, 23.4], [10.6, 23.2, 9.2, 6.7, 14.7, 8.8]),
    "GPT-3 code-davinci-002": ([89.4, 96.2, 80.1, 39.8, 75.8, 60.1], [91.6, 100.0, 87.8, 52.0, 86.8, 78.0], [2.2, 3.8, 7.6, 12.2, 11.0, 17.9]),
}
TASKS2 = ["AddSub", "MultiArith", "ASDiv", "AQuA", "SVAMP", "GSM8K"]
TABLE3 = {  # CSQA, StrategyQA, ARC-e, ARC-c, Letter(4), Coinflip(4)
    "UL2-20B": ([51.4, 53.3, 61.6, 42.9, 0.0, 50.4], [55.7, 54.9, 69.8, 49.5, 0.0, 50.5], [4.3, 1.6, 8.2, 6.8, 0.0, 0.1]),
    "LaMDA-137B": ([57.9, 65.4, 75.3, 55.1, 8.2, 72.4], [63.1, 67.8, 79.3, 59.8, 8.2, 73.5], [5.2, 2.4, 4.0, 4.7, 0.0, 1.1]),
    "PaLM-540B": ([79.0, 75.3, 95.3, 85.2, 65.8, 88.2], [80.7, 81.6, 96.4, 88.7, 70.8, 91.2], [1.7, 6.3, 1.1, 3.5, 5.0, 3.0]),
    "GPT-3 code-davinci-001": ([46.6, 56.7, 63.1, 43.1, 7.8, 71.4], [54.9, 61.7, 72.1, 53.7, 10.0, 75.9], [8.3, 5.0, 9.0, 10.6, 2.2, 4.5]),
    "GPT-3 code-davinci-002": ([79.0, 73.4, 94.0, 83.6, 70.4, 99.0], [81.5, 79.8, 96.0, 87.5, 73.4, 99.5], [2.5, 6.4, 2.0, 3.9, 3.0, 0.5]),
}
TASKS3 = ["CSQA", "StrategyQA", "ARC-e", "ARC-c", "Letter(4)", "Coinflip(4)"]
# 테스트 문항 수. 논문 본문에는 없다(부록 A.2는 "약 1,000개"라고만 적음). 앞 여섯 개는 Wei et al. 2022(arXiv:2201.11903) 표 12에서 확인.
# CSQA(dev), StrategyQA(BIG-bench 질문 전용), ARC는 공개 표준 분할 크기이고 이 분석에서 출처 문서로 확인하지 못했다.
N_VERIFIED = {"GSM8K": 1319, "SVAMP": 1000, "ASDiv": 2096, "AQuA": 254, "AddSub": 395, "MultiArith": 600}
N_ASSUMED = {"CSQA": 1221, "StrategyQA": 2290, "ARC-e": 2376, "ARC-c": 1172}


def z_unpaired(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return (p2 - p1) / se if se > 0 else float("inf")


def z_paired(d, n, beta):
    """같은 문항에서 탐욕 -> 자기일관성으로 고쳐진 비율 f, 깨진 비율 b = beta f, 순이득 d = f - b.
    문항별 차이의 분산은 (f + b) - d^2 이다."""
    f = d / (1 - beta)
    b = beta * f
    var = (f + b) - d * d
    return d / math.sqrt(var / n)


def n_needed(p1, p2):
    """비짝 z가 1.96이 되는 최소 문항 수 (정확도는 p1, p2)."""
    d = p2 - p1
    return math.ceil((1.96 ** 2) * (p1 * (1 - p1) + p2 * (1 - p2)) / d ** 2)


rows, mismatch = [], []
for tbl, tasks in ((TABLE2, TASKS2), (TABLE3, TASKS3)):
    for model, (cot, sc, diff) in tbl.items():
        for t, a, b, dd in zip(tasks, cot, sc, diff):
            if abs((b - a) - dd) > 0.101:
                mismatch.append((model, t, a, b, dd))
            n = N_VERIFIED.get(t) or N_ASSUMED.get(t)
            if n is None or a in (0.0,) or dd == 0:
                continue
            p1, p2, d = a / 100, b / 100, (b - a) / 100
            rows.append({
                "model": model, "task": t, "cot": a, "sc": b, "gain_pp": round(b - a, 1), "n": n,
                "n_verified": t in N_VERIFIED,
                "z_unpaired": round(z_unpaired(p1, p2, n), 2),
                "z_paired_beta0": round(z_paired(d, n, 0.0), 2),
                "z_paired_beta025": round(z_paired(d, n, 0.25), 2),
                "z_paired_beta05": round(z_paired(d, n, 0.5), 2),
                "n_for_z196_unpaired": n_needed(p1, p2),
                "ci95_halfwidth_sc_pp_normal": round(196 * math.sqrt(p2 * (1 - p2) / n) / 1.0, 2),
            })
OUT["A_gain_arithmetic_mismatch"] = mismatch  # 인쇄된 이득이 두 값의 차와 0.1%p 넘게 다른 칸
OUT["A_rows"] = rows
OUT["A_note"] = ("z는 정규근사. 비짝은 같은 문항이라는 정보를 버려 보수적이다. 짝지음은 고쳐진 문항 중 beta 비율만큼 깨졌다고 가정한 시나리오"
                 "(beta=0은 깨진 문항 없음, 이 값에서 z가 가장 크다). 문항별 결과가 없어 실제 불일치 수는 모른다.")
sig = {k: sum(1 for r in rows if r[k] >= 1.96) for k in ("z_unpaired", "z_paired_beta0", "z_paired_beta025", "z_paired_beta05")}
OUT["A_count_significant"] = {"n_cells": len(rows), **sig}
OUT["A_weak_cells_unpaired"] = [f'{r["model"]} {r["task"]} +{r["gain_pp"]} (n={r["n"]}, z={r["z_unpaired"]}, 짝지음 beta=0.25 z={r["z_paired_beta025"]})'
                                for r in rows if r["z_unpaired"] < 1.96]
OUT["A_headline"] = [r for r in rows if r["model"] == "PaLM-540B" and r["task"] in ("GSM8K", "SVAMP", "AQuA", "StrategyQA", "ARC-c")]

# ----------------------------------------------------------------------------- B. 곡선 읽기
curves_all = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_curves.json")))
TABLE_AT40 = {"PaLM-540B": dict(zip(TASKS2 + TASKS3, TABLE2["PaLM-540B"][1] + TABLE3["PaLM-540B"][1])),
              "LaMDA-137B": dict(zip(TASKS2 + TASKS3, TABLE2["LaMDA-137B"][1] + TABLE3["LaMDA-137B"][1]))}
B, fit_inputs = [], {}
for fig, model in (("fig8_palm540b", "PaLM-540B"), ("fig2_lamda137b", "LaMDA-137B")):
    for task, c in curves_all[fig].items():
        mean = c["mean"]
        gain40 = mean[4] - mean[0]
        frac = [(mean[i] - mean[0]) / gain40 for i in (1, 2, 3)]
        sd = [s if s is not None else 0.0 for s in c["sd_from_errorbar"]]
        B.append({
            "fig": fig, "model": model, "task": task, "greedy": c["greedy"], "m1_sample": mean[0],
            "m1_minus_greedy": round(mean[0] - c["greedy"], 2),
            "m40_read": mean[4], "m40_table": TABLE_AT40[model][task], "read_minus_table": round(mean[4] - TABLE_AT40[model][task], 2),
            "gain_m40_over_m1": round(gain40, 2), "frac_of_gain_at_m5_10_20": [round(f, 2) for f in frac],
            "m40_minus_m20": round(mean[4] - mean[3], 2), "m40_minus_m20_in_sd_m20": round((mean[4] - mean[3]) / sd[3], 2) if sd[3] else None,
            "decreases_after_m5": [round(mean[i + 1] - mean[i], 2) for i in (1, 2, 3) if mean[i + 1] < mean[i]],
            "m5_beats_greedy": mean[1] > c["greedy"],
        })
        fit_inputs[(model, task)] = (mean, sd)
OUT["B_curves"] = B
OUT["B_summary"] = {
    "max_abs_read_minus_table": max(abs(r["read_minus_table"]) for r in B),
    "m1_below_greedy_cells": sum(1 for r in B if r["m1_minus_greedy"] < 0), "n_cells": len(B),
    "median_frac_at_m5": float(np.median([r["frac_of_gain_at_m5_10_20"][0] for r in B])),
    "median_frac_at_m10": float(np.median([r["frac_of_gain_at_m5_10_20"][1] for r in B])),
    "median_frac_at_m20": float(np.median([r["frac_of_gain_at_m5_10_20"][2] for r in B])),
    "m5_beats_greedy_cells": sum(1 for r in B if r["m5_beats_greedy"]),
}

# ----------------------------------------------------------------------------- C. 혼합 모형 맞춤
MS = [1, 5, 10, 20, 40]
grid_ab = np.exp(np.linspace(math.log(0.15), math.log(12), 28))
C = []
for (model, task), (mean, sd) in fit_inputs.items():
    y = np.array(mean) / 100
    best, cand = None, []
    for rho in (0.3, 0.5, 0.8):
        tab = mi.curve_table(MS, "random", rho, 4, 40)
        for a in grid_ab:
            for b in grid_ab:
                x, w = mi.beta_grid(a, b, 40)
                rmse = float(np.sqrt(np.mean((w @ tab - y) ** 2)))
                cand.append((rmse, a, b, rho))
    cand.sort()
    best = cand[0]
    tol = best[0] + 0.005  # 최소 오차에서 0.5%p 이내인 모든 (a, b, rho)
    near = [c for c in cand if c[0] <= tol]
    lims = [mi.mixture_limit(a, b, rho, 4, 200) for _, a, b, rho in near[:400]]
    C.append({"model": model, "task": task, "best_rmse_pp": round(best[0] * 100, 2), "a": round(best[1], 2), "b": round(best[2], 2), "rho": best[3],
              "limit_pp_at_best": round(100 * mi.mixture_limit(best[1], best[2], best[3], 4, 200), 1),
              "limit_range_pp_within_0.5pp_rmse": [round(100 * min(lims), 1), round(100 * max(lims), 1)], "n_near_fits": len(near),
              "m40_obs": mean[4], "gap_limit_minus_m40_at_best": round(100 * mi.mixture_limit(best[1], best[2], best[3], 4, 200) - mean[4], 1)})
OUT["C_mixture_fits"] = C
OUT["C_note"] = ("모형: 문항의 정답 확률 p0 ~ Beta(a, b), 오답 질량의 rho가 한 오답에, 나머지는 4개에 균등. 3개 모수로 5개 점을 맞추므로 "
                 "점근값은 식별되지 않는다(범위로 보고). 문항별 답 분포가 공개되지 않아 모형 가정이다.")

# ----------------------------------------------------------------------------- D. 최소 구현 시연
D = {}
D["limits"] = {"correct_modal_[0.5,0.3,0.2]": mi.majority_limit([0.5, 0.3, 0.2]), "wrong_modal_[0.3,0.5,0.2]": mi.majority_limit([0.3, 0.5, 0.2]),
               "tied_top_[0.4,0.4,0.2]": mi.majority_limit([0.4, 0.4, 0.2])}
ms_dense = [1, 2, 3, 5, 10, 20, 40, 80, 150]
D["curves_by_m"] = {"m": ms_dense}
for name, p in {"correct_modal_[.4,.35,.25]": [0.4, 0.35, 0.25], "correct_modal_[.6,.3,.1]": [0.6, 0.3, 0.1], "wrong_modal_[.3,.45,.25]": [0.3, 0.45, 0.25],
                "wrong_modal_[.4,.45,.15]": [0.4, 0.45, 0.15], "tied_[.4,.4,.2]": [0.4, 0.4, 0.2]}.items():
    D["curves_by_m"][name] = {tie: [round(mi.majority_correct_prob(p, m, tie), 4) for m in ms_dense] for tie in ("pessimistic", "random", "optimistic")} \
        if name.startswith("tied") else [round(mi.majority_correct_prob(p, m), 4) for m in ms_dense]
D["decay_rate_[.6,.3,.1]"] = round(mi.decay_rate([0.6, 0.3, 0.1]), 4)
D["error_vs_bound_[.6,.3,.1]"] = {str(m): [round(1 - mi.majority_correct_prob([0.6, 0.3, 0.1], m, "pessimistic"), 6),
                                          round(mi.error_bound([0.6, 0.3, 0.1], m), 6)] for m in (5, 10, 20, 40)}
easy = [mi.majority_correct_prob([0.9, 0.06, 0.04], m) for m in range(1, 61)]
hard = [mi.majority_correct_prob([0.4, 0.6], m) for m in range(1, 61)]
agg = [0.7 * e + 0.3 * h for e, h in zip(easy, hard)]
D["easy_hard_mixture"] = {"easy_frac": 0.7, "agg_m1_m4_m10_m40_m60": [round(agg[i - 1], 4) for i in (1, 4, 10, 40, 60)], "peak_m": int(np.argmax(agg)) + 1,
                          "peak_value": round(max(agg), 4)}
# 문항 집합 예: GSM8K 곡선(PaLM)에 맞춘 혼합이 예측하는 m별 정확도
g = next(c for c in C if c["model"] == "PaLM-540B" and c["task"] == "GSM8K")
D["gsm8k_palm_fit"] = {"a": g["a"], "b": g["b"], "rho": g["rho"],
                       "pred_by_m": {str(m): round(100 * v, 1) for m, v in zip([1, 2, 5, 10, 20, 40, 80, 150], mi.mixture_curve(g["a"], g["b"], [1, 2, 5, 10, 20, 40, 80, 150], "random", g["rho"], 4, 40))},
                       "limit": g["limit_pp_at_best"]}
# 같은 혼합 모형에서 커버리지(표본 m개 중 하나라도 정답) 대 다수결: 커버리지는 p0 > 0인 문항 전부로 가고 다수결은 정답이 최빈인 문항으로만 간다
xg, wg = mi.beta_grid(g["a"], g["b"], 400)
D["coverage_vs_majority_gsm8k_fit"] = {str(m): {"coverage_pass_at_m": round(100 * float(wg @ (1 - (1 - xg) ** m)), 1),
                                                 "majority": round(100 * float(mi.mixture_curve(g["a"], g["b"], [m], "random", g["rho"], 4, 40)[0]), 1)}
                                       for m in (1, 5, 10, 40, 150)}
# 가중 합산 토이: 문항마다 p0를 Beta에서 뽑은 것을 격자로 근사하고 시드 고정 몬테카를로
x, w = mi.beta_grid(g["a"], g["b"], 12)
agg_sch = {}
for xi, wi in zip(x, w):
    r = mi.simulate_schemes(mi.answer_dist(xi, g["rho"], 4), m=40, n_trials=150, seed=int(xi * 1000))
    for k, v in r.items():
        agg_sch[k] = agg_sch.get(k, 0.0) + wi * v
D["weighted_toy_gsm8k_like_m40"] = {k: round(100 * v, 1) if not k.startswith("ess") else round(v, 1) for k, v in agg_sch.items()}
D["weighted_toy_note"] = ("토큰 길이 N(60, 15), 토큰 평균 로그확률 N(-0.25, 0.03)에 경로별 잡음 10%, 정답과 무관(논문 각주 2의 관측을 가정). "
                          "수치는 표 1과 크기를 맞춘 것이 아니라 규칙 사이의 순서만 본다.")
D["table1_paper_gsm8k_palm"] = {"greedy": 56.5, "avg_unnorm": 56.3, "avg_norm": 22.1, "sum_unnorm": 59.9, "sum_norm": 74.1, "majority": 74.4}
OUT["D_minimal_impl_demo"] = D

# ----------------------------------------------------------------------------- E. 표본 밖 점검
# 다른 논문(Huang et al. 2023, arXiv:2310.01798 표 7, GPT-3.5, GSM8K 1,319문항)의 자기 일관성 3, 6, 9응답 값: 82.5, 85.3, 88.2, 표준 프롬프팅 76.7.
# 모수 둘(a, b; rho=0.5 고정)을 m=1, 3의 두 점에 맞추고 m=6, 9를 예측한다(맞춘 점 밖의 시험).
obs = {1: 76.7, 3: 82.5, 6: 85.3, 9: 88.2}
best = None
for a in np.exp(np.linspace(math.log(0.3), math.log(40), 80)):
    for b in np.exp(np.linspace(math.log(0.1), math.log(20), 80)):
        c = mi.mixture_curve(a, b, [1, 3], "random", 0.5, 4, 40) * 100
        e = (c[0] - 76.7) ** 2 + (c[1] - 82.5) ** 2
        if best is None or e < best[0]:
            best = (e, a, b)
_, a_, b_ = best
pred = mi.mixture_curve(a_, b_, [1, 3, 6, 9], "random", 0.5, 4, 40) * 100
OUT["E_out_of_sample_huang_gsm8k"] = {"fit_on": "m=1 (76.7), m=3 (82.5)", "a": round(a_, 2), "b": round(b_, 2),
                                      "pred_m1_3_6_9": [round(float(v), 1) for v in pred], "obs_m1_3_6_9": [76.7, 82.5, 85.3, 88.2],
                                      "limit": round(100 * mi.mixture_limit(a_, b_, 0.5, 4, 200), 1),
                                      "note": "m=1은 탐욕이 아니라 표준 프롬프팅 값(76.7)이라 정확히는 표본 정확도와 다를 수 있다. n=1,319이므로 1문항=0.08%p, 비짝 SE 약 1.5%p"}
print("E:", OUT["E_out_of_sample_huang_gsm8k"])

# ----------------------------------------------------------------------------- F. 표 2 규모별 이득, 표 7·9 비교
G = {}
sc_gain = {m: dict(zip(TASKS2, TABLE2[m][2])) for m in TABLE2}
G["gain_gt_by_pair"] = {
    "LaMDA>UL2": sum(1 for t in TASKS2 if sc_gain["LaMDA-137B"][t] > sc_gain["UL2-20B"][t]),
    "PaLM>LaMDA": [t for t in TASKS2 if sc_gain["PaLM-540B"][t] > sc_gain["LaMDA-137B"][t]],
    "GPT3_002>GPT3_001": [t for t in TASKS2 if sc_gain["GPT-3 code-davinci-002"][t] > sc_gain["GPT-3 code-davinci-001"][t]],
}
# 표 7 (LaMDA-137B): CoT, 프롬프트 3세트 앙상블, 프롬프트 40순열 앙상블, SC 40경로 (GSM8K, MultiArith, SVAMP, ARC-e, ARC-c)
T7 = {"GSM8K": (17.1, 18.6, 19.2, 27.7, 1319), "MultiArith": (51.8, 57.1, 60.9, 75.7, 600), "SVAMP": (38.9, 42.1, 42.7, 53.3, 1000),
      "ARC-e": (75.3, 76.6, 76.9, 79.3, 2376), "ARC-c": (55.1, 57.0, 57.0, 59.8, 1172)}
G["table7_sc_minus_best_ensemble"] = {t: {"best_ensemble": max(v[1:3]), "sc": v[3], "diff_pp": round(v[3] - max(v[1:3]), 1), "n": v[4],
                                          "z_unpaired": round(z_unpaired(max(v[1:3]) / 100, v[3] / 100, v[4]), 2),
                                          "z_paired_beta025": round(z_paired((v[3] - max(v[1:3])) / 100, v[4], 0.25), 2)} for t, v in T7.items()}
# 표 9 (PaLM GSM8K, 프롬프트 세트 1·2·3): CoT 56.5/54.6/54.0, SC 74.4/72.1/70.4
G["table9_prompt_sets"] = {"sc_range_pp": round(74.4 - 70.4, 1), "gain_range_pp": [16.4, 17.9],
                          "z_unpaired_sc_set1_vs_set3": round(z_unpaired(0.704, 0.744, 1319), 2)}
OUT["F_scale_and_baselines"] = G

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)

print("gain mismatch:", OUT["A_gain_arithmetic_mismatch"])
print("A significant:", OUT["A_count_significant"])
print("weak cells:", *OUT["A_weak_cells_unpaired"], sep="\n  ")
print("headline:")
for r in OUT["A_headline"]:
    print("  ", r["task"], r["gain_pp"], "n", r["n"], "z", r["z_unpaired"], r["z_paired_beta0"], r["z_paired_beta025"], r["z_paired_beta05"])
print("B summary:", OUT["B_summary"])
for r in B:
    print(" ", r["model"], r["task"], "greedy", r["greedy"], "m1", r["m1_sample"], "m40", r["m40_read"], "tab", r["m40_table"], "frac", r["frac_of_gain_at_m5_10_20"], "dec", r["decreases_after_m5"])
for r in C:
    print(" fit", r["model"], r["task"], r["best_rmse_pp"], r["a"], r["b"], r["rho"], r["limit_pp_at_best"], r["limit_range_pp_within_0.5pp_rmse"], "m40", r["m40_obs"])
print(json.dumps(D, ensure_ascii=False, indent=1))

print("F:", json.dumps(OUT["F_scale_and_baselines"], ensure_ascii=False))
