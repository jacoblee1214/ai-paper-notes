"""LLM-Modulo 논문(arXiv:2402.01817v3)이 인용하거나 보고한 표의 값을 다시 계산한다.

원 논문의 표·문항 수는 arXiv에서 받은 선행 논문 원문(Valmeekam 2305.15771, 2310.08118, Stechly 2402.08115,
Gundawar 2405.20625, TravelPlanner 2402.01622, Valmeekam 2409.13373, 2410.02162)에서 옮겨 적었다.
모델 호출, 실험 실행은 없다. 표준 라이브러리만 쓴다.

실행: cd analysis && python3 -I recompute_tables.py   -> recompute_results.json
"""
import json
from math import comb, log, sqrt


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def binom_two_sided(k, n):
    """H0: p = 0.5, 정확 양측 p (McNemar 정확 검정에 쓴다)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def fisher(a, n1, b, n2):
    """2x2 Fisher 정확 양측 p. 첫 집단 a/n1, 둘째 집단 b/n2 (짝지음 없음)."""
    k, n = a + b, n1 + n2
    lo, hi = max(0, k - n2), min(k, n1)
    denom = comb(n, k)
    pobs = comb(n1, a) * comb(n2, b) / denom
    return sum(comb(n1, i) * comb(n2, k - i) / denom for i in range(lo, hi + 1)
               if comb(n1, i) * comb(n2, k - i) / denom <= pobs * (1 + 1e-9))


R = {}

# --------------------------------------------------------------------------------------------
# 1. 논문 표 1 (v3): 개수, 퍼센트 재계산, 선행 논문 표와의 일치
# --------------------------------------------------------------------------------------------
# (정답 수, 문항 수, 논문이 인쇄한 퍼센트)
T1 = {
    "GPT-4o":       {"BW one": (170, 600, 28.33), "BW zero": (213, 600, 35.5), "Mystery one": (5, 600, 0.83), "Mystery zero": (0, 600, 0.0)},
    "GPT-4-Turbo":  {"BW one": (138, 600, 23.0), "BW zero": (241, 600, 40.1), "Mystery one": (5, 600, 0.83), "Mystery zero": (1, 600, 0.16)},
    "Claude-3-Opus": {"BW one": (289, 600, 48.17), "BW zero": (356, 600, 59.3), "Mystery one": (8, 600, 1.3), "Mystery zero": (0, 600, 0.0)},
    "LLaMA-3 70B":  {"BW one": (76, 600, 12.6), "BW zero": (205, 600, 34.16), "Mystery one": (15, 600, 2.5), "Mystery zero": (0, 600, 0.0)},
    "Gemini Pro":   {"BW one": (68, 600, 11.3), "BW zero": (3, 600, 0.5), "Mystery one": (2, 500, 0.4), "Mystery zero": (0, 500, 0.0)},
    "GPT-4":        {"BW one": (206, 600, 34.3), "BW zero": (210, 600, 34.6), "Mystery one": (26, 600, 4.3), "Mystery zero": (1, 600, 0.16)},
}
# Valmeekam 외 2409.13373 표 1에서 옮긴 같은 모델의 개수 (Claude 3 Opus, GPT-4o, GPT-4, GPT-4 Turbo, LLaMA 3 70B, Gemini 1 Pro)
T1_PRIOR_2409 = {
    "GPT-4o":       {"BW one": 170, "BW zero": 213, "Mystery one": 5, "Mystery zero": 0},
    "GPT-4-Turbo":  {"BW one": 138, "BW zero": 241, "Mystery one": 5, "Mystery zero": 1},
    "Claude-3-Opus": {"BW one": 289, "BW zero": 356, "Mystery one": 8, "Mystery zero": 0},
    "LLaMA-3 70B":  {"BW one": 76, "BW zero": 205, "Mystery one": 15, "Mystery zero": 0},
    "Gemini Pro":   {"BW one": 68, "BW zero": 3, "Mystery one": 2, "Mystery zero": 0},
    "GPT-4":        {"BW one": 206, "BW zero": 210, "Mystery one": 26, "Mystery zero": 1},
}
cells, pct_diff, mismatch_prior = [], [], []
for model, d in T1.items():
    for cond, (k, n, printed) in d.items():
        calc = 100 * k / n
        cells.append({"model": model, "cond": cond, "k": k, "n": n, "printed_pct": printed,
                      "recomputed_pct": round(calc, 2), "wilson95": wilson(k, n)})
        pct_diff.append(abs(calc - printed))
        if T1_PRIOR_2409[model][cond] != k:
            mismatch_prior.append((model, cond))
R["table1_v3"] = {
    "cells": cells,
    "max_abs_diff_printed_vs_recomputed_pct_points": round(max(pct_diff), 3),
    "cells_differing_by_more_than_0.05pp": [(c["model"], c["cond"], c["printed_pct"], c["recomputed_pct"])
                                           for c in cells if abs(c["printed_pct"] - c["recomputed_pct"]) > 0.05],
    "mismatch_vs_2409.13373_table1": mismatch_prior,
    "note": "Gemini Pro Mystery 두 칸의 문항 수가 500(다른 칸은 600). 두 논문 모두 같은 값(2/500, 0/500).",
    "pooled": {
        "BW_best": "Claude-3-Opus zero-shot 356/600 = 59.3 pct (Wilson %s)" % wilson(356, 600),
        "Mystery_max": "GPT-4 one-shot 26/600 = 4.3 pct (Wilson %s)" % wilson(26, 600),
    },
}
# 같은 6개 모델의 Mystery 평균과 BW 평균(모델 단순 평균)
bw_one = [T1[m]["BW one"][0] / T1[m]["BW one"][1] for m in T1]
bw_zero = [T1[m]["BW zero"][0] / T1[m]["BW zero"][1] for m in T1]
my_one = [T1[m]["Mystery one"][0] / T1[m]["Mystery one"][1] for m in T1]
R["table1_v3"]["model_mean_pct"] = {
    "BW one-shot": round(100 * sum(bw_one) / 6, 1), "BW zero-shot": round(100 * sum(bw_zero) / 6, 1),
    "Mystery one-shot": round(100 * sum(my_one) / 6, 2),
}

# --------------------------------------------------------------------------------------------
# 2. "GPT-4 평균 약 12%" (2305.15771 초록·본문, v3 Sec 2.1이 그대로 인용)
# --------------------------------------------------------------------------------------------
G4 = {"BW one": (206, 600), "BW zero": (210, 600), "BW CoT": (214, 600), "Logistics one": (28, 200),
      "Logistics zero": (15, 200), "Mystery one": (26, 600)}
rates = {k: 100 * a / b for k, (a, b) in G4.items()}
one_shot_3 = [rates["BW one"], rates["Logistics one"], rates["Mystery one"]]
zero_shot_pool = [rates["BW zero"], rates["Logistics zero"]]
R["avg12"] = {
    "gpt4_cells_pct": {k: round(v, 1) for k, v in rates.items()},
    "mean_one_shot_3_domains": round(sum(one_shot_3) / 3, 1),
    "instance_weighted_one_shot": round(100 * (206 + 28 + 26) / (600 + 200 + 600), 1),
    "mean_all_6_cells": round(sum(rates.values()) / 6, 1),
    "mean_zero_shot_BW_Log_and_Mystery_one": round((rates["BW zero"] + rates["Logistics zero"] + rates["Mystery one"]) / 3, 1),
    "claimed": 12.0,
    "verdict": "표 1의 GPT-4 칸 어느 평균으로도 약 12%가 나오지 않는다(14–22%). 약 12%의 계산식은 원 논문에도 없다.",
}

# --------------------------------------------------------------------------------------------
# 3. 검증기 되먹임 표 (2305.15771 표 4, 실패한 50문항 부분집합) -> 모집단 환산
# --------------------------------------------------------------------------------------------
bp = {
    "Blocksworld": {"one_shot": (206, 600), "backprompt": (41, 50), "avg_rounds": 3.68},
    "Logistics": {"one_shot": (28, 200), "backprompt": (35, 50), "avg_rounds": 3.31},
    "Mystery BW": {"one_shot": (26, 600), "backprompt": (5, 50), "avg_rounds": 7.0},
}
rows = {}
for dom, d in bp.items():
    (k1, n1), (k2, n2) = d["one_shot"], d["backprompt"]
    q = k1 / n1
    s = k2 / n2
    pop = q + (1 - q) * s
    lo, hi = wilson(k2, n2)
    # 구간 끝점도 같은 식으로 환산
    pop_lo = q + (1 - q) * lo / 100
    pop_hi = q + (1 - q) * hi / 100
    # 한 라운드 성공확률이 모든 문항에서 q로 같다고 가정한 15라운드 누적(iid) 예측
    iid15 = 1 - (1 - q) ** 15
    rows[dom] = {
        "one_shot_pct": round(100 * q, 1),
        "failed_subset_success_pct": round(100 * s, 1), "failed_subset_wilson95": [lo, hi],
        "population_estimate_pct": round(100 * pop, 1),
        "population_estimate_range_pct": [round(100 * pop_lo, 1), round(100 * pop_hi, 1)],
        "iid_15_rounds_prediction_pct": round(100 * iid15, 1),
    }
R["backprompt_VAL_2305.15771_table4"] = rows
R["backprompt_VAL_2305.15771_table4"]["note"] = (
    "논문(v3) Sec 4의 82%, 70%, 10%는 한 번 시도에서 실패한 50문항에서의 성공률이다. 전체 문항 기준으로 환산하면 BW 약 88%, "
    "Logistics 약 74%, Mystery 약 14%. iid 가정(모든 문항이 라운드마다 같은 q)의 예측은 관측보다 훨씬 높아 문항 이질성이 크다.")

# --------------------------------------------------------------------------------------------
# 4. 자기 비판 (2310.08118 표 1·2, Blocksworld 100문항, GPT-4, 온도 0)
# --------------------------------------------------------------------------------------------
# McNemar: LLM+LLM 55 대 단독 40 (짝 정보 없음) -> b - c = 15, 가능한 불일치 쌍 범위의 p
ps = []
for c in range(0, 41):
    b = c + 15
    if b <= 60 and b + c <= 100:
        ps.append((b + c, binom_two_sided(c, b + c)))
R["self_critique_2310.08118"] = {
    "acc": {"LLM+LLM": 55, "LLM+VAL": 88, "generator_only": 40, "n": 100},
    "wilson95": {"LLM+LLM": wilson(55, 100), "generator_only": wilson(40, 100), "LLM+VAL": wilson(88, 100)},
    "unpaired_fisher_p_55_vs_40": round(fisher(55, 100, 40, 100), 4),
    "mcnemar_p_range_for_b_minus_c_15": {"min": min(p for _, p in ps), "max": max(p for _, p in ps),
                                         "p_at_discordant_20": next(p for d, p in ps if d == 25)},
    "unpaired_fisher_p_88_vs_55": round(fisher(88, 100, 55, 100), 8),
}
tp, fp, tn, fn = 54, 38, 7, 1
R["self_critique_2310.08118"]["verifier_confusion"] = {
    "counts": {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": tp + fp + tn + fn},
    "ground_truth_valid": tp + fn, "ground_truth_invalid": fp + tn,
    "accuracy": 100 * (tp + tn) / 100, "FPR": [fp, fp + tn, round(100 * fp / (fp + tn), 1), wilson(fp, fp + tn)],
    "TPR": [tp, tp + fn, round(100 * tp / (tp + fn), 1)],
    "accepted_total": tp + fp,
    "P_invalid_given_accepted_pct": round(100 * fp / (tp + fp), 1), "wilson95": wilson(fp, tp + fp),
    "precision_of_accept_pct": round(100 * tp / (tp + fp), 1),
    "youden_J": round(tp / (tp + fn) + tn / (tn + fp) - 1, 3),
    "always_accept_accuracy_pct": 55.0, "always_reject_accuracy_pct": 45.0,
    "final_correct_check": "TP + FN = %d = 'LLM+LLM 55/100'" % (tp + fn),
}

# --------------------------------------------------------------------------------------------
# 5. Stechly 외 (2402.08115) 표 1·2: 검증기 판별력과 되먹임 내용
# --------------------------------------------------------------------------------------------
S2 = {  # 도메인: (정확도 개수, 정확도 분모, FP, 음성 분모, FN, 양성 분모)
    "Game of 24": (3567, 4100, 320, 3071, 213, 1029),
    "Graph Coloring": (362, 500, 25, 382, 113, 118),
    "Blocksworld": (359, 500, 64, 345, 24, 155),
    "Mystery Blocksworld": (398, 500, 2, 397, 100, 103),
}
s2rows = {}
for dom, (ac, an, fp_, neg, fn_, pos) in S2.items():
    tn_ = neg - fp_
    tp_ = pos - fn_
    implied_acc = tp_ + tn_
    s2rows[dom] = {
        "printed_accuracy": [ac, an, round(100 * ac / an, 1)],
        "implied_accuracy_from_FPR_FNR_counts": [implied_acc, an, round(100 * implied_acc / an, 1)],
        "consistent": implied_acc == ac,
        "FPR_pct": round(100 * fp_ / neg, 2), "FNR_pct": round(100 * fn_ / pos, 2),
        "youden_J": round(tp_ / pos + tn_ / neg - 1, 3),
        "always_reject_accuracy_pct": round(100 * neg / an, 1), "always_accept_accuracy_pct": round(100 * pos / an, 1),
    }
R["verifier_discrimination_2402.08115_table2"] = s2rows
S1 = {  # Stechly 표 1 (100문항): 단독, LLM+LLM, 이진 되먹임, 첫 오류, 전체 오류, 샘플링 k=15, k=25, 자기 일관성
    "Game of 24": (5, 3, 36, 38, None, 28, 42, 6),
    "Graph Coloring": (16, 2, 38, 37, 34, 40, 44, 14),
    "Blocksworld": (40, 55, 60, 87, 83, 68, 72, 42),
    "Mystery Blocksworld": (4, 0, 10, 8, 6, 9, 14, 4),
}
s1 = {}
for dom, (sp, ll, bf, fef, aef, k15, k25, sc) in S1.items():
    s1[dom] = {
        "standard": sp, "LLM+LLM": ll, "binary_feedback": bf, "first_error_feedback": fef, "sampling_k25_no_critique": k25,
        "fisher_p_first_error_vs_sampling_k25": round(fisher(fef, 100, k25, 100), 4),
        "fisher_p_binary_vs_sampling_k15": round(fisher(bf, 100, k15, 100), 4),
        "fisher_p_LLM_vs_standard": round(fisher(ll, 100, sp, 100), 4),
    }
R["feedback_content_2402.08115_table1"] = s1

# --------------------------------------------------------------------------------------------
# 6. 건전성 식 (v3에는 식이 없다. 우리가 세운 단순 모형)
# --------------------------------------------------------------------------------------------
def modulo(q, alpha, beta, K):
    """후보마다 독립인 모형. q: 후보가 진짜 정답일 확률, alpha: 오답 후보를 비판자가 통과시킬 확률(거짓 수락),
    beta: 정답 후보를 비판자가 막을 확률(거짓 기각). 첫 수락 후보를 내놓고, K번 안에 없으면 실패(None)."""
    a = q * (1 - beta)
    w = (1 - q) * alpha
    stop = a + w
    p_out = 1 - (1 - stop) ** K
    prec = a / stop if stop > 0 else float("nan")
    return {"P_output": round(p_out, 4), "P_correct_and_output": round(p_out * prec, 4),
            "P_wrong_and_output": round(p_out * (1 - prec), 4), "P_wrong_given_output": round(1 - prec, 4)}


grid = []
for alpha in (0.0, 0.01, 0.05, 0.2, 0.844):
    for q in (0.05, 0.343):
        for K in (1, 15, 50):
            grid.append({"alpha": alpha, "beta": 0.0, "q": q, "K": K, **modulo(q, alpha, 0.0, K)})
# 생성기가 아예 못 푸는 문항(q = 0)에서 거짓 수락률 alpha의 비판자: 상한 K가 클수록 틀린 후보가 통과할 기회가 늘어난다
unsolvable = []
for alpha in (0.01, 0.05, 0.2):
    for K in (1, 5, 15, 50):
        unsolvable.append({"alpha": alpha, "K": K, "P_wrong_output": round(1 - (1 - alpha) ** K, 4)})

R["soundness_model"] = {
    "formulas": {
        "per_round_accept_correct": "a = q (1 - beta)",
        "per_round_accept_wrong": "w = (1 - q) alpha",
        "P_output_within_K": "1 - (1 - a - w)^K",
        "P_wrong_given_output": "w / (a + w)   (K와 무관)",
        "K_for_coverage_c": "ln(1 - c) / ln(1 - a - w)",
    },
    "grid_beta0": grid,
    "unsolvable_instance_q0_wrong_output": unsolvable,
    "alpha_0_is_sound": all(g["P_wrong_and_output"] == 0 for g in grid if g["alpha"] == 0.0),
    "K_for_90pct_coverage_q0.343_alpha0": round(log(0.1) / log(1 - 0.343), 1),
    "K_for_90pct_coverage_q0.043_alpha0": round(log(0.1) / log(1 - 0.043), 1),
    "empirical_P_wrong_given_accepted_LLM_verifier_BW": R["self_critique_2310.08118"]["verifier_confusion"]["P_invalid_given_accepted_pct"],
}

# --------------------------------------------------------------------------------------------
# 7. 여행 계획 사례 (Gundawar 2405.20625 표 1, 검증 180문항; TravelPlanner 2402.01622 표 3)
# --------------------------------------------------------------------------------------------
N = 180
TP = {"GPT-4-Turbo direct": 8, "GPT-4-Turbo LLM-Modulo All": 37, "GPT-3.5 direct": 0, "GPT-3.5 CoT": 0,
      "GPT-3.5 ReAct": 1, "GPT-3.5 Reflexion": 0, "GPT-3.5 LLM-Modulo All": 9, "GPT-3.5 Modulo Common": 5,
      "GPT-3.5 Modulo Hard": 3, "GPT-3.5 Modulo Json": 2}
printed = {"GPT-4-Turbo direct": 4.4, "GPT-4-Turbo LLM-Modulo All": 20.6, "GPT-3.5 direct": 0.0, "GPT-3.5 CoT": 0.0,
           "GPT-3.5 ReAct": 0.6, "GPT-3.5 Reflexion": 0.0, "GPT-3.5 LLM-Modulo All": 5.0, "GPT-3.5 Modulo Common": 2.8,
           "GPT-3.5 Modulo Hard": 1.6, "GPT-3.5 Modulo Json": 1.1}
trav = {k: {"count_of_180": v, "recomputed_pct": round(100 * v / N, 2), "printed_pct": printed[k], "wilson95": wilson(v, N)}
        for k, v in TP.items()}
R["travel_planning"] = {
    "cells": trav,
    "ratio_gpt4turbo_modulo_over_direct": round(37 / 8, 2),
    "fisher_p_37_vs_8_unpaired": fisher(37, 180, 8, 180),
    "fisher_p_gpt35_modulo_9_vs_react_1": round(fisher(9, 180, 1, 180), 4),
    "fisher_p_gpt35_modulo_9_vs_direct_0": round(fisher(9, 180, 0, 180), 4),
    "ratio_if_baseline_0.7_test_set": round(5.0 / 0.7, 1),
    "claimed_ratio_in_paper": "6x",
    "note": ("논문 Sec 4: GPT-3.5-Turbo 최선 전략 0.7%는 TravelPlanner 시험 세트 1,000문항 ReAct 값이고(2402.01622 표 3), "
             "LLM-Modulo는 검증 세트 180문항에서 돌렸다. 검증 세트의 최선 GPT-3.5 기준선은 ReAct 0.6%(1/180). "
             "'6x'는 이 표들로 재현되지 않는다: GPT-4-Turbo 37/8 = 4.6배, GPT-3.5는 0에서 5.0%(분모 0이라 배수 정의 불가)."),
    "printed_1.6pct_vs_3_of_180": "3/180 = 1.67%(1.7로 반올림), 표는 1.6",
}

# --------------------------------------------------------------------------------------------
# 8. 이후 추론 모델 (Valmeekam 2409.13373, 2410.02162)
# --------------------------------------------------------------------------------------------
o1 = {
    "o1-preview BW 3-5 blocks zero-shot": (587, 600), "o1-mini BW zero-shot": (340, 600),
    "o1-preview Mystery one-shot": (247, 600), "o1-preview Mystery zero-shot": (317, 600),
    "o1-mini Mystery zero-shot": (115, 600), "o1-preview Randomized Mystery zero-shot": (224, 600),
    "o1-preview BW hard (20-40 steps)": (26, 110),
}
printed_o1 = {"o1-preview BW 3-5 blocks zero-shot": 97.8, "o1-mini BW zero-shot": 56.6, "o1-preview Mystery one-shot": 41.6,
              "o1-preview Mystery zero-shot": 52.8, "o1-mini Mystery zero-shot": 19.1,
              "o1-preview Randomized Mystery zero-shot": 37.3, "o1-preview BW hard (20-40 steps)": 23.63}
R["reasoning_models"] = {
    k: {"k": a, "n": b, "recomputed_pct": round(100 * a / b, 2), "printed_pct": printed_o1[k], "wilson95": wilson(a, b)}
    for k, (a, b) in o1.items()
}
LR = {  # 2410.02162 표 5: (직접 %, LRM-Modulo %, n)
    "Blocksworld hard (n=110) o1-preview": (23.65, 98.2, 110), "Sokoban (n=55) o1-preview": (12.7, 43.6, 55),
    "Graph coloring hard (n=50) o1-preview": (64, 94, 50), "Travel planning (n=180) o1-preview": (10, 65, 180),
    "Travel planning (n=180) o1-mini": (1.67, 41.11, 180), "Trip planning (n=200) o1-preview": (4, 15.5, 200),
}
lr = {}
for k, (d, m, n) in LR.items():
    kd, km = round(d * n / 100), round(m * n / 100)
    lr[k] = {"direct_count": kd, "modulo_count": km, "direct_recomputed_pct": round(100 * kd / n, 2),
             "modulo_recomputed_pct": round(100 * km / n, 2), "printed": [d, m],
             "wilson95_modulo": wilson(km, n), "fisher_p_unpaired": fisher(km, n, kd, n)}
R["lrm_modulo_2410.02162_table5"] = lr
R["o1_unsolvable_2409.13373_table3"] = {
    "BW": {"explicit_unsolvable": 27, "empty_plan": 19, "full_plan": 54, "sum": 27 + 19 + 54},
    "Randomized Mystery": {"explicit_unsolvable": 16, "empty_plan": 5, "full_plan": 79, "sum": 16 + 5 + 79},
}

with open("recompute_results.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)

# 요약 출력
print("table1 max |printed - recomputed| pp:", R["table1_v3"]["max_abs_diff_printed_vs_recomputed_pct_points"])
print("table1 differing >0.05:", R["table1_v3"]["cells_differing_by_more_than_0.05pp"])
print("table1 vs 2409:", R["table1_v3"]["mismatch_vs_2409.13373_table1"])
print("avg12:", R["avg12"])
for k, v in R["backprompt_VAL_2305.15771_table4"].items():
    if k != "note":
        print(k, v)
sc = R["self_critique_2310.08118"]
print({k: sc[k] for k in ("unpaired_fisher_p_55_vs_40", "mcnemar_p_range_for_b_minus_c_15", "unpaired_fisher_p_88_vs_55")})
print(sc["verifier_confusion"])
for k, v in s2rows.items():
    print(k, v["consistent"], v["printed_accuracy"], v["implied_accuracy_from_FPR_FNR_counts"], v["youden_J"],
          v["always_reject_accuracy_pct"])
for k, v in s1.items():
    print(k, v)
print(R["soundness_model"]["unsolvable_instance_q0_wrong_output"])
print({k: R["soundness_model"][k] for k in ("alpha_0_is_sound", "K_for_90pct_coverage_q0.343_alpha0", "K_for_90pct_coverage_q0.043_alpha0")})
tv = R["travel_planning"]
print(tv["ratio_gpt4turbo_modulo_over_direct"], tv["fisher_p_37_vs_8_unpaired"], tv["fisher_p_gpt35_modulo_9_vs_react_1"],
      tv["fisher_p_gpt35_modulo_9_vs_direct_0"], tv["ratio_if_baseline_0.7_test_set"])
for k, v in R["reasoning_models"].items():
    print(k, v["recomputed_pct"], v["printed_pct"])
for k, v in lr.items():
    print(k, v["direct_recomputed_pct"], v["modulo_recomputed_pct"], v["printed"], v["fisher_p_unpaired"])
