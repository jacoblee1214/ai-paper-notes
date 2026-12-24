"""Escaping the Cognitive Well (arXiv:2602.16793 v2) 인쇄된 표 재계산과 공개 결과 파일 재계산.
입력: 논문 표·본문에서 옮긴 값(이 파일의 상수)과 analysis/release_run_extract.json(저자 공개 결과에서 뽑은 점수·토큰).
모델 호출, 학습, 합성 표집(몬테카를로)은 없다. 부트스트랩은 공개된 30개 문항 점수의 재표집뿐이다(고정 시드).
실행: 논문 폴더에서  OMP_NUM_THREADS=1 python3 -I analysis/recompute.py  -> analysis/recompute_results.json
(numpy, scipy 필요)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def clopper(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return [round(100 * lo, 1), round(100 * hi, 1)]


# ---------------------------------------------------------------- 1. 비용 표 (표 10, 그림 2)
T10 = {  # 표 10, PB-Adv 30문항 총비용(USD)
    "2.5 Pro": (607.60, 618.88, 1226.48),
    "3.0 Pro": (428.16, 505.48, 933.64),
    "3.0 Flash": (93.60, 89.86, 183.46),
}
F2 = {  # 그림 2 라벨: (점수%, 문항당 비용), 단일은 한 번 실행, Combined는 두 번 실행+판정
    "2.5 Pro single": (49.8, 20.44), "2.5 Pro combined": (55.2, 40.87),
    "3.0 Pro single": (57.9, 15.56), "3.0 Pro combined": (64.8, 31.12),
    "3.0 Flash single": (52.6, 3.06),
    "3.1 Pro": (91.4, 9.40), "Opus 4.6": (85.7, 34.00), "DeepSeek V3.2": (66.7, 1.13),
    "Huang-Yang": (44.3, 371.00),
}
cost = {}
for m, (r1, r2, comb) in T10.items():
    cost[m] = {"run1_per_q": round(r1 / 30, 2), "run2_per_q": round(r2 / 30, 2),
               "mean_single_per_q": round((r1 + r2) / 60, 2), "combined_per_q": round(comb / 30, 2),
               "combined_equals_sum": abs(r1 + r2 - comb) < 0.01}
R["cost_table10"] = cost
R["cost_vs_fig2"] = {
    "2.5 Pro": [cost["2.5 Pro"]["mean_single_per_q"], 20.44, cost["2.5 Pro"]["combined_per_q"], 40.87],
    "3.0 Pro": [cost["3.0 Pro"]["mean_single_per_q"], 15.56, cost["3.0 Pro"]["combined_per_q"], 31.12],
    "3.0 Flash": [cost["3.0 Flash"]["mean_single_per_q"], 3.06, cost["3.0 Flash"]["combined_per_q"], 6.12],
}
R["table10_has_3p1_pro_opus_deepseek_rows"] = False

# 경쟁 방법 비용 추정식 (부록 C.3)
hy_max = 32000 * 30 * 2 * 100 * 10 / 1e6
ds_calls = 16 * 64 * 64
ds_tokens = ds_calls * 128_000
R["competitor_cost"] = {
    "huang_yang_max_usd_per_q": hy_max,                       # 1920
    "huang_yang_paper_extrapolated": 372, "huang_yang_fig2": 371,
    "deepseek_v2_calls_lower_bound": ds_calls,                # 65,536
    "deepseek_v2_tokens_if_all_calls_use_128K": ds_tokens,    # 8.39e9
    "deepseek_v2_implied_price_per_Mtok_for_3000usd_at_8e9": 3000 / 8000,
    "saving_vs_HY_3.0pro_combined_pct": round(100 * (1 - 31.12 / 371), 1),
    "saving_vs_HY_2.5pro_combined_pct": round(100 * (1 - 40.87 / 371), 1),
    "saving_vs_HY_3.1pro_pct": round(100 * (1 - 9.40 / 371), 1),
    "ratio_HY_over_ours_2.5pro_single": round(371 / 20.44, 1),
}

# ---------------------------------------------------------------- 2. 점수는 210점 중 몇 점인가
SCORES = {
    "abstract 3.1 Pro (전문가?)": 87.6, "fig2 3.1 Pro": 91.4, "Opus 4.6 ours": 85.7, "DeepSeek ours": 66.7,
    "Opus base": 23.8, "DeepSeek base": 15.2, "noconj 2.5 Pro": 34.3, "ablation full 2.5 Pro": 55.0,
    "Flash L=1": 52.4, "Flash L=3": 58.1, "Flash L=6": 47.6, "Flash K=2": 59.6, "Flash K=8": 60.5,
    "Flash single (fig2)": 52.6, "3.0 Pro single": 57.9, "3.0 Pro combined": 64.8, "2.5 Pro single": 49.8,
    "2.5 Pro combined": 55.2, "HY fig2": 44.3,
}
pts = {}
for k, v in SCORES.items():
    x = v * 2.1
    nr = round(x)
    pts[k] = {"pct": v, "x_210": round(x, 2), "nearest_int": nr, "int_pct": round(nr / 2.1, 2),
              "integer_consistent": abs(round(nr / 2.1, 1) - v) < 0.051}
R["scores_as_points_of_210"] = pts

# ---------------------------------------------------------------- 3. Flash 10회 실행 (부록 B.3)와 스윕, 공개 실행
lo, hi, n = 49.1, 56.1, 10
mean = (lo + hi) / 2
tcrit = stats.t.ppf(0.975, n - 1)
se = (hi - lo) / 2 / tcrit
sd = se * math.sqrt(n)
pi_half = tcrit * sd * math.sqrt(1 + 1 / n)
R["flash_10trials"] = {
    "ci95": [lo, hi], "mean": mean, "t_crit": round(tcrit, 3), "se_pp": round(se, 2), "sd_pp": round(sd, 2),
    "pred_interval95_single_run": [round(mean - pi_half, 1), round(mean + pi_half, 1)],
    "note": "점수는 30문항 평균이라 이 SD는 증명 표집과 채점 표집의 합(실행 단위)이다. 문항 집합 표집 오차는 들어 있지 않다.",
}
sweep = {"L=1,K=4": 52.4, "L=3,K=4": 58.1, "L=6,K=4": 47.6, "L=3,K=2": 59.6, "L=3,K=8": 60.5}
R["flash_sweep_z_vs_10trial_mean"] = {k: round((v - mean) / sd, 2) for k, v in sweep.items()}
R["flash_sweep_max_minus_min"] = {"depth": round(58.1 - 47.6, 1), "width": round(60.5 - 58.1, 1),
                                  "z_diff_two_single_runs_depth": round((58.1 - 47.6) / (sd * math.sqrt(2)), 2)}
R["flash_L3K4_vs_fig2"] = {"sweep_58.1_minus_mean": round(58.1 - mean, 1), "z": round((58.1 - mean) / sd, 2)}

# ---------------------------------------------------------------- 4. 저자 공개 Flash 실행 (release_results)
ex = json.loads((HERE / "release_run_extract.json").read_text())
P = ex["problems"]
pts_list = [p["points"] for p in P]
tot = sum(pts_list)
mean_pts = tot / 30
rel_pct = 100 * tot / 210
rng = np.random.default_rng(20261224)
idx = rng.integers(0, 30, size=(10000, 30))
boot = np.array(pts_list)[idx].mean(axis=1) / 7 * 100
R["release_run"] = {
    "total_points": tot, "mean_points": mean_pts, "pct_of_210": round(rel_pct, 2),
    "points_histogram": {str(k): pts_list.count(k) for k in sorted(set(pts_list))},
    "pass_ge6": sum(1 for x in pts_list if x >= 6),
    "pass_ge6_clopper": clopper(sum(1 for x in pts_list if x >= 6), 30),
    "full7": sum(1 for x in pts_list if x == 7), "full7_clopper": clopper(sum(1 for x in pts_list if x == 7), 30),
    "bootstrap_problem_level_95": [round(float(np.percentile(boot, 2.5)), 1), round(float(np.percentile(boot, 97.5)), 1)],
    "bootstrap_seed": 20261224, "bootstrap_B": 10000,
    "z_vs_flash_10trial_mean": round((rel_pct - mean) / sd, 2),
    "outside_prediction_interval": bool(rel_pct > mean + pi_half),
    "minus_sweep_L3K4_58.1": round(rel_pct - 58.1, 1),
    "z_vs_sweep_L3K4": round((rel_pct - 58.1) / sd, 2),
    "bimodal_share_0_1_2_6_7": sum(1 for x in pts_list if x in (0, 1, 2, 6, 7)) / 30,
}

# 내부 채점기 수락 대 외부 자동 채점기
perfect = [p for p in P if p["internal_perfect_3of3"]]
perfect_ids = [p["id"] for p in perfect]
extra_hi = []  # 후속 강화 단계에서 평균 6 이상으로 고른 풀이
for p in P:
    if p["internal_perfect_3of3"]:
        continue
    if p["post_enh_enhanced"] and p["post_enh_used"] == "ENHANCED":
        m = np.mean(p["post_enh_enhanced"])
        if m >= 6:
            extra_hi.append((p["id"], round(float(m), 2)))
hi_ids = perfect_ids + [i for i, _ in extra_hi]
by_id = {p["id"]: p for p in P}
fp_perfect = [i for i in perfect_ids if by_id[i]["points"] <= 2]
fp_hi = [i for i in hi_ids if by_id[i]["points"] <= 2]
R["internal_vs_external"] = {
    "internal_perfect_3of3_n": len(perfect_ids), "internal_perfect_ids": perfect_ids,
    "external_ge6_among_perfect": sum(1 for i in perfect_ids if by_id[i]["points"] >= 6),
    "false_accept_ids_perfect": fp_perfect,
    "false_accept_rate_perfect": round(len(fp_perfect) / len(perfect_ids), 3),
    "false_accept_wilson95_perfect": wilson(len(fp_perfect), len(perfect_ids)),
    "internal_mean_ge6_n": len(hi_ids), "extra_from_post_enhancement": extra_hi,
    "external_ge6_among_hi": sum(1 for i in hi_ids if by_id[i]["points"] >= 6),
    "false_accept_ids_hi": fp_hi, "false_accept_rate_hi": round(len(fp_hi) / len(hi_ids), 3),
    "false_accept_wilson95_hi": wilson(len(fp_hi), len(hi_ids)),
    "mean_5.33_but_external_0": [i for i in (6, 23)],
    "external_ge6_not_internally_high": [p["id"] for p in P if p["points"] >= 6 and p["id"] not in hi_ids],
    "false_accepts_within_ge6_claim": "내부 수락 22개 중 외부 0-1점이 5개",
}
# 토큰과 비용 (단가는 가정. 논문과 이 저장소 어디에도 단가가 없다)
tk = {"prompt": sum(p["prompt_tokens"] for p in P), "output": sum(p["output_tokens"] for p in P),
      "thinking": sum(p["thinking_tokens"] for p in P), "cached": sum(p["cached_tokens"] for p in P)}
PRICE = {"input_per_M": 0.50, "output_per_M": 3.00, "cached_per_M": 0.05}  # 가정(미확인): Gemini 3 Flash 공개 단가
usd = ((tk["prompt"] - tk["cached"]) * PRICE["input_per_M"] + tk["cached"] * PRICE["cached_per_M"]
       + (tk["output"] + tk["thinking"]) * PRICE["output_per_M"]) / 1e6
per_prob = []
for p in P:
    u = ((p["prompt_tokens"] - p["cached_tokens"]) * PRICE["input_per_M"] + p["cached_tokens"] * PRICE["cached_per_M"]
         + (p["output_tokens"] + p["thinking_tokens"]) * PRICE["output_per_M"]) / 1e6
    per_prob.append(u)
srt = sorted(per_prob, reverse=True)
R["release_cost"] = {
    "tokens": tk, "assumed_price_usd_per_Mtok": PRICE,
    "usage_blocks_vs_api_calls": [sum(p["usage_blocks"] for p in P), sum(p["api_calls"] for p in P)],
    "usd_total_estimate": round(usd, 1), "usd_per_question": round(usd / 30, 2),
    "paper_flash_single_total_usd": [93.60, 89.86], "paper_flash_per_q": 3.06,
    "ratio_estimate_over_paper_mean": round(usd / ((93.60 + 89.86) / 2), 2),
    "usd_per_problem_min_median_max": [round(min(per_prob), 2), round(float(np.median(per_prob)), 2), round(max(per_prob), 2)],
    "top8_share_of_cost": round(sum(srt[:8]) / sum(per_prob), 3),
    "cost_per_pass_ge6_usd": round(usd / sum(1 for x in pts_list if x >= 6), 2),
    "early_exit_problems_n": len(perfect_ids),
    "early_exit_calls_le_25": sum(1 for p in P if p["api_calls"] <= 25),
    "note": "토큰은 로그의 'Token Usage' 블록 합이며 API 호출 2,693건 중 2,055건에만 있다(나머지 호출은 로그에 사용량 없음). 비용 추정은 하한에 가깝다.",
}
R["release_cost"]["api_calls_total"] = sum(p["api_calls"] for p in P)

# ---------------------------------------------------------------- 5. 헤드라인 주장의 구간 (문항 30개)
claims = {"ours 3.1 Pro expert 87.6": 87.6, "ours 3.1 Pro auto 91.4": 91.4, "ours Opus auto 85.7": 85.7,
          "ours 3.0 Pro expert ~67": 67.1, "DeepSeekMath-V2 61.9": 61.9, "Deep Think Gold 65": 65.0,
          "Huang-Yang expert 24": 24.0, "ours 2.5 Pro expert ~55": 55.0}
cl = {}
for k, v in claims.items():
    kk = round(v * 30 / 100)
    cl[k] = {"k_of_30": kk, "clopper95": clopper(kk, 30), "wilson95": wilson(kk, 30)}
R["headline_intervals_n30"] = cl


def fisher(a, b, n=30):
    t = stats.fisher_exact([[a, n - a], [b, n - b]])
    return round(t[1], 4)


R["headline_pairs_fisher_two_sided"] = {
    "ours3.1(26) vs DeepSeekMath-V2(19)": fisher(26, 19),
    "ours3.1(26) vs DeepThinkGold(20)": fisher(26, 20),
    "ours3.1(26) vs HY expert(7)": fisher(26, 7),
    "ours2.5Pro(16) vs HY expert(7)": fisher(16, 7),
    "ours3.1(26) vs ours3.0Pro(20)": fisher(26, 20),
    "ours3.1(26) vs Aletheia(~29)": fisher(26, 29),
    "note": "문항별 점수가 없어 점수를 문항 수로 환산한 비짝 근사(전부 맞음/전부 틀림 가정). 짝 비교가 아니다.",
}
R["ratio_to_HY_expert"] = {"3.1Pro": round(87.6 / 24, 2), "2.5Pro_same_backbone": round(55.0 / 24, 2)}

# 같은 백본(2.5 Pro)에서 자동 채점기 기준 차이
R["same_backbone_2.5pro_autograder"] = {
    "ours_single_minus_HY": round(49.8 - 44.3, 1), "ours_combined_minus_HY": round(55.2 - 44.3, 1),
    "ours_single_cost_ratio_HY_over_ours": round(371 / 20.44, 1),
    "z_single_vs_HY_with_flash_sd": round((49.8 - 44.3) / (sd * math.sqrt(2)), 2),
    "z_combined_vs_HY_with_flash_sd": round((55.2 - 44.3) / (sd * math.sqrt(2)), 2),
    "note": "SD는 Flash 10회 실행에서 구한 값을 2.5 Pro에 빌려 쓴 가정. HY는 실행 횟수가 한두 번이라 자체 SD 없음.",
}
# 토큰 일치 절제
R["token_matched_ablation_2.5pro"] = {
    "noconj": 34.3, "full": 55.0, "diff": 20.7,
    "z_with_flash_sd_both_single_runs": round(20.7 / (sd * math.sqrt(2)), 2),
    "p_two_sided": round(2 * (1 - stats.norm.cdf(20.7 / (sd * math.sqrt(2)))), 4),
    "caveat": "55%는 반올림 값, 비교 상대가 단일 실행(55.2 combined와 49.8 single 중 무엇인지 불명).",
}

# ---------------------------------------------------------------- 6. 부록 B.4 표 5, 6
R["table5_HY"] = {"7": 14, "0": 1, "DNF": 15, "score_pct_if_DNF_zero": round(14 * 7 / 210 * 100, 1),
                  "reported_in_fig2": 44.3, "gap_pp": round(14 * 7 / 210 * 100 - 44.3, 1),
                  "accepted_by_HY_verifier": 15, "false_positive": 1,
                  "fp_rate_wilson95": wilson(1, 15),
                  "luong_claim": "28/30 문항에서 5회 연속 7/7을 받았으나 다수가 오답(Luong et al. 2025)"}
ft = stats.fisher_exact([[6, 14], [0, 20]])
R["table6_fisher"] = {"full_6of20_wilson": wilson(6, 20), "truncated_0of20_wilson": wilson(0, 20),
                      "fisher_two_sided": round(ft[1], 4),
                      "fisher_one_sided": round(stats.fisher_exact([[6, 14], [0, 20]], alternative="greater")[1], 4),
                      "note": "한 문항(PB-Adv-011), 한 검증기 프롬프트. 20회 검증은 독립 표본이 아니라 같은 풀이의 반복."}

# ---------------------------------------------------------------- 7. 부록 B.8 문맥 오염 절제
# 73개 추측: 고립 30/73 성공, 문맥 포함 25/73. 고립 성공 30개 중 20개가 문맥에서 실패
b, c = 20, 15            # 고립만 성공, 문맥만 성공
both = 30 - b            # 10
neither = 73 - b - c - both
mc = stats.binomtest(b, b + c, 0.5)
pooled = (30 + 25) / 146
exp_fail = 30 * (1 - pooled)
tail = 1 - stats.binom.cdf(19, 30, 1 - pooled)
R["context_contamination_B8"] = {
    "n": 73, "iso_success": 30, "ctx_success": 25, "iso_pct": round(100 * 30 / 73, 1), "ctx_pct": round(100 * 25 / 73, 1),
    "iso_wilson": wilson(30, 73), "ctx_wilson": wilson(25, 73),
    "abs_diff_pp": round(100 * (25 - 30) / 73, 1), "relative_drop_pct": round(100 * 5 / 30, 1),
    "cells": {"both": both, "iso_only": b, "ctx_only": c, "neither": neither},
    "ctx_only_derived": "문맥 25 = 둘 다 10 + 문맥만 15 (논문이 직접 적지 않은 값, 25와 20/30에서 유도)",
    "mcnemar_exact_p_two_sided": round(float(mc.pvalue), 3),
    "fail_rate_among_iso_success": round(20 / 30, 3),
    "null_pooled_p": round(pooled, 3),
    "null_expected_fail_among_30_if_no_context_effect": round(exp_fail, 1),
    "p_ge20_fail_of_30_under_null": round(float(tail), 3),
    "clusters": "73개는 30문항에서 나옴(문항당 평균 2.4개), 군집 보정 없음",
    "note": "고립 조건 30/73이 기록된 배치 실행의 값이면 같은 조건 재실행 대조가 없어 평균으로의 회귀만으로 설명 가능",
}

# ---------------------------------------------------------------- 8. GraderBench (표 1, 2), 1000개 자료점
T1 = {"Gemini 2.5 Pro": (44.3, 30.2), "Momus": (28.1, 25.9), "o4-mini": (47.3, 25.2), "Gemini 2.5 Deep Think": (52.5, 20.5),
      "o3": (54.0, 20.2), "Momus w/ p.sols": (49.8, 19.9), "Deep Think IMO Gold": (50.2, 18.4)}
gb = {}
for k, (acc, mae) in T1.items():
    gb[k] = {"acc": acc, "wilson95_n1000": wilson(round(acc * 10), 1000), "mae_pct": mae}
R["graderbench_acc"] = gb


def two_prop(p1, p2, n=1000):
    p = (p1 + p2) / 2
    se_ = math.sqrt(2 * p * (1 - p) / n)
    return round((p1 - p2) / se_, 2)


R["graderbench_pairs_z_unpaired"] = {
    "Momus w/ p.sols vs Gemini 2.5 Pro": two_prop(.498, .443),
    "Momus w/ p.sols vs o3": two_prop(.498, .540),
    "Momus w/ p.sols vs Deep Think IMO Gold": two_prop(.498, .502),
    "note": "1000개는 PB-Adv 30문항의 AI 풀이라서 군집(문항당 약 33개)이 있고 짝 구조도 있어 이 z는 방향만 참고."}
fpr = {"Momus": 17.2, "ProofAutoGrader": 31.7, "Momus w/ p.sols": 26.9}
fnr = {"Momus": 26.1, "ProofAutoGrader": 6.2, "Momus w/ p.sols": 8.8}
R["graderbench_fpr_fnr"] = {
    "denominators_given": False,
    "fpr_wilson_if_500_negatives": {k: wilson(round(v * 5), 500) for k, v in fpr.items()},
    "fnr_wilson_if_500_positives": {k: wilson(round(v * 5), 500) for k, v in fnr.items()},
    "z_FPR_momus_vs_proofautograder_by_n": {str(nn): two_prop(.172, .317, nn) for nn in (100, 200, 300, 500)},
    "acc_footnote7_merged_buckets": {"ProofAutoGrader": 73.5, "Momus w/ p.sols": 72.0, "Momus": 53.7},
}

# ---------------------------------------------------------------- 9. 표 3 (ProofBench, IMO-AnswerBench)
T3 = {"Qwen3-30B": (26.1, 67.0), "Qwen3-235B": (33.7, 70.5), "GPT-OSS-120B": (47.5, 70.5), "DeepSeek-Math-V2": (60.6, 75.8),
      "Gemini 3 Pro": (66.7, 83.2), "Ours (Gemini 3 Flash)": (80.3, 91.3)}
t3 = {}
for k, (pb, ab) in T3.items():
    t3[k] = {"proofbench_145": wilson(round(pb * 1.45), 145), "proofbench_400": wilson(round(pb * 4.0), 400),
             "answerbench_400": wilson(round(ab * 4.0), 400)}
R["table3_wilson"] = t3
R["table3_pairs"] = {
    "answerbench ours-vs-Gemini3Pro diff": round(91.3 - 83.2, 1), "answerbench_z_unpaired_n400": two_prop(.913, .832, 400),
    "proofbench ours-vs-Gemini3Pro diff": round(80.3 - 66.7, 1),
    "proofbench_z_unpaired_n145": two_prop(.803, .667, 145), "proofbench_z_unpaired_n400": two_prop(.803, .667, 400),
    "n_conflict": "본문 3.2는 ProofBench 145문항, 부록 B.1은 약 400문항",
    "cost_answerbench_flash_usd": 1000, "cost_per_question_usd": round(1000 / 400, 2),
    "note": "ProofBench 점수는 정답률이 아니라 점수 비율일 수 있어 Wilson은 근사. 기준선은 단일 호출, 우리는 다단계 파이프라인이라 계산량이 맞춰져 있지 않다.",
}

# ---------------------------------------------------------------- 10. 표 4, 표 7
R["table4"] = {"Opus": {"base": 23.8, "ours": 85.7, "diff": round(85.7 - 23.8, 1)},
               "DeepSeek": {"base": 15.2, "ours": 66.7, "diff": round(66.7 - 15.2, 1)},
               "graded_column_missing": "캡션은 'Graded (Ours)' 열(채점이 끝난 문항 수)을 말하지만 표에 열이 없다",
               "ours_85.7_is_6_over_7_or_180_over_210": True, "66.7_is_2_over_3_or_140_over_210": True}
need_sd = 0.18 * math.sqrt(30) / stats.t.ppf(0.975, 29)
R["table7_PBBasic"] = {"momus_avg4": 5.10, "hy_avg4": 4.92, "diff_points": 0.18, "diff_pct_of_scale": round(0.18 / 7 * 100, 1),
                      "score_at_1": [5.33, 4.90], "max_at_4": [6.67, 6.50],
                      "max_sd_of_paired_diff_for_significance": round(need_sd, 2),
                      "reading": "문항별 차이의 SD가 0.5점 이하여야 유의(점수 0-7에서 비현실적)"}

# ---------------------------------------------------------------- 11. 초록 수치 정합
R["abstract_checks"] = {
    "v2_abstract_87.6_is_184_over_210": round(87.6 * 2.1, 1),
    "v1_abstract_67.1_cost_31": "v1은 Gemini 3.0 Pro 67.1% $31, v2는 3.1 Pro 87.6% $9",
    "v2_text_mentions_87.6_outside_abstract": False,
    "triples_next_best": "87.6 / 24 = 3.65 (HY 전문가 점수, 비용 약 371달러). 비용 300달러 미만 중 차선이라는 각주 2와 HY 비용 371달러가 충돌",
}

(HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("wrote recompute_results.json")
