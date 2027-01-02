"""논문에 인쇄된 표·그림 1 값과 digitize_*_results.json의 읽은 값으로 하는 재계산과 정확 검정. 난수와 표본 추출 없음.

1. 그림 1 (4모델 x 6보상, MATH-500 N=500): 증분을 문항 수로 바꾸고, 쌍 비교(McNemar) 정확 p의 범위를 낸다.
   쌍별 정답표가 공개되지 않아 최선(불일치가 한쪽뿐)과 최악(집합 크기가 허용하는 최대 불일치)의 범위만 안다.
2. 측정 도구의 잡음: 같은 기반 모델이 그림 8에서 52.6%, 그림 1·2에서 49.4%로 측정됨(16문항 차이).
3. 무작위 보상 대 정답 보상의 격차(Qwen2.5-Math-7B)의 쌍 비교 범위.
4. 표 1 일관성(전체 정확도 = 코드 빈도 x 코드 정확도 + (1 - 빈도) x 언어 정확도), 표 2 산술, 표 5의 파싱률 보정.
5. 그림 10(시드 9개) 요약과 갱신 횟수를 맞춘 비교, 그림 8 gamma별 속도.
6. 본문의 AMC 증분 서술 대 그림 2 AMC 곡선.
7. 학습 규모 산술.
결과는 stats_checks_results.json. 실행: python -I analysis/stats_checks.py (numpy, scipy)
"""
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
figs = json.load(open(HERE / "digitize_figs_results.json"))
seeds = json.load(open(HERE / "digitize_seeds_results.json"))
out = {}


def mcnemar_range(N, B0, net):
    """기준 정답 B0개, 증분 net문항. 불일치(b: 오답->정답, c: 정답->오답)의 최소와 최대 합에서 양측 정확 p."""
    B1 = B0 + net
    if net >= 0:
        b_min, c_min = net, 0
        b_max = min(N - B0, B1)
        c_max = b_max - net
    else:
        c_min, b_min = -net, 0
        c_max = min(B0, N - B1)
        b_max = c_max + net
    p_best = stats.binomtest(b_min, b_min + c_min, 0.5).pvalue if b_min + c_min > 0 else 1.0
    p_worst = stats.binomtest(b_max, b_max + c_max, 0.5).pvalue if b_max + c_max > 0 else 1.0
    return {"b_c_best": [b_min, c_min], "b_c_worst": [b_max, c_max], "p_best": p_best, "p_worst": p_worst}


N = 500
# ---- 1. 그림 1 ----
REW = ["ground_truth", "majority_vote", "one_shot", "format", "incorrect", "random"]
tab = {}
for m, e in figs["fig1"].items():
    base = e["base"]
    B0 = round(N * base / 100)
    row = {"base": base, "base_correct": B0}
    for r in REW:
        d = e.get(r + "_printed_delta")
        if d is None:
            continue
        net = round(N * d / 100)
        row[r] = {"delta_points": d, "net_questions": net, "final": round(base + d, 1), **mcnemar_range(N, B0, net)}
    tab[m] = row
out["fig1_table"] = tab
NOISE_Q = round(N * (52.6 - 49.4) / 100)  # 16문항: 같은 모델의 기반 정확도가 두 실행에서 다름
sign = {}
for r in REW:
    vals = [tab[m][r]["delta_points"] for m in tab if r in tab[m]]
    sign[r] = {"n_models": len(vals), "n_positive": sum(v > 0 for v in vals), "n_gain_beyond_instrument_noise": sum(v > 3.2 for v in vals), "n_loss_beyond_instrument_noise": sum(v < -3.2 for v in vals), "values": vals}
out["fig1_signs"] = sign
out["instrument_noise"] = {"base_in_fig1_fig2": 49.4, "base_in_fig8_gamma_runs": 52.6, "difference_points": 3.2, "difference_questions": NOISE_Q, "note": "같은 Qwen2.5-Math-7B, 온도 0, MATH-500 500문항. 저장소 README는 온도 0 재현에 GPU 종류와 --shards가 같아야 한다고 적음"}
f8 = seeds["_fig8_gamma_curves"]
out["fig8_gamma"] = f8
out["fig8_gamma_gain_vs_start_52_6"] = {g: round(100 * (v["mean_last_50_steps"] - 0.5268), 1) for g, v in f8.items() if g != "0"}
out["fig8_gamma_gain_vs_start_49_4"] = {g: round(100 * (v["mean_last_50_steps"] - 0.4938), 1) for g, v in f8.items() if g != "0"}

# ---- 3. 무작위 대 정답 보상의 격차 ----
qm = tab["Qwen2.5-Math-7B"]
gt_final, rnd_final = qm["ground_truth"]["final"], qm["random"]["final"]
gap_q = round(N * (gt_final - rnd_final) / 100)
B_r = round(N * rnd_final / 100)
gap = {"gap_points": round(gt_final - rnd_final, 1), "gap_questions": gap_q, "random_share_of_gt_gain": round(qm["random"]["delta_points"] / qm["ground_truth"]["delta_points"], 3)}
rows = []
max_disc = 2 * min(N - B_r, round(N * gt_final / 100)) - gap_q
for disc in (gap_q, 60, 100, 150, 200, max_disc):
    b = (disc + gap_q) // 2
    c = disc - b
    rows.append({"discordant": disc, "b": b, "c": c, "p_two_sided": stats.binomtest(b, b + c, 0.5).pvalue})
gap["mcnemar_by_assumed_discordance"] = rows
out["random_vs_gt_gap"] = gap

# ---- 4. 표 1, 2, 5 ----
t1 = {"Qwen2.5-Math-7B": (65.0, 60.9, 35.0, 49.4), "Qwen2.5-Math-1.5B": (53.6, 52.6, 17.2, 36.2), "Qwen2.5-7B": (92.2, 39.9, 61.5, 41.6), "OLMo2-7B-SFT": (98.0, 21.0, 40.0, 21.4)}
t1r = {}
for m, (f, ac, al, ov) in t1.items():
    pred = f / 100 * ac + (1 - f / 100) * al
    t1r[m] = {"code_freq": f, "acc_code": ac, "acc_lang_table1": al, "overall_from_table2_or_fig1": ov, "predicted_overall": round(pred, 2), "discrepancy_points": round(pred - ov, 2)}
# Qwen2.5-Math-7B: 서론의 28.0%로 바꾸면
t1r["Qwen2.5-Math-7B"]["predicted_overall_if_acc_lang_is_28_0_from_intro"] = round(0.65 * 60.9 + 0.35 * 28.0, 2)
t1r["Qwen2.5-Math-7B"]["acc_lang_implied_by_overall"] = round((49.4 - 0.65 * 60.9) / 0.35, 2)
t1r["Qwen2.5-Math-7B"]["note"] = "서론은 28.0%, 표 1은 35.0%, 부록 B는 '64% 대 29%'(세 서술이 다름)"
out["table1_consistency"] = t1r
t2 = {"Qwen2.5-Math-1.5B": (36.2, 60.4, 24.2), "Qwen2.5-Math-7B": (49.4, 64.4, 15.0), "Qwen2.5-1.5B": (3.0, 13.0, 10.0), "Qwen2.5-7B": (41.6, 22.2, -19.4),
      "Llama3.2-3B-Instruct": (36.8, 8.2, -28.6), "Llama3.1-8B-Instruct": (36.8, 15.2, -21.6), "OLMo2-7B": (9.0, 7.8, -1.2), "OLMo2-7B-SFT": (21.4, 18.6, -2.8)}
t2r = {}
for m, (o, p, d) in t2.items():
    t2r[m] = {"orig": o, "python_prompt": p, "reported_diff": d, "recomputed_diff": round(p - o, 1), "match": abs(round(p - o, 1) - d) < 0.05, "questions": round(N * (p - o) / 100), **mcnemar_range(N, round(N * o / 100), round(N * (p - o) / 100))}
out["table2_recompute"] = t2r
t5 = {"Default": (49.4, 78.9), "MathProblem": (55.8, 72.1), "SimpleRL-Zoo": (63.2, 85.4), "Sober": (61.6, 93.1), "Spurious(lorem ipsum)": (68.8, 84.1)}
out["table5_prompts"] = {k: {"acc": a, "parsable": p, "acc_given_parsable": round(100 * a / p, 1), "gain_vs_default_points": round(a - 49.4, 1), "gain_questions": round(N * (a - 49.4) / 100)} for k, (a, p) in t5.items()}
out["spurious_prompt_vs_random_rl"] = {"spurious_prompt_acc": 68.8, "random_reward_rl_acc_300steps": 70.8, "diff_points": 2.0, "diff_questions": 10, "instrument_noise_questions": NOISE_Q}

# ---- 5. 시드 요약과 갱신 횟수 맞춤 ----
M, A = seeds["MATH-500"], seeds["AMC@8"]
sd = {}
for bench, S in (("MATH-500", M), ("AMC@8", A)):
    for s, v in S.items():
        sd[f"{bench}/{s}"] = {k: v[k] for k in ("n_seeds", "start_mean", "end_mean", "end_sd", "end_min", "end_max", "end_mean_t95", "n_seed_gain_ge_10pt", "n_seed_end_below_start")}
out["fig10_seed_summary"] = sd
out["fig10_default_clip_end_per_seed_MATH"] = M["default_clip"]["end_per_seed"]
# 갱신 횟수 맞춤: 기본 실행의 25단계(8갱신/단계 x 25 = 200갱신) 대 (c)(d)의 200단계(1갱신/단계 x 200 = 200갱신)
match = {}
for bench, S in (("MATH-500", M), ("AMC@8", A)):
    a_m, a_s = S["default_clip"]["mean_at_steps"]["25"], S["default_clip"]["sd_at_steps"]["25"]
    for other in ("minibatch_1024", "rollout_8"):
        b_m, b_s = S[other]["mean_at_steps"]["200"], S[other]["sd_at_steps"]["200"]
        t = stats.ttest_ind_from_stats(a_m, a_s, 9, b_m, b_s, 9, equal_var=False)
        match[f"{bench}: default step25 (200 updates) vs {other} step200 (200 updates)"] = {"default": a_m, "other": b_m, "diff_points": round(100 * (a_m - b_m), 1), "welch_p": float(t.pvalue)}
    # 표본 수(롤아웃 수) 맞춤은 (c)만 가능: (c) 200단계 = 1024 x 200 롤아웃 = 기본 200단계와 같은 표본, 갱신만 8배 적음
out["update_matched_comparison"] = match
out["fig10_updates"] = {"default_updates_per_step": 8, "others_updates_per_step": 1, "note": "(c)(d)는 같은 단계 수에서 갱신이 8분의 1이다. 논문 그림 10 캡션도 이를 적음"}

# ---- 6. 본문 AMC 증분 대 그림 2 곡선 ----
amc7 = figs["fig2"]["Qwen2.5-Math-7B AMC avg@8"]
amc15 = figs["fig2"]["Qwen2.5-Math-1.5B AMC avg@8"]
text_claim = {"format": 13.8, "incorrect": 24.1, "random": 21.4, "majority_vote": 27.1, "ground_truth": 29.1}
cmp = {}
for r, t in text_claim.items():
    cur = round(100 * (amc7[r]["end"] - amc7[r]["start"]), 1)
    cmp[r] = {"text_says": t, "curve_end_minus_start": cur, "diff": round(t - cur, 1), "text_equals_MATH500_fig1_delta": round(figs["fig1"]["Qwen2.5-Math-7B"][r + "_printed_delta"], 1) == t}
out["amc_text_vs_curve_7B"] = cmp
out["amc_1p5b_random_gain"] = {"text_says": 4.9, "curve": round(100 * (amc15["random"]["end"] - amc15["random"]["start"]), 1)}
out["amc_size"] = {"n_problems": 83, "samples_per_problem": 8, "points_per_problem": round(100 / 83, 2)}

# ---- 7. 학습 규모 산술 ----
out["training_scale"] = {"prompts_per_step": 64, "rollouts_per_prompt": 16, "rollouts_per_step": 1024, "minibatch": 128, "updates_per_step": 8,
                         "updates_300_steps": 2400, "prompts_seen_300_steps": 64 * 300, "deepscaler_rows": 40315, "deepscaler_unique_prompts": 39097,
                         "epochs_300_steps": round(64 * 300 / 40315, 3), "rollouts_300_steps": 1024 * 300, "a100_hours_per_run_reported": 24 * 8,
                         "lr": 5e-7, "max_generate_len_code": 3072}
# 논문 그림의 실행 수(최소): 그림 1 24(4모델 x 6, 원샷 포함) + 그림 3 중복 제외 6모델 x 5 + 그림 2 1.5B 5 + 그림 10 36 + 그림 8 4
out["training_scale"]["approx_runs_in_figs_1_3_8_10"] = 24 + 6 * 5 + 5 + 36 + 4

(HERE / "stats_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for m, row in tab.items():
    print(m, {r: (row[r]["delta_points"], row[r]["net_questions"], f"{row[r]['p_best']:.2g}", f"{row[r]['p_worst']:.2g}") for r in REW if r in row})
print(sign)
print(gap)
print(json.dumps(t1r, ensure_ascii=False))
print(cmp)
print(match)
