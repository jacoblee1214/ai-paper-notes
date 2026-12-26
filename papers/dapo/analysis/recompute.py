"""DAPO(arXiv:2503.14476 v2) 인쇄된 표·식·곡선에 대한 재계산과 검산. 결과는 recompute_results.json.

학습, 추론, 몬테카를로 없이 닫힌 식과 수치 적분, sympy 검산, digitize_results.json(그림 곡선 점)만 쓴다.
  1. 표 1: 단계별 증분, 총 이득 기여, 문항 환산
  2. AIME 2024 avg@32의 표본 오차 분해(문항 30개 x 표본 32개), Wilson, 쌍 비교의 검출 한계
  3. 곡선 최고값 보고의 상향 편향(정규 잡음 n개 최댓값의 기댓값을 수치 적분)
  4. 표 1 값이 곡선 최고값과 일치하는지(그림 5a), 그림 6의 DS 이득, 공개 재현 표(verl)와의 비교
  5. 토큰 단위 손실 대 표본 단위 손실의 기울기 가중(sympy), 식 8의 그룹 정규화 대 배치 정규화
  6. Clip-Higher 상한 산술, 식 13 과장 점검, Dynamic Sampling 비용 산술, Adam 척도 불변
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (numpy, scipy, sympy)
"""
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy import integrate, stats

HERE = Path(__file__).parent
DIG = json.loads((HERE / "digitize_results.json").read_text())
OUT = {}

# ---------------------------------------------------------------- 1. 표 1
rows = [("Naive GRPO", 30), ("+ Overlong Filtering", 36), ("+ Clip-Higher", 38),
        ("+ Soft Overlong Punishment", 41), ("+ Token-level Loss", 42), ("+ Dynamic Sampling (DAPO)", 50)]
t1 = []
total = rows[-1][1] - rows[0][1]
for (n0, v0), (n1, v1) in zip(rows[:-1], rows[1:]):
    t1.append({"step": n1, "from": v0, "to": v1, "delta_pp": v1 - v0,
               "share_of_total_gain_pct": round(100 * (v1 - v0) / total, 1),
               "delta_in_questions_of_30": round((v1 - v0) / 100 * 30, 2)})
OUT["table1"] = {"rows": t1, "total_gain_pp": total,
                 "vs_deepseek_r1_zero_qwen32b_47_pp": 50 - 47, "vs_47_in_questions_of_30": round(3 / 100 * 30, 2),
                 "one_point_in_questions": round(0.01 * 30, 2)}

# ---------------------------------------------------------------- 2. 표본 오차
# AIME 2024 30문항, 문항마다 32번 표집. 문항별 정답 확률 p_i의 평균 mu, 표준편차 s(문항 간).
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


OUT["wilson_30_questions"] = {f"{k}/30": [round(100 * x, 1) for x in wilson(k, 30)] for k in (12, 13, 14, 15)}
OUT["wilson_note"] = "50.0%와 47.0%를 30문항 중 15개, 14.1개 정답으로 보는 환산. 모집단(다른 시험) 일반화 구간"
se = []
for mu in (0.42, 0.50):
    for s in (0.2, 0.3, 0.4, 0.45):
        v_between = s * s / 30                       # 문항 군집(모집단 일반화)
        e_pq = max(mu * (1 - mu) - s * s, 0)         # E[p(1-p)] = mu(1-mu) - s^2
        v_sampling = e_pq / (32 * 30)                # 32회 표집 잡음(고정 문항 30개)
        se.append({"mu": mu, "sd_between_questions": s,
                   "SE_population_pp": round(100 * math.sqrt(v_between), 1),
                   "SE_sampling32_pp": round(100 * math.sqrt(v_sampling), 2)})
OUT["se_decomposition"] = se
OUT["se_sampling_upper_pp"] = round(100 * math.sqrt(0.25 / (32 * 30)), 2)   # s = 0, mu = 0.5 (p_i = 0.5 모두)
# 같은 30문항 쌍 비교: 문항별 차이의 표준편차 s_d에서 양측 5% 검출 한계(표본 추출 잡음 제외, 한 번씩의 학습)
OUT["paired_detectable_pp"] = {str(sd): round(100 * 1.96 * sd / math.sqrt(30), 1) for sd in (0.05, 0.1, 0.15, 0.2, 0.3)}

# ---------------------------------------------------------------- 3. 최댓값 보고의 상향 편향
def emax_normal(n):
    f = lambda x: x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    m1 = integrate.quad(f, -10, 10)[0]
    f2 = lambda x: x * x * n * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    m2 = integrate.quad(f2, -10, 10)[0]
    return m1, math.sqrt(m2 - m1 * m1)


bias = {}
CURVES = {
    "fig1_avg@32": DIG["fig1"]["avg@32"],
    "fig2a_wo_clip_higher": DIG["fig2a"]["w/o Clip-Higher"], "fig2a_w_clip_higher": DIG["fig2a"]["w/ Clip-Higher"],
    "fig5a_wo_overlong_filtering": DIG["fig5a"]["w/o Overlong Filtering"], "fig5a_w_overlong_filtering": DIG["fig5a"]["w/ Overlong Filtering"],
    "fig6_w_dynamic_sampling": DIG["fig6"]["w/ Dynamic Sampling"], "fig6_wo_dynamic_sampling": DIG["fig6"]["w/o Dynamic Sampling"],
}
for name, c in CURVES.items():
    n = c["n_points"]
    # 인접 점 차이의 평균 절대값에서 점당 잡음 SD 추정(추세를 잡음으로 세므로 상한에 가까움): E|d| = 1.128 sigma
    sigma = c["mean_abs_diff_adjacent"] / 1.1284
    em, sdm = emax_normal(n)
    bias[name] = {"n_points": n, "sigma_hat_pp": round(sigma, 2), "E_max_over_mean_sigma": round(em, 2),
                  "expected_peak_inflation_pp": round(sigma * em, 1), "sd_of_max_pp": round(sigma * sdm, 2),
                  "reported_max_pp": c["max"], "mean_last10_pp": c["mean_last10"], "last_pp": c["last"],
                  "max_minus_mean_last10_pp": round(c["max"] - c["mean_last10"], 1)}
OUT["peak_selection_bias"] = bias
p1 = DIG["fig1"]["avg@32"]["points"]
OUT["fig1_headline"] = {"last_point": DIG["fig1"]["avg@32"]["last"], "last_step": DIG["fig1"]["avg@32"]["step_last"],
                        "prev10_mean": round(float(np.mean([v for _, v in p1[-11:-1]])), 2),
                        "last_minus_prev10_mean_pp": DIG["fig1"]["avg@32_last_minus_prev10_mean"],
                        "prev10_sd": DIG["fig1"]["avg@32_prev10_sd"],
                        "max_pass32": DIG["fig1"]["pass@32"]["max"], "max_cons32": DIG["fig1"]["cons@32"]["max"]}
# 그림 1 마지막 10점 평균(46.5)을 쓰면 DeepSeek-R1-Zero-Qwen-32B 47.0과의 차이
OUT["fig1_headline"]["mean_last10_minus_47_pp"] = round(DIG["fig1"]["avg@32"]["mean_last10"] - 47.0, 2)
_st = np.array([a for a, _ in p1[-10:]], float)
_vv = np.array([b for _, b in p1[-10:]], float)
_a, _b = np.polyfit(_st, _vv, 1)
OUT["fig1_headline"]["linear_fit_last10_value_at_last_step"] = round(float(_a * _st[-1] + _b), 2)
OUT["fig1_headline"]["linear_fit_last10_slope_per_1000"] = round(float(_a * 1000), 2)
OUT["fig1_headline"]["step_ratio_vs_r1_zero_if_steps_comparable"] = round(DIG["fig1"]["avg@32"]["step_last"] / 10000, 3)

# ---------------------------------------------------------------- 4. 표 1 대 곡선, 재현 표
OUT["table1_vs_curves"] = {
    "naive_GRPO_table1": 30, "fig5a_wo_filtering_curve_max": DIG["fig5a"]["w/o Overlong Filtering"]["max"],
    "plus_overlong_filtering_table1": 36, "fig5a_w_filtering_curve_max": DIG["fig5a"]["w/ Overlong Filtering"]["max"],
    "fig5a_wo_last": DIG["fig5a"]["w/o Overlong Filtering"]["last"], "fig5a_w_last": DIG["fig5a"]["w/ Overlong Filtering"]["last"],
    "fig5a_wo_mean_last10": DIG["fig5a"]["w/o Overlong Filtering"]["mean_last10"],
    "fig5a_w_mean_last10": DIG["fig5a"]["w/ Overlong Filtering"]["mean_last10"],
    "fig5a_gap_of_maxima": round(DIG["fig5a"]["w/ Overlong Filtering"]["max"] - DIG["fig5a"]["w/o Overlong Filtering"]["max"], 1),
    "fig5a_gap_of_last10_means": round(DIG["fig5a"]["w/ Overlong Filtering"]["mean_last10"] - DIG["fig5a"]["w/o Overlong Filtering"]["mean_last10"], 1),
    "fig5a_steps_overlap": [DIG["fig5a"]["w/ Overlong Filtering"]["step_last"], DIG["fig5a"]["w/o Overlong Filtering"]["step_last"]],
    "fig2a_gap_of_maxima_clip_higher": round(DIG["fig2a"]["w/ Clip-Higher"]["max"] - DIG["fig2a"]["w/o Clip-Higher"]["max"], 1),
    "fig2a_baseline_max_vs_fig5a_baseline_max": [DIG["fig2a"]["w/o Clip-Higher"]["max"], DIG["fig5a"]["w/o Overlong Filtering"]["max"]],
    "table1_clip_higher_delta": 2,
    "fig6_gap_of_maxima_dynamic_sampling": round(DIG["fig6"]["w_ds_max"] - DIG["fig6"]["wo_ds_max"], 1),
    "fig6_first_step_w_ds_reaches_wo_ds_peak_minus_0.5": DIG["fig6"]["first_step_w_ds_reaches"],
    "fig6_first_step_wo_ds_reaches": DIG["fig6"]["first_step_wo_ds_reaches"],
    "fig6_steps_speedup": round(DIG["fig6"]["first_step_wo_ds_reaches"] / DIG["fig6"]["first_step_w_ds_reaches"], 2),
    "fig6_sample_speedup_upper_with_mult_1.46": round(DIG["fig6"]["first_step_wo_ds_reaches"] / DIG["fig6"]["first_step_w_ds_reaches"] / 1.46, 2),
    "fig6_sample_speedup_with_mult_1.71": round(DIG["fig6"]["first_step_wo_ds_reaches"] / DIG["fig6"]["first_step_w_ds_reaches"] / 1.71, 2),
    "fig6_w_ds_last_step": DIG["fig6"]["w/ Dynamic Sampling"]["step_last"],
    "table1_dynamic_sampling_delta": 8,
    "fig1_dapo_value_near_step_2320": [v for st, v in DIG["fig1"]["avg@32"]["points"] if abs(st - 2320) < 50][0],
    "fig6_w_ds_value_at_peak_step_2320": DIG["fig6"]["w_ds_max"],
}
# verl 레시피 README의 공개 재현 표(2025-04 기록, 하드웨어와 verl 판 다름)
repro = {"DAPO full": 52, "DAPO w/o dynamic sampling (token-level 있음)": 50, "DAPO w/o token-level and dynamic sampling": 44}
paper = {"DAPO full": 50, "DAPO w/o dynamic sampling (token-level 있음)": 42, "DAPO w/o token-level and dynamic sampling": 41}
OUT["verl_reproduction_vs_table1"] = {
    "paper_table1": paper, "verl_readme_repro": repro,
    "diff_repro_minus_paper": {k: repro[k] - paper[k] for k in repro},
    "paper_delta_dynamic_sampling": 50 - 42, "repro_delta_dynamic_sampling": 52 - 50,
    "paper_delta_token_level": 42 - 41, "repro_delta_token_level": 50 - 44,
    "note": "재현의 'w/o token-level and DS'는 Overlong Filtering 없이 Clip-Higher+Soft Overlong Punishment만 쓴 스크립트(run_dapo_early). 표 1 4행(+SOP, 41)과 같은 구성이라 하나 판·하드웨어가 다름",
}

# ---------------------------------------------------------------- 5. 토큰 단위 대 표본 단위 (sympy)
G, k = sp.symbols("G k", positive=True)
Lc, Lw = sp.symbols("L_c L_w", positive=True)
# 그룹 G개 중 k개 정답(길이 L_c), G-k개 오답(길이 L_w). p = k/G. 표준화 이점: A_c = (1-p)/s, A_w = -p/s, s = sqrt(p(1-p)) (모표준편차)
p = k / G
s = sp.sqrt(p * (1 - p))
Ac, Aw = (1 - p) / s, -p / s
tot_len = k * Lc + (G - k) * Lw
# 표본 단위(식 5): 토큰 t의 가중 = 1/(G |o_i|). 표본 i의 총 가중 = 1/G. 총 부호 있는 가중 = sum_i A_i / G
sample_net = sp.simplify((k * Ac + (G - k) * Aw) / G)
# 토큰 단위(식 8 그룹 정규화): 토큰 가중 = 1/sum|o|. 표본 i의 총 가중 = |o_i|/sum|o|
token_net = sp.simplify((k * Lc * Ac + (G - k) * Lw * Aw) / tot_len)
closed = sp.simplify(G * p * (1 - p) * (Lc - Lw) / (s * tot_len))
OUT["token_vs_sample"] = {
    "sample_level_net_signed_weight": str(sample_net),
    "token_level_net_signed_weight": str(token_net),
    "closed_form_G_p(1-p)(Lc-Lw)/(s*sum_len)": str(closed),
    "identity_ok": bool(sp.simplify(token_net - closed) == 0),
    "sample_net_is_zero": bool(sample_net == 0),
}
# 수치 예: G=16, k=4, L_c=8000, L_w=14000 (오답이 더 길 때)
ex = {Gs: v for Gs, v in [(G, 16), (k, 4), (Lc, 8000), (Lw, 14000)]}
OUT["token_vs_sample"]["example_G16_k4_Lc8000_Lw14000"] = {
    "token_level_net_signed_weight": float(token_net.subs(ex)),
    "per_token_weight_ratio_long_to_short_sample_level": 8000 / 14000,
    "per_token_weight_ratio_long_to_short_token_level": 1.0,
    "sample_total_weight_correct_vs_wrong_token_level": [8000 / (4 * 8000 + 12 * 14000), 14000 / (4 * 8000 + 12 * 14000)],
    "sample_total_weight_each_sample_level": 1 / 16,
}
# 식 8의 정규화 범위: 그룹마다 sum|o_i|로 나눈 뒤 프롬프트 평균(그룹 정규화) 대 배치 전체 토큰 수로 나눔(verl token-mean)
# 두 프롬프트: 그룹 총 길이 T1, T2. 그룹 정규화에서 프롬프트 q의 총 가중 = 1/B, 배치 정규화에서 T_q/sum T
T1, T2 = sp.symbols("T1 T2", positive=True)
OUT["eq8_group_vs_batch_normalization"] = {
    "group_norm_prompt_weight": "1/B (모든 프롬프트 같음)",
    "batch_norm_prompt_weight": "T_q / sum_q T_q (그룹 총 토큰 수에 비례)",
    "example_T1=100k_T2=200k_batch_weights": [100 / 300, 200 / 300], "example_group_weights": [0.5, 0.5],
}

# ---------------------------------------------------------------- 6. 산술
def clip_up(pold, eps):
    return pold * (1 + eps)


OUT["clip_higher_bounds"] = {
    "p_old_0.01": {"eps_0.2": round(clip_up(0.01, 0.2), 5), "eps_0.28": round(clip_up(0.01, 0.28), 5),
                   "absolute_gain": round(clip_up(0.01, 0.28) - clip_up(0.01, 0.2), 5)},
    "p_old_0.9": {"eps_0.2": round(clip_up(0.9, 0.2), 3), "eps_0.28": round(clip_up(0.9, 0.28), 3),
                  "note": "1을 넘어 확률로는 제약이 아님(논문 본문의 1.08)"},
    "p_unconstrained_threshold": {"eps_0.2": round(1 / 1.2, 4), "eps_0.28": round(1 / 1.28, 4)},
    "relative_headroom_ratio": round(1.28 / 1.2, 4),
    "ratio_clip_range_total_width": {"symmetric_0.2": 0.4, "decoupled_0.2_0.28": 0.48},
}
# 식 13 점검
def r_len(L, Lmax=20480, Lcache=4096):
    if L <= Lmax - Lcache:
        return 0.0
    if L <= Lmax:
        return ((Lmax - Lcache) - L) / Lcache
    return -1.0


OUT["eq13_checks"] = {
    "continuous_at_Lmax_minus_Lcache": r_len(16384) == 0.0 and abs(r_len(16385)) < 1e-3,
    "value_at_Lmax": r_len(20480), "value_at_18432": r_len(18432),
    "script_formula_matches": "verl dapo reward manager: min(-(len-(max_resp-buf))/buf*factor, 0)",
    "paper_L_max_is_20480_not_16384": "본문 §4.1은 '예상 최대 16384 + 캐시 4096 = 최대 생성 20480'이라 식 13의 L_max = 20480, L_max - L_cache = 16384",
    "correct_answer_reward_at_L_18432": 1 + r_len(18432), "wrong_answer_reward_at_L_18432": -1 + r_len(18432),
    "truncated_no_answer_reward": -1 + r_len(20480),
}
# Dynamic Sampling 산술
f1 = {kk: v for kk, v in DIG["fig3b"].items() if kk.startswith("mean_")}
ds = {}
for kk, v in f1.items():
    ds[kk] = {"frac_acc1": v, "kept_upper_bound": round(1 - v, 3), "sampling_multiplier_lower_bound": round(1 / (1 - v), 2)}
OUT["dynamic_sampling_cost_from_fig3b"] = ds
OUT["all_correct_probability_G16"] = {str(pp): round(pp ** 16, 3) for pp in (0.8, 0.9, 0.95, 0.97, 0.99)}
OUT["all_wrong_probability_G16"] = {str(pp): round((1 - pp) ** 16, 8) for pp in (0.05, 0.1, 0.2)}
OUT["gen_batch_arithmetic"] = {"gen_prompt_bsz": 1536, "train_prompt_bsz": 512, "G": 16,
                               "responses_per_generation_round": 1536 * 16, "kept_fraction_needed_for_one_round": round(512 / 1536, 3),
                               "grad_updates_per_rollout_step": 512 // 32, "mini_batch_prompts": 32,
                               "dapo_math_17k_prompts": 17000, "rollout_steps_per_epoch_if_no_filter": round(17000 / 512, 1),
                               "paper_fig1_axis_steps": 10000, "rollout_steps_if_axis_is_gradient_updates": round(5280 / 16, 0)}
# token-mean 분모: 제로 이점 그룹(길이 L0)을 걸러내면 같은 토큰 가중이 1/kappa 배로 커진다
OUT["token_mean_rescale"] = {"kept_fraction_by_prompts_0.44_equal_length": round(1 / 0.44, 2),
                             "note": "필터가 분모에서 제로 이점 토큰을 뺌. AdamW는 gradient의 상수배에 불변이라(아래) 효과는 크기가 아니라 잡음(유효 표본 수) 쪽"}
# Adam 상수배 불변: 같은 gradient 열에 상수 c를 곱해도 갱신이 (eps 제외) 같다
def adam_updates(gs, b1=0.9, b2=0.999, eps=1e-8):
    m = v = 0.0
    out = []
    for t, g in enumerate(gs, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        out.append((m / (1 - b1 ** t)) / (math.sqrt(v / (1 - b2 ** t)) + eps))
    return np.array(out)


gs = np.sin(np.arange(1, 41) * 0.7) + 0.3
u1, u2 = adam_updates(gs), adam_updates(2.27 * gs)
OUT["adam_scale_invariance"] = {"max_abs_diff_update_c2.27": float(np.abs(u1 - u2).max()), "n_steps": 40}

# 버전 간 차이(v1 대 v2): 표 1 수치는 같음. 그림 3a 설명이 '최대 클립 확률'에서 '평균 상향 클립 확률'로 바뀜(본문 diff)
OUT["fig3a_mean_up_clipped_probability_note"] = "그림 3a의 값은 0.10-0.15 대(곡선 육안), 본문 '< 0.2'와 일치"

(HERE / "recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print("saved recompute_results.json")
