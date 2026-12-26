"""표 재계산, 정합 점검, 잡음 기준, 식 검산(JSD 극한, 클리핑 기울기), 토큰 산술. 결과는 recompute_results.json.

입력: 원문 v4의 인쇄값(아래 상수), digitize_results.json(그림 3-5 점), 공개 저장소 README의 수치(OP2SD 재평가).
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (numpy, scipy, 약 40 MB)
합성 자료 시뮬레이션, 몬테카를로, 모델 추론은 하지 않는다. 기댓값은 수치 적분 또는 고정 배열의 닫힌 식으로 계산한다.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, stats

HERE = Path(__file__).parent
DIG = json.loads((HERE / "digitize_results.json").read_text())
R = {}

# ---------------------------------------------------------------- 인쇄값 (v4)
BENCH = ["AIME24", "AIME25", "HMMT25"]
T2 = {  # 표 2: 방법 -> [AIME24, AIME25, HMMT25, Average]
    "8B": {"Base": [75.8, 65.6, 43.9, 61.8], "SFT": [72.3, 64.2, 42.9, 59.8], "GRPO_peak": [76.4, 68.9, 46.7, 64.0],
           "OPSD_100": [77.8, 69.2, 43.3, 63.4], "OPSD_peak": [77.8, 70.8, 45.8, 64.8]},
    "4B": {"Base": [74.9, 66.4, 42.2, 61.2], "SFT": [70.2, 62.3, 43.4, 58.6], "GRPO_peak": [75.6, 68.1, 44.4, 62.7],
           "OPSD_100": [73.6, 66.7, 43.9, 61.4], "OPSD_peak": [76.4, 68.3, 46.1, 63.6]},
    "1.7B": {"Base": [51.5, 36.7, 23.1, 37.1], "SFT": [48.4, 36.3, 22.7, 35.8], "GRPO_peak": [51.1, 38.3, 23.7, 37.7],
             "OPSD_100": [57.2, 41.1, 29.2, 42.5], "OPSD_peak": [57.2, 43.9, 29.2, 43.4]},
}
T5 = {  # 표 5: 모델 -> 벤치마크 -> [Base, 25, 50, 75, 100]
    "1.7B": {"AIME24": [51.5, 51.4, 52.8, 54.4, 57.2], "AIME25": [36.7, 42.5, 43.9, 40.6, 41.1], "HMMT25": [23.1, 24.7, 27.8, 26.9, 29.2]},
    "4B": {"AIME24": [74.9, 76.4, 72.5, 74.4, 73.6], "AIME25": [66.4, 65.3, 68.3, 67.8, 66.7], "HMMT25": [42.2, 42.2, 42.2, 46.1, 43.9]},
    "8B": {"AIME24": [75.8, 76.9, 76.1, 76.4, 77.8], "AIME25": [65.6, 68.6, 68.1, 70.8, 69.2], "HMMT25": [43.9, 43.3, 45.3, 45.8, 43.3]},
}
T3 = {"forward": [36.7, 43.9, 41.1], "reverse": [36.7, 37.5, 35.0], "jsd0.5": [36.7, 36.9, 39.0]}  # AIME25, 1.7B, [Base, 50, 100]
T4 = {"full_vocab": {"AIME25": 84.1, "HMMT25": 60.0}, "sampled_token": {"AIME25": 82.1, "HMMT25": 57.3}}  # pass@8, 4B
T6 = {  # 표 6: (학생, 교사) -> 모델 -> [Style, Math, Other]
    ("off", "off"): {"1.7B": [0.68, 0.12, 0.11], "4B": [0.61, 0.06, 0.10], "8B": [0.56, 0.05, 0.11]},
    ("on", "off"): {"1.7B": [0.51, 0.10, 0.17], "4B": [0.41, 0.05, 0.18], "8B": [0.33, 0.05, 0.15]},
    ("on", "on"): {"1.7B": [0.51, 0.09, 0.08], "4B": [0.50, 0.04, 0.09], "8B": [0.42, 0.04, 0.08]},
    ("off", "on"): {"1.7B": [0.85, 0.14, 0.25], "4B": [0.92, 0.10, 0.29], "8B": [0.79, 0.06, 0.25]},
}
# 공개 저장소 OP2SD README (제3자 재평가, 디코딩 시드 4개 x 12표본 = 48표본 평균, ± 는 디코딩 MC 표준오차). Qwen3-1.7B 사고 모드
OP2SD = {"AIME24": (49.86, 0.94, 55.42, 0.82, 100), "AIME25": (37.36, 0.81, 40.35, 0.77, 50), "HMMT25": (23.61, 0.64, 25.76, 0.63, 100)}
OP2SD_SE48 = [0.94, 0.82, 0.81, 0.77, 0.64, 0.63]  # 위 1.7B 행의 base, OPSD 표준오차
V1 = {"8B": {"Base": [75.2, 68.3, 43.1, 13.4, 50.0], "SFT": [76.3, 66.2, 44.7, 12.9, 50.0], "GRPO": [76.7, 68.7, 45.0, 14.8, 51.3], "OPSD": [77.5, 69.8, 47.1, 14.3, 52.2]},
      "4B": {"Base": [74.6, 65.8, 40.3, 12.4, 48.3], "SFT": [75.2, 66.3, 44.4, 12.5, 49.6], "GRPO": [75.6, 67.1, 42.7, 12.8, 49.6], "OPSD": [76.0, 66.9, 45.8, 13.5, 50.6]},
      "1.7B": {"Base": [50.2, 35.2, 25.4, 4.3, 28.8], "SFT": [48.3, 36.3, 23.3, 3.9, 28.0], "GRPO": [52.1, 38.3, 26.7, 4.5, 30.5], "OPSD": [51.4, 39.5, 25.8, 5.0, 30.4]}}

# ---------------------------------------------------------------- 1. 표 2 평균, 1/360 격자, 표 2 대 표 5
out1 = {"avg_mismatch": [], "grid_mismatch": []}
for m, rows in T2.items():
    for meth, v in rows.items():
        a = round(sum(v[:3]) / 3, 1)
        if abs(a - v[3]) > 0.051:
            out1["avg_mismatch"].append([m, meth, v[3], a])
        for x in v[:3]:
            k = round(x * 3.6)
            if abs(round(k / 3.6, 1) - x) > 1e-9:
                out1["grid_mismatch"].append([m, meth, x, k / 3.6])
for m, bm in T5.items():
    for b, v in bm.items():
        for x in v:
            k = round(x * 3.6)
            if abs(round(k / 3.6, 1) - x) > 1e-9:
                out1["grid_mismatch"].append([m, b, x, k / 3.6])
n_all = 3 * 5 * 3 + 3 * 5 * 3  # 표 2(15행x3칸 중 평균 제외) + 표 5(9줄x5열)는 아래에서 실제 개수로 센다
cnt = 0
for m, rows in T2.items():
    cnt += 3 * len(rows)
for m, bm in T5.items():
    cnt += 3 * 5
out1["n_values_checked"] = cnt
out1["n_off_lattice"] = len(out1["grid_mismatch"])
out1["lattice"] = "12표본 x 30문항 평균은 k/360 격자(0.2778%p 간격). 무작위 값이 0.1 반올림으로 격자와 맞을 확률은 약 36%인데 실제로는 대부분 일치하고, 일부 칸(특히 SFT 행)은 격자에서 0.1-0.2 벗어난다. 일부 실행의 분모가 360이 아닐 가능성(원인 미상)"
for m_ in ("1.7B",):
    pass
# 표 2 OPSD(step 100), OPSD(peak) 대 표 5
t25 = {}
for m, bm in T5.items():
    step100 = [bm[b][4] for b in BENCH]
    peak = [max(bm[b][1:]) for b in BENCH]
    avg_by_ckpt = [round(sum(bm[b][i] for b in BENCH) / 3, 2) for i in range(5)]  # Base,25,50,75,100
    t25[m] = {"step100_ok": step100 == T2[m]["OPSD_100"][:3], "peak_ok": peak == T2[m]["OPSD_peak"][:3],
              "avg_by_checkpoint": avg_by_ckpt, "best_single_ckpt_avg": max(avg_by_ckpt[1:]), "peak_row_avg": T2[m]["OPSD_peak"][3],
              "peak_row_minus_best_ckpt": round(T2[m]["OPSD_peak"][3] - max(avg_by_ckpt[1:]), 2),
              "peak_row_checkpoints": [int(np.argmax(bm[b][1:])) * 25 + 25 if max(bm[b][1:]) == T2[m]["OPSD_peak"][BENCH.index(b)] else None for b in BENCH],
              "gain_step100_vs_base": round(T2[m]["OPSD_100"][3] - T2[m]["Base"][3], 2),
              "gain_peak_vs_base": round(T2[m]["OPSD_peak"][3] - T2[m]["Base"][3], 2)}
out1["table5_vs_table2"] = t25
R["s1_consistency"] = out1

# ---------------------------------------------------------------- 2. 그림 3 대 표 2 (1.7B)
f3 = {b: DIG["fig3_" + b] for b in BENCH}
g = {b: [round(p[1], 1) for p in f3[b]["GRPO"]] for b in BENCH}
o = {b: [round(p[1], 1) for p in f3[b]["OPSD"]] for b in BENCH}
out2 = {"opsd_fig3_equals_table5": all(o[b] == T5["1.7B"][b] for b in BENCH),  # 점 5개(Base, 25, 50, 75, 100)
        "grpo_fig3_curve": g, "grpo_fig3_max_over_25_100": {b: max(g[b][1:]) for b in BENCH},
        "grpo_table2_peak": dict(zip(BENCH, T2["1.7B"]["GRPO_peak"][:3]))}
out2["grpo_fig3_max_avg"] = round(sum(out2["grpo_fig3_max_over_25_100"].values()) / 3, 2)
out2["grpo_fig3_avg_by_step"] = [round(sum(g[b][i] for b in BENCH) / 3, 2) for i in range(5)]
out2["grpo_avg_panel_points"] = [round(p[1], 2) for p in DIG["fig3_Average_tokens_x1e6"]["GRPO"]]
out2["opsd_avg_panel_points"] = [round(p[1], 2) for p in DIG["fig3_Average_tokens_x1e6"]["OPSD"]]
out2["table2_grpo_below_own_curve"] = {b: round(out2["grpo_fig3_max_over_25_100"][b] - out2["grpo_table2_peak"][b], 2) for b in BENCH}
out2["opsd100_minus_grpo_fig3max_avg"] = round(T2["1.7B"]["OPSD_100"][3] - out2["grpo_fig3_max_avg"], 2)
R["s2_fig3_vs_table2"] = out2

# ---------------------------------------------------------------- 3. 잡음 기준
# (a) 12표본 평균의 표준오차 상한: 문항 30, 문항별 정답률 p, SE = sqrt(sum p(1-p)/12)/30, 최대는 p=0.5
se_max12 = math.sqrt(30 * 0.25 / 12) / 30 * 100
# (b) OP2SD 재평가의 48표본 MC 표준오차 -> 12표본으로 환산(x2)
se48 = float(np.mean(OP2SD_SE48))
se12 = 2 * se48
noise = {"se12_upper_bound_pt": round(se_max12, 2), "op2sd_se48_mean_pt": round(se48, 2), "op2sd_se48_range": [min(OP2SD_SE48), max(OP2SD_SE48)],
         "se12_from_op2sd_pt": round(se12, 2), "se_diff_two_benchmark_cells_pt": round(se12 * math.sqrt(2), 2),
         "se_avg3_pt": round(se12 / math.sqrt(3), 2), "se_diff_avg3_pt": round(se12 / math.sqrt(3) * math.sqrt(2), 2),
         "note": "디코딩 잡음만. 학습 실행 간 분산은 포함하지 않음(단일 실행)"}


def emax(k):
    f = lambda x: k * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1)
    return integrate.quad(f, -10, 10)[0]


noise["E_max_of_k_std_normals"] = {str(k): round(emax(k), 3) for k in (2, 4, 5, 8, 10)}
noise["selection_inflation_pt"] = {"OPSD_4_checkpoints": round(emax(4) * se12, 2), "GRPO_8_checkpoints": round(emax(8) * se12, 2),
                                   "note": "참 변화가 없을 때 칸별 최댓값 선택이 더하는 기대 상승(디코딩 잡음만, SE12 기준)"}
R["s3_noise"] = noise

# 표 2 격차와 z (평균 열은 SE_diff_avg3, 칸은 SE_diff)
gaps = {}
for m, rows in T2.items():
    d = {}
    for name, a, b in [("OPSD100-GRPOpeak", "OPSD_100", "GRPO_peak"), ("OPSDpeak-GRPOpeak", "OPSD_peak", "GRPO_peak"),
                       ("OPSD100-Base", "OPSD_100", "Base"), ("OPSDpeak-Base", "OPSD_peak", "Base"), ("GRPOpeak-Base", "GRPO_peak", "Base"),
                       ("SFT-Base", "SFT", "Base")]:
        cells = [round(rows[a][i] - rows[b][i], 1) for i in range(3)]
        avg = round(rows[a][3] - rows[b][3], 1)
        d[name] = {"cells": cells, "avg": avg, "z_cells": [round(c / noise["se_diff_two_benchmark_cells_pt"], 2) for c in cells],
                   "z_avg": round(avg / noise["se_diff_avg3_pt"], 2)}
    gaps[m] = d
R["s3_table2_gaps"] = gaps

# 표 5 체크포인트 간 변동(4B, 8B 칸): 평균 변화가 없다고 보고 단계 간 표준편차를 잡음 척도로 비교
steps = {}
for m, bm in T5.items():
    sd = [float(np.std(bm[b][1:], ddof=1)) for b in BENCH]
    steps[m] = {"sd_across_4_checkpoints": [round(x, 2) for x in sd], "mean_sd": round(float(np.mean(sd)), 2)}
R["s3_checkpoint_sd"] = steps

# ---------------------------------------------------------------- 4. 그림 3 가로축 산술
ox = [p[0] for p in DIG["fig3_Average_tokens_x1e6"]["OPSD"]]
gx = [p[0] for p in DIG["fig3_Average_tokens_x1e6"]["GRPO"]]
steps_ = [0, 25, 50, 75, 100]
opsd_nominal = [s * 32 * 1024 / 1e6 for s in steps_]
grpo_nominal_8x = [s * 32 * 8 * 1024 / 1e6 for s in steps_]
grpo_cap16k = [s * 32 * 8 * 16000 / 1e6 for s in steps_]
R["s4_token_axis"] = {
    "opsd_x_digitized": ox, "opsd_x_nominal_32x1024": [round(x, 4) for x in opsd_nominal],
    "grpo_x_digitized": gx, "grpo_x_nominal_32x8x1024": [round(x, 4) for x in grpo_nominal_8x],
    "grpo_x_if_every_completion_hit_16k_cap": [round(x, 1) for x in grpo_cap16k],
    "grpo_over_opsd_x_at_step100": round(gx[-1] / ox[-1], 3),
    "max_rel_err_opsd": round(max(abs(a - b) / b for a, b in zip(ox[1:], opsd_nominal[1:])), 4),
    "max_rel_err_grpo": round(max(abs(a - b) / b for a, b in zip(gx[1:], grpo_nominal_8x[1:])), 4),
    "implied_grpo_tokens_per_completion_if_256_completions_per_step": round(gx[-1] * 1e6 / (100 * 256), 1),
    "implied_grpo_tokens_per_completion_if_32_completions_per_step": round(gx[-1] * 1e6 / (100 * 32), 1),
    "text_ratio_cap": round(8 * 16000 / 1024, 1),
    "plot_ratio": round(gx[-1] / ox[-1], 2),
}

# ---------------------------------------------------------------- 5. 비용 모델 (식 검산, FLOPs 대리량)
# 단위: 토큰 하나의 순전파 = 1 (2N FLOPs). 역전파 = 2, 활성 재계산(gradient checkpointing) = 1 -> 학습 토큰 = 4.
# OPSD 한 문항: 학생 생성 G토큰(디코딩) + 학생 학습 4(P+G) + 교사 순전파 (P+S+G). GRPO 한 문항(8표본, 길이 g): 8 x [디코딩 g + 4(P+g)].
P = 150  # 문제 프롬프트 토큰(가정)
G = 1024
cost = []
for S in (500, 2000, 8000, 16000):
    opsd = G + 4 * (P + G) + (P + S + G)
    row = {"S_reference_tokens": S, "opsd_per_prompt_units": opsd, "opsd_decode_tokens": G, "opsd_teacher_fwd_tokens": P + S + G}
    for g_ in (1024, 4000, 8000, 16000):
        grpo = 8 * (g_ + 4 * (P + g_))
        row[f"ratio_grpo_g{g_}_over_opsd"] = round(grpo / opsd, 1)
    cost.append(row)
R["s5_cost_model"] = {"assumptions": "P=150 프롬프트 토큰, G=1024, LoRA와 어텐션의 문맥 길이 항, 디코딩 메모리 병목 무시. S는 교사 문맥의 참조 풀이 길이(논문 미보고)",
                      "rows": cost,
                      "per_step_note": "OPSD 32 문항/스텝, GRPO는 (A) 32 문항 x 8 또는 (B) 4 문항 x 8; 같은 스텝에서 소비 문항 수가 다를 수 있음"}
# 스텝당 비교(읽기 A: 둘 다 32 문항/스텝)
perstep = []
for S in (500, 2000, 8000, 16000):
    opsd = 32 * (G + 4 * (P + G) + (P + S + G))
    for g_ in (1024, 8000):
        grpo = 32 * 8 * (g_ + 4 * (P + g_))
        perstep.append({"S": S, "g": g_, "ratio_grpo_over_opsd_per_step_reading_A": round(grpo / opsd, 1)})
R["s5_cost_model"]["per_step_reading_A"] = perstep

# ---------------------------------------------------------------- 6. 식 검산: JSD_beta 극한, 클리핑 기울기
rng = np.random.default_rng(0)  # 고정 배열 생성용(표본 평균이 아님)
V = 8
zt = rng.normal(size=V) * 1.5
zs = rng.normal(size=V) * 1.5
sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
pT, pS = sm(zt), sm(zs)
kl = lambda p, q: float(np.sum(p * np.log(p / q)))


def jsd(beta):
    m = beta * pT + (1 - beta) * pS
    return beta * kl(pT, m) + (1 - beta) * kl(pS, m)


eps = 1e-6
R["s6_eq7"] = {
    "JSD_beta0_exact": jsd(0.0), "JSD_beta1_exact": jsd(1.0),
    "JSD_eps_over_eps": jsd(eps) / eps, "KL_T_S": kl(pT, pS),
    "JSD_1minus_eps_over_eps": jsd(1 - eps) / eps, "KL_S_T": kl(pS, pT),
    "note": "식 7의 JSD_beta는 beta=0,1에서 0이고, beta->0에서 beta*KL(pT||pS), beta->1에서 (1-beta)*KL(pS||pT)로 수렴한다. "
            "코드는 beta==0이면 F.kl_div(student_logp, teacher_logp, log_target=True)=KL(pT||pS), beta==1이면 KL(pS||pT)를 직접 계산한다."}

# 점별 클리핑: loss = sum_v min(l_v, tau), l_v = pT log(pT/pS). logit z(학생)에 대한 해석적 기울기
def loss_clip(z, tau):
    p = sm(z)
    l = pT * np.log(pT / p)
    return float(np.minimum(l, tau).sum())


def grad_clip(z, tau):
    p = sm(z)
    l = pT * np.log(pT / p)
    keep = l <= tau  # PyTorch clamp(max=tau)의 역전파는 l <= tau인 원소에서만 기울기를 통과시킨다(문서화된 동작; 여기서는 실행하지 않음)
    # d l_v / d z_u = -pT_v (delta_vu - p_u)
    g = np.zeros(V)
    for v in np.where(keep)[0]:
        g += -pT[v] * (np.eye(V)[v] - p)
    return g, keep


def fd_grad(z, tau, h=1e-6):
    g = np.zeros(V)
    for i in range(V):
        e = np.zeros(V); e[i] = h
        g[i] = (loss_clip(z + e, tau) - loss_clip(z - e, tau)) / (2 * h)
    return g


clip_res = []
for tau in (1e6, 0.05, 0.01, 1e-7):
    g_an, keep = grad_clip(zs, tau)
    g_fd = fd_grad(zs, tau)
    # 같은 기울기 = 남긴 집합 S에 대한 부분 교차엔트로피 -sum_{v in S} pT_v log pS_v 의 기울기
    gce = np.zeros(V)
    for v in np.where(keep)[0]:
        gce += -pT[v] * (np.eye(V)[v] - sm(zs))
    clip_res.append({"tau": tau, "kept_entries": int(keep.sum()), "of": V, "max_abs_err_vs_finite_diff": float(np.abs(g_an - g_fd).max()),
                     "max_abs_err_vs_partial_CE": float(np.abs(g_an - gce).max()),
                     "kept_entries_all_have_pT_le_pS": bool(np.all(pT[keep] <= pS[keep] + 1e-12)) if keep.sum() else None,
                     "loss_value": loss_clip(zs, tau), "unclipped_KL": kl(pT, pS)})
R["s6_clip"] = {"rows": clip_res, "pT": pT.round(4).tolist(), "pS": pS.round(4).tolist(),
                "note": "l_v = pT log(pT/pS)는 pT>pS인 원소에서만 양수. tau가 작으면 그런 원소는 min(l,tau)=tau로 기울기가 0이 되어, 남는 기울기는 pT<=pS인 원소(교사가 더 낮게 보는 토큰)의 부분 교차엔트로피뿐이다."}

# ---------------------------------------------------------------- 7. 표 3, 4, 6
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


t3 = {k: {"step50-base": round(v[1] - v[0], 1), "step100-base": round(v[2] - v[0], 1)} for k, v in T3.items()}
t3["forward_minus_jsd_step100"] = round(T3["forward"][2] - T3["jsd0.5"][2], 1)
t3["forward_minus_reverse_step100"] = round(T3["forward"][2] - T3["reverse"][2], 1)
t3["z_forward_minus_jsd_step100"] = round(t3["forward_minus_jsd_step100"] / noise["se_diff_two_benchmark_cells_pt"], 2)
t3["z_forward_minus_reverse_step100"] = round(t3["forward_minus_reverse_step100"] / noise["se_diff_two_benchmark_cells_pt"], 2)
t3["note"] = "표 3은 AIME25 30문항, 칸당 단일 실행. 1.7B 순방향 KL은 step 50(43.9)에서 step 100(41.1)로 2.8 하락."
R["s7_table3"] = t3
# pass@8: 문항 30, 12표본에서의 비편향 추정. 문항별 pass@8의 분산 상한: 0.25 -> SE <= 0.5/sqrt(30)
se_p8 = 0.5 / math.sqrt(30) * 100
R["s7_table4"] = {"diff_AIME25": round(T4["full_vocab"]["AIME25"] - T4["sampled_token"]["AIME25"], 1),
                  "diff_HMMT25": round(T4["full_vocab"]["HMMT25"] - T4["sampled_token"]["HMMT25"], 1),
                  "se_pass8_upper_bound_pt": round(se_p8, 2),
                  "z_diff_upper_bound_unpaired": {"AIME25": round(2.0 / (se_p8 * math.sqrt(2)), 2), "HMMT25": round(2.7 / (se_p8 * math.sqrt(2)), 2)},
                  "note": "pass@8 평균 격차 2.0, 2.7 = 문항 0.6, 0.8개 분량. 짝지은 문항별 자료가 없어 짝 검정 불가."}
t6 = {}
for (s, t), mm in T6.items():
    for m, (st, ma, ot) in mm.items():
        t6[f"S-{s}/T-{t}/{m}"] = {"style_over_math": round(st / ma, 1), "other_over_math": round(ot / ma, 1)}
R["s7_table6"] = {"ratios": t6, "chosen_row": "S-off/T-on",
                  "note": "표 6은 범주별 토큰당 평균 KL(10문항). 범주 빈도가 없어 '손실 기여 비중'은 계산 불가. 선택된 행(S-off/T-on)에서 'Other'가 Math의 1.8-4.2배."}

# ---------------------------------------------------------------- 8. 그림 4, 5
f4 = DIG["fig4_AIME24_clip"]
f5a = DIG["fig5_AIME25_len"]
f5b = DIG["fig5_AIME24_len"]
vals = lambda L: [round(p[1], 1) for p in L]
R["s8_fig4_5"] = {
    "fig4_noclip": vals(f4["no_clip_or_len4096"]), "fig4_clip": vals(f4["clip_or_len1024"]),
    "fig4_diff_clip_minus_noclip": [round(a - b, 1) for a, b in zip(vals(f4["clip_or_len1024"]), vals(f4["no_clip_or_len4096"]))],
    "fig5_AIME25_len4096": vals(f5a["no_clip_or_len4096"]), "fig5_AIME25_len1024": vals(f5a["clip_or_len1024"]),
    "fig5_AIME24_len4096": vals(f5b["no_clip_or_len4096"]), "fig5_AIME24_len1024": vals(f5b["clip_or_len1024"]),
    "fig5_diff_4096_minus_1024_AIME24": [round(a - b, 1) for a, b in zip(vals(f5b["no_clip_or_len4096"]), vals(f5b["clip_or_len1024"]))],
    "fig5_diff_4096_minus_1024_AIME25": [round(a - b, 1) for a, b in zip(vals(f5a["no_clip_or_len4096"]), vals(f5a["clip_or_len1024"]))],
    "z_fig4_step100": round((vals(f4["clip_or_len1024"])[-1] - vals(f4["no_clip_or_len4096"])[-1]) / noise["se_diff_two_benchmark_cells_pt"], 2),
}

# ---------------------------------------------------------------- 9. 0-표준편차 비율(그림 3 우측)
zs_ = [p[1] for p in DIG["fig3_ZeroStdFrac"]["GRPO"]]
mean_z = float(np.mean(zs_))
units_mult20 = all(abs(x * 20 - round(x * 20)) < 1e-6 for x in zs_)
n_units = 20 * len(zs_)
k = round(mean_z * n_units)
R["s9_zero_std"] = {"values": zs_, "mean": round(mean_z, 3), "all_values_multiples_of_0.05": units_mult20,
                    "wilson95_if_20_units_per_point_independent": wilson(k, n_units),
                    "note": "단위(그룹인지 배치인지)가 논문에 없다. 점당 20단위라면 점 하나의 SE는 약 0.10"}

# ---------------------------------------------------------------- 10. OP2SD 재평가와 논문 비교
paper_base = {b: T5["1.7B"][b][0] for b in BENCH}
paper_gain = {"AIME24": T5["1.7B"]["AIME24"][4] - 51.5, "AIME25": T5["1.7B"]["AIME25"][2] - 36.7, "HMMT25": T5["1.7B"]["HMMT25"][4] - 23.1}
op = {}
for b, (b0, bse, o0, ose, step) in OP2SD.items():
    op[b] = {"op2sd_base": b0, "op2sd_opsd": o0, "op2sd_step": step, "op2sd_gain": round(o0 - b0, 2), "paper_gain_same_step": round(paper_gain[b], 1),
             "gain_gap": round(paper_gain[b] - (o0 - b0), 2)}
R["s10_op2sd"] = {"rows": op, "note": "OP2SD 저장소는 OPSD를 자체 실행해 4 디코딩 시드로 재평가(학습은 1회). 1.7B 사고 모드. 같은 스텝 비교(AIME24 100, AIME25 50, HMMT25 100)"}

# ---------------------------------------------------------------- 11. 판본별 표 2 (v1 대 v4)
v4_over_v1 = {}
for m in ("8B", "4B", "1.7B"):
    v4_over_v1[m] = {"v1_gain_OPSD_over_base_avg4bench": round(V1[m]["OPSD"][4] - V1[m]["Base"][4], 1),
                     "v1_gain_GRPO_over_base_avg4bench": round(V1[m]["GRPO"][4] - V1[m]["Base"][4], 1),
                     "v4_gain_OPSDpeak_over_base_avg3bench": round(T2[m]["OPSD_peak"][3] - T2[m]["Base"][3], 1),
                     "v4_gain_GRPOpeak_over_base_avg3bench": round(T2[m]["GRPO_peak"][3] - T2[m]["Base"][3], 1)}
R["s11_versions"] = v4_over_v1

(HERE / "recompute_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: R[k] for k in ("s1_consistency", "s2_fig3_vs_table2", "s3_noise", "s4_token_axis")}, indent=1, ensure_ascii=False, default=float)[:6000])
