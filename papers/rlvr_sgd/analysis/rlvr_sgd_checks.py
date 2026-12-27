"""arXiv:2602.07729 (Do We Need Adam? RLVR with SGD) 표 재계산과 검산.
의존: numpy, scipy(없으면 math만). 실행: python analysis/rlvr_sgd_checks.py -> analysis/rlvr_sgd_checks_results.json
몬테카를로, 학습, 모델 추론 없음. 모든 값은 논문 표·본문의 숫자이거나 닫힌 식·결정적 구적이다.
"""
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
res = {}

# ---------------------------------------------------------------- 표 2 (GRPO, 수학)
BENCH = ["MATH500", "AIME24", "AIME25", "AMC", "Olym", "GPQA"]
N = {"MATH500": 500, "AIME24": 30, "AIME25": 30, "AMC": 83, "Olym": 675, "GPQA": 198}
T2 = {  # (모델, 길이): {옵티마이저: [6개 벤치, 표의 Mean]}
    ("Qwen3-8B", "3K"): {"AdamW": [89.2, 50.0, 43.3, 60.2, 51.1, 39.9, 55.6], "SGD": [87.4, 56.7, 43.4, 57.8, 48.3, 40.9, 55.8],
                         "SGD+Mom": [86.2, 23.3, 20.0, 63.9, 48.3, 40.9, 47.1], "RMSProp": [89.6, 60.0, 40.0, 63.9, 49.6, 41.9, 57.5]},
    ("Qwen3-8B", "8K"): {"AdamW": [93.8, 63.3, 66.7, 74.7, 60.1, 58.1, 69.5], "SGD": [95.0, 63.3, 63.3, 80.7, 59.7, 58.1, 70.0],
                         "SGD+Mom": [92.6, 60.0, 53.3, 81.9, 58.5, 57.6, 67.3], "RMSProp": [94.8, 83.3, 63.3, 72.3, 60.0, 53.0, 71.1]},
    ("Qwen3-1.7B", "3K"): {"AdamW": [80.2, 50.0, 36.7, 49.4, 38.2, 21.2, 46.0], "SGD": [82.6, 46.7, 36.7, 50.6, 43.1, 31.8, 48.6],
                           "SGD+Mom": [82.8, 50.0, 36.7, 55.4, 41.2, 27.3, 48.9], "RMSProp": [80.8, 40.0, 43.3, 53.0, 42.7, 20.7, 46.8]},
    ("Qwen3-1.7B", "8K"): {"AdamW": [85.6, 66.7, 46.7, 63.8, 47.9, 38.4, 58.2], "SGD": [86.2, 56.7, 43.3, 65.1, 49.2, 40.4, 56.8],
                           "SGD+Mom": [86.2, 60.0, 43.3, 67.5, 48.6, 40.4, 57.7], "RMSProp": [85.6, 63.3, 50.0, 66.3, 50.2, 38.4, 59.0]},
    ("Llama-3.1-8B", "3K"): {"AdamW": [58.4, 23.3, 23.3, 26.5, 21.3, 22.2, 29.2], "SGD": [56.2, 30.0, 13.3, 30.1, 21.5, 25.3, 29.4],
                             "SGD+Mom": [54.8, 30.0, 16.7, 21.4, 19.6, 21.7, 27.4], "RMSProp": [54.0, 30.0, 20.0, 27.7, 18.4, 26.7, 29.5]},
    ("Llama-3.1-8B", "8K"): {"AdamW": [58.4, 20.0, 16.7, 26.5, 21.2, 22.7, 27.6], "SGD": [56.2, 26.7, 16.7, 31.3, 23.0, 23.7, 29.6],
                             "SGD+Mom": [54.4, 30.0, 20.0, 21.7, 19.6, 21.7, 27.9], "RMSProp": [53.8, 30.0, 13.3, 27.7, 18.5, 26.8, 28.4]},
}


def kn(v, n):
    """v(%)가 k/n의 소수 첫째 자리 반올림인 k 목록."""
    return [k for k in range(n + 1) if abs(round(100 * k / n, 1) - v) < 1e-9 or abs(100 * k / n - v) < 0.05 + 1e-9]


mean_check, gran_fail = [], []
for key, d in T2.items():
    for opt, row in d.items():
        m = sum(row[:6]) / 6
        mean_check.append({"cfg": f"{key[0]} {key[1]} {opt}", "table": row[6], "recomputed": round(m, 2), "ok": abs(m - row[6]) <= 0.051})
        for b, v in zip(BENCH, row[:6]):
            ks = [k for k in range(N[b] + 1) if abs(100 * k / N[b] - v) <= 0.0501]
            if not ks:
                gran_fail.append((key, opt, b, v))
res["t2_mean_recompute"] = {"n_rows": len(mean_check), "n_ok": sum(c["ok"] for c in mean_check), "bad": [c for c in mean_check if not c["ok"]]}
res["t2_granularity"] = {"N": N, "n_cells": 6 * 4 * 6, "not_k_over_n": gran_fail}

# SGD - AdamW 차이
diffs = {}
wins = ties = losses = 0
for key, d in T2.items():
    dm = d["SGD"][6] - d["AdamW"][6]
    per = [round(s - a, 1) for s, a in zip(d["SGD"][:6], d["AdamW"][:6])]
    diffs[f"{key[0]} {key[1]}"] = {"mean_diff_table": round(dm, 1), "per_bench": dict(zip(BENCH, per))}
    for x in per:
        wins += x > 0
        ties += x == 0
        losses += x < 0
res["t2_sgd_minus_adamw"] = diffs
from math import comb
_n = wins + losses
_p = sum(comb(_n, i) for i in range(wins, _n + 1)) / 2**_n
res["t2_bench_cells_sgd_vs_adamw"] = {"sgd_higher": wins, "tie": ties, "sgd_lower": losses, "sign_test_one_sided_p": round(_p, 3), "sign_test_two_sided_p": round(min(1, 2 * _p), 3),
                                      "note": "36칸(6구성 x 6벤치), 동점 제외. 벤치 칸은 같은 문항을 공유해 독립이 아님"}
c3 = {k: [round(d["SGD"][i] - d["AdamW"][i], 1) for i in range(6)] for k, d in {f"{a} {b}": v for (a, b), v in T2.items()}.items() if k.endswith("3K")}
res["t2_3K_per_bench_diffs"] = c3
res["t2_3K_means_sgd_higher"] = {f"{a} {b}": d["SGD"][6] > d["AdamW"][6] for (a, b), d in T2.items() if b == "3K"}


def se_diff(p1, p2, n, rho):
    """두 실행의 정확도 차의 표준오차(문항 추출 오차만). rho = 문항별 맞음의 상관(짝). p(1-p) 상한 사용."""
    v = p1 * (1 - p1) / n + p2 * (1 - p2) / n - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2)) / n
    return math.sqrt(max(v, 0))


def mean_diff_se(row_s, row_a, rho):
    v = 0.0
    for b, s, a in zip(BENCH, row_s[:6], row_a[:6]):
        v += se_diff(s / 100, a / 100, N[b], rho) ** 2
    return 100 * math.sqrt(v) / 6


se_tab = {}
for key, d in T2.items():
    dm = d["SGD"][6] - d["AdamW"][6]
    se_tab[f"{key[0]} {key[1]}"] = {"diff": round(dm, 2), **{f"se_rho{r}": round(mean_diff_se(d["SGD"], d["AdamW"], r), 2) for r in (0.0, 0.5, 0.8)}}
res["t2_mean_diff_se"] = se_tab
dms = [v["diff"] for v in se_tab.values()]
res["t2_pooled"] = {"mean_diff": round(float(np.mean(dms)), 2), "n_cfg": len(dms)}
for r in (0.0, 0.5, 0.8):
    # 6개 구성의 평균. 문항은 같고 모델은 다르므로 독립 가정은 낙관적(SE가 작게 나옴)
    se = math.sqrt(sum(v[f"se_rho{r}"] ** 2 for v in se_tab.values())) / 6
    mean = float(np.mean(dms))
    res["t2_pooled"][f"se_rho{r}"] = round(se, 2)
    res["t2_pooled"][f"tost90_ci_rho{r}"] = [round(mean - 1.645 * se, 2), round(mean + 1.645 * se, 2)]
res["t2_pooled"]["note"] = "TOST 90% 구간이 동등 한계(예: ±2점) 안에 들어와야 동등. 훈련 시드 분산과 구성 간 문항 공유는 반영하지 않아 구간이 낙관적"

# ---------------------------------------------------------------- 표 3 (코드)
T3 = {"4K": {"AdamW": [44.0, 54.9, 37.0, 47.0, 39.3, 64.4, 46.8, 72.2], "SGD": [49.3, 56.1, 44.1, 50.6, 49.6, 65.2, 59.0, 73.0], "d1": 8.7, "d10": 1.6},
      "8K": {"AdamW": [43.7, 54.9, 37.0, 46.3, 40.9, 65.2, 49.0, 73.5], "SGD": [49.0, 56.7, 44.5, 50.0, 50.1, 65.4, 60.5, 75.1], "d1": 8.3, "d10": 1.8}}
t3 = {}
for L, d in T3.items():
    a, s = d["AdamW"], d["SGD"]
    d1 = np.mean([s[i] - a[i] for i in (0, 2, 4, 6)])
    d10 = np.mean([s[i] - a[i] for i in (1, 3, 5, 7)])
    t3[L] = {"table_d1": d["d1"], "recomp_d1": round(float(d1), 3), "table_d10": d["d10"], "recomp_d10": round(float(d10), 3),
             "per_bench_d1": [round(s[i] - a[i], 1) for i in (0, 2, 4, 6)], "per_bench_d10": [round(s[i] - a[i], 1) for i in (1, 3, 5, 7)]}
res["t3_recompute"] = t3
# pass@10 값이 k/N인 N 후보(문제 수)
cands = {}
for nm, idx in {"HumanEval": 1, "HumanEval+": 3, "MBPP": 5, "MBPP+": 7}.items():
    vals = [T3[L][o][idx] for L in T3 for o in ("AdamW", "SGD")]
    ok = [n for n in range(100, 1001) if all(any(abs(100 * k / n - v) <= 0.0501 for k in range(n + 1)) for v in vals)]
    cands[nm] = ok[:12]
res["t3_pass10_N_candidates"] = cands
# 비짝 SE로 pass@1 차이의 z (문제 수 164, MBPP는 378 가정)
zs = {}
for L, d in T3.items():
    a, s = d["AdamW"], d["SGD"]
    row = {}
    for nm, i, n in (("HumanEval", 0, 164), ("HumanEval+", 2, 164), ("MBPP", 4, 399), ("MBPP+", 6, 378)):
        row[nm] = {"diff": round(s[i] - a[i], 1), **{f"z_rho{r}": round((s[i] - a[i]) / (100 * se_diff(s[i] / 100, a[i] / 100, n, r)), 2) for r in (0.0, 0.5, 0.8)}}
    zs[L] = row
res["t3_z"] = zs
res["t3_note"] = "HumanEval과 HumanEval+, MBPP와 MBPP+는 같은 문제의 다른 테스트라 독립 표본이 아님(문제 집합 2개). 문제 수는 HumanEval 164, MBPP 399(pass@10 값이 k/N이 되는 N은 399, 500, 974 중 하나이고 MBPP+는 378 또는 974라 MBPP와 MBPP+의 문제 수가 같다고 볼 수 없음), MBPP+ 378 가정"

# ---------------------------------------------------------------- 표 5, 6
T5 = {"Qwen3-8B": {"AdamW": [81.8, 56.6, 45.6, 31.8, 54.0], "SGD": [80.0, 55.5, 44.7, 46.5, 56.7]},
      "Qwen3-1.7B": {"AdamW": [73.2, 43.4, 34.2, 14.6, 41.4], "SGD": [73.2, 37.4, 30.8, 26.3, 41.9]}}
t5 = {}
for m, d in T5.items():
    row = {}
    for o, v in d.items():
        row[o] = {"table_mean": v[4], "recomputed": round(sum(v[:4]) / 4, 2)}
    dd = [round(s - a, 1) for s, a in zip(d["SGD"][:4], d["AdamW"][:4])]
    nogp = round(sum(dd[:3]) / 3, 2)
    row["diff_math_amc_oly_gpqa"] = dd
    row["mean_diff_without_gpqa"] = nogp
    t5[m] = row
res["t5_ppo"] = t5
T6 = {"8K": {"AdamW": [85.2, 56.7, 36.7, 67.5, 53.9, 46.0, 57.1], "SGD": [84.2, 46.7, 43.3, 66.5, 53.5, 44.6, 56.5]},
      "16K": {"AdamW": [85.8, 73.3, 56.7, 67.5, 55.9, 47.5, 64.5], "SGD": [85.1, 66.7, 60.0, 71.1, 53.9, 41.1, 63.0]}}
res["t6_rlve"] = {L: {o: {"table": v[6], "recomputed": round(sum(v[:6]) / 6, 2)} for o, v in d.items()} for L, d in T6.items()}
res["t6_mean_mismatch"] = [f"{L} {o}: 표 {v[6]} 대 재계산 {round(sum(v[:6])/6,2)}" for L, d in T6.items() for o, v in d.items() if abs(sum(v[:6]) / 6 - v[6]) > 0.051]
res["t6_adamw8k_if_aime25_33.3"] = round((sum(T6["8K"]["AdamW"][:6]) - 36.7 + 33.3) / 6, 2)
res["t6_diffs"] = {L: round(d["SGD"][6] - d["AdamW"][6], 1) for L, d in T6.items()}

# ---------------------------------------------------------------- 표 4 희소성 비
T4 = {"Math Qwen3-8B": (91.30, 99.99), "Math Qwen3-1.7B": (91.09, 99.94), "Code Qwen3-1.7B": (92.01, 99.94), "RLVE Qwen3-1.7B": (86.69, 99.84),
      "PPO Qwen3-8B (본문)": (87.9, 99.92), "PPO Qwen3-1.7B (본문)": (89.02, 99.98)}
t4 = {}
for k, (a, s) in T4.items():
    ua, us = 100 - a, 100 - s
    dec = 0.005 if k.startswith(("Math", "Code", "RLVE", "PPO Qwen3-1.7B")) else 0.005  # 소수 둘째 자리 반올림
    lo = ua / (us + dec) if us + dec > 0 else None
    hi = ua / max(us - dec, 1e-9)
    t4[k] = {"adamw_updated_pct": round(ua, 2), "sgd_updated_pct": round(us, 3), "ratio": round(ua / us, 0), "ratio_range_given_rounding": [round(lo, 0), round(hi, 0)]}
res["t4_ratio"] = t4
res["t4_abstract_claims"] = {"abstract": "fewer than 0.02% and >1000x", "intro": "0.02%-0.46%, nearly 500x",
                             "table_max_ratio": max(v["ratio"] for v in t4.values()), "n_settings_sgd_updated_le_0.02pct": sum(v["sgd_updated_pct"] <= 0.02 for v in t4.values())}

# ---------------------------------------------------------------- 그림 2: 제곱근 v의 분포
f2 = {"SFT": {"mu": 1.07e-6, "sigma": 5.11e-6}, "RL": {"mu": 8.83e-8, "sigma": 2.29e-7}}
res["fig2_sqrt_v"] = {k: {**v, "cv": round(v["sigma"] / v["mu"], 2)} for k, v in f2.items()}
res["fig2_sqrt_v"]["sigma_ratio"] = round(f2["SFT"]["sigma"] / f2["RL"]["sigma"], 1)
res["fig2_sqrt_v"]["mean_ratio"] = round(f2["SFT"]["mu"] / f2["RL"]["mu"], 1)
res["fig2_sqrt_v"]["cv_ratio"] = round(res["fig2_sqrt_v"]["SFT"]["cv"] / res["fig2_sqrt_v"]["RL"]["cv"], 2)
eff = 1e-6 / (8.83e-8 + 1e-8)
res["fig6_effective_lr"] = {"eta_over_(mean_sqrt_v+eps)": round(eff, 2), "sgd_lr": 0.1, "ratio_sgd_vs_adam_bulk_1_to_10": [0.1 / 1, 0.1 / 10]}

# ---------------------------------------------------------------- 메모리 산술
p = 1.7e9
res["memory"] = {"adamw_state_bytes_per_param": 12, "sgd_bytes_per_param": 4, "saving_GB_for_1.7B_total": round(8 * p / 1e9, 1),
                 "saving_GB_per_gpu_if_fsdp_4way": round(8 * p / 4 / 1e9, 1), "paper_optimizer_state_saving_GB": 13.6, "paper_peak_saving_GB": 15.7,
                 "shard_params_appendixD": 430e6, "shard_x4": 4 * 430e6}

# ---------------------------------------------------------------- bf16 반올림과 갱신 비율
def bf16_round(x):
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32)
    b = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return b.view(np.float32)


# (1) w가 bf16 격자 위에 있을 때 w+D의 반올림이 바뀌는 조건은 |D| > ulp/2 (정확 검사)
exps = range(-14, 0)
grid = np.array([(1 + m / 128) * 2.0**e for e in exps for m in range(128)], dtype=np.float32)
ulp = np.array([2.0**e / 128 for e in exps for m in range(128)], dtype=np.float64)
fr = np.array([0.3, 0.45, 0.49, 0.51, 0.55, 0.7, 1.5])  # D = fr * ulp
bad = 0
tot = 0
for f in fr:
    D = (f * ulp).astype(np.float64)
    w2 = bf16_round((grid.astype(np.float64) + D).astype(np.float32))
    changed = w2 != grid
    pred = f > 0.5
    bad += int((changed != pred).sum())
    tot += changed.size
res["bf16_exact_rule"] = {"n_checked": tot, "mismatch_with_|D|>ulp/2": bad}

# (2) w~N(0,sw^2), D~N(0,sD^2) 독립일 때 갱신된 비율: 닫힌 식(코시 비)과 결정적 구적
def frac_closed(s, r=2.0**-8):
    """s = sD/sw, r = 반 ulp / |w| (2^-9..2^-8, 가수에 따라). P(|D/w|>r)=1-(2/pi)arctan(r/s)."""
    return 1 - (2 / math.pi) * math.atan(r / s)


def frac_quad(s):
    """w의 bf16 구간 질량 x P(|D|>ulp/2) 정확 합 (sw=1). 격자: 지수 -20..4, 가수 128."""
    from math import erf, erfc, sqrt
    tot = 0.0
    for e in range(-24, 3):
        for m in range(128):
            lo = (1 + m / 128) * 2.0**e
            hi = lo + 2.0**e / 128
            mass = erf(hi / sqrt(2)) - erf(lo / sqrt(2))  # 양쪽 부호 합
            half = 2.0**e / 128 / 2
            tot += mass * erfc(half / (s * sqrt(2)))
    return tot


cmp = []
for s in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2):
    r_eff = 2.0**-8 / 1.44  # 가수 평균 1.44(= 1/ln2)에 해당하는 유효 문턱
    cmp.append({"s": s, "quad": round(frac_quad(s), 6), "closed_r_eff": round(frac_closed(s, r_eff), 6)})
res["bf16_updated_fraction_model"] = cmp


def solve_s(target, f):
    lo, hi = -9.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(10**mid) < target:
            lo = mid
        else:
            hi = mid
    return 10 ** ((lo + hi) / 2)


sA = solve_s(0.0870, frac_quad)
sS = solve_s(0.0001, frac_quad)
res["bf16_implied_scale"] = {"adamw_updated_8.7pct_s": sA, "sgd_updated_0.01pct_s": sS, "ratio_s": sA / sS,
                             "ratio_of_fractions": 0.0870 / 0.0001,
                             "sD_if_sw_0.02_adamw": sA * 0.02, "sD_if_sw_0.02_sgd": sS * 0.02,
                             "adam_randomwalk_sD_lr1e-6_T270": 1e-6 * math.sqrt(270), "adam_coherent_sD": 1e-6 * 270,
                             "note": "sw=0.02는 가정(공식 체크포인트 가중치 표준편차를 확인하지 못함). 갱신 비율은 sD/sw만의 함수"}
# 문턱이 절대 1e-5일 때(해석 2): |w|가 작아 ulp<2e-5인 가중치는 바뀌어도 '갱신 안 됨'으로 센다
sw = 0.02
ab = 0.0
from math import erf, sqrt
for e in range(-24, 3):
    for m in range(128):
        lo = (1 + m / 128) * 2.0**e
        hi = lo + 2.0**e / 128
        if 2.0**e / 128 / 2 <= 1e-5 / 2:  # 반 ulp <= 5e-6 (한 칸 변화 <= 1e-5)
            ab += erf(hi / sw / sqrt(2)) - erf(lo / sw / sqrt(2))
res["abs_threshold_reading"] = {"share_of_weights_with_one_ulp_step_le_1e-5_if_sw_0.02": round(ab, 4)}

# ---------------------------------------------------------------- 그림 5 판독
pts = json.load(open(ROOT / "analysis" / "fig5_points.json"))
f5 = {}
for k in ("adamw_1e-6", "sgd_1e-3", "sgd_1e-2", "sgd_1e-1", "sgd_1e0"):
    xy = np.array(pts[k])
    st, v = xy[:, 0], xy[:, 1]
    first = next((float(s) for s, y in zip(st, v) if y >= 0.5), None)
    last50 = v[st >= 223]
    blocks = np.array_split(last50, 5)
    bm = np.array([b.mean() for b in blocks])
    f5[k] = {"first_step_reward_ge_0.5": first, "end_value": round(float(v[-1]), 3), "mean_last50": round(float(last50.mean()), 3),
             "block_mean_sd": round(float(bm.std(ddof=1)), 4)}
f5["right_panel_final_reward"] = {str(lr): r for lr, r in pts["right_final_reward"]}
f5["right_minus_left_end"] = {k: round(dict((lr, r) for lr, r in pts["right_final_reward"])[lr] - f5[k]["end_value"], 3)
                              for k, lr in (("sgd_1e-3", 1e-3), ("sgd_1e-2", 1e-2), ("sgd_1e-1", 1e-1), ("sgd_1e0", 1e0))}
res["fig5"] = f5

# ---------------------------------------------------------------- 그림 4 판독: 갱신 비율의 단계별 성장
f4 = json.load(open(ROOT / "analysis" / "fig4_points.json"))
g = {}
for k, v in f4.items():
    a = np.array(v)
    upd = 100 - a[:, 1]
    row = {"steps": a[:, 0].tolist(), "updated_pct": [round(float(x), 3) for x in upd]}
    if upd[0] > 0.015 and upd[-1] > 0.015:
        row["ratio_250_over_50"] = round(float(upd[-1] / upd[0]), 2)
        row["exponent"] = round(float(math.log(upd[-1] / upd[0]) / math.log(5)), 2)
    g[k] = row
res["fig4_updated_fraction_growth"] = g
res["fig4_note"] = "그림 4의 y축은 희소성(%)이라 SGD의 0.01% 단위 변화는 눈에 안 보임. 8B의 SGD는 읽기 해상도(0.01%p)에 막혀 비를 못 구함. 1.7B는 0.02 -> 0.06%"

# ---------------------------------------------------------------- 유효 랭크 기준선 (밀집 가우시안 n x n, 99% 에너지)
def mp_rank99(n):
    """n x n 가우시안의 특이값 제곱이 따르는 Marchenko-Pastur(비 1) 분포로 99% 에너지 랭크 비율을 구한다(결정적 구적)."""
    # 비 1: 밀도 f(x)=sqrt((4-x)/x)/(2 pi), x in (0,4), 평균 1. 큰 값부터 에너지 누적.
    xs = np.linspace(1e-9, 4 - 1e-9, 400001)
    f = np.sqrt((4 - xs) / xs) / (2 * math.pi)
    dx = xs[1] - xs[0]
    mass, energy = f * dx, xs * f * dx
    cum_e = np.cumsum(energy[::-1])  # 큰 값부터
    cum_m = np.cumsum(mass[::-1])
    i = int(np.searchsorted(cum_e / cum_e[-1], 0.99))
    return float(cum_m[i] / cum_m[-1]) * n


res["dense_gaussian_rank99"] = {"n=2048": round(mp_rank99(2048)), "n=4096": round(mp_rank99(4096)), "paper_rank_adamw_8B": 88.48, "paper_rank_sgd_8B": 26.11,
                                "paper_rank_adamw_1.7B": 87.79, "paper_rank_sgd_1.7B": 24.30}

json.dump(res, open(ROOT / "analysis" / "rlvr_sgd_checks_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
