"""Star Elastic 표 재계산과 표본 오차 검정 (numpy 없이 표준 라이브러리만, 수 초).
입력은 논문 표 1·4·7·9·10·14를 옮겨 적은 값. 출력: table_stats_results.json
"""
import json, math

# ---------- 표 1 (논문 p.8) ----------
COLS = ["E12", "E23", "E30", "Parent30", "Qwen3_30B"]
T1 = {
 "AIME-2025": [78.54, 85.63, 88.54, 87.92, 80.00],
 "GPQA": [57.39, 69.82, 72.10, 73.11, 70.83],
 "LiveCodeBench v5": [55.24, 67.30, 72.70, 71.75, 68.25],
 "MMLU-Pro": [68.28, 76.07, 78.63, 78.86, 81.11],
 "IFBench (prompt)": [64.03, 67.43, 70.58, 70.82, 43.28],
 "IFBench (instruct)": [67.39, 70.75, 73.96, 73.19, 46.57],
 "Tau-Airline": [24.67, 38.67, 43.33, 44.67, 52.67],
 "Tau-Retail": [49.12, 55.56, 59.36, 53.51, 56.43],
 "Tau-Telecom": [29.33, 30.99, 33.33, 30.99, 28.36],
}
# 문항 수 n (알려진 값 또는 점수에서 역산): AIME25 30(점수가 k/480 → avg@16), GPQA 198(k/1584 → avg@8),
# LCB 315의 배수(역산), MMLU-Pro 12032(전체 세트라고 가정, 정수 일치 안 됨), IFBench 300, Tau2 airline 50 · retail 114 · telecom 114
N_PROB = {"AIME-2025": 30, "GPQA": 198, "LiveCodeBench v5": 315, "MMLU-Pro": 12032,
          "IFBench (prompt)": 300, "IFBench (instruct)": 300,
          "Tau-Airline": 50, "Tau-Retail": 114, "Tau-Telecom": 114}
N_SAMPLES = {"AIME-2025": 480, "GPQA": 1584, "Tau-Airline": 150, "Tau-Retail": 342}  # 정수 일치가 확인된 칸

def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def paired_se_upper(pa, pb, n):
    """같은 문항에서의 두 점수 차의 SE 상한. 문항별 차 d_i in [-1,1]이면 E d^2 <= E|d| <= min(pa+pb, 2-pa-pb)."""
    qmax = min(pa + pb, 2 - pa - pb)
    d = pa - pb
    return math.sqrt(max(qmax - d * d, 0) / n), qmax

res = {}
# --- A. 정수 일치(avg@k 역산) 확인
chk = {}
for b, n in N_SAMPLES.items():
    j = COLS and [round(v / 100 * n, 3) for v in T1[b]]
    chk[b] = dict(N=n, counts=j, max_abs_dev_from_int=max(abs(x - round(x)) for x in j))
res["integer_fit"] = chk

# --- B. Wilson 구간(문항 수 기준, 보수적)과 표본 수 기준(낙관적)
w = {}
for b, vals in T1.items():
    n = N_PROB[b]
    w[b] = {c: dict(p=v, wilson_n_problems=[round(100 * x, 1) for x in wilson(v / 100, n)],
                    half_width_pts=round(50 * (wilson(v / 100, n)[1] - wilson(v / 100, n)[0]), 1))
            for c, v in zip(COLS, vals)}
    if b in N_SAMPLES:
        w[b]["half_width_if_all_samples_independent_pts"] = round(50 * (wilson(vals[2] / 100, N_SAMPLES[b])[1] - wilson(vals[2] / 100, N_SAMPLES[b])[0]), 1)
res["wilson"] = w

# --- C. 쌍 비교: 차이, SE 상한, z 상한 ... (E30 대 Parent, E23 대 Qwen, E12 대 Qwen, E30 대 E23, E23 대 E12)
pairs = [("E30", "Parent30"), ("E23", "Qwen3_30B"), ("E12", "Qwen3_30B"), ("E30", "E23"), ("E23", "E12")]
P = {}
for a, b2 in pairs:
    rows = {}
    for bench, vals in T1.items():
        pa, pb = vals[COLS.index(a)] / 100, vals[COLS.index(b2)] / 100
        n = N_PROB[bench]
        se, q = paired_se_upper(pa, pb, n)
        d = pa - pb
        rows[bench] = dict(diff_pts=round(100 * d, 2), se_upper_pts=round(100 * se, 2),
                           ci95_upper_bound_pts=[round(100 * (d - 1.96 * se), 1), round(100 * (d + 1.96 * se), 1)],
                           z_lower_bound=round(d / se, 2) if se > 0 else None,
                           excludes_zero_even_in_worst_case=abs(d) > 1.96 * se,
                           mde80_pts_worst=round(100 * 2.8 * se, 1),
                           se_pts_if_discordant_20pct=round(100 * math.sqrt(max(0.2 - d * d, 0) / n), 2))
    P[f"{a}_vs_{b2}"] = rows
res["paired_bounds"] = P

# --- D. 부록 표 14, 표 4 재계산
T14 = {  # MATH, AIME, GPQA, LCB, MMLU, IFP, IFI, TAU, AVG(논문)
 "30B BF16": [97.70, 88.54, 72.10, 72.70, 78.63, 70.58, 73.96, 45.34, 74.94],
 "30B FP8": [97.35, 86.66, 73.23, 70.16, 78.71, 70.24, 73.36, 41.96, 73.96],
 "30B NVFP4": [97.60, 86.46, 72.60, 68.25, 78.17, 69.18, 72.24, 41.80, 73.29],
 "23B BF16": [97.60, 85.63, 69.82, 67.30, 76.07, 67.43, 70.75, 41.74, 72.04],
 "23B FP8": [97.35, 83.33, 68.18, 66.59, 76.05, 66.33, 69.85, 43.07, 71.34],
 "23B NVFP4": [96.95, 85.00, 67.30, 67.62, 74.76, 68.16, 71.58, 40.08, 71.43],
 "12B BF16": [96.00, 78.54, 57.39, 55.24, 68.28, 64.03, 67.39, 34.37, 65.16],
 "12B FP8": [96.10, 76.46, 58.02, 54.60, 68.30, 65.87, 68.85, 34.38, 65.32],
 "12B NVFP4": [95.85, 74.17, 55.43, 54.29, 62.49, 64.42, 67.88, 31.62, 63.27],
}
r14 = {k: dict(mean8=round(sum(v[:8]) / 8, 2), paper=v[8], diff=round(sum(v[:8]) / 8 - v[8], 3)) for k, v in T14.items()}
res["table14_avg"] = r14
# TAU 칸 = 표 1의 세 Tau 평균?
tau = {"30B": (43.33 + 59.36 + 33.33) / 3, "23B": (38.67 + 55.56 + 30.99) / 3, "12B": (24.67 + 49.12 + 29.33) / 3}
res["tau_avg_from_table1"] = {k: round(v, 2) for k, v in tau.items()}
res["tau_in_table14"] = {"30B": 45.34, "23B": 41.74, "12B": 34.37}
T4 = {"30B": (98.69, 97.79), "23B": (99.03, 99.15), "12B": (100.26, 97.10)}
rec = {}
for s in ("30B", "23B", "12B"):
    bf = T14[f"{s} BF16"][8]
    rec[s] = dict(fp8=round(100 * T14[f"{s} FP8"][8] / bf, 2), nvfp4=round(100 * T14[f"{s} NVFP4"][8] / bf, 2), paper=T4[s])
res["table4_recovery"] = rec
# Table 1 값과 Table 14의 같은 칸 일치
res["table1_vs_table14_bf16_match"] = all(
    abs(T1[b][i] - T14[f"{s} BF16"][j]) < 1e-9
    for s, i in (("12B", 0), ("23B", 1), ("30B", 2))
    for b, j in (("AIME-2025", 1), ("GPQA", 2), ("LiveCodeBench v5", 3), ("MMLU-Pro", 4), ("IFBench (prompt)", 5), ("IFBench (instruct)", 6)))
# NVFP4/FP8 열화 대 표본 오차: AIME 30문항, 1 문항 = 3.3%p
res["aime_one_problem_pts"] = round(100 / 30, 2)

# --- E. 표 9, 표 10, 표 7
T9 = {"8K only": [97.05, 82.92, 67.42, 64.76, 77.17, 57.48, 59.76, 72.37],
      "8K->49K": [97.40, 87.08, 69.94, 67.94, 77.49, 59.25, 61.67, 74.40],
      "49K from start": [97.65, 87.50, 68.75, 65.71, 77.63, 58.02, 60.65, 73.70]}
res["table9_avg"] = {k: dict(mean7=round(sum(v[:7]) / 7, 2), paper=v[7]) for k, v in T9.items()}
# 표 9 평균 차 0.70(8K->49K 대 49K 처음부터)의 SE 상한(7칸, 문항 수: MATH-500 500, AIME 30, GPQA 198, LCB 315, MMLU-Pro 12032, IFB 300 x2)
n9 = [500, 30, 198, 315, 12032, 300, 300]
a, b = T9["8K->49K"], T9["49K from start"]
se_sq = sum(paired_se_upper(x / 100, y / 100, n)[0] ** 2 for x, y, n in zip(a, b, n9))
res["table9_staged_vs_49k_start"] = dict(diff=round(a[7] - b[7], 2), se_upper_avg_pts=round(100 * math.sqrt(se_sq) / 7, 2),
                                         se_if_discordant_10pct_pts=round(100 * math.sqrt(sum(0.1 / n for n in n9)) / 7, 2))
T10 = {"Baseline": [0.918, 0.915, 0.703, 0.775, 0.724, 0.613, 0.782, 0.884, 0.762, 0.783],
       "Depth15": [0.883, 0.892, 0.649, 0.728, 0.666, 0.559, 0.727, 0.868, 0.737, 0.745],
       "Width15": [0.908, 0.886, 0.696, 0.724, 0.711, 0.604, 0.764, 0.874, 0.744, 0.768]}
m10 = {k: round(sum(v[:9]) / 9, 4) for k, v in T10.items()}
res["table10"] = dict(mean9=m10, paper={k: v[9] for k, v in T10.items()},
                      width_over_base_paper=round(0.768 / 0.783, 4), width_over_base_recomputed=round(m10["Width15"] / m10["Baseline"], 4),
                      depth_over_base_paper=round(0.745 / 0.783, 4), depth_over_base_recomputed=round(m10["Depth15"] / m10["Baseline"], 4))
T7 = {"6B AIME": (56.88, 68.13), "9B AIME": (68.75, 75.42), "12B AIME": (72.92, 75.83),
      "6B GPQA": (49.12, 53.78), "9B GPQA": (59.43, 62.50), "12B GPQA": (62.50, 63.25)}
res["table7"] = {k: dict(abs_pts=round(b - a, 2), rel_pct=round(100 * (b - a) / a, 1)) for k, (a, b) in T7.items()}
# 6B AIME 56.88 -> 68.13 이 문항 30개 중 몇 개: 정수 확인(avg@16 이면 480 표본)
res["table7_aime_counts"] = {k: [round(x / 100 * 480, 2) for x in v] for k, v in T7.items() if "AIME" in k}

# --- F. 처리량·속도 산수
res["fig4_speedup"] = dict(nvfp4_12b=7426, bf16_30b=2178, ratio=round(7426 / 2178, 3), paper=3.4)
res["table2_batch_ratio"] = dict(b23_over_b30=round(108 / 36, 2), b12_over_b30=round(224 / 36, 2), speedup=(1.8, 2.4))
res["memory_ratio_text_vs_table"] = dict(table3=round(126.1 / 58.9, 3), text_says="~2.2x", readme_says="2.14x")
# 360x: 논문은 Nano v3에 대해 계산을 보이지 않음. 160B 토큰 기준 함의
res["tokens_360x_implied_scratch_tokens_T"] = round(360 * 0.160, 1)
res["parent_pretrain_tokens_T_hf_card"] = 25
res["tokens_ratio_parent_only"] = round(25e12 / 160e9, 1)
res["tokens_ratio_three_models_25T_each"] = round(75e12 / 160e9, 1)

json.dump(res, open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), "table_stats_results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: res[k] for k in ("integer_fit", "table14_avg", "tau_avg_from_table1", "table4_recovery", "table1_vs_table14_bf16_match",
      "table9_avg", "table9_staged_vs_49k_start", "table10", "table7", "fig4_speedup", "tokens_360x_implied_scratch_tokens_T", "tokens_ratio_parent_only")}, indent=1, ensure_ascii=False))
for k in P:
    print(k)
    for bch, r in P[k].items():
        print("  %-20s d=%6.2f  se_up=%5.2f  ci_up=%s  z>=%s  mde80=%s  se20=%s" % (bch, r["diff_pts"], r["se_upper_pts"], r["ci95_upper_bound_pts"], r["z_lower_bound"], r["mde80_pts_worst"], r["se_pts_if_discordant_20pct"]))
