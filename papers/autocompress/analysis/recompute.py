#!/usr/bin/env python3
"""AutoCompress (arXiv:2611.08290 v1) 표·본문 수치 재계산. 표준 라이브러리만 씁니다(수 초).

출력: recompute_results.json
절: 1 표 3 Avg8, 2 문항 수 역산, 3 표본 오차·검정, 4 벤치마크 하나씩 빼기, 5 탐색 토큰 회계,
    6 탐색 공간 크기, 7 하드웨어 수치(그림 1·2·5·12, 표 1), 8 사례 연구(그림 6·14), 9 그림 4 지연 표 적합
"""
import json, math, itertools, os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recompute_results.json")
R = {}

BENCH = ["AIME25", "LiveCodeBench", "MMLU-Pro", "MATH-500", "GSM8K", "IFEval", "IFBench", "GPQA-D"]
# 표 3 (논문 그대로, %)
T3 = {
    "RTX 5070": {
        "AutoCompress": [0.42, 1.11, 26.46, 36.40, 47.54, 55.13, 24.49, 21.78],
        "Minitron++":   [0.00, 0.48, 19.76, 29.90, 34.29, 43.76, 17.43, 15.21],
        "avg_reported": {"AutoCompress": 26.67, "Minitron++": 20.10},
        "kd_loss": {"AutoCompress": 0.1909, "Minitron++": 0.2366},
        "search_tokens_B": {"AutoCompress": 4.18, "Minitron++": 8.49}, "kd_tokens_B": 30,
    },
    "RTX 5080": {
        "AutoCompress": [52.71, 49.44, 67.45, 93.60, 92.87, 83.64, 55.61, 55.87],
        "Minitron++":   [48.75, 43.81, 67.89, 92.70, 92.93, 79.57, 49.83, 56.94],
        "avg_reported": {"AutoCompress": 68.90, "Minitron++": 66.55},
        "kd_loss": {"AutoCompress": 0.1637, "Minitron++": 0.1710},
        "search_tokens_B": {"AutoCompress": 2.85, "Minitron++": 8.57}, "kd_tokens_B": 10,
    },
    "8xH100": {
        "AutoCompress": [55.42, 48.02, 64.80, 92.80, 92.49, 82.53, 53.74, 53.09],
        "Minitron++":   [53.54, 47.78, 64.43, 92.85, 92.72, 81.38, 52.04, 53.60],
        "avg_reported": {"AutoCompress": 67.86, "Minitron++": 67.29},
        "kd_loss": {"AutoCompress": 0.1809, "Minitron++": 0.1820},
        "search_tokens_B": {"AutoCompress": 3.00, "Minitron++": 9.98}, "kd_tokens_B": 10,
    },
}
CLAIM_GAIN = {"RTX 5070": 6.57, "RTX 5080": 2.35, "8xH100": 0.57}
CLAIM_KD = {"RTX 5070": 19.3, "RTX 5080": 4.3, "8xH100": 0.6}


def avg(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- 1. 표 3
s1 = {}
for c, t in T3.items():
    a, m = t["AutoCompress"], t["Minitron++"]
    ra, rm = avg(a), avg(m)
    d = [x - y for x, y in zip(a, m)]
    wins = sum(1 for x in d if x > 0)
    kd_gain = (t["kd_loss"]["Minitron++"] - t["kd_loss"]["AutoCompress"]) / t["kd_loss"]["Minitron++"] * 100
    s1[c] = {
        "avg8_AC": round(ra, 3), "avg8_MP": round(rm, 3),
        "avg8_reported": t["avg_reported"], "diff": round(ra - rm, 3), "claimed_gain": CLAIM_GAIN[c],
        "match_avg_AC": abs(ra - t["avg_reported"]["AutoCompress"]) < 0.006,
        "match_avg_MP": abs(rm - t["avg_reported"]["Minitron++"]) < 0.006,
        "per_bench_diff": {b: round(x, 2) for b, x in zip(BENCH, d)},
        "wins_AC": wins, "kd_loss_gain_pct": round(kd_gain, 2), "kd_loss_gain_claimed": CLAIM_KD[c],
        "rel_gain_pct": round((ra - rm) / rm * 100, 1),
    }
R["s1_table3"] = s1

# ---------------------------------------------------------------- 2. 문항 수 역산
# 보고값(소수 둘째 자리)이 문제 수 N, 샘플 수 n의 정수 개수 k/(N n)에 맞는 N을 찾는다.
SAMPLES = {"AIME25": 16, "LiveCodeBench": 4, "MMLU-Pro": 1, "MATH-500": 4, "GSM8K": 4, "IFEval": 4, "IFBench": 4, "GPQA-D": 8}
STD_N = {"AIME25": 30, "MATH-500": 500, "GSM8K": 1319, "IFEval": 541, "IFBench": 300, "GPQA-D": 198, "MMLU-Pro": 12032}


def consistent(vals, total):
    for v in vals:
        k = round(v / 100 * total)
        if abs(k / total * 100 - v) > 0.0051:
            return False
    return True


s2 = {}
for i, b in enumerate(BENCH):
    vals = [T3[c][m][i] for c in T3 for m in ("AutoCompress", "Minitron++")]
    n = SAMPLES[b]
    cands = [N for N in range(10, 13000) if consistent(vals, N * n)]
    s2[b] = {"samples_per_prompt": n, "n_values": len(vals), "consistent_N_first": cands[:8], "n_consistent": len(cands),
             "standard_N": STD_N.get(b), "standard_consistent": (consistent(vals, STD_N[b] * n) if b in STD_N else None)}
R["s2_prompt_count_inversion"] = s2
# 사용할 문제 수: 표준값, LiveCodeBench(315)와 IFBench(294)는 6개 보고값에 맞는 가장 작은 값으로 역산. 논문에는 문항 수 없음.
NPROMPT = {"AIME25": 30, "LiveCodeBench": 315, "MMLU-Pro": 12032, "MATH-500": 500, "GSM8K": 1319, "IFEval": 541, "IFBench": 294, "GPQA-D": 198}
R["s2_N_used"] = NPROMPT


# ---------------------------------------------------------------- 3. 표본 오차와 검정
def phi_sf(z):  # 양측 p
    return math.erfc(abs(z) / math.sqrt(2))


def var_bench(p, N, n, rho):
    p = min(max(p, 0.0), 1.0)
    return p * (1 - p) / N * (1.0 / n + (n - 1.0) / n * rho)


def holm(ps, alpha=0.05):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    m = len(ps)
    for r, i in enumerate(idx):
        if ps[i] <= alpha / (m - r):
            rej[i] = True
        else:
            break
    return rej


def contract_stats(c, rho, paired_r=0.0):
    a, m = T3[c]["AutoCompress"], T3[c]["Minitron++"]
    zs, ps, ses = [], [], []
    va = vm = 0.0
    for i, b in enumerate(BENCH):
        pa, pm = a[i] / 100, m[i] / 100
        N, n = NPROMPT[b], SAMPLES[b]
        v = var_bench(pa, N, n, rho) + var_bench(pm, N, n, rho)
        v *= (1 - paired_r)
        se = math.sqrt(v)
        z = (pa - pm) / se if se > 0 else float("inf")
        zs.append(z); ps.append(phi_sf(z)); ses.append(se * 100)
        va += v
    se_avg = math.sqrt(va) / 8 * 100
    diff = avg(a) - avg(m)
    z_avg = diff / se_avg
    return {"se_bench_pct": [round(x, 2) for x in ses], "z_bench": [round(x, 2) for x in zs],
            "p_bench": [float(f"{x:.3g}") for x in ps], "holm8": holm(ps), "se_avg8_pct": round(se_avg, 3),
            "diff_avg8": round(diff, 3), "z_avg8": round(z_avg, 2), "p_avg8": float(f"{phi_sf(z_avg):.3g}"),
            "ci95_avg8": [round(diff - 1.96 * se_avg, 2), round(diff + 1.96 * se_avg, 2)]}


s3 = {}
for c in T3:
    s3[c] = {
        "rho0_iid_unpaired": contract_stats(c, 0.0),
        "rho0.5_unpaired": contract_stats(c, 0.5),
        "rho1_unpaired_conservative": contract_stats(c, 1.0),
        "rho0.5_paired_r0.5": contract_stats(c, 0.5, 0.5),
    }
# 24개 전체에 Holm
allp = []
for c in T3:
    allp += s3[c]["rho0.5_unpaired"]["p_bench"]
rej24 = holm(allp)
for k, c in enumerate(T3):
    s3[c]["holm24_rho0.5"] = rej24[k * 8:(k + 1) * 8]
R["s3_stats"] = s3

# ---------------------------------------------------------------- 4. 하나씩 빼기
s4 = {}
for c in T3:
    a, m = T3[c]["AutoCompress"], T3[c]["Minitron++"]
    out = {}
    for j, b in enumerate(BENCH):
        aa = [x for i, x in enumerate(a) if i != j]
        mm = [x for i, x in enumerate(m) if i != j]
        out[b] = round(avg(aa) - avg(mm), 3)
    s4[c] = {"leave_one_out_diff": out, "min": min(out.values()), "max": max(out.values())}
    # 문항 수가 큰 MMLU-Pro와 포화 벤치(MATH-500, GSM8K)를 빼고 어려운 쪽만
    hard = [0, 1, 6, 7]  # AIME, LCB, IFBench, GPQA
    s4[c]["hard4_diff"] = round(avg([a[i] for i in hard]) - avg([m[i] for i in hard]), 3)
    s4[c]["ifeval_ifbench_diff"] = round(avg([a[5], a[6]]) - avg([m[5], m[6]]), 3)
R["s4_leave_one_out"] = s4

# ---------------------------------------------------------------- 5. 탐색 토큰 회계
TOK_PER_ITER = 2048 * 8192
s5 = {"tokens_per_iter": TOK_PER_ITER, "tokens_100_iter_B": round(100 * TOK_PER_ITER / 1e9, 3)}
iters = {"RTX 5080": 170, "RTX 5070": 249, "8xH100": 179}
s5["ac_search_B_from_iter"] = {k: round(v * TOK_PER_ITER / 1e9, 2) for k, v in iters.items()}
s5["ac_search_B_reported"] = {"RTX 5080": 2.85, "RTX 5070": 4.18, "8xH100": 3.00}
cands = {"RTX 5070": 6, "RTX 5080": 11, "8xH100": 95}
mp_rep = {c: T3[c]["search_tokens_B"]["Minitron++"] for c in T3}
s5["mp_candidates"] = cands
s5["mp_tokens_if_all_trained_B"] = {c: round(cands[c] * 100 * TOK_PER_ITER / 1e9, 2) for c in cands}
s5["mp_reported_B"] = mp_rep
s5["mp_equiv_candidates_trained"] = {c: round(mp_rep[c] / (100 * TOK_PER_ITER / 1e9), 2) for c in cands}
s5["ratio_reported"] = {c: round(mp_rep[c] / T3[c]["search_tokens_B"]["AutoCompress"], 2) for c in T3}
s5["ratio_claimed"] = {"RTX 5070": 2.0, "RTX 5080": 3.0, "8xH100": 3.3}
# 총 토큰 (탐색 + 복구)
s5["total_B"] = {c: {"AC": T3[c]["search_tokens_B"]["AutoCompress"] + T3[c]["kd_tokens_B"],
                     "MP": mp_rep[c] + T3[c]["kd_tokens_B"]} for c in T3}
s5["search_share_of_kd_pct"] = {c: {"AC": round(T3[c]["search_tokens_B"]["AutoCompress"] / T3[c]["kd_tokens_B"] * 100, 1),
                                    "MP": round(mp_rep[c] / T3[c]["kd_tokens_B"] * 100, 1)} for c in T3}
s5["kd_iters"] = {c: round(T3[c]["kd_tokens_B"] * 1e9 / TOK_PER_ITER) for c in T3}
# 토큰당 계산 비용 보정: 슈퍼넷은 마스크만 씌운 전체 모델이라 토큰당 비용이 부모 규모(학생이 아님)
# cost_AC = 8 Na_p (학습 6 + 교사 순전파 2), cost_MP = 6 Na_s + 2 Na_p. phi = Na_s / Na_p
fl = {}
for c in T3:
    r = s5["ratio_reported"][c]
    fl[c] = {str(phi): round(r * (6 * phi + 2) / 8, 2) for phi in (0.3, 0.5, 0.8, 1.0)}
s5["flops_ratio_MP_over_AC_by_student_active_fraction"] = fl
# 프로파일링 GPU 시간(표 4)
s5["profiling_gpu_h"] = {"RTX 5080": 3.5, "8xH100": 24.8, "RTX 5070": 4.5}
s5["search_hw"] = "RTX 5080/H100 탐색: H100 32노드(8장씩, 256장), RTX 5070 탐색: 8노드(64장). 탐색 시간은 논문에 없음"
R["s5_search_cost"] = s5

# ---------------------------------------------------------------- 6. 탐색 공간 크기 (4.2절)
def lightning():
    per_moe = 5 * 4 * 3  # 전문가 수 x 라우팅 폭 x 공유 폭
    return 6 * 5 * per_moe ** 23  # 은닉 x Mamba 헤드(전역) x 23개 MoE 층


def nano():
    # 라우팅 폭 0이면 전문가 수는 의미가 없음(밀집 MLP로 붕괴): 4x4 + 1 = 17
    per_moe = (4 * 4 + 1) * 5
    return 6 * (2 ** 23) * per_moe ** 23


def nano_naive():
    return 6 * (2 ** 23) * (4 * 5 * 5) ** 23


R["s6_search_space"] = {"lightning": f"{lightning():.3e}", "lightning_paper": "2.37e42",
                        "nano_dedup_zero_width": f"{nano():.3e}", "nano_naive_product": f"{nano_naive():.3e}", "nano_paper": "1.20e52"}

# ---------------------------------------------------------------- 7. 하드웨어 수치
s7 = {}
s7["fig1a_latency_ratio"] = round(911 / 674, 3)  # 논문 "35% higher"
s7["fig1b_param_ratio"] = round(19.3 / 8.8, 3)  # 논문 "2.2x"
s7["fig1b_throughput_gap_pct"] = round((7375 - 7355) / 7355 * 100, 2)
s7["base_vs_target_pct"] = {"5070_latency": round(1147.1 / 750 * 100, 1), "5070_memory": round(8.76 / 4.0 * 100, 1),
                           "5080_latency": round(12.44 / 11.5 * 100, 1), "5080_memory": round(23.67 / 13.96 * 100, 1),
                           "H100_throughput": round(4922 / 7330 * 100, 1)}
s7["ac_vs_target_pct"] = {"5070_latency": round(739.7 / 750 * 100, 1), "5070_memory": round(3.93 / 4.0 * 100, 1),
                          "5080_latency": round(11.1 / 11.5 * 100, 1), "5080_memory": round(13.61 / 13.96 * 100, 1)}
s7["fig5_paper_labels_ac"] = {"5070_latency": 98.6, "5070_memory": 98.3, "5080_latency": 96.6, "5080_memory": 97.5, "H100": 101.0}
s7["fig5_paper_labels_mp"] = {"5070_latency": 95.4, "5070_memory": 99.2, "5080_latency": 94.9, "5080_memory": 98.7, "H100": 102.1}
# 목표 대비 사용률: 아래쪽 한계(98%)에 얼마나 붙었나 -> Minitron++가 예산을 덜 쓴 정도
s7["budget_use_gap_pp_ac_minus_mp"] = {k: round(s7["fig5_paper_labels_ac"][k] - s7["fig5_paper_labels_mp"][k], 1) for k in s7["fig5_paper_labels_ac"]}
s7["throughput_target"] = {"parent": 4922, "plus50_exact": round(4922 * 1.5, 1), "target_in_paper": 7330,
                           "target_over_parent_pct": round((7330 / 4922 - 1) * 100, 2),
                           "ac_from_fig5": round(7330 * 1.010, 0), "ac_over_parent_pct": round((7330 * 1.010 / 4922 - 1) * 100, 2)}
# 그림 12 메모리
s7["fig12"] = {"5070": {"formula": 2.58, "rule": 3.99, "measured": 3.93, "formula_err_pct": round((2.58 / 3.93 - 1) * 100, 1),
                        "rule_err_pct": round((3.99 / 3.93 - 1) * 100, 1)},
               "5080": {"formula": 9.36, "rule": 13.95, "measured": 13.61, "formula_err_pct": round((9.36 / 13.61 - 1) * 100, 1),
                        "rule_err_pct": round((13.95 / 13.61 - 1) * 100, 1)}}
s7["fig12_share_formula_5070_5080"] = [round(2.58 / 3.93 * 100), round(9.36 / 13.61 * 100)]
# 그림 11 (논문 인쇄값): 중앙 절대 오차 0.6, 1.7, 1.6%, 허용 구간 +-3%
s7["fig11_median_abs_err_pct"] = {"5070": 0.6, "5080": 1.7, "H100": 1.6}
R["s7_hardware"] = s7

# ---------------------------------------------------------------- 8. 사례 연구 (5.3절, 그림 6, 14)
s8 = {"params_reduction_pct": round((1 - 74 / 120) * 100, 2), "paper_reduction_pct": 38.3,
      "score_parent": 57.58, "score_ac": 54.74, "score_super3": 45.44,
      "retention_pct": round(54.74 / 57.58 * 100, 2), "drop": round(57.58 - 54.74, 2), "drop_paper": 2.85,
      "ac_minus_super3": round(54.74 - 45.44, 2),
      "tokens_B": {"search": 4, "recovery_8k": 68, "recovery_128k": 48, "sum_recovery": 68 + 48, "sum_with_search": 4 + 68 + 48, "paper_total": 120},
      "gpu_hours": {"gb200_gpus": 32 * 4, "hours": 64, "gpu_h": 32 * 4 * 64}}
# 그림 14에서 PDF 좌표로 읽은 27개 값(그룹마다 [3 Super, 3.5 Super, AutoCompress] 순서 가정)
FIG14 = {
    "GDPval-AA v2": [12.27, 34.48, 34.06], "Terminal-Bench 2.1": [39.61, 61.94, 56.04], "Tau3-Bench Banking": [12.37, 19.85, 17.65],
    "HLE": [20.30, 31.84, 28.78], "SciCode subtasks": [35.11, 47.27, 44.75], "GPQA": [78.60, 90.78, 88.51],
    "AA-LCR": [58.44, 68.81, 64.50], "IFBench": [71.92, 73.04, 68.40], "PinchBench": [80.36, 90.25, 89.95],
}
means = [round(avg([v[i] for v in FIG14.values()]), 2) for i in range(3)]
s8["fig14_means_recomputed"] = {"3_Super": means[0], "3.5_Super": means[1], "AutoCompress": means[2]}
s8["fig14_retention_by_bench_pct"] = {k: round(v[2] / v[1] * 100, 1) for k, v in FIG14.items()}
s8["fig14_drop_by_bench"] = {k: round(v[2] - v[1], 2) for k, v in FIG14.items()}
s8["fig14_ac_vs_super3_by_bench"] = {k: round(v[2] - v[0], 2) for k, v in FIG14.items()}
s8["fig14_mean_wo_gdpval_index"] = {"parent": round(avg([v[1] for k, v in FIG14.items() if not k.startswith("GDPval")]), 2),
                                    "ac": round(avg([v[2] for k, v in FIG14.items() if not k.startswith("GDPval")]), 2)}
R["s8_case_study"] = s8

# ---------------------------------------------------------------- 9. 그림 4 지연 표 (hidden 1408)
fig4 = {"Mamba 64 heads": (6.1, 42.8), "Mamba 48 heads": (4.5, 31.9),
        "MoE 128e F1856": (25.9, 52.3), "MoE 128e F1536": (20.3, 49.6), "MoE 96e F1856": (25.6, 51.8),
        "Attention 32 heads": (857.1, 213.5), "Non-layer": (685.0, 262.0)}  # (프리필 ms, 디코드 us)
s9 = {"table": fig4}
b_m = (42.8 - 31.9) / (64 - 48)
s9["mamba_decode_us_per_head"] = round(b_m, 3)
s9["mamba_decode_intercept_us"] = round(42.8 - b_m * 64, 2)
b_f = (52.3 - 49.6) / (1856 - 1536)
a_f = 52.3 - b_f * 1856
s9["moe_decode_us_per_width"] = round(b_f, 5)
s9["moe_decode_floor_us"] = round(a_f, 1)
s9["moe_decode_floor_share_pct"] = round(a_f / 52.3 * 100, 1)
s9["moe_expert_128_to_96_decode_change_pct"] = round((51.8 - 52.3) / 52.3 * 100, 2)
s9["moe_width_1856_to_1536_decode_change_pct"] = round((49.6 - 52.3) / 52.3 * 100, 2)
s9["moe_width_change_pct"] = round((1536 - 1856) / 1856 * 100, 1)
s9["moe_prefill_width_change_pct"] = round((20.3 - 25.9) / 25.9 * 100, 1)
# 같은 파라미터에서 층 수를 두 배로 하고 폭을 절반으로 하면 MoE 층만 볼 때 지연비
s9["deep_over_wide_moe_layer_ratio"] = round((2 * (a_f + b_f * 1856 / 2)) / (a_f + b_f * 1856), 2)
s9["note"] = "그림 4의 예시 행(hidden 1408, 어떤 GPU·배치인지 그림에 없음) 두 점에 맞춘 직선이라 방향만 본다"
R["s9_fig4_fit"] = s9

json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1)
print("wrote", OUT)
for c, v in s1.items():
    print(c, v["avg8_AC"], v["avg8_MP"], v["diff"], v["claimed_gain"], v["match_avg_AC"], v["match_avg_MP"], "wins", v["wins_AC"], "kd%", v["kd_loss_gain_pct"])
for b, v in s2.items():
    print(b, v["n_consistent"], v["consistent_N_first"][:4], v["standard_N"], v["standard_consistent"])
for c in T3:
    for k in ("rho0_iid_unpaired", "rho0.5_unpaired", "rho1_unpaired_conservative", "rho0.5_paired_r0.5"):
        x = s3[c][k]
        print(c, k, "diff", x["diff_avg8"], "se", x["se_avg8_pct"], "z", x["z_avg8"], "ci", x["ci95_avg8"], "holm8", sum(x["holm8"]))
    print(c, "holm24", sum(s3[c]["holm24_rho0.5"]))
for c in T3:
    print(c, s4[c]["min"], s4[c]["max"], s4[c]["hard4_diff"])
print(json.dumps(s5, indent=0)[:1800])
print(R["s6_search_space"])
print(means)
