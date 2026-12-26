"""QLoRA 논문 표를 다시 계산한다(표 3, 4, 5, 6, 7, 11, 12-13), 그림 6 메모리 숫자와 산술, Elo의 표본 오차 규모.
인쇄된 수치만 쓰고 모델·데이터·표본 평균은 쓰지 않는다. 실행: python3 recompute.py  -> recompute_results.json (scipy 필요)
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

import torch

from minimal_impl import (LLAMA, constant_bits_per_param, create_normal_map, dequantize_blockwise, double_dequantize, double_quantize,
                          elo_win_prob, llama_param_count, lora_param_count, quantize_blockwise, storage_bits)

OUT = {}

# ---------------------------------------------------------------- 표 4: MMLU 5-shot (LLaMA 7/13/33/65B x Alpaca/FLAN v2)
T4 = {
    "BF16": [38.4, 45.6, 47.2, 50.6, 57.7, 60.5, 61.8, 62.5],
    "FP4": [37.2, 44.0, 47.3, 50.0, 55.9, 58.5, 61.3, 63.3],
    "NF4+DQ": [39.0, 44.5, 47.5, 50.7, 57.3, 59.2, 61.8, 63.9],
}
T4_PRINTED_MEAN = {"BF16": 53.0, "FP4": 52.2, "NF4+DQ": 53.1}
CELL_NAMES = ["7B-Alpaca", "7B-FLAN", "13B-Alpaca", "13B-FLAN", "33B-Alpaca", "33B-FLAN", "65B-Alpaca", "65B-FLAN"]


def exact_signflip_p(d):
    """H0: 차이의 분포가 0 중심 대칭. 부호를 2^n가지로 전부 열거해 |평균|이 같거나 큰 비율 (정확)."""
    d = np.asarray(d, float)
    obs = abs(d.mean())
    n = len(d)
    cnt = 0
    for signs in itertools.product([-1, 1], repeat=n):
        if abs((np.array(signs) * d).mean()) >= obs - 1e-12:
            cnt += 1
    return cnt / 2 ** n


def paired(a, b):
    d = np.array(a) - np.array(b)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    t = d.mean() / se
    tcrit90 = stats.t.ppf(0.95, n - 1)
    tcrit95 = stats.t.ppf(0.975, n - 1)
    return dict(
        diffs=[round(float(x), 2) for x in d], mean=round(float(d.mean()), 3), sd=round(float(d.std(ddof=1)), 3),
        t=round(float(t), 3), p_t=round(float(2 * stats.t.sf(abs(t), n - 1)), 4), p_signflip_exact=round(exact_signflip_p(d), 4),
        n_neg=int((d < 0).sum()), n_pos=int((d > 0).sum()),
        ci95=[round(float(d.mean() - tcrit95 * se), 3), round(float(d.mean() + tcrit95 * se), 3)],
        ci90=[round(float(d.mean() - tcrit90 * se), 3), round(float(d.mean() + tcrit90 * se), 3)],
    )


t4 = {"means_recomputed": {k: round(float(np.mean(v)), 3) for k, v in T4.items()}, "means_printed": T4_PRINTED_MEAN}
t4["nf4dq_minus_bf16"] = paired(T4["NF4+DQ"], T4["BF16"])
t4["fp4_minus_bf16"] = paired(T4["FP4"], T4["BF16"])
t4["fp4_minus_nf4dq"] = paired(T4["FP4"], T4["NF4+DQ"])
# 동등성(TOST) 여지: 90% 구간이 +-1 MMLU점 안에 드는가
t4["nf4dq_vs_bf16_ci90_inside_pm1"] = bool(-1 < t4["nf4dq_minus_bf16"]["ci90"][0] and t4["nf4dq_minus_bf16"]["ci90"][1] < 1)
t4["nf4dq_vs_bf16_ci90_inside_pm0_5"] = bool(-0.5 < t4["nf4dq_minus_bf16"]["ci90"][0] and t4["nf4dq_minus_bf16"]["ci90"][1] < 0.5)
OUT["table4_mmlu_data_types"] = t4

# ---------------------------------------------------------------- 표 5(MMLU, QLoRA NF4+DQ, 데이터셋별)와 표 4의 같은 설정 비교
T5 = {
    "LLaMA no tuning": [35.1, 46.9, 57.8, 63.4],
    "Self-Instruct": [36.4, 33.3, 53.0, 56.7],
    "Longform": [32.1, 43.2, 56.6, 59.7],
    "Chip2": [34.5, 41.6, 53.6, 59.8],
    "HH-RLHF": [34.9, 44.6, 55.8, 60.1],
    "Unnatural Instruct": [41.9, 48.1, 57.3, 61.3],
    "Guanaco (OASST1)": [36.6, 46.4, 57.0, 62.2],
    "Alpaca": [38.8, 47.8, 57.3, 62.5],
    "FLAN v2": [44.5, 51.4, 59.2, 63.9],
}
t4_alpaca = [T4["NF4+DQ"][i] for i in (0, 2, 4, 6)]
t4_flan = [T4["NF4+DQ"][i] for i in (1, 3, 5, 7)]
d_alpaca = np.array(T5["Alpaca"]) - np.array(t4_alpaca)
d_flan = np.array(T5["FLAN v2"]) - np.array(t4_flan)
dd = np.concatenate([d_alpaca, d_flan])
OUT["table5_vs_table4_same_method"] = dict(
    alpaca_t5_minus_t4=[round(float(x), 2) for x in d_alpaca], flan_t5_minus_t4=[round(float(x), 2) for x in d_flan],
    n_cells_differ=int((np.abs(dd) > 1e-9).sum()), rms=round(float(np.sqrt((dd ** 2).mean())), 3), max_abs=round(float(np.abs(dd).max()), 2),
)
OUT["table5_vs_no_tuning"] = {k: [round(a - b, 1) for a, b in zip(v, T5["LLaMA no tuning"])] for k, v in T5.items() if k != "LLaMA no tuning"}
OUT["table5_nonmonotone_in_size"] = {k: v for k, v in T5.items() if any(v[i + 1] < v[i] for i in range(3))}

# ---------------------------------------------------------------- 표 3: GLUE / Super-NaturalInstructions
T3_COLS = ["RoBERTa-large GLUE", "T5-80M", "T5-250M", "T5-780M", "T5-3B", "T5-11B"]
T3 = {
    "BF16 (full FT)": [88.6, 40.1, 42.1, 48.0, 54.3, 62.0],
    "BF16 replication": [88.6, 40.0, 42.2, 47.3, 54.9, None],
    "LoRA BF16": [88.8, 40.5, 42.6, 47.1, 55.4, 60.7],
    "QLoRA Int8": [88.8, 40.4, 42.9, 45.4, 56.5, 60.7],
    "QLoRA FP4": [88.6, 40.3, 42.4, 47.5, 55.6, 60.9],
    "QLoRA NF4+DQ": [None, 40.4, 42.7, 47.7, 55.3, 60.9],
}
base = T3["BF16 (full FT)"]
t3 = {}
for k, row in T3.items():
    if k.startswith("BF16 ("):
        continue
    t3[k] = {c: (None if v is None else round(v - b, 1)) for c, v, b in zip(T3_COLS, row, base)}
OUT["table3_diff_vs_full_finetune"] = t3
rep = [abs(v - b) for v, b in zip(T3["BF16 replication"], base) if v is not None]
OUT["table3_replication_noise_abs_diffs"] = [round(x, 1) for x in rep]
snat = [c for c in T3_COLS[1:]]
nf4 = [T3["QLoRA NF4+DQ"][i] - base[i] for i in range(1, 6)]
OUT["table3_nf4_minus_full_snat"] = dict(diffs=[round(x, 1) for x in nf4], mean=round(float(np.mean(nf4)), 3),
                                          mean_without_11B=round(float(np.mean(nf4[:4])), 3), exact_signflip_p=round(exact_signflip_p(nf4), 4))
OUT["table3_t5_11b_full_minus_lora_variants"] = dict(lora=round(base[5] - T3["LoRA BF16"][5], 1), int8=round(base[5] - T3["QLoRA Int8"][5], 1),
                                                      fp4=round(base[5] - T3["QLoRA FP4"][5], 1), nf4=round(base[5] - T3["QLoRA NF4+DQ"][5], 1))

# ---------------------------------------------------------------- 표 11: 데이터셋 크기·에폭별 MMLU (Chip2 / Unnatural / FLAN v2)
T11 = {  # 크기 -> [Chip e1 e2 e3, Unnat e1 e2 e3, FLAN e1 e2 e3]
    50000: [34.50, 35.30, 34.70, 38.10, 42.20, 38.10, 43.00, 43.50, 44.10],
    100000: [33.70, 33.90, 34.00, 40.10, 41.20, 37.00, 43.90, 43.70, 44.90],
    150000: [34.40, 34.80, 35.10, 39.70, 41.10, 41.50, 44.60, 45.50, 43.50],
}
PRINT_ROW_MEAN = {50000: 39.28, 100000: 39.16, 150000: 40.02}
arr = np.array([T11[k] for k in (50000, 100000, 150000)])
ds = {"Chip2": arr[:, 0:3], "Unnatural": arr[:, 3:6], "FLAN v2": arr[:, 6:9]}
OUT["table11"] = dict(
    row_means_recomputed={str(k): round(float(np.mean(v)), 2) for k, v in T11.items()}, row_means_printed=PRINT_ROW_MEAN,
    dataset_means={k: round(float(v.mean()), 2) for k, v in ds.items()},
    within_dataset_range={k: round(float(v.max() - v.min()), 2) for k, v in ds.items()},
    within_dataset_sd={k: round(float(v.std(ddof=1)), 2) for k, v in ds.items()},
    # 같은 에폭에서 데이터 크기만 바꿨을 때(50k -> 150k)의 변화
    size_effect_50k_to_150k_by_epoch={k: [round(float(x), 2) for x in (v[2] - v[0])] for k, v in ds.items()},
    paper_claim="크기·에폭 증가 효과 0.0-0.5, 데이터셋 차이는 최대 40배(1.5-8.0)",
    max_size_effect_abs=round(float(max(abs(v[2] - v[0]).max() for v in ds.values())), 2),
    spread_between_dataset_means=round(float(max(v.mean() for v in ds.values()) - min(v.mean() for v in ds.values())), 2),
)

# ---------------------------------------------------------------- 표 6: Vicuna 벤치마크 (ChatGPT 대비 %, 두 순서의 평균과 95% CI)
T6 = [  # model, bits, memory GB, chatgpt_vs_sys, sys_vs_chatgpt, mean, ci
    ("GPT-4", None, None, 119.4, 110.1, 114.5, 2.6),
    ("Bard", None, None, 93.2, 96.4, 94.8, 4.1),
    ("Guanaco 65B", 4, 41, 96.7, 101.9, 99.3, 4.4),
    ("Alpaca 65B", 4, 41, 63.0, 77.9, 70.7, 4.3),
    ("FLAN v2 65B", 4, 41, 37.0, 59.6, 48.4, 4.6),
    ("Guanaco 33B", 4, 21, 96.5, 99.2, 97.8, 4.4),
    ("Open Assistant 33B", 16, 66, 91.2, 98.7, 94.9, 4.5),
    ("Alpaca 33B", 4, 21, 67.2, 79.7, 73.6, 4.2),
    ("FLAN v2 33B", 4, 21, 26.3, 49.7, 38.0, 3.9),
    ("Vicuna 13B", 16, 26, 91.2, 98.7, 94.9, 4.5),
    ("Guanaco 13B", 4, 10, 87.3, 93.4, 90.4, 5.2),
    ("Alpaca 13B", 4, 10, 63.8, 76.7, 69.4, 4.2),
    ("HH-RLHF 13B", 4, 10, 55.5, 69.1, 62.5, 4.7),
    ("Unnatural Instr. 13B", 4, 10, 50.6, 69.8, 60.5, 4.2),
    ("Chip2 13B", 4, 10, 49.2, 69.3, 59.5, 4.7),
    ("Longform 13B", 4, 10, 44.9, 62.0, 53.6, 5.2),
    ("Self-Instruct 13B", 4, 10, 38.0, 60.5, 49.1, 4.6),
    ("FLAN v2 13B", 4, 10, 32.4, 61.2, 47.0, 3.6),
    ("Guanaco 7B", 4, 5, 84.1, 89.8, 87.0, 5.4),
    ("Alpaca 7B", 4, 5, 57.3, 71.2, 64.4, 5.0),
    ("FLAN v2 7B", 4, 5, 33.3, 56.1, 44.8, 4.0),
]
rows6 = []
for name, bits, mem, a, b, m, ci in T6:
    rows6.append(dict(model=name, printed_mean=m, recomputed_mean=round((a + b) / 2, 3), diff=round(m - (a + b) / 2, 3)))
OUT["table6_means"] = dict(rows=rows6, n_mismatch_gt_0_06=[r["model"] for r in rows6 if abs(r["diff"]) > 0.06])
dup = [(x[0], y[0]) for x, y in itertools.combinations(T6, 2) if x[3:] == y[3:]]
OUT["table6_identical_rows"] = dup
# 모델 비트·메모리: 4비트 산술과 비교
sz = {"65B": "65B", "33B": "33B", "13B": "13B", "7B": "7B"}
mem_rows = []
for k in sz:
    cfg = LLAMA[k]
    p = llama_param_count(cfg)
    dq_bits = 4 + constant_bits_per_param()
    w4 = p["linear"] * dq_bits / 8 / 1e9
    emb16 = p["embed"] * 2 / 1e9
    emb32 = p["embed"] * 4 / 1e9
    adapters_bf16 = lora_param_count(cfg, 64) * 2 / 1e9
    printed = {"65B": 41, "33B": 21, "13B": 10, "7B": 5}[k]
    mem_rows.append(dict(size=k, params_B=round(p["total"] / 1e9, 3), linear_4bit_dq_GB=round(w4, 2), embed_lm_head_bf16_GB=round(emb16, 2),
                         deploy_4bit_bf16_embed_GB=round(w4 + emb16, 2), deploy_with_r64_adapters_GB=round(w4 + emb16 + adapters_bf16, 2),
                         all_params_at_4_127_bits_GB=round(p["total"] * dq_bits / 8 / 1e9, 2), printed_table6_GB=printed))
OUT["table6_memory_column_vs_arithmetic"] = mem_rows

# 두 모델의 차이를 CI(독립 가정, 보수적)로 본 z
def z_from_ci(m1, c1, m2, c2):
    se = math.sqrt((c1 / 1.96) ** 2 + (c2 / 1.96) ** 2)
    return round((m1 - m2) / se, 2)

OUT["table6_guanaco65_vs_open_models_z_independent_approx"] = {
    "vs Vicuna 13B": z_from_ci(99.3, 4.4, 94.9, 4.5), "vs Open Assistant 33B": z_from_ci(99.3, 4.4, 94.9, 4.5),
    "vs Bard": z_from_ci(99.3, 4.4, 94.8, 4.1), "vs ChatGPT (100%)": round((99.3 - 100) / (4.4 / 1.96), 2),
    "Guanaco 33B vs Vicuna 13B": z_from_ci(97.8, 4.4, 94.9, 4.5),
}

# ---------------------------------------------------------------- 표 7과 표 1: Elo
T7 = {  # model: (human_elo, human_rank, gpt4_elo, gpt4_rank, oa_elo, oa_rank, median_rank)
    "GPT-4": (1176, 1, 1348, 1, 1294, 1, 1), "Guanaco-65B": (1023, 2, 1022, 2, 1008, 3, 2),
    "Guanaco-33B": (1009, 4, 992, 3, 1002, 4, 4), "ChatGPT-3.5 Turbo": (916, 7, 966, 5, 1015, 2, 5),
    "Vicuna-13B": (984, 5, 974, 4, 936, 5, 5), "Guanaco-13B": (975, 6, 913, 6, 885, 6, 6),
    "Guanaco-7B": (1010, 3, 879, 8, 860, 7, 7), "Bard": (909, 8, 902, 7, None, None, 8),
}
T1 = {"GPT-4": 1348, "Guanaco 65B": 1022, "Guanaco 33B": 992, "Vicuna 13B": 974, "ChatGPT": 966, "Guanaco 13B": 916, "Bard": 902, "Guanaco 7B": 879}


def ranks(vals):
    items = [(k, v) for k, v in vals.items() if v is not None]
    srt = sorted(items, key=lambda kv: -kv[1])
    return {k: i + 1 for i, (k, _) in enumerate(srt)}


r_h = ranks({k: v[0] for k, v in T7.items()})
r_g = ranks({k: v[2] for k, v in T7.items()})
r_o = ranks({k: v[4] for k, v in T7.items()})
rank_ok = all(r_h[k] == v[1] and r_g[k] == v[3] and (v[5] is None or r_o[k] == v[5]) for k, v in T7.items())
med = {k: float(np.median([x for x in (r_h[k], r_g[k], r_o.get(k)) if x is not None])) for k in T7}
OUT["table7"] = dict(ranks_consistent_with_elo=rank_ok, median_ranks_recomputed=med, median_ranks_printed={k: v[6] for k, v in T7.items()},
                     median_mismatch=[k for k in T7 if abs(med[k] - T7[k][6]) > 1e-9])
OUT["table1_vs_table7_gpt4_elo"] = {
    "Guanaco 13B": dict(table1=T1["Guanaco 13B"], table7=T7["Guanaco-13B"][2]),
    "others_equal": all(T1[a] == T7[b][2] for a, b in [("GPT-4", "GPT-4"), ("Guanaco 65B", "Guanaco-65B"), ("Guanaco 33B", "Guanaco-33B"), ("Vicuna 13B", "Vicuna-13B"),
                                                         ("ChatGPT", "ChatGPT-3.5 Turbo"), ("Bard", "Bard"), ("Guanaco 7B", "Guanaco-7B")]),
    "note": "표 1의 Guanaco 13B 916은 표 7 사람 열의 ChatGPT 916과 같다(복사 오류 가능성). 표 7의 GPT-4 열은 913",
}
OUT["elo_text_claims"] = dict(
    win_prob_100_diff=round(elo_win_prob(100), 4), per_10_points=round(elo_win_prob(10) - 0.5, 4),
    gpt4_vs_human_self_gap_172=round(elo_win_prob(172) - 0.5, 4),
    g65_vs_gpt4_human=round(elo_win_prob(1023 - 1176), 4), g33_vs_gpt4_human=round(elo_win_prob(1009 - 1176), 4),
)

# Elo 차이의 표본 오차 규모: p = 0.5 근방, 비교 n회, SE_d = (400/ln10) / sqrt(n p (1-p)).  n은 논문에 없음 -> 가정별로
se_rows = {}
for n in (80, 160, 240, 953):
    for p in (0.5, 0.6):
        se = (400 / math.log(10)) / math.sqrt(n * p * (1 - p))
        se_rows[f"n={n},p={p}"] = dict(se_elo=round(se, 1), ci95_halfwidth=round(1.96 * se, 1))
OUT["elo_sampling_error_scale"] = dict(
    formula="d = 400 log10(p/(1-p)),  SE_d = (400/ln 10) / sqrt(n p (1-p))", rows=se_rows,
    reported_ci="표 1 캡션: 무작위 초기 순서 10,000회 평균, 95% CI = +-1 (프롬프트 표본 오차가 아니라 순서 변동만 반영)",
    gaps={"Guanaco-33B vs Vicuna-13B (GPT-4 judge)": 992 - 974, "Guanaco-65B vs Guanaco-33B (GPT-4 judge)": 1022 - 992,
          "Guanaco-33B vs Vicuna-13B (human)": 1009 - 984, "Guanaco-7B human 1010 vs GPT-4 879": 1010 - 879},
)

# ---------------------------------------------------------------- 표 12-13: 쌍별 판정의 반대칭·추이성
MODELS = ["Guanaco 65B", "Guanaco 33B", "Vicuna", "ChatGPT-3.5 Turbo", "Bard", "Guanaco 13B", "Guanaco 7B"]
U = {  # 윗삼각 값: row x, col y 의 (x 우세 - y 우세) / 전체
    (0, 1): 0.21, (0, 2): 0.19, (0, 3): 0.16, (0, 4): 0.72, (0, 5): 0.59, (0, 6): 0.86,
    (1, 2): 0.17, (1, 3): 0.10, (1, 4): 0.51, (1, 5): 0.41, (1, 6): 0.68,
    (2, 3): 0.10, (2, 4): 0.50, (2, 5): 0.20, (2, 6): 0.57,
    (3, 4): 0.35, (3, 5): 0.19, (3, 6): 0.40,
    (4, 5): 0.12, (4, 6): 0.03,
    (5, 6): 0.20,
}
LOWER = {  # 표의 아래삼각 인쇄값 (row, col) -> 값
    (1, 0): -0.21, (2, 0): -0.19, (3, 0): -0.16, (4, 0): -0.72, (5, 0): -0.59, (6, 0): -0.86,
    (2, 1): -0.17, (3, 1): -0.10, (4, 1): -0.51, (5, 1): -0.41, (6, 1): -0.68,
    (3, 2): -0.10, (4, 2): -0.50, (5, 2): -0.20, (6, 2): -0.57,
    (4, 3): -0.35, (5, 3): -0.19, (6, 3): -0.40,
    (5, 4): -0.12, (6, 4): -0.03,
    (6, 5): -0.20,
}
antisym = all(abs(U[(i, j)] + LOWER[(j, i)]) < 1e-9 for (i, j) in U)
order = list(range(7))  # 표 13의 순서 = 위 MODELS 순서
transitive = all(U[(i, j)] > 0 for (i, j) in U)  # 인쇄된 순서(행 < 열)가 모두 양수면 표 13의 완전 순서와 일치
OUT["table12_13"] = dict(antisymmetric=antisym, printed_order_consistent_with_all_pairs=transitive,
                         smallest_margin=min(U.values()), n_pairs=len(U),
                         note="표 12는 인쇄된 값이 (우세 - 열세)/전체 한 가지라 승·패·무 개수와 쌍당 판정 수를 알 수 없다")

# ---------------------------------------------------------------- 표 2 상대 개선
T2 = {"Int4": 34.34, "Float4 (E2M1)": 31.07, "Float4 (E3M0)": 29.48, "NFloat4 + DQ": 27.41}
OUT["table2_mean_ppl"] = {k: dict(ppl=v, nf4_relative=round(27.41 / v - 1, 4)) for k, v in T2.items()}

# ---------------------------------------------------------------- 그림 6 메모리 숫자 (MB)와 산술
FIG6 = {"7B": dict(model=5046, optimizer=1152, weight_grad=288, total_gb=6.9),
        "13B": dict(model=8476, optimizer=1800, weight_grad=450, total_gb=11.3),
        "33B": dict(model=19302, optimizer=3510, weight_grad=877.5, total_gb=24.7),
        "65B": dict(model=37074, optimizer=5760, weight_grad=1440, total_gb=45.0)}
f6 = {}
for k, v in FIG6.items():
    cfg = LLAMA[k]
    p = llama_param_count(cfg)
    n_ad = lora_param_count(cfg, 64)
    dq_bits = 4 + constant_bits_per_param()
    w4_mb = p["linear"] * dq_bits / 8 / 1e6
    f6[k] = dict(
        optimizer_over_weight_grad=round(v["optimizer"] / v["weight_grad"], 3),
        implied_trainable_params_M_from_weight_grad_bf16=round(v["weight_grad"] / 2, 1),
        our_r64_all_linear_params_M=round(n_ad / 1e6, 1), ratio_implied_over_ours=round(v["weight_grad"] / 2 / (n_ad / 1e6), 4),
        model_MB_per_param_bits=round(v["model"] * 8 / (p["total"] / 1e6), 3),
        our_4bit_linear_MB=round(w4_mb, 0), our_plus_bf16_embed_MB=round(w4_mb + p["embed"] * 2 / 1e6, 0),
        our_plus_fp32_embed_MB=round(w4_mb + p["embed"] * 4 / 1e6, 0), figure_model_MB=v["model"],
        gap_to_bf16_embed_MB=round(v["model"] - (w4_mb + p["embed"] * 2 / 1e6), 0),
        sum_bars_known_MB=v["model"] + v["optimizer"] + 2 * v["weight_grad"], total_label_GB=v["total_gb"],
        label_minus_sum_MB_if_adapters_eq_weight_grad=round(v["total_gb"] * 1000 - (v["model"] + v["optimizer"] + 2 * v["weight_grad"]), 0),
        label_minus_sum_MB_gib_convention=round(v["total_gb"] * 1024 - (v["model"] + v["optimizer"] + 2 * v["weight_grad"]), 0),
    )
OUT["figure6_memory"] = f6
OUT["section2_adapter_memory_claim"] = dict(
    text="7B, 배치 1: LoRA 가중치 0.2%에 해당, LoRA 입력 기울기 567 MB, LoRA 파라미터 26 MB, 4비트 기저 5,048 MB",
    params_at_0_2pct_M=round(0.002 * llama_param_count(LLAMA["7B"])["total"] / 1e6, 2), bf16_MB_at_0_2pct=round(0.002 * llama_param_count(LLAMA["7B"])["total"] * 2 / 1e6, 1),
    our_r64_all_params_M=round(lora_param_count(LLAMA["7B"], 64) / 1e6, 1), our_r64_all_bf16_MB=round(lora_param_count(LLAMA["7B"], 64) * 2 / 1e6, 1),
    our_r64_all_fraction=round(lora_param_count(LLAMA["7B"], 64) / llama_param_count(LLAMA["7B"])["total"], 4),
    text_vs_fig6_model_MB=(5048, 5046),
)

# ---------------------------------------------------------------- 서론의 780 GB, 이중 양자화 절감, 기타 산술
n65 = llama_param_count(LLAMA["65B"])["total"]
OUT["intro_arithmetic"] = dict(
    full_ft_12B_per_param_GB=round(12 * n65 / 1e9, 1), full_ft_16B_per_param_GB=round(16 * n65 / 1e9, 1),
    dq_overhead_bits=constant_bits_per_param(), dq_saving_bits=0.5 - constant_bits_per_param(),
    dq_saving_65b_GB=round(n65 * (0.5 - constant_bits_per_param()) / 8 / 1e9, 3),
    int4_nf4_weights_65b_GB_no_dq=round(llama_param_count(LLAMA["65B"])["linear"] * 4.5 / 8 / 1e9, 2),
    int4_nf4_weights_65b_GB_dq=round(llama_param_count(LLAMA["65B"])["linear"] * (4 + constant_bits_per_param()) / 8 / 1e9, 2),
    gpu48_gb_fits_65b_weights_dq=True,
)

# ---------------------------------------------------------------- 이중 양자화 예시 한 번 (시드 0, N(0,1) 가중치 4096 블록): 모집단 추정이 아니라 구현 점검용
g = torch.Generator().manual_seed(0)
w = torch.randn(64 * 4096, generator=g)
nf = create_normal_map()
idx, absmax, n = quantize_blockwise(w, nf, 64)
ah = double_dequantize(double_quantize(absmax))
w1 = dequantize_blockwise(idx, absmax, nf, n)
w2 = dequantize_blockwise(idx, ah, nf, n)
OUT["double_quant_example_seed0"] = dict(
    n_blocks=4096, absmax_mean=round(float(absmax.mean()), 4), absmax_min=round(float(absmax.min()), 4), absmax_max=round(float(absmax.max()), 4),
    absmax_rel_err_max=round(float(((ah - absmax).abs() / absmax).max()), 5), absmax_rel_err_mean=round(float(((ah - absmax).abs() / absmax).mean()), 6),
    mse_single=round(float(((w - w1) ** 2).mean()), 6), mse_double=round(float(((w - w2) ** 2).mean()), 6),
    mse_relative_increase=round(float(((w - w2) ** 2).mean() / ((w - w1) ** 2).mean() - 1), 5),
    note="이 MSE는 표본 한 번의 값이다. 모집단의 정확한 값은 03 §1의 적분(0.00846)",
    storage_bits_per_param_dq=round(storage_bits(w.numel()) / w.numel(), 5), storage_bits_per_param_no_dq=round(storage_bits(w.numel(), double_quant=False) / w.numel(), 5),
)

Path(__file__).with_name("recompute_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", len(json.dumps(OUT)), "bytes")
for k in ("table4_mmlu_data_types",):
    print(json.dumps(OUT[k], ensure_ascii=False)[:1800])
