"""Flextron (arXiv:2406.10260v2) 표·본문 수치 재계산. 표준 라이브러리만 쓰고 수 초 안에 끝난다.

입력은 논문(v2)의 표 1, 2, 3, 4, 5와 본문 수치를 옮겨 적은 것이다(아래 상수).
계산:
  1. 표 1 Avg 열 재계산, MMLU를 뺀 평균
  2. 문항 수 가정에 따른 칸별 표본 오차(이항 SE, Wilson), 평균의 SE, 비교의 z와 Holm
  3. 다른 논문(Sheared-LLaMA, arXiv:2310.06694 표 2)에서 옮겨 온 행과 Flextron 자체 평가의 파이프라인 차이
  4. 학습 토큰·계산량 회계(식 5, 표 4)
  5. 지연(표 2): 임베딩 몫 보정, 파라미터 대 지연
  6. 식 12와 표 3의 적합 값이 가리키는 곡선, 표 5 비율
실행: python3 analysis/recompute.py  ->  analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("recompute_results.json")
TASKS = ["ARC-E", "LAMBADA", "PIQA", "Winogrande", "MMLU", "Hellaswag"]

# 표 1 (v2, 6쪽). (이름, 비임베딩 파라미터 B, 6개 점수, 인쇄된 Avg). 결측은 None.
T1 = [
    ("F8 Full", 6.4, [71.7, 69.7, 79.4, 68.8, 35.4, 75.9], 66.8),
    ("F8 Static-0.7", 4.1, [66.7, 62.9, 75.1, 63.9, 28.7, 70.6], 61.3),
    ("F8 Dynamic-0.7", 4.3, [67.0, 64.8, 75.9, 64.1, 30.0, 70.4], 62.0),
    ("F8 Static-0.6", 3.9, [66.2, 62.8, 75.6, 62.7, 28.8, 68.8], 60.8),
    ("F8 Dynamic-0.6", 3.9, [66.2, 63.7, 76.1, 62.7, 29.1, 69.2], 61.2),
    ("F8 Static-0.5", 3.4, [64.2, 62.0, 74.9, 61.7, 25.1, 66.8], 59.1),
    ("F8 Dynamic-0.5", 3.3, [65.0, 62.5, 75.8, 61.8, 27.1, 67.8], 60.0),
    ("FL Full", 6.5, [75.1, 71.5, 77.5, 69.1, 45.1, 78.1], 69.4),
    ("FL Static-0.7", 4.2, [65.8, 64.2, 75.6, 62.3, 41.9, 67.1], 62.8),
    ("FL Dynamic-0.7", 4.1, [68.6, 65.1, 76.1, 63.7, 42.2, 69.4], 64.2),
    ("FL Static-0.6", 4.0, [66.1, 63.8, 75.0, 62.1, 37.7, 68.0], 62.1),
    ("FL Dynamic-0.6", 3.9, [67.1, 63.8, 74.9, 62.2, 39.4, 69.7], 62.8),
    ("FL Static-0.5", 3.5, [65.9, 61.7, 74.8, 61.9, 35.9, 67.6], 61.3),
    ("FL Dynamic-0.5", 3.4, [66.5, 62.9, 74.1, 62.0, 36.8, 68.5], 61.8),
    ("Llama2-7B", 6.5, [75.2, 68.2, 78.8, 69.2, 45.3, 78.6], 69.2),
    ("OpenLLaMA-3Bv2", 3.2, [63.7, 59.1, 78.1, 63.3, 25.7, 71.6], 60.3),
    ("OpenLLaMA-7Bv2", 6.5, [69.5, 63.8, 79.9, 66.0, 40.4, 76.6], 66.0),
    ("GPT3-8B", 6.4, [70.1, 70.5, 79.7, 69.8, 40.2, 77.7], 68.0),
    ("Pythia-1.4B", 1.2, [53.9, 46.8, 70.6, 57.1, 25.6, 52.2], 51.0),
    ("Pythia-2.8B", 2.5, [57.9, 50.1, 73.8, 58.6, 26.8, 60.0], 54.5),
    ("Pythia-6.9B", 6.4, [60.2, 47.1, 75.2, 59.9, 25.5, 64.4], 55.4),
    ("Sheared-LLaMA-1.3B", 1.2, [61.5, 61.0, 73.4, 57.9, 25.7, 60.7], 56.7),
    ("Sheared-LLaMA-2.7B", 2.5, [67.0, 68.4, 75.8, 64.2, 26.4, 70.8], 62.1),
]
T1D = {r[0]: r for r in T1}

# 문항 수 가정: 논문은 평가 하네스·분할·문항 수를 쓰지 않는다. Xia et al.(2023)을 따른다고만 적었다.
# lm-evaluation-harness의 표준 분할 크기를 가정한다(검증되지 않은 가정).
N_ITEMS = {"ARC-E": 2376, "LAMBADA": 5153, "PIQA": 1838, "Winogrande": 1267, "MMLU": 14042, "Hellaswag": 10042}


def mean(x):
    return sum(x) / len(x)


def binom_se(p_pct, n):
    p = p_pct / 100
    return 100 * math.sqrt(p * (1 - p) / n)


def wilson(p_pct, n, z=1.959964):
    p = p_pct / 100
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def norm_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def holm(pvals, alpha=0.05):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    sig = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            sig[i] = True
        else:
            break
    return sig


def avg_se(scores):
    return math.sqrt(sum(binom_se(s, N_ITEMS[t]) ** 2 for s, t in zip(scores, TASKS))) / len(scores)


def diff_test(a, b):
    """두 모델의 칸별 차이에 대한 짝 없는 z(보수적: 같은 문항에서 나온 짝 상관을 무시)."""
    out = []
    for t, x, y in zip(TASKS, a, b):
        se = math.sqrt(binom_se(x, N_ITEMS[t]) ** 2 + binom_se(y, N_ITEMS[t]) ** 2)
        z = (x - y) / se
        out.append({"task": t, "diff": round(x - y, 2), "se": round(se, 2), "z": round(z, 2), "p": norm_p(z)})
    return out


res = {}

# 1. Avg 열
rows = []
bad = []
for name, par, sc, avg in T1:
    a = mean(sc)
    a_nm = mean([s for t, s in zip(TASKS, sc) if t != "MMLU"])
    rows.append({"name": name, "params_B": par, "avg_recomputed": round(a, 2), "avg_printed": avg,
                 "avg_ex_mmlu": round(a_nm, 2)})
    if abs(round(a, 1) - avg) > 0.051:
        bad.append((name, round(a, 2), avg))
res["table1_avg"] = {"rows": rows, "mismatch_over_0.05": bad}

# 2. 칸별·평균 표본 오차
se_cells = {t: round(binom_se(60.0, N_ITEMS[t]), 2) for t in TASKS}  # p=60% 기준 예시
mean_se = {r[0]: round(avg_se(r[2]), 2) for r in T1}
res["sampling"] = {"n_items_assumed": N_ITEMS, "binom_se_at_p60": se_cells,
                   "avg_se_example_F8_Full": mean_se["F8 Full"], "avg_se_example_FL_Full": mean_se["FL Full"]}

# 2a. Dynamic 대 Static (같은 모델·같은 목표): 36칸 + 6개 평균
dyn = []
pv, labels = [], []
for fam in ("F8", "FL"):
    for tgt in ("0.7", "0.6", "0.5"):
        a = T1D[f"{fam} Dynamic-{tgt}"][2]
        b = T1D[f"{fam} Static-{tgt}"][2]
        d = diff_test(a, b)
        for r in d:
            pv.append(r["p"])
            labels.append((fam, tgt, r["task"]))
        avg_d = mean(a) - mean(b)
        se_a = math.sqrt(2) * avg_se(a)
        dyn.append({"family": fam, "target": tgt, "avg_diff": round(avg_d, 2), "avg_diff_se_unpaired": round(se_a, 2),
                    "z": round(avg_d / se_a, 2), "cells": d,
                    "params_dyn_B": T1D[f"{fam} Dynamic-{tgt}"][1], "params_static_B": T1D[f"{fam} Static-{tgt}"][1]})
sig = holm(pv)
for entry in dyn:
    for r in entry["cells"]:
        i = labels.index((entry["family"], entry["target"], r["task"]))
        r["holm_sig"] = sig[i]
n_sig = sum(sig)
n_pos = sum(1 for e in dyn for r in e["cells"] if r["diff"] > 0)
n_neg = sum(1 for e in dyn for r in e["cells"] if r["diff"] < 0)
res["dynamic_vs_static"] = {"entries": dyn, "cells": len(pv), "holm_significant_cells": n_sig,
                            "cells_dynamic_higher": n_pos, "cells_dynamic_lower": n_neg,
                            "avg_diff_all_six": [e["avg_diff"] for e in dyn],
                            "note": "짝 없는 z라 같은 문항의 짝 상관을 무시한다. 보수적이므로 유의하지 않은 칸은 짝 비교(문항별 결과)로 다시 봐야 한다."}

# 2b. Flextron Full 대 기반 모델
base = {}
for key, a, b in [("GPT3-8B", "F8 Full", "GPT3-8B"), ("Llama2-7B", "FL Full", "Llama2-7B")]:
    d = diff_test(T1D[a][2], T1D[b][2])
    sg = holm([r["p"] for r in d])
    for r, s in zip(d, sg):
        r["holm_sig"] = s
    ad = mean(T1D[a][2]) - mean(T1D[b][2])
    se = math.sqrt(2) * avg_se(T1D[a][2])
    base[key] = {"cells": d, "avg_diff": round(ad, 2), "avg_diff_se_unpaired": round(se, 2), "z": round(ad / se, 2)}
res["full_vs_base"] = base

# 2c. 비슷한 크기 기준선과 비교(평균과 MMLU를 뺀 평균)
cmp_pairs = [("FL Dynamic-0.5", "OpenLLaMA-3Bv2"), ("FL Static-0.5", "OpenLLaMA-3Bv2"),
             ("FL Dynamic-0.5", "Sheared-LLaMA-2.7B"), ("FL Dynamic-0.6", "Sheared-LLaMA-2.7B"),
             ("FL Dynamic-0.7", "OpenLLaMA-7Bv2"), ("FL Dynamic-0.7", "Pythia-6.9B")]
cmp = []
for a, b in cmp_pairs:
    sa, sb = T1D[a][2], T1D[b][2]
    ad = mean(sa) - mean(sb)
    se = math.sqrt(avg_se(sa) ** 2 + avg_se(sb) ** 2)
    nm = lambda s: mean([x for t, x in zip(TASKS, s) if t != "MMLU"])
    cmp.append({"a": a, "b": b, "params_a": T1D[a][1], "params_b": T1D[b][1], "avg_diff": round(ad, 2),
                "avg_diff_se": round(se, 2), "z": round(ad / se, 2), "ex_mmlu_diff": round(nm(sa) - nm(sb), 2),
                "mmlu_diff": round(sa[4] - sb[4], 2)})
res["vs_baselines"] = cmp

# 2d. Wilson 95% 구간 예시: Flextron-Llama2 Dynamic-0.5와 Full 칸
res["wilson_examples"] = {
    nm: {t: [round(x, 1) for x in wilson(v, N_ITEMS[t])] for t, v in zip(TASKS, T1D[nm][2])}
    for nm in ("FL Dynamic-0.5", "FL Full")}

# 3. 파이프라인 차이: Sheared-LLaMA 표 2(arXiv:2310.06694)의 같은 모델 값과 Flextron 표 1의 값
# Sheared 표 2에서 옮김. (ARC-E, LAMBADA, PIQA, Winogrande, MMLU, Hellaswag)
SH = {
    "Llama2-7B": [76.4, 73.9, 78.1, 69.3, 46.6, 78.6],
    "Pythia-1.4B": [60.7, 61.6, 70.9, 57.4, 25.7, 53.0],
    "Pythia-2.8B": [64.4, 64.7, 74.0, 59.7, 26.9, 60.8],
    "OpenLLaMA-3Bv2": [66.5, 66.5, 76.2, 63.5, 26.9, 67.6],
    "Sheared-LLaMA-1.3B": [61.5, 61.0, 73.4, 57.9, 25.7, 60.7],
    "Sheared-LLaMA-2.7B": [67.0, 68.4, 75.8, 64.2, 26.4, 70.8],
}
pipe = {}
for name, sh in SH.items():
    fl = T1D[name][2]
    pipe[name] = {"flextron_minus_sheared": [round(a - b, 1) for a, b in zip(fl, sh)]}
    pipe[name]["copied_exactly"] = all(abs(a - b) < 0.05 for a, b in zip(fl, sh))
# 같은 모델 3개(Llama2, Pythia 둘, OpenLLaMA)의 평균 차이로 Sheared 행을 Flextron 파이프라인 쪽으로 옮기면
ref = ["Llama2-7B", "Pythia-1.4B", "Pythia-2.8B", "OpenLLaMA-3Bv2"]
off = [mean([T1D[m][2][k] - SH[m][k] for m in ref]) for k in range(6)]
adj = [SH["Sheared-LLaMA-2.7B"][k] + off[k] for k in range(6)]
pipe["offset_mean_over_ref"] = [round(x, 2) for x in off]
pipe["sheared27_adjusted_to_flextron_pipeline"] = {"scores": [round(x, 1) for x in adj], "avg": round(mean(adj), 2),
                                                   "avg_ex_mmlu": round(mean([x for t, x in zip(TASKS, adj) if t != "MMLU"]), 2)}
res["pipeline_mix"] = pipe

# 4. 토큰과 계산량 회계
SEQ, BATCH = 4096, 256
ct_steps, rt_steps = 80000, 1000
tok_ct_formula = ct_steps * BATCH * SEQ
tok_rt_formula = rt_steps * BATCH * SEQ
PRE_GPT3, PRE_LLAMA = 1.1e12, 2.0e12
CT_STATED, RT_STATED, JT = 89.9e9, 1.049e9, 2.62e9
# 하위 모델 비용: 층마다 4개 후보(25, 50, 75, 100%)에서 균일 추출(논문에 분포가 없어 가정)이고 비용이 폭에 비례한다고 가정
mean_frac = mean([0.25, 0.5, 0.75, 1.0])
mult = 1 + 3 * mean_frac  # 전체 모델 1개 + 하위 모델 3개(4.2절)
flops_per_param_token = 6
llama_nonemb = 6.5e9
flex_flops = flops_per_param_token * llama_nonemb * mult * CT_STATED
llama_pre_flops = flops_per_param_token * llama_nonemb * PRE_LLAMA
# Sheared-LLaMA: 모델마다 50.4B 토큰(0.4B 가지치기 + 50B 지속 사전학습), 두 모델
shear_flops = flops_per_param_token * (1.2e9 + 2.5e9) * 50e9
res["token_accounting"] = {
    "ct_tokens_from_steps_B": round(tok_ct_formula / 1e9, 3),
    "router_tokens_from_steps_B": round(tok_rt_formula / 1e9, 3),
    "stated_ct_B": 89.9, "stated_router_B": 1.049,
    "steps_implied_by_89.9B": round(CT_STATED / (BATCH * SEQ), 0),
    "ratio_stated_ct_over_gpt3_pretrain_pct": round(100 * CT_STATED / PRE_GPT3, 2),
    "ratio_formula_ct_over_gpt3_pretrain_pct": round(100 * tok_ct_formula / PRE_GPT3, 3),
    "table4_printed_gpt3_ct_pct": 7.54, "table4_printed_gpt3_router_pct": 0.09, "abstract_pct": 7.63,
    "sum_printed_gpt3_pct": 7.63,
    "gpt3_pretrain_implied_by_7.54pct_B": round(CT_STATED / 0.0754 / 1e9, 0),
    "ratio_stated_ct_over_llama_pretrain_pct": round(100 * CT_STATED / PRE_LLAMA, 2),
    "ratio_llama_ct_jt_rt_pct": round(100 * (CT_STATED + RT_STATED + JT) / PRE_LLAMA, 2),
    "table4_printed_llama_ct_pct": 4.50, "table4_printed_llama_total_router_pct": 0.18,
    "llama_router_plus_joint_pct": round(100 * (RT_STATED + JT) / PRE_LLAMA, 3),
    "abstract_7.63_equals_formula_ct_over_1.1T_pct": round(100 * tok_ct_formula / PRE_GPT3, 2),
    "assumed_mean_subnet_fraction": mean_frac,
    "assumed_cost_multiplier_per_token": round(mult, 3),
    "flextron_llama_ct_flops_e21": round(flex_flops / 1e21, 2),
    "llama2_pretrain_flops_e21": round(llama_pre_flops / 1e21, 1),
    "flops_ratio_pct": round(100 * flex_flops / llama_pre_flops, 1),
    "token_ratio_pct": round(100 * CT_STATED / PRE_LLAMA, 2),
    "sheared_two_models_flops_e21": round(shear_flops / 1e21, 2),
    "flextron_over_sheared_flops": round(flex_flops / shear_flops, 1),
    "sheared_tokens_two_models_B": 2 * 50.4,
    "flextron_llama_tokens_B": round((CT_STATED + RT_STATED + JT) / 1e9, 1),
    "num_candidate_subnets_llama_32layers_4choices_2ops": "4^64 = %.3e" % (4.0 ** 64),
    "sampled_subnet_draws_ct": ct_steps * 3,
    "fraction_of_space_sampled": (ct_steps * 3) / (4.0 ** 64),
}

# 5. 지연(표 2)
LAT = {"F8": {"Full": (6.4, 10.43), "0.7": (4.1, 8.02), "0.6": (3.9, 6.39), "0.5": (3.4, 5.48)},
       "FL": {"Full": (6.5, 9.64), "0.7": (4.1, 7.09), "0.6": (3.9, 5.41), "0.5": (3.4, 4.91)}}
EMB = {"F8": 1.82, "FL": 0.69}
lat = {}
for fam, d in LAT.items():
    pf, lf = d["Full"]
    e = EMB[fam]
    lat[fam] = {"embedding_share_pct_printed": 17.4 if fam == "F8" else 7.2,
                "embedding_share_pct_recomputed": round(100 * e / lf, 1)}
    for k in ("0.7", "0.6", "0.5"):
        p, l = d[k]
        lat[fam][k] = {"latency_ratio": round(l / lf, 3), "param_ratio": round(p / pf, 3),
                       "latency_ratio_excl_embedding": round((l - e) / (lf - e), 3),
                       "label_minus_ratio": round(float(k) - l / lf, 3)}
res["latency_table2"] = lat
res["mha_vs_mlp_gpt3_2b"] = {"latency_ms": {"MHA": 3.830, "MLP": 3.016}, "latency_ratio": round(3.830 / 3.016, 2),
                             "param_ratio_MHA_over_MLP": 0.5,
                             "note": "GPT-3 형 층(MHA 4h^2, MLP 8h^2)에서 MHA 파라미터는 MLP의 절반인데 지연은 1.27배."}

# 6. 식 12 / 표 3
T3 = {"Matformer": (1.680, 52.74, 1.729), "Flextron-Static": (1.465, 38.57, 1.733), "Flextron-Adaptive": (1.289, 25.52, 1.729)}
curve = {}
for name, (nc, al, e) in T3.items():
    curve[name] = {str(n): round((n / nc) ** (-al) + e, 3) for n in (1.0, 1.2, 1.5, 2.0, 3.0, 6.4)}
res["eq12_table3_curves_if_N_in_billions"] = {
    "curves": curve,
    "note": "N의 단위가 논문에 없다. N을 10억 단위로 두면 Matformer 곡선이 1.5에서 400 근처로 솟아 손실 곡선으로 쓸 수 없다. "
            "표 3의 값을 식 12에 바로 넣어 그림 5를 재현할 수 없다(단위·정규화 불명)."}

# 표 5
res["table5"] = {"mha": {"unsorted": 184.5, "sorted": 179.9, "improvement_pct": round(100 * (1 - 179.9 / 184.5), 1)},
                 "mlp": {"unsorted": 1902.0, "sorted": 193.6, "improvement_x": round(1902.0 / 193.6, 1)},
                 "full_ppl": 9.144, "sorted_mlp_over_full_x": round(193.6 / 9.144, 1),
                 "sorted_mha_over_full_x": round(179.9 / 9.144, 1)}

# 7. 판 차이: PMLR(ICML 2024)과 arXiv v1은 같은 값, v2(2024-08-28)에서 Flextron-Llama2 행이 바뀜. (이름, v1·PMLR 6개 점수, v1 Avg)
V1_FL = [
    ("FL Full", [75.1, 71.5, 77.5, 69.1, 43.0, 78.1], 69.1),
    ("FL Static-0.7", [65.8, 64.2, 75.6, 62.3, 32.5, 67.1], 61.3),
    ("FL Dynamic-0.7", [68.6, 65.1, 76.1, 63.7, 35.9, 69.4], 63.1),
    ("FL Static-0.6", [66.1, 63.8, 75.0, 62.1, 31.9, 68.0], 61.2),
    ("FL Dynamic-0.6", [67.1, 63.8, 74.9, 62.2, 34.5, 69.7], 62.0),
    ("FL Static-0.5", [65.9, 61.7, 74.8, 61.9, 30.3, 67.6], 60.4),
    ("FL Dynamic-0.5", [66.5, 62.9, 74.1, 62.0, 33.4, 68.5], 61.2),
]
ver = []
for name, sc, avg in V1_FL:
    new = T1D[name][2]
    ver.append({"name": name, "v1_avg_printed": avg, "v1_avg_recomputed": round(mean(sc), 2), "v2_avg": T1D[name][3],
                "mmlu_v1": sc[4], "mmlu_v2": new[4], "mmlu_change": round(new[4] - sc[4], 1),
                "other_five_changed": [round(a - b, 1) for t, a, b in zip(TASKS, new, sc) if t != "MMLU" and abs(a - b) > 0.05]})
res["version_diff_v1pmlr_to_v2"] = {"rows": ver,
    "table4_llama2_router_pct_v1": 0.05, "table4_llama2_router_pct_v2": 0.18,
    "v2_added": "Llama2에 Nemotron-4 curated 연속 학습 데이터 2.62B 토큰의 joint tuning(4.1절), 5.3의 라우터 학습 단계 설명, 5.2의 uniform 선택 대조(그림 10)"}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
print("avg mismatches:", bad)
print("dyn>static cells:", n_pos, "dyn<static:", n_neg, "holm sig:", n_sig, "of", len(pv))
for k, v in base.items():
    print(k, "avg diff", v["avg_diff"], "z", v["z"], [(r["task"], r["diff"], r["holm_sig"]) for r in v["cells"]])
for c in cmp:
    print(c)
print(json.dumps(res["pipeline_mix"], ensure_ascii=False))
print(json.dumps(res["token_accounting"], ensure_ascii=False, indent=1))
print(json.dumps(lat, ensure_ascii=False))
print(json.dumps(res["eq12_table3_curves_if_N_in_billions"]["curves"]))
