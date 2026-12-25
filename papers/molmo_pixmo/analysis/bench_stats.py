"""표 1·2·3·4·11·12와 그림 9의 표본 오차와 재계산. numpy + scipy.

실행: OMP_NUM_THREADS=1 python3 -I analysis/bench_stats.py  -> analysis/bench_results.json

벤치마크 문항 수는 논문에 거의 없다. 아래 N_ASSUMED는 일반적으로 알려진 크기를 가정한 값이며 이번 세션에서 확인하지 않았다
(예외: PixMo-Count 테스트·검증 540은 공개 데이터에서 확인, 포인팅 평가 493은 논문 값).
비교는 짝 정보가 없어 독립 두 표본 z로 한다(짝지으면 더 좁아지므로 보수적).
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables import BENCH, T1  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_results.json")
res = {}

N_ASSUMED = {"AI2D": 3088, "ChartQA": 2500, "VQAv2": 107394, "DocVQA": 5188, "InfoQA": 3288, "TextVQA": 5000,
             "RealWorldQA": 765, "MMMU": 900, "MathVista": 1000, "CountBenchQA": 491, "PixMo-Count": 540}
# 소거 실험의 11-avg는 "가능하면 검증 세트"(논문 §6). 검증 세트 크기도 가정.
N_ABL_ASSUMED = {"AI2D": 2000, "ChartQA": 1920, "VQAv2": 100000, "DocVQA": 5349, "InfoQA": 2801, "TextVQA": 5000,
                 "RealWorldQA": 765, "MMMU": 900, "MathVista": 1000, "CountBenchQA": 491, "PixMo-Count": 540}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def z2(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return (p1 - p2) / se


def holm(pvals, alpha=0.05):
    idx = np.argsort(pvals)
    m = len(pvals)
    rej = [False] * m
    for rank, i in enumerate(idx):
        if pvals[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


# ------------------------------------------------------------- 1. 표 1: Molmo-72B 대 각 모델
byname = {r[0]: r for r in T1}
comp = {}
for other in ["GPT-4o-0513", "Gemini 1.5 Pro", "Claude-3.5 Sonnet", "Qwen2-VL-72B", "InternVL2-Llama-3-76B",
              "LLaVA OneVision-72B"]:
    rows = []
    zs = []
    for i, b in enumerate(BENCH):
        p1, p2 = byname["Molmo-72B"][2][i] / 100, byname[other][2][i] / 100
        n = N_ASSUMED[b]
        z = z2(p1, n, p2, n)
        pv = 2 * (1 - stats.norm.cdf(abs(z)))
        zs.append(pv)
        rows.append({"bench": b, "molmo72b": round(100 * p1, 1), "other": round(100 * p2, 1),
                     "diff": round(100 * (p1 - p2), 1), "z": round(z, 2), "p": round(pv, 4)})
    rej = holm(zs)
    for r, rj in zip(rows, rej):
        r["holm_reject"] = rj
    comp[other] = {"rows": rows,
                   "molmo_ahead_sig": [r["bench"] for r in rows if r["holm_reject"] and r["diff"] > 0],
                   "molmo_behind_sig": [r["bench"] for r in rows if r["holm_reject"] and r["diff"] < 0],
                   "n_ahead_nominal": sum(1 for r in rows if r["diff"] > 0)}
res["molmo72b_vs"] = comp

# 문서화된 핵심 문장: "RealWorldQA에서 모든 모델과 같거나 앞선다", "VQA v2 최고", "카운팅에서 모든 모델 선두"
res["claims_table1"] = {
    "RealWorldQA_molmo72b_75.2_vs_gpt4o_75.4": {"diff": -0.2, "ci_halfwidth_pp_at_765": round(100 * (wilson(0.752, 765)[1] - wilson(0.752, 765)[0]) / 2, 1)},
    "VQAv2_molmo72b_86.5_vs_internvl76_85.6": {"diff": 0.9, "z_n107k": round(z2(0.865, 107394, 0.856, 107394), 2)},
    "CountBenchQA_molmo72b_91.2_vs_claude35_89.7": {"diff": 1.5, "z_n491": round(z2(0.912, 491, 0.897, 491), 2)},
    "PixMo-Count_molmo72b_85.2_vs_best_other_64.3": {"diff": 20.9, "z_n540": round(z2(0.852, 540, 0.643, 540), 2)},
    "MMMU_molmo72b_54.1_vs_gpt4o_69.1": {"diff": -15.0, "z_n900": round(z2(0.541, 900, 0.691, 900), 2)},
}

# ------------------------------------------------------------- 2. 표 4 (카운팅 소거)
T4A = {"count": (87.9, 80.2), "point then count": (89.4, 86.3), "count then point": (81.5, 77.6), "pointing + regex": (88.4, 85.4)}
T4B = {"order on": (89.4, 86.3), "order off": (85.4, 74.1)}
T4C = {"actual,correct": (89.4, 86.3), "random,correct": (85.9, 76.3), "random,random": (76.3, 75.7)}
T4D = {"plain-text": (89.4, 86.3), "special": (85.8, 80.9)}
n_cb, n_pc = 491, 540
t4 = []
for tab, d, base in (("4a", T4A, "point then count"), ("4b", T4B, "order on"), ("4c", T4C, "actual,correct"),
                     ("4d", T4D, "plain-text")):
    for k, (cb, pc) in d.items():
        if k == base:
            continue
        b_cb, b_pc = d[base]
        t4.append({"table": tab, "variant": k, "base": base,
                   "CBQA_diff": round(cb - b_cb, 1), "CBQA_z": round(z2(cb / 100, n_cb, b_cb / 100, n_cb), 2),
                   "PCQA_diff": round(pc - b_pc, 1), "PCQA_z": round(z2(pc / 100, n_pc, b_pc / 100, n_pc), 2)})
res["table4"] = t4
res["table4_mde_pp"] = {"CBQA_at_89": round(100 * 1.96 * math.sqrt(2 * 0.89 * 0.11 / n_cb), 1),
                         "PCQA_at_86": round(100 * 1.96 * math.sqrt(2 * 0.86 * 0.14 / n_pc), 1)}

# ------------------------------------------------------------- 3. 포인팅 평가 (표 11)
T11 = {"MolmoE-1B": (73.0, 72.9, 72.2), "Molmo-7B-O": (75.7, 75.5, 75.1), "Molmo-7B-D": (75.0, 74.6, 74.3),
       "Molmo-7B-D (36 crops)": (58.4, 58.7, 58.1), "Molmo-72B": (75.8, 75.4, 75.2)}
N_PT = 493
pt = {}
for k, (p, r, f1) in T11.items():
    hm = 2 * p * r / (p + r)
    lo, hi = wilson(f1 / 100, N_PT)
    pt[k] = {"P": p, "R": r, "F1_printed": f1, "harmonic_of_means": round(hm, 1),
             "gap_hm_minus_printed": round(hm - f1, 1), "F1_wilson95": [round(100 * lo, 1), round(100 * hi, 1)]}
res["table11"] = pt
res["table11_note"] = {"n": N_PT, "released_n": 436,
                       "z_7bD_vs_72B": round(z2(0.743, N_PT, 0.752, N_PT), 2),
                       "z_E1B_vs_72B": round(z2(0.722, N_PT, 0.752, N_PT), 2),
                       "z_7bD_12crop_vs_36crop": round(z2(0.743, N_PT, 0.581, N_PT), 2),
                       "baselines_in_table11": 0}

# ------------------------------------------------------------- 4. 11-avg 잡음 (소거 표)
p7 = byname["Molmo-7B-D"][2]
var_sum = sum((p7[i] / 100) * (1 - p7[i] / 100) / N_ABL_ASSUMED[b] for i, b in enumerate(BENCH))
se_single = math.sqrt(var_sum) / 11 * 100
noise = {"se_single_model_pp": round(se_single, 3)}
for rho in (0.0, 0.5, 0.7, 0.85):
    se_d = se_single * math.sqrt(2 * (1 - rho))
    noise[f"mde95_diff_pp_rho{rho}"] = round(1.96 * se_d, 2)
res["avg11_noise"] = noise

# 표 2·3·15의 11-avg 차이를 MDE(rho=0.7)와 비교
DEFAULT = 76.9
diffs = {"MetaCLIP": 77.2, "SigLIP": 77.1, "DINOv2": 75.6, "dropout off/on": 76.6, "dropout off/off": 74.6,
         "multi no overlap": 75.7, "single crop": 62.8, "length hint off": 76.2, "stacking": 76.1,
         "Cap 89k": 75.5, "Cap 178k": 76.3, "Cap 356k": 76.2, "Cap 0": 74.9, "raw only": 76.4, "cleaned only": 76.5,
         "GPT-4o captions": 77.5, "LAION": 76.9, "ShareGPT4V+o": 74.9, "layers 3rd-last only": 76.6,
         "layers 10th-last only": 76.3, "train crop 36": 77.2, "train crop 12 test 12": 74.9,
         "remove AMA": 76.8, "remove CapQA": 77.0, "remove Docs": 75.8, "remove Clocks": 76.9,
         "remove pointing": 76.2, "academic only": 72.5, "plus Docs": 74.0}
mde7 = noise["mde95_diff_pp_rho0.7"]
res["avg11_ablation_vs_mde"] = {k: {"diff": round(v - DEFAULT, 1), "beyond_mde_rho0.7": abs(v - DEFAULT) > mde7}
                                for k, v in diffs.items()}
res["avg11_ablation_summary"] = {
    "mde_rho0.7": mde7,
    "n_total": len(diffs),
    "n_beyond": sum(1 for v in diffs.values() if abs(v - DEFAULT) > mde7),
    "within": [k for k, v in diffs.items() if abs(v - DEFAULT) <= mde7],
}

# PixMo-Cap 규모 (표 3a): 11-avg의 로그 규모 적합과 비단조
sizes = np.array([0.0, 89e3, 178e3, 356e3, 712e3])
avg = np.array([74.9, 75.5, 76.3, 76.2, 76.9])
x = np.log2(sizes[1:])
sl, ic, r, p, se = stats.linregress(x, avg[1:])
res["table3a_scaling"] = {"slope_11avg_per_doubling": round(sl, 3), "r": round(r, 3),
                          "se_slope": round(se, 3), "non_monotonic": "356k(76.2) < 178k(76.3)",
                          "drop_vs_mde": round(76.3 - 76.2, 1), "mde": mde7}
capf1 = np.array([49.6, 51.6, 52.6, 54.1])
sl2, ic2, r2, p2, se2 = stats.linregress(np.log2(sizes[1:]), capf1)
res["table3a_scaling"]["capF1_slope_per_doubling"] = round(sl2, 3)
res["table3a_scaling"]["capF1_r"] = round(r2, 3)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
for k in ["claims_table1", "table4", "table4_mde_pp", "table11", "table11_note", "avg11_noise",
          "avg11_ablation_summary", "table3a_scaling"]:
    print(k, json.dumps(res[k], ensure_ascii=False))
for o, v in comp.items():
    print(o, "ahead_sig", v["molmo_ahead_sig"], "behind_sig", v["molmo_behind_sig"], "ahead_nominal", v["n_ahead_nominal"])
