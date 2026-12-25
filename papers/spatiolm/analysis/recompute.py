"""SpatioLM(arXiv:2608.01899) 인쇄된 표 재계산과 표본 오차 점검. 모델 추론·학습·시뮬레이션 없음.

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py  -> analysis/recompute_results.json
표 값은 논문 PDF(v1)에서 손으로 옮긴 것이다. 벤치마크 문항 수(N)는 공개 벤치마크의 크기를 가정한다(아래 N 참조).
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}
Z90 = 1.6449  # TOST 5% 단측 두 개 = 90% 구간
Z95 = 1.96


def se_bin(p, n):
    """p는 0-1. [0,1] 값 점수의 분산은 p(1-p) 이하이므로 이항 SE는 상한이다."""
    return math.sqrt(p * (1 - p) / n)


def diff_se(p1, p2, n, rho=0.0):
    v1, v2 = p1 * (1 - p1) / n, p2 * (1 - p2) / n
    return math.sqrt(max(v1 + v2 - 2 * rho * math.sqrt(v1 * v2), 1e-12))


# ---------------------------------------------------------------- 1. 표 내부 정합
chk = {}
vsi_cols = ["count", "abs_dist", "obj_size", "room_size", "rel_dist", "rel_dir", "route", "order"]
VSI = {
    "SenseNovaSI-8B(base)": (68.7, [75.7, 53.2, 72.8, 67.5, 77.0, 72.7, 48.5, 82.6]),
    "SpatioLM-SenseNovaSI-8B": (71.6, [81.9, 55.7, 75.2, 71.5, 78.2, 74.4, 47.9, 87.8]),
    "InternVL3.5-8B(base)": (56.1, [70.7, 43.3, 68.1, 63.6, 55.6, 49.1, 36.6, 61.5]),
    "SpatioLM-InternVL3.5-8B": (65.0, [76.1, 50.9, 73.6, 65.1, 73.3, 70.1, 44.3, 66.9]),
    "Cambrian-S-7B": (67.5, [73.2, 50.5, 74.9, 72.2, 71.1, 76.2, 41.8, 80.1]),
}
chk["vsi_avg"] = {k: {"printed": a, "mean8": round(float(np.mean(v)), 2)} for k, (a, v) in VSI.items()}
# MD-S, MD-M (표 10): 데이터셋 세 개 평균
T10 = {
    "Sense_base": {"MD-S": (52.6, [77.2, 76.0, 4.67]), "MD-M": (37.7, [40.4, 71.3, 1.40])},
    "Spatio_Sense": {"MD-S": (83.5, [88.5, 84.6, 77.5]), "MD-M": (69.0, [47.6, 84.1, 75.2])},
    "Intern_base": {"MD-S": (41.0, [59.8, 54.8, 8.50]), "MD-M": (28.3, [30.2, 48.6, 6.20])},
    "Spatio_Intern": {"MD-S": (50.9, [77.0, 65.6, 10.0]), "MD-M": (32.0, [33.6, 57.1, 5.40])},
}
chk["table10_avg"] = {k: {t: {"printed": a, "mean3": round(float(np.mean(v)), 2)} for t, (a, v) in d.items()} for k, d in T10.items()}
# 표 13 DR(5개 하위 과제 평균)
T13 = {"Sense_base": (17.5, [7.17, 11.17, 5.67, 32.6, 30.8]), "Spatio_Sense": (41.8, [78.2, 71.7, 14.2, 16.8, 28.2]),
       "Spatio_Intern": (24.1, [44.7, 31.8, 9.00, 8.20, 26.6])}
chk["table13_avg"] = {k: {"printed": a, "mean5": round(float(np.mean(v)), 2)} for k, (a, v) in T13.items()}
# 표 4 LIBERO
T4 = {"SenseNovaSI-VLA0": (79.2, [93.8, 84.0, 79.4, 59.4]), "SpatioLM-VLA0": (91.0, [95.6, 97.2, 92.8, 78.6]),
      "SenseNovaSI-OFT": (95.3, [92.2, 98.6, 96.4, 93.8]), "SpatioLM-OFT": (96.3, [93.4, 99.0, 97.8, 94.8])}
chk["table4_avg"] = {k: {"printed": a, "mean4": round(float(np.mean(v)), 2)} for k, (a, v) in T4.items()}
# 표 14 Avg (6열 단순 평균)
COLS14 = ["VideoMME", "MVBench", "MMMU", "VM_perception", "VM_comprehension", "VM_adaptation"]
T14 = {
    "Intern_base": (52.8, [65.2, 73.2, 56.3, 35.7, 50.7, 35.7]),
    "Spatio_Intern": (50.5, [57.7, 60.5, 51.8, 35.0, 42.0, 55.7]),
    "Sense_base": (49.8, [62.5, 65.6, 50.6, 53.0, 36.3, 30.7]),
    "Spatio_Sense": (48.1, [60.7, 60.7, 50.1, 51.7, 33.7, 31.7]),
    "Qwen3B_base": (49.8, [58.5, 67.0, 47.2, 56.3, 39.7, 30.3]),
    "SpatialMLLM_Qwen3B": (27.9, [43.6, 51.9, 35.7, 10.0, 7.33, 18.7]),
}
chk["table14_avg"] = {k: {"printed": a, "mean6": round(float(np.mean(v)), 2)} for k, (a, v) in T14.items()}
R["internal_consistency"] = chk

# 점수 해상도로 본 문항 수 단서: VideoMMMU 35.7 = 107/300, 7.33 = 22/300, MMMU 56.3 = 507/900
R["resolution_check"] = {"VideoMMMU_n300": [round(x / 100 * 300, 2) for x in (35.7, 50.7, 7.33, 18.7)],
                         "MMMU_n900": [round(56.3 / 100 * 900, 2), round(51.8 / 100 * 900, 2)]}

# ---------------------------------------------------------------- 2. 일반 능력 유지(표 14, 16)
N14 = {"VideoMME": 2700, "MVBench": 4000, "MMMU": 900, "VM_perception": 300, "VM_comprehension": 300, "VM_adaptation": 300}
gen = {}
for pair, (b, s) in {"Intern": ("Intern_base", "Spatio_Intern"), "Sense": ("Sense_base", "Spatio_Sense")}.items():
    bv, sv = T14[b][1], T14[s][1]
    rows = []
    for i, c in enumerate(COLS14):
        n = N14[c]
        p1, p2 = bv[i] / 100, sv[i] / 100
        d = (p2 - p1) * 100
        row = {"col": c, "n": n, "base": bv[i], "spatio": sv[i], "diff": round(d, 2), "rel_pct": round(d / bv[i] * 100, 1)}
        for rho in (0.0, 0.5, 0.8):
            se = diff_se(p1, p2, n, rho) * 100
            row[f"se_rho{rho}"] = round(se, 2)
            row[f"z_rho{rho}"] = round(d / se, 2)
            row[f"delta_star_rho{rho}"] = round(abs(d) + Z90 * se, 2)  # 이 폭 이상의 동등 한계에서만 TOST 통과
        rows.append(row)
    # 6열 평균
    d_avg = float(np.mean(sv) - np.mean(bv))
    out = {"per_column": rows, "avg_diff": round(d_avg, 2), "avg_base": round(float(np.mean(bv)), 2),
           "avg_rel_pct": round(d_avg / float(np.mean(bv)) * 100, 1)}
    for rho in (0.0, 0.5, 0.8):
        var = 0.0
        for i, c in enumerate(COLS14):
            var += diff_se(bv[i] / 100, sv[i] / 100, N14[c], rho) ** 2
        se_avg = math.sqrt(var) / 6 * 100
        out[f"avg_se_rho{rho}"] = round(se_avg, 2)
        out[f"avg_delta_star_rho{rho}"] = round(abs(d_avg) + Z90 * se_avg, 2)
        # 논문 기준 "4% 이내"를 상대 4%로 환산한 동등 한계(점)
    out["paper_margin_pts_4pct"] = round(0.04 * float(np.mean(bv)), 2)
    # VideoMMMU 적응 열을 빼고(이상치 의심) 5열 평균
    idx = [0, 1, 2, 3, 4]
    d5 = float(np.mean([sv[i] for i in idx]) - np.mean([bv[i] for i in idx]))
    out["avg5_no_adaptation_diff"] = round(d5, 2)
    out["avg5_no_adaptation_rel_pct"] = round(d5 / float(np.mean([bv[i] for i in idx])) * 100, 1)
    # 열별 상대 변화(그림 6 형식)와 VideoMMMU 세 열 평균
    vm_b, vm_s = float(np.mean(bv[3:])), float(np.mean(sv[3:]))
    out["videommmu_mean3"] = {"base": round(vm_b, 2), "spatio": round(vm_s, 2), "rel_pct": round((vm_s / vm_b - 1) * 100, 1)}
    gen[pair] = out
R["general_capability_table14"] = gen

# 표 16 MVBench 20개 하위 과제 (각 200문항)
SUB = [
    ("Motion", "Moving Direction", 80.5, 50.0, 65.0, 40.0), ("Motion", "Moving Attribute", 97.0, 71.5, 92.0, 81.5),
    ("Motion", "Moving Count", 79.5, 55.5, 69.0, 65.5),
    ("ActionSem", "Action Antonym", 88.5, 60.5, 63.5, 35.5), ("ActionSem", "Action Count", 70.5, 35.0, 46.0, 51.0),
    ("ActionSem", "Action Sequence", 83.0, 73.0, 73.5, 71.0), ("ActionSem", "Action Localization", 67.5, 54.0, 64.0, 60.5),
    ("ActionSem", "Fine-Grained Action", 42.5, 39.0, 41.0, 37.5),
    ("ObjState", "Object Existence", 97.0, 79.0, 90.5, 83.5), ("ObjState", "State Change", 72.5, 53.0, 59.5, 55.0),
    ("ObjState", "Character Order", 77.0, 62.0, 77.0, 72.0), ("ObjState", "Fine-Grained Pose", 82.5, 64.5, 75.5, 76.5),
    ("ObjState", "Counterfactual Infer.", 78.5, 64.0, 67.5, 69.0),
    ("Scene", "Scene Transition", 89.5, 88.0, 89.5, 89.5), ("Scene", "Episodic Reasoning", 56.5, 59.5, 47.0, 47.5),
    ("Scene", "Unexpected Action", 77.0, 74.5, 75.0, 72.5), ("Scene", "Action Prediction", 61.0, 57.5, 58.5, 54.5),
    ("Scene", "Object Interaction", 82.5, 73.5, 80.5, 78.0), ("Scene", "Object Shuffle", 43.5, 34.5, 40.0, 41.0),
    ("Scene", "Egocentric Navigation", 36.5, 38.0, 36.5, 31.5),
]
mv = {}
for tag, (ib, isp, sb, ss) in {"Intern": (2, 3, None, None), "Sense": (None, None, 4, 5)}.items():
    j0, j1 = (2, 3) if tag == "Intern" else (4, 5)
    b = np.array([r[j0] for r in SUB]); s = np.array([r[j1] for r in SUB])
    d = s - b
    cats = {}
    for cat in ["Motion", "ActionSem", "ObjState", "Scene"]:
        m = [i for i, r in enumerate(SUB) if r[0] == cat]
        n_cat = 200 * len(m)
        dc = float(d[m].mean())
        p1, p2 = float(b[m].mean()) / 100, float(s[m].mean()) / 100
        se = diff_se(p1, p2, n_cat) * 100
        cats[cat] = {"n_tasks": len(m), "mean_delta": round(dc, 1), "se_unpaired": round(se, 2), "z": round(dc / se, 1)}
    mv[tag] = {"mean_base": round(float(b.mean()), 2), "mean_spatio": round(float(s.mean()), 2),
               "table14_base_spatio": T14["Intern_base" if tag == "Intern" else "Sense_base"][1][1],
               "n_tasks_drop_ge5": int((d <= -5).sum()), "n_tasks_drop_ge9": int((d <= -9).sum()), "n_tasks_up": int((d > 0).sum()),
               "categories": cats}
R["mvbench_table16"] = mv
R["mvbench_table16_vs_table14"] = {
    "Intern": {"table14": [73.2, 60.5], "table16_mean": [mv["Intern"]["mean_base"], mv["Intern"]["mean_spatio"]]},
    "Sense": {"table14": [65.6, 60.7], "table16_mean": [mv["Sense"]["mean_base"], mv["Sense"]["mean_spatio"]]},
}

# ---------------------------------------------------------------- 3. VSI-Bench 개선의 표본 오차
VN = {"count": 565, "abs_dist": 834, "obj_size": 953, "room_size": 288, "rel_dist": 710, "rel_dir": 968, "route": 194, "order": 618}
assert sum(VN.values()) == 5130


def vsi_diff(a, b, rho=0.0):
    va, vb = VSI[a][1], VSI[b][1]
    per = {}
    var = 0.0
    for i, c in enumerate(vsi_cols):
        n = VN[c]
        p1, p2 = va[i] / 100, vb[i] / 100
        se = diff_se(p1, p2, n, rho) * 100
        per[c] = {"diff": round(vb[i] - va[i], 1), "se": round(se, 2), "z": round((vb[i] - va[i]) / se, 2)}
        var += se ** 2
    se_avg = math.sqrt(var) / 8
    d = float(np.mean(vb) - np.mean(va))
    return {"avg_diff": round(d, 2), "avg_se": round(se_avg, 2), "avg_z": round(d / se_avg, 2), "per_task": per}


vs = {}
for pair in [("SenseNovaSI-8B(base)", "SpatioLM-SenseNovaSI-8B"), ("InternVL3.5-8B(base)", "SpatioLM-InternVL3.5-8B"),
             ("Cambrian-S-7B", "SpatioLM-SenseNovaSI-8B")]:
    vs["|".join(pair)] = {f"rho{r}": vsi_diff(*pair, rho=r) for r in (0.0, 0.5, 0.8)}
R["vsi_bench_diffs"] = vs

# 평균 SE만 필요한 비교: 표 5 단계, LoRA, 어텐션, SV 블록 수 (VSI 평균의 SE는 과제 가중 없이 8과제 단순 평균이므로 p=0.7 근방으로 근사)
def avg_se_at(level, rho=0.0):
    # 8과제 SE 합성: 모든 과제 정확도를 level로 가정
    var = sum(diff_se(level / 100, level / 100, VN[c], rho) ** 2 for c in vsi_cols)
    return math.sqrt(var) / 8 * 100


abl = {}
for name, steps in {
    "table5_steps": [("SV없음 -> SV만", 68.7, 69.1), ("SV만 -> +VTS", 69.1, 69.6), ("SV만 -> +DGS", 69.1, 70.8), ("+DGS -> +VTS+DGS", 70.8, 71.6), ("SV없음 -> 전체", 68.7, 71.6)],
    "lora": [("LoRA r16 -> SpatioLM", 69.8, 71.6)],
    "attention": [("self-attn -> alternating", 70.4, 71.6)],
    "sv_blocks": [("4 -> 6", 71.3, 71.6), ("6 -> 8", 71.6, 71.7), ("6 -> 12", 71.6, 71.5)],
}.items():
    abl[name] = []
    for lab, a, b in steps:
        row = {"step": lab, "diff": round(b - a, 1)}
        for rho in (0.0, 0.5, 0.8):
            se = avg_se_at((a + b) / 2, rho)
            row[f"z_rho{rho}"] = round((b - a) / se, 2)
        abl[name].append(row)
abl["vsi_se_at_70"] = {"rho0": round(avg_se_at(70, 0), 2), "diff_se_rho0": round(math.sqrt(2) * avg_se_at(70, 0), 2)}
# 표 6, 8: 손실 가중치, 블록 수의 범위
abl["table6_ranges"] = {"VSI": [71.4, 71.9], "ScanQA_C": [100.2, 103.2], "SQA3D_ER1": [58.5, 60.2]}
# SQA3D test n=3610, ER1 정확도 기준 SE
abl["sqa3d_er1"] = {"n": 3610, "se_single_pts": round(se_bin(0.59, 3610) * 100, 2), "se_diff_unpaired": round(diff_se(0.59, 0.59, 3610) * 100, 2),
                    "alt_vs_self": {"diff": 1.8, "z_rho0": round(1.8 / (diff_se(0.577, 0.595, 3610) * 100), 2)},
                    "lora_vs_spatiolm": {"diff": 2.9, "z_rho0": round(2.9 / (diff_se(0.557, 0.586, 3610) * 100), 2)}}
R["ablations"] = abl

# 표 15 정합: 실패 수와 표 2의 정확도
t15 = {}
for name, fails_ours, fails_base, shared, n, acc_ours, acc_base in [
    ("route", 101, 100, 96, VN["route"], 47.9, 48.5), ("rel_dir", 120, 166, 64, VN["rel_dir"], 74.4, 72.7)]:
    t15[name] = {
        "n": n, "implied_acc_ours": round((1 - fails_ours / n) * 100, 1), "table2_acc_ours": acc_ours,
        "implied_acc_base": round((1 - fails_base / n) * 100, 1), "table2_acc_base": acc_base,
        "n_implied_by_ours": round(fails_ours / (1 - acc_ours / 100), 1), "n_implied_by_base": round(fails_base / (1 - acc_base / 100), 1),
        "consistency": round(shared / fails_ours * 100, 1),
    }
    only_ours, only_base = fails_ours - shared, fails_base - shared
    bsum = only_ours + only_base
    p = stats.binomtest(min(only_ours, only_base), bsum, 0.5).pvalue if bsum else 1.0
    t15[name].update({"discordant_ours_only": only_ours, "discordant_base_only": only_base, "mcnemar_exact_p": round(float(p), 4)})
R["table15"] = t15

# ---------------------------------------------------------------- 4. 깊이 벤치마크와 도메인
dom = {}
TRAIN_DOM = {"SUN RGB-D": "unseen", "NYU-v2": "unseen", "Waymo": "train", "NRGBD": "unseen", "ScanNet": "train", "KITTI": "near(vKITTI2, Waymo)"}
names_s = ["SUN RGB-D", "NYU-v2", "Waymo"]
names_m = ["NRGBD", "ScanNet", "KITTI"]
for tag, (bk, sk) in {"Sense": ("Sense_base", "Spatio_Sense"), "Intern": ("Intern_base", "Spatio_Intern")}.items():
    for task, nm in (("MD-S", names_s), ("MD-M", names_m)):
        bv, sv = T10[bk][task][1], T10[sk][task][1]
        gains = {n: round(s - b, 1) for n, b, s in zip(nm, bv, sv)}
        tot = sum(gains.values())
        dom[f"{tag}_{task}"] = {"gains": gains, "avg_gain": round(tot / 3, 1),
                                "largest_share_pct": round(max(gains.values()) / tot * 100, 1) if tot > 0 else None,
                                "domain": {n: TRAIN_DOM[n] for n in nm}}
R["depth_domain_split"] = dom
# DA-2K: 2000쌍
da = {"n_pairs": 2000, "sense_base": 71.8, "spatio_sense": 83.8, "spatio_intern": 81.7, "intern_base": 60.3}
da["se_diff_sense"] = round(diff_se(.718, .838, 2000) * 100, 2)
da["z_sense"] = round(12.0 / da["se_diff_sense"], 1)
da["se_diff_intern"] = round(diff_se(.603, .817, 2000) * 100, 2)
da["z_intern"] = round(21.4 / da["se_diff_intern"], 1)
R["da2k"] = da

# LIBERO: 500 시행 / suite
lib = {}
for a, b in [("SenseNovaSI-VLA0", "SpatioLM-VLA0"), ("SenseNovaSI-OFT", "SpatioLM-OFT")]:
    va, vb = T4[a][1], T4[b][1]
    suites = ["Spatial", "Object", "Goal", "Long"]
    rows = {}
    for s_, x, y in zip(suites, va, vb):
        se = diff_se(x / 100, y / 100, 500) * 100
        rows[s_] = {"diff": round(y - x, 1), "z_rho0": round((y - x) / se, 2)}
    var = sum(diff_se(x / 100, y / 100, 500) ** 2 for x, y in zip(va, vb))
    se_avg = math.sqrt(var) / 4 * 100
    d = float(np.mean(vb) - np.mean(va))
    lib[f"{a}->{b}"] = {"suites": rows, "avg_diff": round(d, 2), "avg_se": round(se_avg, 2), "avg_z": round(d / se_avg, 2)}
R["libero"] = lib

# ---------------------------------------------------------------- 5. 파라미터와 연산 산술
def layer_params(h, heads, hd, kv, inter, qkv_bias, qk_norm):
    q = h * heads * hd + (heads * hd if qkv_bias else 0)
    k = h * kv * hd + (kv * hd if qkv_bias else 0)
    v = k
    o = heads * hd * h
    mlp = 3 * h * inter
    norms = 2 * h + (2 * hd if qk_norm else 0)
    return q + k + v + o + mlp + norms


par = {}
for tag, h, kv, qb, qn, llm_params in [("Qwen2(SenseNovaSI-8B, h=3584)", 3584, 4, True, False, 7.62e9),
                                       ("Qwen3(InternVL3.5-8B, h=4096)", 4096, 8, False, True, 8.19e9)]:
    lp = layer_params(h, 16, 32, kv, 1024, qb, qn)
    zero = 2 * h * h
    block = 2 * lp + zero
    par[tag] = {"layer": lp, "zero_proj_per_block": zero, "block": block, "block_M": round(block / 1e6, 1),
                "six_blocks_M": round(6 * block / 1e6, 1), "zero_proj_share_pct": round(zero / block * 100, 1),
                "paper_block_M": 50, "ratio_to_paper": round(block / 50e6, 2), "vs_llm_pct": round(6 * block / llm_params * 100, 1)}
# LoRA r=16 (Qwen2.5-7B 형태: h=3584, kv=512, inter=18944, 28층)
def lora(r, h, kvd, inter, layers, attn_only=False):
    attn = r * ((h + h) * 2 + (h + kvd) * 2)
    mlp = 0 if attn_only else r * (h + inter) * 3
    return layers * (attn + mlp)

par["lora_r16_Qwen25_7B_all_linear_M"] = round(lora(16, 3584, 512, 18944, 28) / 1e6, 1)
par["lora_r16_Qwen25_7B_attn_only_M"] = round(lora(16, 3584, 512, 18944, 28, True) / 1e6, 1)
par["sv_module_over_lora_all_linear"] = round(par["Qwen2(SenseNovaSI-8B, h=3584)"]["six_blocks_M"] / par["lora_r16_Qwen25_7B_all_linear_M"], 1)
# 사전 채우기 연산 증가: 비전 토큰 수 T_v 와 텍스트 토큰에 대해 2*P*tokens
for tag, tv in [("12타일", 12 * 256), ("48프레임", 48 * 256)]:
    llm = 2 * 7.62e9 * (tv + 100)
    sv = 2 * 6 * par["Qwen2(SenseNovaSI-8B, h=3584)"]["block"] * tv  # 선형 층만(전역 어텐션 N^2 항 제외)
    att = 6 * 4 * tv * tv * 16 * 32  # 전역 어텐션 QK^T, AV (층 6개, 헤드 16, head_dim 32)
    par[f"prefill_overhead_{tag}"] = {"vision_tokens": tv, "llm_TFLOPs": round(llm / 1e12, 1), "sv_linear_TFLOPs": round(sv / 1e12, 2),
                                      "sv_global_attn_TFLOPs": round(att / 1e12, 2), "overhead_pct": round((sv + att) / llm * 100, 1)}
R["params_flops"] = par

R["assumptions"] = {
    "N": {"VideoMME": "2700 문항(900 영상 x 3)", "MVBench": "4000(20 x 200, 표 16의 0.5점 단위로 확인)", "MMMU_val": 900,
          "VideoMMMU": "과제 유형별 300(점수 해상도 1/3점으로 확인)", "VSI-Bench": "5130(HF 데이터셋 통계), 과제별 N 표 참조",
          "DA-2K": "2000쌍", "LIBERO": "suite당 500 시행", "SQA3D_test": 3610, "MD-S/MD-M": "500 이미지/데이터셋(질문 수는 논문 불명)"},
    "rho": "두 모델의 문항별 정오 지시자 상관 가정. 짝 데이터가 없어 0(보수적), 0.5, 0.8을 모두 보인다",
    "se": "[0,1] 점수 분산 <= p(1-p) 이므로 이항 SE는 MRA 과제에도 상한이다",
    "tost": "동등 한계 d에 대해 90% 신뢰구간이 (-d, d) 안이면 동등. delta_star는 통과하는 최소 한계",
}
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
