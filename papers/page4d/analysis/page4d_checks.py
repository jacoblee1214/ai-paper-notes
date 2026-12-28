"""PAGE-4D (arXiv:2510.17568v8) 검산. numpy, scipy, torch(CPU, 무작위 텐서)만 쓴다.
실행: python3 page4d_checks.py  (torch가 있으면 6절 토이도 실행, BLAS 스레드 1 권장)
결과는 page4d_checks_results.json. 논문 수치는 paper/paper.txt의 표를 옮긴 것이다.
모델 가중치, 데이터셋, 몬테카를로, 학습, 추론은 하지 않는다.
6절의 torch 토이는 무작위 텐서로 하는 결정적 순전파 비교이고, 공식 코드를 import하지 않고 식만 다시 짠 것이다."""
import json
import math
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}


def rel(a, b):
    """(a-b)/b"""
    return round((a - b) / b, 4)


# ------------------------------------------------------------ 1. 파라미터와 미세조정 비율 (표 6, 3.3절, 공개 학습 설정)
d, heads, hd = 1024, 16, 64
ln = lambda n: 2 * n
lin = lambda i, o: i * o + o
block_page = (ln(d) + lin(d, 3 * d) + 2 * ln(hd) + lin(d, d) + d + ln(d) + lin(d, 4 * d) + lin(4 * d, d) + d)
block_dino = block_page - 2 * ln(hd)
dino = (24 * block_dino + (3 * 14 * 14 * d + d) + d + 1370 * d + 4 * d + d + ln(d))
cam_reg_tokens = 2 * 1 * d + 2 * 4 * d
agg_est = 48 * block_page + dino + cam_reg_tokens
T6 = {"depth": 32.7e6, "point": 32.7e6, "track": 65.9e6, "camera": 216.2e6, "aggregator": 909.1e6}
total = sum(T6.values())
mask_head = (d * 9 + d) + (d * 256 + 256) + (256 * 1 + 1)
r = {
    "block_params_page(frame or global)": block_page,
    "dino_vitl14_reg_params_est": dino,
    "aggregator_est_48blocks+dino+tokens": agg_est,
    "aggregator_table6": T6["aggregator"],
    "aggregator_est_vs_table6": rel(agg_est, T6["aggregator"]),
    "table6_total": total,
    "table6_total_B": round(total / 1e9, 4),
    "mask_head_params(공개 코드 SpatialMaskHead_IMP)": mask_head,
    "mask_head_share_of_total": round(mask_head / total, 6),
}
for name, nb in [("글로벌 10블록만(논문 3.3절 문장)", 10), ("프레임+글로벌 10쌍=20블록(공개 학습 설정)", 20), ("30블록(30%를 맞추려면)", 30)]:
    p = nb * block_page + (mask_head if nb == 20 else 0)
    r[f"trainable_{name}"] = {"params": p, "share_of_table6_total": round(p / total, 4),
                              "share_excluding_unused_track_head": round(p / (total - T6['track']), 4)}
R["1_params"] = r

# ------------------------------------------------------------ 2. 학습 데이터 (표 8, 9절, 공개 학습 설정)
T8 = {  # 프레임, 장면, 비율(%), 동적, 실제
    "CO3D": (1.5e6, 19_000, 20, False, True), "PointOdyssey": (6e3, 131, 10, True, False),
    "Kubric-MV": (70e3, 3_000, 10, True, False), "DynamicReplica": (145e3, 484, 20, True, False),
    "Spring": (200e3, 37, 10, True, False), "Waymo": (230e3, 1_100, 10, True, True), "Ours(내부)": (480e3, 2_000, 20, True, True)}
fr = sum(v[0] for v in T8.values())
sc = sum(v[1] for v in T8.values())
ra = sum(v[2] for v in T8.values())
dyn_real_frames = sum(v[0] for v in T8.values() if v[3] and v[4])
dyn_frames = sum(v[0] for v in T8.values() if v[3])
# 공개 학습 설정(training_final.yaml)의 len_train
CFG = {"PointOdyssey(train+val+test)": 5000 + 1000 + 1000, "DynamicReplica(train+val)": 10000 + 1000, "Kubric": 5000,
       "Spring(오른쪽+왼쪽)": 5000, "CO3D": 10000, "Waymo": 10000}
cfg_tot = sum(CFG.values())
r = {
    "table8_frames_sum": fr, "table8_scenes_sum": sc, "table8_ratio_sum": ra,
    "text_sampled_sequences": 2.39e6, "frames_sum_over_text": round(fr / 2.39e6, 3),
    "dynamic_frames_share": round(dyn_frames / fr, 4),
    "dynamic_and_real_frames": dyn_real_frames, "dynamic_and_real_share": round(dyn_real_frames / fr, 4),
    "dynamic_real_ratio_share": 10 + 20,  # Waymo 10 + 내부 20
    "co3d_is_static_ratio": 20,
    "config_len_train_sum": cfg_tot,
    "config_share_pct": {k: round(100 * v / cfg_tot, 1) for k, v in CFG.items()},
    "text_lists_sintel_in_training_but_table8_and_config_do_not": True,
    "internal_dataset_in_released_config": False,
}
R["2_training_data"] = r

# ------------------------------------------------------------ 3. 마스크 스케줄 (공개 학습 설정)
def mask_alpha(step, hold, end):
    if step < hold:
        return 1.0
    if step >= end:
        return 0.0
    u = (step - hold) / float(end - hold)
    return 0.5 * (1 + math.cos(math.pi * u))

hold, end = 6000, 10000
epochs, batches, accum = 1600, 20, 2
fw_calls = epochs * batches * accum
r = {"hold": hold, "end": end, "max_epochs": epochs, "limit_train_batches": batches, "accum_steps": accum,
     "forward_calls_if_each_chunk_is_one_call": fw_calls,
     "mask_on_fraction_of_calls": round(end / fw_calls, 4),
     "mask_on_fraction_if_one_call_per_batch": round(end / (epochs * batches), 4),
     "alpha_curve": {s: round(mask_alpha(s, hold, end), 4) for s in [0, 5999, 6000, 7000, 8000, 9000, 9999, 10000, 20000]},
     "bias_scale": 64.0, "m_range": [-0.5, 0.5],
     "bias_range_at_alpha1": [-32.0, 32.0],
     "softmax_weight_ratio_for_bias_gap_64": f"exp(64)={math.exp(64):.3e}"}
R["3_mask_schedule"] = r

# ------------------------------------------------------------ 4. 식 4(에피폴라 잔차) 수치 검산
rng = np.random.default_rng(0)

def rotvec(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

err_identity, ratios, ratios_unit_t, zero_in_plane = [], [], [], []
for _ in range(2000):
    Rm = rotvec(rng.normal(size=3) * 0.2)
    t = rng.normal(size=3)
    t /= np.linalg.norm(t)
    Zr = rng.uniform(2, 10)
    xr = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 1.0])
    Xr = Zr * xr
    dX = rng.normal(size=3) * 0.05
    Xt = Rm @ Xr + t + dX
    if Xt[2] <= 0.1:
        continue
    Zt = Xt[2]
    xt = Xt / Zt
    E = skew(t) @ Rm
    delta = xt @ E @ xr
    m = np.cross(t, Rm @ xr)  # 에피폴라 평면의 법선(비정규)
    delta_formula = dX @ m / Zt
    err_identity.append(abs(delta - delta_formula))
    nm = np.linalg.norm(m)
    paper_form = (1 / Zr) * (dX @ (m / nm))
    ratios.append(delta / paper_form)
    ratios_unit_t.append(nm * Zr / Zt)
    # 평면 안 변위는 잔차 0
    dX_in = rng.normal() * (Rm @ xr) + rng.normal() * t
    Xt2 = Rm @ Xr + t + dX_in
    if Xt2[2] > 0.1:
        zero_in_plane.append(abs((Xt2 / Xt2[2]) @ E @ xr))
ratios = np.array(ratios)
R["4_eq4_epipolar_residual"] = {
    "n_samples": len(ratios),
    "max_abs_err_identity_delta=dX.(t x R xr)/Zt": float(max(err_identity)),
    "max_abs_err_in_plane_displacement_residual": float(max(zero_in_plane)),
    "ratio_exact_over_paper_form_min": round(float(ratios.min()), 4),
    "ratio_exact_over_paper_form_median": round(float(np.median(ratios)), 4),
    "ratio_exact_over_paper_form_max": round(float(ratios.max()), 4),
    "ratio_equals_|t x R xr| Zr/Zt_max_err": float(np.max(np.abs(ratios - np.array(ratios_unit_t)))),
    "note": "식 4의 비례 상수는 1이 아니라 |t x R x_r| Z_r / Z_t이고, |t|=1에서도 에피폴 근처에서 0에 가까워진다.",
}

# ------------------------------------------------------------ 5. 표 재계산
# 표 1 (Sintel Abs, d1, Bonn Abs, d1, DyCheck Abs, d1), 칸 순서 고정
T1 = {
    "scale": {
        "DUSt3R": (0.662, 0.434, 0.151, 0.839, None, None), "MASt3R": (0.558, 0.487, 0.188, 0.765, None, None),
        "CUT3R": (0.430, 0.465, 0.077, 0.937, 0.176, 0.740), "Fast3R": (0.638, 0.422, 0.194, 0.772, None, None),
        "FLARE": (0.729, 0.336, 0.152, 0.790, None, None), "VGGT": (0.484, 0.553, 0.107, 0.883, 0.182, 0.743),
        "PAGE-4D": (0.357, 0.699, 0.092, 0.904, 0.170, 0.785)},
    "scale&shift": {
        "DUSt3R": (0.570, 0.493, 0.152, 0.835, None, None), "MASt3R": (0.480, 0.517, 0.189, 0.771, None, None),
        "CUT3R": (0.534, 0.558, 0.075, 0.943, 0.228, 0.635), "Fast3R": (0.518, 0.486, 0.196, 0.768, None, None),
        "FLARE": (0.791, 0.358, 0.142, 0.797, None, None), "VGGT": (0.261, 0.639, 0.102, 0.890, 0.155, 0.792),
        "PAGE-4D": (0.212, 0.763, 0.090, 0.903, 0.145, 0.854)},
    "monocular": {
        "DUSt3R": (0.488, 0.532, 0.139, 0.832, None, None), "MASt3R": (0.413, 0.569, 0.123, 0.833, None, None),
        "MonST3R": (0.402, 0.525, 0.069, 0.954, None, None), "CUT3R": (0.418, 0.520, 0.058, 0.967, 0.149, 0.790),
        "Fast3R": (0.544, 0.509, 0.169, 0.796, None, None), "FLARE": (0.606, 0.402, 0.130, 0.836, None, None),
        "VGGT": (0.292, 0.629, 0.071, 0.947, 0.160, 0.799), "PAGE-4D": (0.242, 0.742, 0.053, 0.970, 0.141, 0.840)}}
cols = ["Sintel Abs", "Sintel d1", "Bonn Abs", "Bonn d1", "DyCheck Abs", "DyCheck d1"]
lower_better = [True, False, True, False, True, False]
r1 = {"cells": {}, "page_vs_vggt_wins": 0, "page_vs_vggt_cells": 0, "page_not_best_cells": []}
for blk, rows in T1.items():
    for j, c in enumerate(cols):
        pv, vv = rows["PAGE-4D"][j], rows["VGGT"][j]
        gain = (pv - vv) / vv
        win = (pv < vv) if lower_better[j] else (pv > vv)
        r1["page_vs_vggt_cells"] += 1
        r1["page_vs_vggt_wins"] += int(win)
        r1["cells"][f"{blk}|{c}"] = {"page": pv, "vggt": vv, "rel_change": round(gain, 4)}
        vals = {k: v[j] for k, v in rows.items() if v[j] is not None}
        best = min(vals, key=vals.get) if lower_better[j] else max(vals, key=vals.get)
        if best != "PAGE-4D":
            r1["page_not_best_cells"].append(f"{blk}|{c}: 최고 {best} {vals[best]} (PAGE-4D {pv})")
r1["claim_sintel_s&s_d1_+19.4%"] = rel(0.763, 0.639)
r1["claim_sintel_s&s_abs_-18.8%"] = rel(0.212, 0.261)
r1["intro_abs_0.484_to_0.357"] = rel(0.357, 0.484)
r1["n_cells_total"] = 18
R["5a_table1"] = r1

# 표 2 자세
T2 = {"MonST3R*": (0.108, 0.042, 0.732, 0.098, 0.019, 0.935), "DUSt3R": (0.417, 0.250, 5.796, 0.140, 0.106, 3.286),
      "Spann3R": (0.329, 0.110, 4.471, 0.056, 0.021, 0.591), "CUT3R": (0.213, 0.066, 0.621, 0.046, 0.015, 0.473),
      "VGGT": (0.214, 0.079, 0.643, 0.028, 0.014, 0.371), "PAGE-4D": (0.178, 0.069, 0.547, 0.016, 0.011, 0.323)}
c2 = ["Sintel ATE", "Sintel RPEt", "Sintel RPEr", "TUM ATE", "TUM RPEt", "TUM RPEr"]
r2 = {"vs_VGGT": {c2[j]: rel(T2["PAGE-4D"][j], T2["VGGT"][j]) for j in range(6)},
      "vs_CUT3R": {c2[j]: rel(T2["PAGE-4D"][j], T2["CUT3R"][j]) for j in range(6)},
      "vs_MonST3R_optim": {c2[j]: rel(T2["PAGE-4D"][j], T2["MonST3R*"][j]) for j in range(6)}}
r2["not_best_cells_among_all_rows"] = [c2[j] for j in range(6) if min(v[j] for v in T2.values()) != T2["PAGE-4D"][j]]
r2["not_best_cells_among_feedforward_rows"] = [c2[j] for j in range(6) if min(v[j] for k, v in T2.items() if k != "MonST3R*") != T2["PAGE-4D"][j]]
r2["intro_sintel_ate_0.143_vs_table2_0.178"] = {"intro_claim_rel": rel(0.143, 0.214), "table2_rel": rel(0.178, 0.214)}
r2["version_history_sintel_row"] = {"v1-v5": (0.143, 0.078, 0.538), "v6-v8": (0.178, 0.069, 0.547),
                                    "ate_change": rel(0.178, 0.143), "rpet_change": rel(0.069, 0.078), "rper_change": rel(0.547, 0.538)}
r2["text_sintel_rpe_rot_17pct"] = {"vs_VGGT_v8": round(-rel(0.547, 0.643), 4), "vs_VGGT_v1": round(-rel(0.538, 0.643), 4), "vs_CUT3R_v8": round(-rel(0.547, 0.621), 4)}
r2["text_tum_rpe_trans_21pct_rot_13pct_vs_VGGT"] = [round(-rel(0.011, 0.014), 4), round(-rel(0.323, 0.371), 4)]
R["5b_table2_pose"] = r2

# 표 3 DyCheck 점 지도: Overall이 (Acc+Comp)/2인지 검사
T3 = {"MonST3R": (0.851, 0.689, 1.734, 0.958, 1.292, 0.823), "DUSt3R": (0.802, 0.595, 1.950, 0.815, 1.376, 0.705),
      "CUT3R": (0.458, 0.342, 1.633, 0.792, 1.042, 0.567), "DAS3R": (1.772, 1.438, 2.503, 1.548, 0.475, 0.352),
      "VGGT": (1.051, 1.016, 1.594, 1.393, 1.322, 1.204), "PAGE-4D": (0.403, 0.284, 1.222, 0.728, 1.115, 0.559)}
r3 = {"overall_vs_mean_of_acc_comp": {}}
for k, v in T3.items():
    r3["overall_vs_mean_of_acc_comp"][k] = {
        "mean_overall_reported": v[4], "mean_acc_comp_avg": round((v[0] + v[2]) / 2, 4),
        "median_overall_reported": v[5], "median_acc_comp_avg": round((v[1] + v[3]) / 2, 4),
        "consistent_mean": abs(v[4] - (v[0] + v[2]) / 2) < 0.01, "consistent_median": abs(v[5] - (v[1] + v[3]) / 2) < 0.01}
r3["inconsistent_rows"] = [k for k, v in r3["overall_vs_mean_of_acc_comp"].items() if not (v["consistent_mean"] and v["consistent_median"])]
r3["text_claims"] = {"acc_mean_-60pct": rel(0.403, 1.051), "acc_median_-70pct": rel(0.284, 1.016),
                     "comp_mean_-20pct": rel(1.222, 1.594), "comp_median_-20pct": rel(0.728, 1.393)}
r3["page_overall_if_consistent"] = {"mean": round((0.403 + 1.222) / 2, 4), "median": round((0.284 + 0.728) / 2, 4)}
r3["page_vs_cut3r_overall_reported"] = {"mean": rel(1.115, 1.042), "median": rel(0.559, 0.567)}
R["5c_table3_pointmap"] = r3

# 표 4 NVS (PSNR, SSIM, LPIPS) × 5장면
scenes = ["chess4", "dvd", "hand8", "laptop8", "tomato-mark8"]
T4 = {"dust3r": [(11.572, .263, .633), (12.363, .494, .546), (12.445, .269, .639), (11.818, .185, .622), (14.961, .361, .564)],
      "monst3r": [(12.210, .276, .618), (13.495, .542, .532), (12.248, .281, .645), (12.900, .217, .616), (14.060, .333, .562)],
      "cut3r": [(17.480, .448, .525), (14.856, .528, .465), (14.466, .365, .559), (16.505, .437, .365), (17.289, .461, .447)],
      "vggt": [(16.807, .390, .497), (18.288, .676, .379), (15.633, .510, .489), (15.954, .353, .475), (17.624, .488, .428)],
      "page4d": [(17.338, .393, .491), (18.355, .671, .382), (18.047, .536, .479), (15.718, .318, .502), (18.511, .504, .393)]}
T4avg = {"dust3r": (12.632, .314, .601), "monst3r": (12.982, .325, .595), "cut3r": (16.319, .448, .472), "vggt": (16.861, .483, .454), "page4d": (17.593, .485, .449)}
r4 = {"recomputed_avg_vs_reported": {}, "page_vs_vggt_per_scene": {}, "paired_tests_page_vs_vggt": {}}
for k, v in T4.items():
    a = np.array(v).mean(axis=0)
    r4["recomputed_avg_vs_reported"][k] = {"recomputed": [round(float(x), 3) for x in a], "reported": list(T4avg[k]),
                                           "max_abs_diff": round(float(np.max(np.abs(a - np.array(T4avg[k])))), 4)}
P, V = np.array(T4["page4d"]), np.array(T4["vggt"])
sign = np.array([1, 1, -1])  # PSNR, SSIM 높을수록, LPIPS 낮을수록 좋음
better = ((P - V) * sign) > 0
r4["page_vs_vggt_per_scene"] = {s: better[i].tolist() for i, s in enumerate(scenes)}
r4["page_wins_of_15_cells_vs_vggt"] = int(better.sum())
r4["page_wins_vs_vggt_by_metric(psnr,ssim,lpips)"] = better.sum(axis=0).tolist()
for j, mname in enumerate(["PSNR", "SSIM", "LPIPS"]):
    diff = P[:, j] - V[:, j]
    t, p = stats.ttest_1samp(diff, 0.0)
    r4["paired_tests_page_vs_vggt"][mname] = {"diffs": [round(float(x), 3) for x in diff], "mean": round(float(diff.mean()), 4),
                                                "sd": round(float(diff.std(ddof=1)), 4), "t(df=4)": round(float(t), 3), "p_two_sided": round(float(p), 3),
                                                "sign_test_p_two_sided": round(float(stats.binomtest(int((diff * sign[j] > 0).sum()), 5, 0.5).pvalue), 3)}
    r4["paired_tests_page_vs_vggt"][mname]["ci95_half_width_t"] = round(float(stats.t.ppf(0.975, 4) * diff.std(ddof=1) / math.sqrt(5)), 4)
R["5d_table4_nvs"] = r4

# 표 5 절제와 분해 (scale 정렬 영상 깊이)
base = {"Sintel Abs": 0.484, "Sintel d1": 0.553, "Bonn Abs": 0.107, "Bonn d1": 0.883, "DyCheck Abs": 0.182, "DyCheck d1": 0.743}
whole = {"Sintel Abs": 0.405, "Sintel d1": 0.593, "Bonn Abs": 0.101, "Bonn d1": 0.891, "DyCheck Abs": 0.175, "DyCheck d1": 0.775}
mid = {"Sintel Abs": 0.409, "Sintel d1": 0.590, "Bonn Abs": 0.099, "Bonn d1": 0.879, "DyCheck Abs": 0.177, "DyCheck d1": 0.766}
full = {"Sintel Abs": 0.357, "Sintel d1": 0.699, "Bonn Abs": 0.092, "Bonn d1": 0.904, "DyCheck Abs": 0.170, "DyCheck d1": 0.785}
r5 = {}
for c in base:
    tot = full[c] - base[c]
    ft = mid[c] - base[c]
    mk = full[c] - mid[c]
    r5[c] = {"VGGT(표1)": base[c], "VGGT*_whole": whole[c], "VGGT*_middle": mid[c], "PAGE-4D": full[c],
             "total_gain": round(tot, 4), "from_finetune_only": round(ft, 4), "from_mask": round(mk, 4),
             "finetune_share": round(ft / tot, 3), "mask_share": round(mk / tot, 3),
             "middle_vs_whole_rel": rel(mid[c], whole[c])}
R["5e_table5_decomposition"] = r5

# 표 7 (VGGT 가중치에 마스킹을 훈련 없이 적용)
T7 = {"Normal": (0.244, 0.942, 0.085, 17.071), "Input-MSK": (0.246, 1.006, 0.099, 17.866), "DD-MSK": (0.243, 0.869, 0.566, 24.797),
      "w/o 4th": (None, None, 0.114, 18.821), "w/o 11th": (None, None, 0.095, 18.403), "w/o 17th": (None, None, 1.663, 39.841), "w/o 23rd": (None, None, 0.103, 17.645)}
R["5f_table7"] = {
    "DD-MSK_vs_Normal": {"RPEt": rel(0.243, 0.244), "RPEr": rel(0.869, 0.942), "StaticD_x": round(0.566 / 0.085, 2), "StaticT_x": round(24.797 / 17.071, 2)},
    "Input-MSK_vs_Normal": {"RPEt": rel(0.246, 0.244), "RPEr": rel(1.006, 0.942)},
    "w/o 17th_StaticD_x": round(1.663 / 0.085, 2), "w/o 11th_StaticD_x": round(0.095 / 0.085, 2),
    "note": "표 7은 미세조정하지 않은 VGGT에 마스크를 추론 때 적용한 결과이고, PAGE-4D의 학습된 마스크 결과가 아니다."}

# ------------------------------------------------------------ 5g. 기준선 재측정 대조 (π3 논문: ../pi3_geometry/paper/paper.txt 표 1, 4, 5)
PI3_T4 = {"DUSt3R": (0.662, 0.434, 0.151, 0.839), "MASt3R": (0.558, 0.487, 0.188, 0.765), "MonST3R": (0.399, 0.519, 0.072, 0.957),
          "Fast3R": (0.638, 0.422, 0.194, 0.772), "CUT3R": (0.417, 0.507, 0.078, 0.937), "FLARE": (0.729, 0.336, 0.152, 0.790),
          "VGGT": (0.299, 0.638, 0.057, 0.966)}
PI3_T5 = {"DUSt3R": (0.488, 0.532, 0.139, 0.832), "MASt3R": (0.413, 0.569, 0.123, 0.833), "MonST3R": (0.402, 0.525, 0.069, 0.954),
          "Fast3R": (0.544, 0.509, 0.169, 0.796), "CUT3R": (0.418, 0.520, 0.058, 0.967), "FLARE": (0.606, 0.402, 0.130, 0.836),
          "VGGT": (0.335, 0.599, 0.053, 0.970)}
PI3_T1 = {"CUT3R": (0.217, 0.070, 0.636, 0.047, 0.015, 0.451), "VGGT": (0.167, 0.062, 0.491, 0.012, 0.010, 0.311)}
r6 = {"video_scale_block": {}, "mono_block": {}, "pose": {}}
same_v, tot_v = 0, 0
for k, v in PI3_T4.items():
    if k in T1["scale"]:
        a = T1["scale"][k][:4]
        eq = [x == y for x, y in zip(a, v)]
        r6["video_scale_block"][k] = {"page4d_table": a, "pi3_table": v, "identical_cells": sum(eq), "rel_diff": [rel(x, y) for x, y in zip(a, v)]}
        if k != "VGGT":
            same_v += sum(eq)
            tot_v += 4
same_m, tot_m = 0, 0
for k, v in PI3_T5.items():
    a = T1["monocular"][k][:4]
    eq = [x == y for x, y in zip(a, v)]
    r6["mono_block"][k] = {"page4d_table": a, "pi3_table": v, "identical_cells": sum(eq), "rel_diff": [rel(x, y) for x, y in zip(a, v)]}
    if k != "VGGT":
        same_m += sum(eq)
        tot_m += 4
r6["identical_baseline_cells_video_scale(비-VGGT)"] = f"{same_v}/{tot_v}"
r6["identical_baseline_cells_mono(비-VGGT)"] = f"{same_m}/{tot_m}"
r6["page4d_own_row_vs_pi3_vggt_row_mono_bonn"] = {"page4d(Ours)": T1["monocular"]["PAGE-4D"][2:4], "pi3_VGGT": PI3_T5["VGGT"][2:4], "identical": T1["monocular"]["PAGE-4D"][2:4] == PI3_T5["VGGT"][2:4]}
pv = T1["scale"]["PAGE-4D"][:4]
r6["page4d_vs_pi3_measured_vggt_video_scale"] = {
    "Sintel Abs": {"page4d": pv[0], "vggt_pi3": 0.299, "page_better": pv[0] < 0.299},
    "Sintel d1": {"page4d": pv[1], "vggt_pi3": 0.638, "page_better": pv[1] > 0.638},
    "Bonn Abs": {"page4d": pv[2], "vggt_pi3": 0.057, "page_better": pv[2] < 0.057},
    "Bonn d1": {"page4d": pv[3], "vggt_pi3": 0.966, "page_better": pv[3] > 0.966}}
r6["vggt_baseline_gap_video_scale(page4d표/π3표-1)"] = {"Sintel Abs": rel(0.484, 0.299), "Bonn Abs": rel(0.107, 0.057)}
r6["gap_vs_claimed_gain_sintel_abs"] = {"baseline_spread": round(0.484 - 0.299, 3), "claimed_gain": round(0.484 - 0.357, 3)}
mv = T1["monocular"]["PAGE-4D"][:4]
r6["page4d_vs_pi3_measured_vggt_mono"] = {"Sintel Abs": {"page4d": mv[0], "vggt_pi3": 0.335, "page_better": mv[0] < 0.335},
                                           "Bonn Abs": {"page4d": mv[2], "vggt_pi3": 0.053, "page_better": mv[2] < 0.053},
                                           "Bonn d1": {"page4d": mv[3], "vggt_pi3": 0.970, "page_better": mv[3] > 0.970}}
for k in ["CUT3R", "VGGT"]:
    a = T2[k]
    r6["pose"][k] = {"page4d_table": a, "pi3_table": PI3_T1[k], "rel_diff": [rel(x, y) for x, y in zip(a, PI3_T1[k])]}
pg = T2["PAGE-4D"]
r6["pose"]["PAGE-4D_vs_pi3_VGGT"] = {c2[j]: {"page4d": pg[j], "vggt_pi3": PI3_T1["VGGT"][j], "page_better": pg[j] < PI3_T1["VGGT"][j]} for j in range(6)}
r6["pose"]["page4d_better_cells_vs_pi3_vggt"] = sum(pg[j] < PI3_T1["VGGT"][j] for j in range(6))
R["5g_baseline_remeasure_vs_pi3"] = r6

# ------------------------------------------------------------ 5h. 시퀀스 수와 구분 가능성 문턱
SEQ = {"Sintel(깊이, 자세: 공개 평가 코드)": 14, "Bonn": 5, "DyCheck(공개 평가 코드 목록)": 13, "TUM(MonST3R 규약, 이 폴더 코드는 디렉터리 전체)": 8}
def sign_test_min_p(n):
    return round(2 * 0.5 ** n, 6)

def sd_limit(n, gain_rel):
    """쌍별 차이의 표준편차(기준선 평균 대비)가 이 값 이하여야 t 검정 p<0.05(양쪽)."""
    return round(gain_rel * math.sqrt(n) / stats.t.ppf(0.975, n - 1), 3)

claims = {  # 이름: (시퀀스 수, 기준선 대비 상대 개선)
    "Sintel 깊이 scale Abs Rel (표 1)": (14, 0.262), "Sintel 깊이 s&s Abs Rel": (14, 0.188),
    "Bonn 깊이 scale Abs Rel": (5, 0.140), "Bonn 깊이 s&s Abs Rel": (5, 0.118),
    "DyCheck 깊이 scale Abs Rel": (13, 0.066), "DyCheck 깊이 s&s Abs Rel": (13, 0.065),
    "Sintel 자세 ATE (vs VGGT)": (14, 0.168), "Sintel 자세 RPEr": (14, 0.149),
    "VGGT*중간 대 PAGE-4D, Sintel Abs Rel (표 5)": (14, 0.127), "VGGT*중간 대 PAGE-4D, Bonn Abs Rel": (5, 0.071),
    "VGGT*중간 대 PAGE-4D, DyCheck Abs Rel": (13, 0.040),
    "VGGT*전체 대 VGGT*중간, Sintel Abs Rel(동등 주장)": (14, 0.010)}
r7 = {"sign_test_min_two_sided_p": {k: {"n": v, "p_all_wins": sign_test_min_p(v)} for k, v in SEQ.items()},
      "sd_diff_limit_over_mean_baseline(t,0.05)": {k: {"n": n, "gain": g, "sd_limit": sd_limit(n, g)} for k, (n, g) in claims.items()}}
# 표 5 중간 대 전체: 동등(±5% 이내)을 보이려면
r7["note"] = "시퀀스별 점수가 논문에도 공개 결과 파일에도 없어서 구분 가능성은 문턱(필요한 쌍별 변동 크기)으로만 적는다."
R["5h_samples_thresholds"] = r7

# ------------------------------------------------------------ 5i. 마스크 추가 계산량 (머리 차원 64 -> 72)
def flops_aggregator(S, P=1374, d=1024, masked_layers=0, dpad=72, dhead=64):
    N = S * P
    lin_per_blk = 8 * N * d * d + 16 * N * d * d  # qkv+proj, mlp (프레임·글로벌 모두 토큰 수 N)
    frame_attn = 4 * S * P * P * d
    glob_attn = 4 * N * N * d
    base = 24 * (2 * lin_per_blk + frame_attn + glob_attn)
    extra = masked_layers * glob_attn * (dpad / dhead - 1)
    return base, extra

r8 = {}
for S in [2, 8, 16, 32, 100]:
    b, e = flops_aggregator(S, masked_layers=10)
    r8[f"S={S}"] = {"tokens_N": S * 1374, "aggregator_TFLOPs": round(b / 1e12, 2), "mask_extra_TFLOPs": round(e / 1e12, 3), "extra_share": round(e / b, 4),
                    "full_mask_matrix_entries_per_head_x1e6": round((S * 1374) ** 2 / 1e6, 1),
                    "full_mask_bf16_MB_per_batch_if_shared_over_heads": round((S * 1374) ** 2 * 2 / 2 ** 20, 1)}
R["5i_mask_flops"] = r8

# ------------------------------------------------------------ 6. torch 토이: 식 5의 rank-1 가산 마스크 구현이 정확한지 (무작위 텐서, CPU)
try:
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    B, H, S, P, D, ps = 1, 4, 3, 10, 64, 5  # ps = 카메라 1 + 레지스터 4
    N = S * P
    q, k, v = (torch.randn(B, H, N, D, dtype=torch.float64) for _ in range(3))
    m = (torch.rand(B, N, dtype=torch.float64) - 0.5)  # 키별 값 (-0.5, 0.5)
    key_vis = m.clone().view(B, S, P)
    key_vis[:, :, :ps] = 0
    key_vis = key_vis.view(B, N)
    alpha = 64.0
    row = torch.zeros(B, S, P, dtype=torch.float64)
    row[:, :, :ps] = alpha
    row = row.view(B, N)
    # 기준: softmax(QK^T/sqrt(D) + r_i c_j) V
    bias = row[:, :, None] * key_vis[:, None, :]  # (B,N,N) rank-1
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None])
    # 공개 코드 방식: 머리 차원을 8의 배수(72)로 늘려 q,k,v를 이어 붙임
    def aug(q, k, v, r_, c_, Daug):
        Bq, Hq, Nq, Dq = q.shape
        r_ = r_[:, None, :, None].expand(Bq, Hq, Nq, 1)
        c_ = c_[:, None, :, None].expand(Bq, Hq, Nq, 1)
        pad = Daug - Dq - 1
        q2 = torch.cat([q * (Daug / Dq) ** 0.5, r_ * Daug ** 0.5, torch.zeros(Bq, Hq, Nq, pad, dtype=q.dtype)], -1)
        k2 = torch.cat([k, c_, torch.zeros(Bq, Hq, Nq, pad, dtype=q.dtype)], -1)
        v2 = torch.cat([v, torch.zeros(Bq, Hq, Nq, Daug - Dq, dtype=q.dtype)], -1)
        return F.scaled_dot_product_attention(q2, k2, v2)[..., :Dq]
    out72 = aug(q, k, v, row, key_vis, 72)
    out65 = aug(q, k, v, row, key_vis, 65)
    plain = F.scaled_dot_product_attention(q, k, v)
    qi = torch.zeros(B, S, P, dtype=torch.bool)
    qi[:, :, :ps] = True
    qi = qi.view(B, N)[:, None, :, None].expand(B, H, N, D)
    # 마스크가 켜진 카메라·레지스터 질의가 패치 키에 주는 가중치 질량 (m>0과 m<0 키)
    A = torch.softmax(torch.einsum("bhnd,bhmd->bhnm", q, k) / math.sqrt(D) + bias[:, None], dim=-1)
    pos_keys = (key_vis > 0)[:, None, None, :].expand(B, H, N, N)
    neg_keys = (key_vis < 0)[:, None, None, :].expand(B, H, N, N)
    cam_rows = qi[..., :1].expand(B, H, N, N)
    mass_pos = float((A * (pos_keys & cam_rows)).sum(-1)[qi[..., 0]].mean())
    mass_neg = float((A * (neg_keys & cam_rows)).sum(-1)[qi[..., 0]].mean())
    A0 = torch.softmax(torch.einsum("bhnd,bhmd->bhnm", q, k) / math.sqrt(D), dim=-1)
    mass_neg0 = float((A0 * (neg_keys & cam_rows)).sum(-1)[qi[..., 0]].mean())
    mass_pos0 = float((A0 * (pos_keys & cam_rows)).sum(-1)[qi[..., 0]].mean())
    # 1토큰 키를 m>0 쪽에 두는 것이 억제인지 증폭인지는 부호 규약이 정한다: 코드는 key_vis를 그대로 더하므로 m>0 키가 증폭된다.
    R["6_toy_mask_equivalence"] = {
        "max_abs_diff_aug72_vs_reference": float((out72 - ref).abs().max()),
        "max_abs_diff_aug65_vs_reference": float((out65 - ref).abs().max()),
        "patch_query_rows_equal_plain_attention(max_abs_diff)": float(((out72 - plain).abs() * (~qi)).max()),
        "special_query_rows_differ_from_plain(max_abs_diff)": float(((out72 - plain).abs() * qi).max()),
        "mass_on_positive_m_patch_keys_by_special_queries": {"with_mask": round(mass_pos, 6), "without_mask": round(mass_pos0, 6)},
        "mass_on_negative_m_patch_keys_by_special_queries": {"with_mask": mass_neg, "without_mask": round(mass_neg0, 6)},
        "bias_is_rank1": bool(torch.linalg.matrix_rank(bias[0]) == 1),
        "note": "식 5의 N x N 마스크는 질의 쪽 r과 키 쪽 c의 곱 하나로만 표현되므로, '카메라·레지스터 질의 x 키 별 값'이라는 한 가지 모양의 마스크만 만들 수 있다.",
    }
except Exception as e:  # torch가 없으면 이 절만 건너뛴다
    R["6_toy_mask_equivalence"] = {"skipped": repr(e)}

with open(os.path.join(HERE, "page4d_checks_results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("ok", list(R.keys()))
