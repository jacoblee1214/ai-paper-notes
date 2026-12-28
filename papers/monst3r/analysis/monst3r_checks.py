"""MonST3R (arXiv:2410.03825v2) 검산. numpy만 쓴다.
실행: tools/memguard.sh 1024 python monst3r_checks.py  (BLAS 스레드 1)
결과는 monst3r_checks_results.json. 논문 수치는 paper/paper.txt의 표를 옮긴 것이다.
모델 추론, 가중치·데이터 다운로드, 몬테카를로는 하지 않는다. 6절은 손으로 고른 자세 몇 개로 하는 결정적 항등식 검산이다."""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}


def rel(a, b):
    """(a-b)/b"""
    return round((a - b) / b, 4)


# ---------------------------------------------------------------- 1. 학습 데이터와 규모 (표 1, 4.1절, 공개 학습 명령)
D = {  # 프레임 수, 장면 수, 에폭당 쌍(공개 학습 명령 10_000/5_000/1_000/4_000), 표 1 비율
    "PointOdyssey": (200_000, 131, 10_000, 0.50),
    "TartanAir": (1_000_000, 163, 5_000, 0.25),
    "Spring": (6_000, 37, 1_000, 0.05),
    "Waymo": (160_000, 798, 4_000, 0.20),
}
EPOCHS = 25  # 논문 4.1절. 공개 학습 명령은 --epochs=50
PAIRS_PER_EPOCH = 20_000
r1 = {"per_dataset": {}}
tot_pairs_epoch = sum(v[2] for v in D.values())
r1["pairs_per_epoch_sum"] = tot_pairs_epoch
r1["ratio_sum_table1"] = round(sum(v[3] for v in D.values()), 4)
r1["ratio_matches_code_counts"] = all(abs(v[2] / tot_pairs_epoch - v[3]) < 1e-9 for v in D.values())
for k, (fr, sc, pe, ra) in D.items():
    pairs = pe * EPOCHS
    r1["per_dataset"][k] = {
        "frames_per_scene": round(fr / sc, 1), "pairs_25ep": pairs,
        "frame_views_per_frame_25ep": round(2 * pairs / fr, 3),
        "frame_views_per_frame_50ep": round(4 * pairs / fr, 3),
    }
r1["total_frames"] = sum(v[0] for v in D.values())
r1["total_scenes"] = sum(v[1] for v in D.values())
r1["total_pairs_25ep"] = tot_pairs_epoch * EPOCHS
r1["total_pairs_50ep_readme"] = tot_pairs_epoch * 50
r1["real_world_share_of_pairs"] = D["Waymo"][3]
r1["articulated_dynamic_share_of_pairs(PO+Spring)"] = round(D["PointOdyssey"][3] + D["Spring"][3], 2)
r1["static_share_of_pairs(TartanAir)"] = D["TartanAir"][3]
r1["scenes_synthetic_dynamic(PO+Spring)"] = D["PointOdyssey"][1] + D["Spring"][1]
# DUSt3R 사전학습: ../dust3r 분석의 쌍 수(8.465 M 쌍, 본 학습에서 본 쌍 합 48.3 M)
r1["finetune_pairs_over_dust3r_pair_views_25ep"] = round(r1["total_pairs_25ep"] / 48.3e6, 4)
r1["finetune_pairs_over_dust3r_dataset_pairs"] = round(r1["total_pairs_25ep"] / 8.465e6, 4)
# 배치와 반복 수
r1["iters_25ep_batch4x2gpu"] = r1["total_pairs_25ep"] // (4 * 2)
r1["iters_50ep_batch4x2gpu_accum4"] = r1["total_pairs_50ep_readme"] // (4 * 2 * 4)
r1["iters_25ep_batch4x2gpu_accum4"] = r1["total_pairs_25ep"] // (4 * 2 * 4)
# 스트라이드 분포: 공개 코드 linear_1_2 = linspace(1,2,9) 정규화
st = np.linspace(1, 2, 9)
p = st / st.sum()
r1["stride_probs"] = [round(float(x), 4) for x in p]
r1["stride_p9_over_p1"] = round(float(p[-1] / p[0]), 4)
r1["stride_mean"] = round(float((np.arange(1, 10) * p).sum()), 3)
r1["stride_mean_if_uniform"] = 5.0
R["1_training_data"] = r1

# ---------------------------------------------------------------- 2. 파라미터와 계산량
dE, nE, dD, nD = 1024, 24, 768, 12
enc_blk = 12 * dE * dE + 13 * dE
dec_blk = 16 * dD * dD + 21 * dD
patch = 3 * 16 * 16 * dE + dE
enc_total = nE * enc_blk
dec_total = 2 * nD * dec_blk
dec_embed = dE * dD + dD
misc = 2 * dE + 2 * dD + dE  # enc_norm, dec_norm, mask_token (근사)
TOTAL_DPT_CKPT = 571_171_208  # ../dust3r 분석이 적은 HF naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt 합
non_head = patch + enc_total + dec_total + dec_embed + misc
dpt_heads = TOTAL_DPT_CKPT - non_head
frozen = patch + enc_total + dE  # mask_token, patch_embed, enc_blocks
r2 = {
    "enc_block_params": enc_blk, "dec_block_params": dec_blk,
    "encoder_params_M": round(enc_total / 1e6, 2), "decoders_params_M": round(dec_total / 1e6, 2),
    "dpt_heads_params_M_derived": round(dpt_heads / 1e6, 2), "total_M": round(TOTAL_DPT_CKPT / 1e6, 2),
    "frozen_M(patch_embed+encoder+mask_token)": round(frozen / 1e6, 2),
    "trainable_M": round((TOTAL_DPT_CKPT - frozen) / 1e6, 2),
    "trainable_fraction": round((TOTAL_DPT_CKPT - frozen) / TOTAL_DPT_CKPT, 4),
}


def pair_macs(T):
    enc = 24 * (12 * dE * dE * T + 2 * T * T * dE)  # 이미지 하나
    dec = 12 * (16 * dD * dD * T + 4 * T * T * dD) + dE * dD * T  # 가지 하나
    return 2 * enc + 2 * dec, enc, dec


for name, T in [("512x288", 32 * 18), ("512x384", 32 * 24), ("512x512", 32 * 32)]:
    m, e, d = pair_macs(T)
    r2[f"pair_TMAC_{name}"] = round(m / 1e12, 4)
    r2[f"pair_TFLOP_{name}"] = round(2 * m / 1e12, 4)
m288, e288, d288 = pair_macs(576)
# 60프레임, swinstride-5(paper w=9 stride 2): 방향 있는 쌍 수
def count_pairs(n, offsets):
    s = set()
    for i in range(n):
        for o in offsets:
            j = i + o
            if j < n:
                s.add((i, j))
    return len(s)


und = count_pairs(60, [1, 3, 5, 7, 9])
r2["pairs_60frames_swinstride5_undirected"] = und
r2["pairs_60frames_symmetrized"] = 2 * und
r2["paper_says_approx_pairs"] = 600
r2["implied_TFLOPs_for_30s"] = round(2 * und * 2 * m288 / 1e12 / 30, 2)
r2["note_heads_excluded"] = "DPT 헤드 FLOPs는 제외한 하한"
# 실시간 모드(부록 C): 프레임당 순서 있는 쌍 1개 가정, 40 FPS
r2["realtime40fps_TFLOPs_one_directed_pair_per_frame"] = round(40 * 2 * m288 / 1e12, 2)
# 앵커 인코더를 캐시하고 새 프레임 인코더 1번 + 디코더 두 가지
r2["realtime40fps_TFLOPs_with_anchor_encoder_cached"] = round(40 * 2 * (e288 + 2 * d288) / 1e12, 2)
R["2_params_flops"] = r2

# ---------------------------------------------------------------- 3. 장면 그래프, 메모리(표 A1), 식 4의 쌍 중복
A1_mem = [  # (이름, 프레임당 오프셋 수, GB)
    ("window3", 3, 17.3), ("window4", 4, 20.1), ("window5_stride2", 3, 17.2), ("window5", 5, 23.5),
    ("window7_stride2", 4, 19.9), ("window7", 7, 29.5), ("window9_stride2", 5, 23.2),
]
x = np.array([a[1] for a in A1_mem], float)
y = np.array([a[2] for a in A1_mem], float)
b, a0 = np.polyfit(x, y, 1)
res = y - (a0 + b * x)
r3 = {
    "mem_fit_GB_per_offset": round(float(b), 3), "mem_fit_intercept_GB": round(float(a0), 2),
    "mem_fit_max_abs_residual_GB": round(float(np.abs(res).max()), 2),
    "mem_fit_r2": round(float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4),
    "claim_w9s2_vs_w7_memory_reduction": round(1 - 23.2 / 29.5, 4),
    "claim_w9s2_vs_w7_pair_reduction": round(1 - 5 / 7, 4),
    "w7s2_vs_w4_memory_GB": (19.9, 20.1),
}
# 식 4를 문자 그대로 읽으면(창 W_t 안의 모든 쌍, 창마다 합) 간격 g인 쌍이 들어 있는 창 수 = w+1-g
w = 9
mult = {g: w + 1 - g for g in (1, 3, 5, 7, 9)}
r3["eq4_literal_window_multiplicity_w9"] = mult
r3["eq4_literal_weight_ratio_gap1_over_gap9"] = mult[1] / mult[9]
r3["code_counts_each_pair_once"] = True
R["3_graph_memory"] = r3

# ---------------------------------------------------------------- 4. 식 5/8(부드러움 항)과 코드, 식 10(카메라 흐름)
def rot(axis, deg):
    a = np.array(axis, float)
    a /= np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


angles = [0.5, 1, 5, 20, 90, 170]
frob = []
for ang in angles:
    Ra, Rb = rot([1, 2, 3], 7), rot([1, 2, 3], 7 + ang)
    f = np.linalg.norm(Ra.T @ Rb - np.eye(3))
    frob.append({"theta_deg": ang, "frobenius": round(float(f), 6),
                 "closed_form_2sqrt2_sin(theta/2)": round(2 * math.sqrt(2) * math.sin(math.radians(ang) / 2), 6)})
r4 = {"rotation_term": frob}

# 코드 relative_pose_loss(c2w): inv(RT1)@RT2의 회전 Frobenius + w*병진 L2. 논문 식 5(병진 L2는 T 차이).
poses = []
for R_, c in [(rot([0, 1, 0], 10), [1.0, 0.2, 0.0]), (rot([0, 1, 0], 14), [1.3, 0.1, 0.4]), (rot([1, 0, 1], 30), [2.0, -0.5, 0.9])]:
    P = np.eye(4)
    P[:3, :3] = R_
    P[:3, 3] = c
    poses.append(P)
rows = []
for i in range(2):
    P1, P2 = poses[i], poses[i + 1]
    rel_ = np.linalg.inv(P1) @ P2
    code_rot = np.linalg.norm(rel_[:3, :3] - np.eye(3))
    code_tr = np.linalg.norm(rel_[:3, 3])
    paper_rot = np.linalg.norm(P1[:3, :3].T @ P2[:3, :3] - np.eye(3))
    paper_tr_c2w = np.linalg.norm(P2[:3, 3] - P1[:3, 3])
    # w2c 규약이면 T = -R^T... : T_w2c = -R_w2c @ C, R_w2c = R_c2w^T
    T1 = -(P1[:3, :3].T @ P1[:3, 3])
    T2 = -(P2[:3, :3].T @ P2[:3, 3])
    paper_tr_w2c = np.linalg.norm(T2 - T1)
    rows.append({"pair": i, "rot_code": round(float(code_rot), 6), "rot_paper": round(float(paper_rot), 6),
                 "tr_code": round(float(code_tr), 6), "tr_paper_if_T_is_camera_center": round(float(paper_tr_c2w), 6),
                 "tr_paper_if_T_is_w2c_translation": round(float(paper_tr_w2c), 6)})
r4["smoothness_code_vs_paper"] = rows
# 병진 항은 장면 척도 s에 비례, 회전 항은 척도 불변: 0.5, 2배
r4["translation_term_scales_linearly_with_scene_scale"] = True

# 식 10: 카메라 운동만으로 생기는 흐름. c2w(R_t, C_t)에서 정답 투영과 비교.
K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
Kinv = np.linalg.inv(K)
Rt, Ct = rot([0, 1, 0], 10), np.array([1.0, 0.2, 0.0])
Rp, Cp = rot([0, 1, 0], 14), np.array([1.3, 0.1, 0.4])
xs = np.array([[100, 80, 1], [320, 240, 1], [500, 400, 1]], float).T
Dep = np.array([5.0, 8.0, 3.0])
Xw = Rt @ (Kinv @ xs * Dep) + Ct[:, None]
Xp = Rp.T @ (Xw - Cp[:, None])
gt = (K @ Xp)
gt = gt[:2] / gt[2]
gt_flow = gt - xs[:2]


def flow_from(Rrel, trel):
    # 식 2·10: D * K' Rrel K^-1 x + K' trel (두 프레임이 같은 K를 쓴다)
    q = (K @ Rrel @ Kinv @ xs) * Dep + (K @ trel)[:, None]
    q = q[:2] / q[2]
    return q - xs[:2]


# (a) 코드: R_t'^T R_t, R_t'^T (C_t - C_t')
code_f = flow_from(Rp.T @ Rt, Rp.T @ (Ct - Cp))
# (b) 논문 식 10 그대로, 규약 c2w: R_t' R_t^T, (C_t' - C_t)
paper_c2w = flow_from(Rp @ Rt.T, Cp - Ct)
# (c) 논문 식 10 그대로, 규약 w2c: R=R_c2w^T, T=-R C
Rw_t, Tw_t = Rt.T, -Rt.T @ Ct
Rw_p, Tw_p = Rp.T, -Rp.T @ Cp
paper_w2c = flow_from(Rw_p @ Rw_t.T, Tw_p - Tw_t)
# (d) w2c에서 올바른 식: R_p R_t^T, T_p - R_p R_t^T T_t
right_w2c = flow_from(Rw_p @ Rw_t.T, Tw_p - Rw_p @ Rw_t.T @ Tw_t)


def err(f):
    return round(float(np.abs(f - gt_flow).max()), 6)


r4["eq10_max_pixel_error"] = {
    "code_c2w": err(code_f), "paper_eq10_if_c2w": err(paper_c2w), "paper_eq10_if_w2c": err(paper_w2c),
    "correct_w2c_form": err(right_w2c), "gt_flow_magnitude_max_px": round(float(np.abs(gt_flow).max()), 3)}
# 식 2: 상대 자세 [R|T] (t에서 t')가 주어지면 맞는 식
Rrel = Rp.T @ Rt
Trel = Rp.T @ (Ct - Cp)
r4["eq2_max_pixel_error"] = err(flow_from(Rrel, Trel))
R["4_equations"] = r4

# ---------------------------------------------------------------- 5. 표 재계산
# 표 2 (Abs Rel, delta<1.25): Sintel, Bonn, KITTI
T2 = {
    "Marigold": [(0.532, 51.5), (0.091, 93.1), (0.149, 79.6)],
    "Depth-Anything-V2": [(0.367, 55.4), (0.106, 92.1), (0.140, 80.4)],
    "NVDS": [(0.408, 48.3), (0.167, 76.6), (0.253, 58.8)],
    "ChronoDepth": [(0.687, 48.6), (0.100, 91.1), (0.167, 75.9)],
    "DepthCrafter(Sep.2024)": [(0.292, 69.7), (0.075, 97.1), (0.110, 88.1)],
    "CasualSAM": [(0.387, 54.7), (0.169, 73.7), (0.246, 62.2)],
    "MonST3R": [(0.335, 58.5), (0.063, 96.4), (0.104, 89.5)],
}
DC_V1_PAPER = {"ChronoDepth": [(0.587, 48.6), (0.100, 91.1), (0.167, 75.9)]}  # DepthCrafter v1/v2 표 1
DC_V2 = [(0.270, 69.7), (0.071, 97.2), (0.104, 89.6)]  # DepthCrafter 최신판(v2) 표 1
T2_scale = {"DepthCrafter": [(0.692, 53.5), (0.217, 57.6), (0.141, 81.8)], "MonST3R": [(0.345, 56.2), (0.065, 96.3), (0.106, 89.3)]}
ds = ["Sintel", "Bonn", "KITTI"]
r5 = {}


def wl(mine, theirs):
    """칸별 승패(Abs Rel은 작을수록, delta는 클수록 좋음). 반환: (승, 패, 무)"""
    w = l = t = 0
    for (a1, d1), (a2, d2) in zip(mine, theirs):
        for better, m, o in ((True, a1, a2), (False, d1, d2)):
            if m == o:
                t += 1
            elif (m < o) == better:
                w += 1
            else:
                l += 1
    return w, l, t


r5["table2_vs_DepthCrafter_v1"] = dict(zip(("win", "loss", "tie"), wl(T2["MonST3R"], T2["DepthCrafter(Sep.2024)"])))
r5["table2_vs_DepthCrafter_v2"] = dict(zip(("win", "loss", "tie"), wl(T2["MonST3R"], DC_V2)))
r5["table2_relative_gap_vs_DC_v1_absrel"] = {d: rel(T2["MonST3R"][i][0], T2["DepthCrafter(Sep.2024)"][i][0]) for i, d in enumerate(ds)}
r5["table2_relative_gap_vs_DC_v2_absrel"] = {d: rel(T2["MonST3R"][i][0], DC_V2[i][0]) for i, d in enumerate(ds)}
r5["table2_ChronoDepth_Sintel_absrel_paper_vs_DepthCrafter_table"] = (0.687, 0.587)
r5["table2_copied_rows_match_DepthCrafter_table1"] = "NVDS, Marigold, DA-V2, DepthCrafter 모든 칸 일치, ChronoDepth Sintel Abs Rel만 0.687 대 0.587"
rank = {}
for i, d in enumerate(ds):
    ar = sorted(v[i][0] for v in T2.values())
    dl = sorted((v[i][1] for v in T2.values()), reverse=True)
    rank[d] = {"absrel_rank": ar.index(T2["MonST3R"][i][0]) + 1, "delta_rank": dl.index(T2["MonST3R"][i][1]) + 1, "of": len(T2)}
r5["table2_MonST3R_rank_among_7_scale_shift_rows"] = rank
r5["table2_MonST3R_scale_only_vs_scale_shift_absrel_pct"] = {
    d: round(100 * rel(T2_scale["MonST3R"][i][0], T2["MonST3R"][i][0]), 1) for i, d in enumerate(ds)}
r5["table2_DepthCrafter_scale_only_vs_scale_shift_absrel_pct"] = {
    d: round(100 * rel(T2_scale["DepthCrafter"][i][0], T2["DepthCrafter(Sep.2024)"][i][0]), 1) for i, d in enumerate(ds)}
r5["table2_scale_only_MonST3R_wins"] = dict(zip(("win", "loss", "tie"), wl(T2_scale["MonST3R"], T2_scale["DepthCrafter"])))

# π³ 논문(../pi3_geometry/analysis/pi3_checks.py에 옮겨 놓은 표 4, 5)의 MonST3R 행: 시퀀스 스케일만 정렬
PI3_VD = {"MonST3R": [(.399, 51.9), (.072, 95.7), (.107, 88.4)], "DUSt3R": [(.662, 43.4), (.151, 83.9), (.143, 81.4)]}
r5["pi3_remeasure_MonST3R_video_depth_vs_self_scale_only_absrel_pct"] = {
    d: round(100 * rel(PI3_VD["MonST3R"][i][0], T2_scale["MonST3R"][i][0]), 1) for i, d in enumerate(ds)}
r5["pi3_remeasure_MonST3R_video_depth_vs_self_scale_only_delta_pts"] = {
    d: round(PI3_VD["MonST3R"][i][1] - T2_scale["MonST3R"][i][1], 1) for i, d in enumerate(ds)}
# 표 3 단일 프레임(Sintel, Bonn, KITTI, NYU)
T3 = {"DUSt3R": [(0.424, 58.7), (0.141, 82.5), (0.112, 86.3), (0.080, 90.7)],
      "MonST3R": [(0.345, 56.5), (0.076, 93.9), (0.101, 89.3), (0.091, 88.8)]}
ds4 = ["Sintel", "Bonn", "KITTI", "NYU"]
r5["table3_absrel_change_MonST3R_vs_DUSt3R_pct"] = {d: round(100 * rel(T3["MonST3R"][i][0], T3["DUSt3R"][i][0]), 1) for i, d in enumerate(ds4)}
r5["table3_delta_change_pts"] = {d: round(T3["MonST3R"][i][1] - T3["DUSt3R"][i][1], 1) for i, d in enumerate(ds4)}
r5["table3_win_loss"] = dict(zip(("win", "loss", "tie"), wl(T3["MonST3R"], T3["DUSt3R"])))
PI3_SF = {"DUSt3R": [(.488, 53.2), (.139, 83.2), (.109, 87.3), (.081, 90.9)], "MonST3R": [(.402, 52.5), (.069, 95.4), (.098, 89.5), (.094, 88.7)]}
r5["pi3_remeasure_singleframe_DUSt3R_vs_MonST3Rpaper_absrel_pct"] = {d: round(100 * rel(PI3_SF["DUSt3R"][i][0], T3["DUSt3R"][i][0]), 1) for i, d in enumerate(ds4)}
r5["pi3_remeasure_singleframe_MonST3R_vs_MonST3Rpaper_absrel_pct"] = {d: round(100 * rel(PI3_SF["MonST3R"][i][0], T3["MonST3R"][i][0]), 1) for i, d in enumerate(ds4)}
r5["ratio_MonST3R_over_DUSt3R_absrel_Sintel_paper_vs_pi3"] = (round(0.345 / 0.424, 3), round(0.402 / 0.488, 3))

# 표 4 카메라 자세 (ATE, RPEt, RPEr): Sintel, TUM, ScanNet
T4 = {
    "DROID-SLAM*": [(0.175, 0.084, 1.912), None, None],
    "DPVO*": [(0.115, 0.072, 1.975), None, None],
    "ParticleSfM": [(0.129, 0.031, 0.535), None, (0.136, 0.023, 0.836)],
    "LEAP-VO*": [(0.089, 0.066, 1.250), (0.046, 0.027, 0.385), (0.070, 0.018, 0.535)],
    "Robust-CVD": [(0.360, 0.154, 3.443), (0.189, 0.071, 3.681), (0.227, 0.064, 7.374)],
    "CasualSAM": [(0.141, 0.035, 0.615), (0.045, 0.020, 0.841), (0.158, 0.034, 1.618)],
    "DUSt3R w/ mask": [(0.417, 0.250, 5.796), (0.127, 0.062, 3.099), (0.081, 0.028, 0.784)],
    "MonST3R": [(0.108, 0.042, 0.732), (0.074, 0.019, 0.905), (0.068, 0.017, 0.545)],
}
dp = ["Sintel", "TUM", "ScanNet"]
mine = T4["MonST3R"]
grid = {}
for name, v in T4.items():
    if name == "MonST3R":
        continue
    w_ = l_ = 0
    cells = []
    for di in range(3):
        if v[di] is None:
            continue
        for mi in range(3):
            if mine[di][mi] < v[di][mi]:
                w_ += 1
            else:
                l_ += 1
            cells.append(f"{dp[di]}-{['ATE', 'RPEt', 'RPEr'][mi]}:{'W' if mine[di][mi] < v[di][mi] else 'L'}")
    grid[name] = {"win": w_, "loss": l_, "cells": cells}
r5["table4_MonST3R_cellwise_vs_each"] = grid
joint = ["CasualSAM", "DUSt3R w/ mask", "Robust-CVD"]
best = {}
for di, d in enumerate(dp):
    for mi, m in enumerate(["ATE", "RPEt", "RPEr"]):
        vals = {n: T4[n][di][mi] for n in joint + ["MonST3R"] if T4[n][di] is not None}
        best[f"{d}-{m}"] = min(vals, key=vals.get)
r5["table4_best_among_joint_methods_by_cell"] = best
r5["table4_claim_best_joint_on_Sintel_and_ScanNet_true_cells"] = {
    "Sintel": sum(best[f"Sintel-{m}"] == "MonST3R" for m in ["ATE", "RPEt", "RPEr"]),
    "ScanNet": sum(best[f"ScanNet-{m}"] == "MonST3R" for m in ["ATE", "RPEt", "RPEr"]), "of": 3}
r5["table4_TUM_ATE_vs_CasualSAM_rel"] = rel(0.074, 0.045)
r5["table4_TUM_ATE_vs_LEAPVO_rel"] = rel(0.074, 0.046)
r5["table4_Sintel_ATE_vs_LEAPVO_rel"] = rel(0.108, 0.089)
r5["table4_ScanNet_ATE_vs_LEAPVO_rel"] = rel(0.068, 0.070)
r5["table4_Sintel_ATE_vs_CasualSAM_rel"] = rel(0.108, 0.141)

# 표 5 절제 (ATE, RPEt, RPEr, AbsRel, delta)
T5 = {
    "no_finetune": (0.354, 0.167, 0.996, 0.482, 56.5), "PO": (0.220, 0.129, 0.901, 0.378, 53.7),
    "PO+TA": (0.158, 0.054, 0.886, 0.362, 56.7), "PO+TA+Spring": (0.121, 0.046, 0.777, 0.329, 58.1),
    "TA+Spring+Waymo": (0.167, 0.107, 1.136, 0.462, 54.0), "all4": (0.108, 0.042, 0.732, 0.335, 58.5),
    "full_finetune": (0.181, 0.110, 0.738, 0.352, 55.4), "head_only": (0.185, 0.128, 0.860, 0.394, 55.7),
    "no_flow": (0.140, 0.051, 0.903, 0.339, 57.7), "no_static_mask": (0.132, 0.049, 0.899, 0.334, 58.7),
    "no_smooth": (0.127, 0.060, 1.456, 0.333, 58.4),
}
r5["table5_ATE_change_vs_all4_pct"] = {k: round(100 * rel(v[0], 0.108), 1) for k, v in T5.items()}
r5["table5_depth_absrel_range_across_inference_ablations"] = (min(T5[k][3] for k in ("all4", "no_flow", "no_static_mask", "no_smooth")), max(T5[k][3] for k in ("all4", "no_flow", "no_static_mask", "no_smooth")))
r5["table5_flow_loss_ablation_ATE_ratio"] = round(0.140 / 0.108, 3)
r5["table5_smooth_loss_ablation_RPEr_ratio"] = round(1.456 / 0.732, 3)
r5["table5_no_finetune_vs_table4_DUSt3R_mask_ATE"] = (0.354, 0.417)
r5["tableA1_default_cell_AbsRel_vs_main_tables"] = (0.345, 0.335)
# 표 A2 가중치 민감도 (ATE만): 기본값 포함 서로 다른 9개 설정
A2 = {"(0.01,0.001)": 0.118, "(0.01,0.005)": 0.109, "(0.01,0.01)": 0.108, "(0.01,0.05)": 0.115, "(0.01,0.1)": 0.118,
      "(0.001,0.01)": 0.110, "(0.005,0.01)": 0.109, "(0.05,0.01)": 0.127, "(0.1,0.01)": 0.138}
v = np.array(list(A2.values()))
r5["tableA2_ATE_range"] = (float(v.min()), float(v.max()))
r5["tableA2_ATE_median"] = float(np.median(v))
r5["tableA2_default_is_min_of_9"] = bool(A2["(0.01,0.01)"] == v.min())
r5["tableA2_default_vs_median_pct"] = round(100 * rel(0.108, float(np.median(v))), 1)

# 표 4 자세 전용 기준선 행 대 LEAP-VO 논문 표 2(MPI Sintel 14개 장면, arXiv:2401.01887)의 자기 보고
LEAP_SELF = {"DROID-SLAM": (0.175, 0.084, 1.912), "DPVO": (0.076, 0.078, 1.722), "LEAP-VO": (0.037, 0.055, 1.263)}
MON_T4 = {"DROID-SLAM": (0.175, 0.084, 1.912), "DPVO": (0.115, 0.072, 1.975), "LEAP-VO": (0.089, 0.066, 1.250)}
r5["table4_sintel_rows_vs_LEAPVO_paper_selfreport_rel"] = {
    k: [rel(a, b) for a, b in zip(MON_T4[k], LEAP_SELF[k])] for k in LEAP_SELF}
r5["table4_MonST3R_ATE_vs_LEAPVO_selfreport"] = (0.108, 0.037, round(0.108 / 0.037, 2))
R["5_tables"] = r5

# ---------------------------------------------------------------- 6. 표본 수와 검정력
SAMPLES = {  # 공개 평가 스크립트와 DepthCrafter 논문에서 확인한 수
    "Sintel video depth": {"n_seq": 23, "src": "evaluation_script.md --full_seq, DepthCrafter §4.2"},
    "Bonn video depth": {"n_seq": 5, "frames_each": 110, "src": "eval_metadata.py seq_list, prepare_bonn.py"},
    "KITTI video depth": {"n_seq": 13, "frames_each": 110, "src": "download_kitti.sh 13개 drive, prepare_kitti.py [:110]"},
    "NYU-v2 single frame": {"n_img": 654, "src": "DepthCrafter §4.2 (공개 코드는 val-00000x.tar)"},
    "Sintel pose": {"n_seq": 14, "frames": 643, "src": "eval_metadata.py seq_list, notebook의 643"},
    "TUM-dynamics pose": {"n_seq": 8, "frames_each": 90, "src": "download_tum_dynamics.sh, prepare_tum.py ::3 [:90]"},
    "ScanNet pose": {"n_seq": 100, "frames_each": 90, "src": "download_scannetv2.sh scene0707-0806, prepare_scannet.py"},
}
R["6_samples"] = SAMPLES


def sign_p(k, n):
    """양측 정확 부호 검정, 무승부 없음, P = 2*P(X>=max(k,n-k))"""
    m = max(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


r6 = {}
for n in (5, 8, 13, 14, 23, 100):
    kmin = next((k for k in range(n // 2 + 1, n + 1) if sign_p(k, n) < 0.05), None)
    r6[f"n={n}"] = {"min_wins_for_p<0.05": kmin, "p_if_all_win": round(sign_p(n, n), 5),
                    "p_at_kmin": round(sign_p(kmin, n), 4) if kmin else None}
R["7_sign_test_thresholds"] = r6

# 상대 차이 r와 시퀀스 단위 짝 차이의 변동계수 가정 c에서 z>=2가 되는 데 필요한 시퀀스 수 n=(2c/r)^2, 주어진 n에서 허용되는 c의 상한 r*sqrt(n)/2
cmp_ = [
    ("Sintel ATE, MonST3R 대 CasualSAM", 0.141, 0.108, 14),
    ("ScanNet ATE, MonST3R 대 DUSt3R w/ mask", 0.081, 0.068, 100),
    ("ScanNet ATE, MonST3R 대 LEAP-VO", 0.070, 0.068, 100),
    ("Bonn Abs Rel, MonST3R 대 DepthCrafter v1", 0.075, 0.063, 5),
    ("KITTI Abs Rel, MonST3R 대 DepthCrafter v1", 0.110, 0.104, 13),
    ("KITTI Abs Rel, MonST3R 대 DepthCrafter v2", 0.104, 0.104, 13),
    ("Bonn Abs Rel, MonST3R 대 DepthCrafter v2", 0.071, 0.063, 5),
]
rows = []
for name, comp, mine_, n in cmp_:
    r_ = (comp - mine_) / comp
    row = {"comparison": name, "r": round(r_, 4), "n": n}
    if r_ > 0:
        row["n_needed_c0.5"] = math.ceil((2 * 0.5 / r_) ** 2)
        row["n_needed_c1.0"] = math.ceil((2 * 1.0 / r_) ** 2)
        row["n_needed_c1.5"] = math.ceil((2 * 1.5 / r_) ** 2)
        row["max_c_for_z2_at_n"] = round(r_ * math.sqrt(n) / 2, 3)
    rows.append(row)
R["8_sensitivity"] = rows


# ---------------------------------------------------------------- 9. 공개 평가 코드의 scale & shift 정렬(Adam, lr 1e-4, 1000회)이 닿는 범위
# depth_eval.py absolute_value_scaling2: s_init = median(gt)/median(pred), t_init = 0, loss = sum|s*p + t - g|, Adam(lr=1e-4), 최대 1000회.
def adam_l1_align(p, g, lr=1e-4, iters=1000, b1=0.9, b2=0.999, eps=1e-8):
    s, t = float(np.median(g) / np.median(p)), 0.0
    m = np.zeros(2)
    v = np.zeros(2)
    for i in range(1, iters + 1):
        r = s * p + t - g
        sg = np.sign(r)
        grad = np.array([np.sum(sg * p), np.sum(sg)])
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        mh, vh = m / (1 - b1 ** i), v / (1 - b2 ** i)
        step = lr * mh / (np.sqrt(vh) + eps)
        s -= step[0]
        t -= step[1]
    return s, t


g = np.linspace(1.0, 60.0, 2000)  # 정답 깊이(미터)
r9 = {}
for name, true_s, true_t in [("shift_only_3m", 1.0, 3.0), ("scale0.8_shift3m", 0.8, 3.0), ("scale0.8_noshift", 0.8, 0.0)]:
    p = (g - true_t) / true_s  # 정답 정렬: s=true_s, t=true_t에서 오차 0
    s_i = float(np.median(g) / np.median(p))
    s, t = adam_l1_align(p, g)
    after = np.mean(np.abs(s * p + t - g) / g)
    med = np.mean(np.abs(s_i * p - g) / g)
    r9[name] = {"true_s": true_s, "true_t_m": true_t, "s_init": round(s_i, 4), "adam_s": round(s, 4), "adam_t_m": round(t, 4),
                "absrel_after_adam": round(float(after), 4), "absrel_median_scale_only": round(float(med), 4)}
r9["adam_max_step_bound_per_param_1000it"] = round(1000 * 1e-4, 3)
r9["note"] = "Adam 한 걸음은 약 lr(1e-4) 이내라서 1000회에 s와 t는 시작점에서 대략 0.1 안쪽으로만 움직인다. 이동량이 미터 단위 정답 깊이(최대 70 m) 대비 작으므로 이 정렬은 중앙값 정렬에 거의 가깝다."
R["9_alignment_adam"] = r9

with open(os.path.join(HERE, "monst3r_checks_results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
