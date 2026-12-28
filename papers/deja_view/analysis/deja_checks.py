"""Déjà View (arXiv:2605.30215) 검산: 매개변수·계산량 산술, 표 재계산, 반복 횟수별 정확도 표 점검.

입력은 모두 논문 표·그림에서 옮긴 수치이거나 공식 코드(정적으로 읽음)의 구조다. 모델은 만들지도 실행하지도 않는다.
실행: tools/memguard.sh 1024 python3 analysis/deja_checks.py   (numpy만 사용, BLAS 스레드 1)
결과: analysis/deja_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "deja_checks_results.json"
R = {}

# ---------------------------------------------------------------- 1. 매개변수 수 (공식 코드 구조를 손으로 세기)


def lin(i, o, bias=True):
    return i * o + (o if bias else 0)


def ln(d):
    return 2 * d


def attn_params(d, heads, qk_norm=True):
    hd = d // heads
    p = lin(d, 3 * d) + lin(d, d)
    if qk_norm:
        p += 2 * ln(hd)  # q_norm, k_norm (헤드 차원 LayerNorm)
    return p


def mlp_params(d, ratio=4):
    return lin(d, ratio * d) + lin(ratio * d, d)


def block_params(d, heads, layerscale=True, qk_norm=True):
    p = 2 * ln(d) + attn_params(d, heads, qk_norm) + mlp_params(d)
    if layerscale:
        p += 2 * d
    return p


def depth_scale_params(d, hidden=64, gates=3):
    # IntervalDepthScaling: Linear(2*hidden, hidden) -> SiLU -> Linear(hidden, gates*d)
    return lin(2 * hidden, hidden) + lin(hidden, gates * d)


d = 768
# DINOv2 ViT-B/14 + register 4 (518 입력, 위치 임베딩 1+37*37 = 1370개). 마지막 norm은 비어핀(DVLT가 교체)이라 0
dino = (
    14 * 14 * 3 * d + d  # patch embed
    + 1370 * d  # pos embed
    + d  # cls
    + 4 * d  # register
    + d  # mask token
    + 12 * block_params(d, 12, layerscale=True, qk_norm=False)
)
dino_with_final_norm = dino + ln(d)
looped_block = 2 * (block_params(d, 12) + depth_scale_params(d, gates=3))  # frame + global, gated(3 gates)
tokens = 2 * d + 4 * d  # camera_token (1,2,1,d), register_token (1,1,4,d)


def decoder_params(head, out_dim, e=384, depth=2, heads=6):
    p = lin(d, e) + depth * block_params(e, heads, layerscale=False) + ln(e)
    if head == "linear":
        p += lin(e, out_dim * 14 * 14)
    else:
        ups = [(384, 256), (256, 128), (128, 64)]
        for cin, cout in ups:
            p += 4 * (cin + 2) * cout + cout  # ConvTranspose2d k=2
            p += 9 * cout * cout + cout  # Conv3x3
            for _ in range(2):  # ResidualConvBlock(cout, 2*cout)
                h = 2 * cout
                p += 2 * cout  # GroupNorm(1, cout)
                p += 9 * cout * h + h
                p += 2 * h  # GroupNorm(h//32, h)
                p += 9 * h * cout + cout
        p += 9 * (64 + 2) * 32 + 32 + lin(32, out_dim)
    return p


ray_dec = decoder_params("linear", 6)
depth_dec_conv = decoder_params("conv", 2)
depth_dec_linear = decoder_params("linear", 2)
cam_head = ln(384) + lin(384, 384) + lin(384, 384) + lin(384, 9)

total_conv = dino_with_final_norm + looped_block + tokens + ray_dec + depth_dec_conv + cam_head
total_conv_nofinalnorm = dino + looped_block + tokens + ray_dec + depth_dec_conv + cam_head
decoupled_core = 16 * 2 * block_params(d, 12)  # recurrence_mode=none: 16개 블록, 게이트 없음
total_decoupled = dino + decoupled_core + tokens + ray_dec + depth_dec_linear + cam_head

R["params"] = {
    "dino_vitb_reg": dino,
    "looped_block_gated": looped_block,
    "looped_block_one_attn_block_no_gate": block_params(d, 12),
    "gate_mlp_per_subblock": depth_scale_params(d, gates=3),
    "special_tokens": tokens,
    "ray_decoder_linear": ray_dec,
    "depth_decoder_conv": depth_dec_conv,
    "depth_decoder_linear": depth_dec_linear,
    "camera_head": cam_head,
    "total_released_model_stage2": total_conv_nofinalnorm,
    "paper_table3_params_M": 117,
    "total_vs_paper_pct": 100 * (total_conv_nofinalnorm / 1e6 - 117) / 117,
    "decoupled_core_16_blocks": decoupled_core,
    "decoupled_total_linear_head": total_decoupled,
    "core_ratio_decoupled_over_shared_no_gate": decoupled_core / (2 * block_params(d, 12)),
    "core_share_of_total_shared_pct": 100 * looped_block / total_conv_nofinalnorm,
    "bf16_weight_GiB_ours": total_conv_nofinalnorm * 2 / 2**30,
}

# 체크포인트 크기(HF API HEAD, x-linked-size)와 대조: fp32라면 바이트/4 = 매개변수 수
ck_bytes = 468_367_852
R["params"]["checkpoint_bytes_hf_nvidia_dvlt"] = ck_bytes
R["params"]["checkpoint_params_if_fp32"] = ck_bytes / 4
R["params"]["closed_form_minus_checkpoint"] = total_conv_nofinalnorm - ck_bytes / 4
R["params"]["closed_form_minus_checkpoint_pct"] = 100 * (total_conv_nofinalnorm - ck_bytes / 4) / (ck_bytes / 4)

# ---------------------------------------------------------------- 2. 계산량 (FLOPs = 2 MAC)


def blk_mac(d_, t, c, seqs=1):
    """블록 하나의 MAC: 토큰 수 t(전체), 어텐션 문맥 길이 c. 선형층 12 d^2, 어텐션 2 c d."""
    return t * (12 * d_ * d_ + 2 * c * d_)


def ours_flops(n_views, n_patch, K, include_decoders=True, include_conv=True):
    P = n_patch + 5  # 반복 구간의 토큰: 패치 + 카메라 1 + register 4
    t_dino = n_patch + 5  # DINOv2: 패치 + cls + register 4
    mac_dino = n_views * (n_patch * 14 * 14 * 3 * d + 12 * blk_mac(d, t_dino, t_dino))
    step_frame = n_views * blk_mac(d, P, P)
    step_global = blk_mac(d, n_views * P, n_views * P)
    mac_loop = K * (step_frame + step_global)
    mac_dec = 0
    if include_decoders:
        e = 384
        per_dec = n_views * (P * d * e + 2 * blk_mac(e, P, P)) + n_views * n_patch * e * 6 * 196
        mac_dec = 2 * per_dec  # 광선, 깊이 (선형 머리로 대략)
        if include_conv:
            h = w = int(round(math.sqrt(n_patch)))
            conv = 0
            for i, (cin, cout) in enumerate([(384, 256), (256, 128), (128, 64)]):
                g_in = n_patch * 4**i
                g_out = g_in * 4
                conv += g_in * 4 * (cin + 2) * cout
                conv += g_out * 9 * cout * cout
                conv += 2 * g_out * (9 * cout * 2 * cout * 2)
            conv += n_patch * 196 * (9 * 66 * 32 + 64)
            mac_dec += n_views * conv
    return 2 * (mac_dino + mac_loop + mac_dec), {
        "dino": 2 * mac_dino,
        "loop": 2 * mac_loop,
        "decoders": 2 * mac_dec,
        "loop_per_step": 2 * (step_frame + step_global),
    }


def vggt_backbone_flops(n_views, n_patch):
    D = 1024
    P = n_patch + 5
    mac_dino = n_views * (n_patch * 14 * 14 * 3 * D + 24 * blk_mac(D, n_patch + 5, n_patch + 5))
    mac_aa = 24 * (n_views * blk_mac(D, P, P) + blk_mac(D, n_views * P, n_views * P))
    return 2 * (mac_dino + mac_aa)


N = 24
shapes = {"504x504": 36 * 36, "504x378": 36 * 27, "504x336": 36 * 24, "504x252": 36 * 18}
tab = {}
for name, npch in shapes.items():
    f, parts = ours_flops(N, npch, 16)
    f_nodec, _ = ours_flops(N, npch, 16, include_decoders=False)
    tab[name] = {
        "patches": npch,
        "ours_TFLOPs_K16_with_decoders": f / 1e12,
        "ours_TFLOPs_K16_backbone_only": f_nodec / 1e12,
        "decoders_TFLOPs": parts["decoders"] / 1e12,
        "per_step_TFLOPs": parts["loop_per_step"] / 1e12,
    }
# VGGT는 518 가로 기준 근사 (패치 37 x 가변)
vg = {}
for name, (h, w) in {"518x518": (37, 37), "518x392": (28, 37), "518x336": (24, 37)}.items():
    vg[name] = {"patches": h * w, "vggt_backbone_TFLOPs_N24": vggt_backbone_flops(N, h * w) / 1e12}
R["flops_table3_check"] = {
    "paper_ours_TFLOPs": 75.9,
    "paper_vggt_TFLOPs": 190.0,
    "paper_ratio_vggt_over_ours": 190.0 / 75.9,
    "ours_by_shape": tab,
    "vggt_backbone_by_shape": vg,
}
# 논문 75.9 TFLOPs와 맞는 패치 수를 이분법으로 역산 (디코더 포함/제외)
for key, kw in {"with_decoders": dict(include_decoders=True), "backbone_only": dict(include_decoders=False)}.items():
    lo, hi = 100, 4000
    for _ in range(60):
        mid = (lo + hi) / 2
        if ours_flops(N, mid, 16, **kw)[0] / 1e12 < 75.9:
            lo = mid
        else:
            hi = mid
    R["flops_table3_check"][f"implied_patches_per_view_{key}"] = lo
lo, hi = 100, 4000
for _ in range(60):
    mid = (lo + hi) / 2
    if vggt_backbone_flops(N, mid) / 1e12 < 190.0:
        lo = mid
    else:
        hi = mid
R["flops_table3_check"]["implied_patches_per_view_vggt_backbone_only"] = lo

# 깊이 = 반복 대응: VGGT 트렁크 24쌍(폭 1024)과 이쪽 16쌍(폭 768)의 선형층 비
R["depth_width_arithmetic"] = {
    "dino_flops_ratio_B12_over_L24": 12 * 768**2 / (24 * 1024**2),
    "loop_linear_flops_ratio_16x768_over_24x1024": 16 * 768**2 / (24 * 1024**2),
    "loop_global_attn_term_ratio_16x768_over_24x1024": 16 * 768 / (24 * 1024),
    "trunk_params_vggt_AA48blocks": 48 * block_params(1024, 16),
    "trunk_params_ours_shared": 2 * block_params(768, 12),
    "trunk_params_ours_decoupled16": 16 * 2 * block_params(768, 12),
}

# K에 따른 계산량 (분수). 반복 구간은 K에 선형, DINOv2와 디코더는 고정
npch = 36 * 36
rows = []
base = ours_flops(N, npch, 0)[0]
for K in [2, 4, 8, 12, 16, 24]:
    f = ours_flops(N, npch, K)[0]
    rows.append({"K": K, "TFLOPs_at_504x504_N24": f / 1e12, "frac_of_K16": f / ours_flops(N, npch, 16)[0]})
R["flops_vs_K"] = {"shape": "504x504 (표 3의 75.9 TFLOPs와 0.1% 이내로 맞는 형태)", "rows": rows, "fixed_part_TFLOPs": base / 1e12}

# 메모리: 가중치 대 피크 (표 3)
R["memory_weights_vs_peak"] = {
    "ours_weights_bf16_GiB": 117e6 * 2 / 2**30,
    "ours_peak_GiB": 4.9,
    "vggt_weights_bf16_GiB": 1257e6 * 2 / 2**30,
    "vggt_peak_GiB": 14.7,
    "peak_gap_GiB": 14.7 - 4.9,
    "weights_gap_GiB": (1257e6 - 117e6) * 2 / 2**30,
}

# ---------------------------------------------------------------- 3. 표 1–3 재계산
methods = ["MASt3R", "MASt3R-SfM", "MapAnything", "Pi3", "VGGT", "VGGT-Omega-1B", "DA3-L", "DA3-G", "Ours"]
bench = ["DTU", "ETH3D", "7-Scenes", "ScanNet++", "nuScenes"]
rel_l2 = {
    "MASt3R": [0.011, 0.340, 0.076, 0.251, 0.360],
    "MASt3R-SfM": [0.009, 0.095, 0.051, 0.042, 0.311],
    "MapAnything": [0.014, 0.227, 0.044, 0.019, 0.089],
    "Pi3": [0.009, 0.034, 0.032, 0.014, 0.078],
    "VGGT": [0.010, 0.053, 0.042, 0.034, 0.081],
    "VGGT-Omega-1B": [0.009, 0.024, 0.039, 0.032, 0.055],
    "DA3-L": [0.010, 0.211, 0.039, 0.051, 0.141],
    "DA3-G": [0.010, 0.129, 0.037, 0.041, 0.080],
    "Ours": [0.009, 0.026, 0.035, 0.015, 0.067],
}
ir = {
    "MASt3R": [94.9, 29.1, 41.7, 14.5, 11.4],
    "MASt3R-SfM": [96.9, 54.1, 64.7, 69.7, 18.4],
    "MapAnything": [95.2, 40.6, 67.9, 89.2, 51.9],
    "Pi3": [97.3, 66.8, 77.8, 94.3, 51.0],
    "VGGT": [95.8, 52.6, 70.8, 68.4, 42.3],
    "VGGT-Omega-1B": [97.2, 78.6, 65.3, 70.6, 62.3],
    "DA3-L": [97.1, 49.9, 69.6, 48.1, 27.0],
    "DA3-G": [97.1, 64.7, 71.1, 57.8, 42.0],
    "Ours": [97.1, 78.3, 74.2, 93.3, 58.5],
}
auc3 = {
    "MASt3R": [21.6, 35.2, 9.3, 15.5, 9.4],
    "MASt3R-SfM": [40.2, 52.8, 16.4, 38.7, 9.1],
    "MapAnything": [18.1, 37.1, 8.2, 70.6, 37.8],
    "Pi3": [70.2, 43.2, 11.3, 76.5, 24.8],
    "VGGT": [96.5, 35.4, 11.1, 15.1, 39.2],
    "VGGT-Omega-1B": [77.4, 64.1, 21.3, 29.9, 42.4],
    "DA3-L": [69.2, 38.8, 11.8, 7.6, 11.0],
    "DA3-G": [74.9, 55.4, 12.0, 26.4, 37.7],
    "Ours": [83.2, 66.0, 13.9, 79.4, 43.4],
}
auc30 = {
    "MASt3R": [81.7, 57.6, 70.6, 43.9, 62.7],
    "MASt3R-SfM": [91.4, 85.0, 80.3, 85.0, 70.9],
    "MapAnything": [88.8, 73.8, 74.6, 96.7, 82.8],
    "Pi3": [97.3, 84.9, 81.3, 97.3, 82.4],
    "VGGT": [99.8, 82.8, 79.1, 74.7, 83.8],
    "VGGT-Omega-1B": [98.1, 95.4, 87.0, 87.3, 85.5],
    "DA3-L": [97.3, 75.3, 79.7, 71.8, 74.7],
    "DA3-G": [97.9, 82.4, 80.9, 80.2, 82.0],
    "Ours": [98.8, 95.4, 81.7, 98.0, 85.3],
}
table3 = {  # params M, TFLOPs, per-img, peak GiB, IR, AUC30
    "MASt3R": (689, 500.0, 20.8, 4.4, 38.3, 63.3),
    "MASt3R-SfM": (690, 1150.1, 47.9, 3.4, 60.8, 82.5),
    "MapAnything": (1228, 148.4, 6.2, 20.1, 69.0, 83.3),
    "Pi3": (959, 153.8, 6.4, 6.6, 77.4, 88.6),
    "VGGT": (1257, 190.0, 7.9, 14.7, 66.0, 84.0),
    "VGGT-Omega-1B": (1144, 99.8, 4.2, 7.9, 74.8, 90.7),
    "DA3-L": (356, 71.4, 3.0, 7.3, 58.3, 79.7),
    "DA3-G": (1201, 178.7, 7.4, 13.0, 66.5, 84.7),
    "Ours": (117, 75.9, 3.2, 4.9, 80.3, 91.8),
}
t3 = {}
for m in methods:
    a_ir = float(np.mean(ir[m]))
    a_auc = float(np.mean(auc30[m]))
    a_auc3 = float(np.mean(auc3[m]))
    a_l2 = float(np.mean(rel_l2[m]))
    p = table3[m]
    t3[m] = {
        "avg_IR_recomputed": round(a_ir, 2),
        "avg_IR_table3": p[4],
        "avg_AUC30_recomputed": round(a_auc, 2),
        "avg_AUC30_table3": p[5],
        "avg_AUC3_recomputed": round(a_auc3, 2),
        "avg_RelL2_recomputed": round(a_l2, 4),
        "per_image_recomputed": round(p[1] / 24, 2),
        "per_image_table3": p[2],
        "IR_diff": round(a_ir - p[4], 2),
        "AUC30_diff": round(a_auc - p[5], 2),
        "params_per_TFLOP_M": round(p[0] / p[1], 2),
    }
R["table3_recompute"] = t3

# 순위 점검: 표 2 "10칸 중 9칸 1·2위, 모든 칸 3위 안"
def ranks(metric_dict, higher_better):
    out = {}
    for j, b in enumerate(bench):
        vals = {m: metric_dict[m][j] for m in methods}
        order = sorted(methods, key=lambda m: -vals[m] if higher_better else vals[m])
        best = vals[order[0]]
        # 공동 순위 처리: 자기보다 엄격히 나은 방법 수 + 1
        r = 1 + sum(1 for m in methods if (vals[m] > vals["Ours"] if higher_better else vals[m] < vals["Ours"]))
        out[b] = {"rank_ours": r, "best": order[0], "best_val": best, "ours": vals["Ours"]}
    return out


R["ranks"] = {
    "table2_AUC@3": ranks(auc3, True),
    "table2_AUC@30": ranks(auc30, True),
    "table1_RelL2": ranks(rel_l2, False),
    "table1_IR": ranks(ir, True),
}
cells = [v["rank_ours"] for k in ("table2_AUC@3", "table2_AUC@30") for v in R["ranks"][k].values()]
R["ranks"]["table2_top2_cells"] = sum(1 for r in cells if r <= 2)
R["ranks"]["table2_top3_cells"] = sum(1 for r in cells if r <= 3)
cells1 = [v["rank_ours"] for k in ("table1_RelL2", "table1_IR") for v in R["ranks"][k].values()]
R["ranks"]["table1_top1_cells"] = sum(1 for r in cells1 if r == 1)
R["ranks"]["table1_top2_cells"] = sum(1 for r in cells1 if r <= 2)
R["ranks"]["table1_top3_cells"] = sum(1 for r in cells1 if r <= 3)
R["ranks"]["table1_cells_outside_top3"] = [
    (k, b, v["rank_ours"]) for k in ("table1_RelL2", "table1_IR") for b, v in R["ranks"][k].items() if v["rank_ours"] > 3
]

# 5개 평균에서 선두와의 차이
R["lead_margins"] = {
    "avg_IR_ours_minus_best_other": 80.3 - max(table3[m][4] for m in methods if m != "Ours"),
    "avg_AUC30_ours_minus_best_other": 91.8 - max(table3[m][5] for m in methods if m != "Ours"),
}

# 공식 저장소 README의 참고 결과와 논문 표 대조 (README 평균 계산)
readme = {
    "DTU": (0.8319, 0.9880, 0.9706, 0.0093),
    "ETH3D": (0.6604, 0.9536, 0.7717, 0.0267),
    "7-Scenes": (0.1393, 0.8172, 0.7437, 0.0349),
    "ScanNet++": (0.7941, 0.9803, 0.9239, 0.0167),
    "nuScenes": (0.4340, 0.8534, 0.5853, 0.0673),
}
cmp = {}
for j, b in enumerate(bench):
    a3, a30, i3, rel = readme[b]
    cmp[b] = {
        "AUC3_readme-paper": round(100 * a3 - auc3["Ours"][j], 2),
        "AUC30_readme-paper": round(100 * a30 - auc30["Ours"][j], 2),
        "IR_readme-paper": round(100 * i3 - ir["Ours"][j], 2),
        "RelL2_readme-paper": round(rel - rel_l2["Ours"][j], 4),
    }
R["readme_vs_paper"] = {
    "per_bench": cmp,
    "avg_IR_readme": round(100 * float(np.mean([v[2] for v in readme.values()])), 2),
    "avg_AUC30_readme": round(100 * float(np.mean([v[1] for v in readme.values()])), 2),
    "avg_RelL2_readme": round(float(np.mean([v[3] for v in readme.values()])), 4),
    "max_abs_AUC_diff": max(max(abs(c["AUC3_readme-paper"]), abs(c["AUC30_readme-paper"])) for c in cmp.values()),
    "max_abs_IR_diff": max(abs(c["IR_readme-paper"]) for c in cmp.values()),
}

# ---------------------------------------------------------------- 4. 표 4, 5, 10, 11, 14 일관성과 검출 가능 차이
t4 = {  # Rel L2, IR, AUC3, AUC30
    "Decoupled": (0.056, 61.1, 23.0, 82.0),
    "Shared": (0.045, 66.4, 30.2, 84.8),
    "Shared+residual gates": (0.042, 67.0, 31.5, 85.9),
    "Shared+state gate (full)": (0.040, 69.2, 33.3, 86.9),
}
t5 = {
    ("fixed12", 12): (0.044, 67.6, 30.4, 85.5),
    ("fixed16", 12): (0.049, 61.0, 24.5, 83.6),
    ("var", 12): (0.043, 66.7, 29.6, 85.4),
    ("fixed12", 16): (0.046, 62.9, 27.3, 83.9),
    ("fixed16", 16): (0.041, 69.6, 33.8, 86.8),
    ("var", 16): (0.040, 69.2, 33.3, 86.9),
}
t10 = {  # K: AUC3, AUC30, IR, AbsRel, RelL2
    8: (24.3, 82.8, 61.7, 0.060, 0.052),
    12: (30.4, 85.5, 67.6, 0.055, 0.044),
    16: (33.8, 86.8, 69.6, 0.053, 0.041),
    24: (35.3, 86.2, 69.3, 0.053, 0.042),
}
t11 = {
    "Beta(2,1)[8,16]": {"auc3": [0.2, 3.5, 21.2, 29.6, 33.3], "auc30": [15.8, 54.7, 79.8, 85.4, 86.9], "ir": [1.2, 24.4, 58.0, 66.7, 69.2]},
    "Beta(2,1)[2,16]": {"auc3": [1.1, 9.4, 26.3, 32.2, 34.6], "auc30": [36.5, 67.6, 82.3, 85.5, 86.5], "ir": [11.2, 42.2, 60.5, 66.0, 67.9]},
    "Uniform[8,16]": {"auc3": [0.3, 4.4, 23.9, 30.9, 32.4], "auc30": [18.9, 60.2, 82.0, 85.6, 86.5], "ir": [6.7, 33.0, 60.6, 65.8, 67.9]},
    "Uniform[2,16]": {"auc3": [3.4, 11.9, 23.0, 26.5, 27.1], "auc30": [52.6, 72.1, 81.3, 83.3, 83.8], "ir": [26.6, 47.9, 61.1, 64.1, 64.8]},
}
K_list = [2, 4, 8, 12, 16]
cons = {
    "t4_full_equals_t5_var16": t4["Shared+state gate (full)"] == t5[("var", 16)],
    "t5_fixed16_equals_t10_K16": (t5[("fixed16", 16)][1], t5[("fixed16", 16)][2], t5[("fixed16", 16)][3]) == (t10[16][2], t10[16][0], t10[16][1]),
    "t5_fixed12_equals_t10_K12": (t5[("fixed12", 12)][1], t5[("fixed12", 12)][2], t5[("fixed12", 12)][3]) == (t10[12][2], t10[12][0], t10[12][1]),
    "t11_default_K12_K16_equals_t5_var": (t11["Beta(2,1)[8,16]"]["auc3"][3], t11["Beta(2,1)[8,16]"]["auc3"][4]) == (t5[("var", 12)][2], t5[("var", 16)][2]),
    "text_gap_fixed12_vs_var12_auc3": round(t5[("fixed12", 12)][2] - t5[("var", 12)][2], 2),
    "text_gap_fixed16_vs_var16_auc3": round(t5[("fixed16", 16)][2] - t5[("var", 16)][2], 2),
    "t4_sharing_gain": {"IR": round(t4["Shared"][1] - t4["Decoupled"][1], 2), "AUC30": round(t4["Shared"][3] - t4["Decoupled"][3], 2), "AUC3": round(t4["Shared"][2] - t4["Decoupled"][2], 2)},
    "t4_full_minus_decoupled": {"IR": round(t4["Shared+state gate (full)"][1] - t4["Decoupled"][1], 2), "AUC30": round(t4["Shared+state gate (full)"][3] - t4["Decoupled"][3], 2)},
    "t4_residual_gate_step": {"IR": round(t4["Shared+residual gates"][1] - t4["Shared"][1], 2), "AUC3": round(t4["Shared+residual gates"][2] - t4["Shared"][2], 2), "AUC30": round(t4["Shared+residual gates"][3] - t4["Shared"][3], 2), "RelL2": round(t4["Shared+residual gates"][0] - t4["Shared"][0], 3)},
    "t4_state_gate_step": {"IR": round(t4["Shared+state gate (full)"][1] - t4["Shared+residual gates"][1], 2), "AUC3": round(t4["Shared+state gate (full)"][2] - t4["Shared+residual gates"][2], 2), "AUC30": round(t4["Shared+state gate (full)"][3] - t4["Shared+residual gates"][3], 2), "RelL2": round(t4["Shared+state gate (full)"][0] - t4["Shared+residual gates"][0], 3)},
    "fig7_relative_gain_K8_auc3": round(0.44 / 0.31 - 1, 3),
    "t14_frozen_minus_ft_K16": {"IR": round(60.4 - 69.2, 2), "AUC3": round(24.5 - 33.3, 2)},
}
R["table_consistency"] = cons

# 반복당 한계 이득과 24 단계 포화 (표 10)
Ks = sorted(t10)
marg = []
for a, b in zip(Ks[:-1], Ks[1:]):
    marg.append(
        {
            "K_from": a,
            "K_to": b,
            "dAUC3": round(t10[b][0] - t10[a][0], 2),
            "dAUC30": round(t10[b][1] - t10[a][1], 2),
            "dIR": round(t10[b][2] - t10[a][2], 2),
            "dAUC30_per_step": round((t10[b][1] - t10[a][1]) / (b - a), 3),
            "dIR_per_step": round((t10[b][2] - t10[a][2]) / (b - a), 3),
            "compute_increase_pct_loop_only": round(100 * (b - a) / a, 1),
        }
    )
R["table10_marginal"] = marg

# 검출 가능 차이: 두 독립 실행의 차이를 α=0.05 양측, 검정력 0.8로 가를 최소 차이 = (1.96+0.84)*sqrt(2)*sigma
z = 1.96 + 0.8416
steps = {
    "표4 공유(vs 분리) IR": 5.3,
    "표4 공유(vs 분리) AUC@3": 7.2,
    "표4 잔차 게이트 IR": 0.6,
    "표4 잔차 게이트 AUC@3": 1.3,
    "표4 상태 게이트 IR": 2.2,
    "표4 상태 게이트 AUC@3": 1.8,
    "표5 가변K 대 고정16 AUC@3": -0.5,
    "표5 가변K 대 고정12 AUC@3": -0.8,
    "표10 K16 대 K24 IR": -0.3,
    "표10 K16 대 K24 AUC@30": -0.6,
}
det = {}
for name, dlt in steps.items():
    det[name] = {"delta": dlt, "max_sigma_run_for_detection": round(abs(dlt) / (z * math.sqrt(2)), 3)}
R["detectability"] = {
    "note": "논문은 시드 1개라 실행 간 SD를 모른다. 차이가 두 독립 실행의 차이로 검출되려면 실행 SD가 이 값 이하여야 한다(양측 5%, 검정력 80%).",
    "min_detectable_delta_per_sigma": z * math.sqrt(2),
    "steps": det,
}

# ---------------------------------------------------------------- 5. 그림 3에서 읽은 값: 절대 갱신량
k = np.arange(1, 17)
cos_k = np.array([0.640, 0.705, 0.768, 0.827, 0.868, 0.900, 0.925, 0.945, 0.960, 0.971, 0.980, 0.987, 0.992, 0.996, 0.999, 1.000])
rel_up = np.array([np.nan, 0.325, 0.293, 0.243, 0.182, 0.138, 0.108, 0.090, 0.080, 0.073, 0.069, 0.067, 0.065, 0.065, 0.066, 0.066])
feat = np.array([3670, 3430, 3365, 3400, 3480, 3570, 3690, 3820, 3960, 4120, 4300, 4520, 4730, 4960, 5230, 5560], float)
abs_up = rel_up * feat
R["fig3_read"] = {
    "note": "그림 3(b)에서 읽은 값(눈금 사이 보간, 오차 약 ±3%). 첫 칸은 반복 1의 갱신이 그림에 없음.",
    "k": k.tolist(),
    "cos_to_z16": cos_k.tolist(),
    "relative_update_norm": [None if np.isnan(x) else float(x) for x in rel_up],
    "feature_norm": feat.tolist(),
    "absolute_update_norm_est": [None if np.isnan(x) else round(float(x), 0) for x in abs_up],
    "abs_update_ratio_k2_over_k8": float(abs_up[1] / abs_up[7]),
    "abs_update_ratio_k8_over_k16": float(abs_up[7] / abs_up[15]),
    "rel_update_ratio_k2_over_k16": float(rel_up[1] / rel_up[15]),
    "feature_norm_ratio_k16_over_k3": float(feat[15] / feat[2]),
    "cos_k_eq_K_trivially_one": True,
}
# 상대 갱신이 0.1 이하로 내려가는 첫 k와 절대 갱신이 k=8 이후 평평한지
R["fig3_read"]["abs_update_k8_to_k16_min_max"] = [float(np.nanmin(abs_up[7:])), float(np.nanmax(abs_up[7:]))]

# ---------------------------------------------------------------- 6. 표 8: 반복별 대응 적중률, 포화 지수 적합
t8_md = [44.6, 57.8, 65.7, 71.2, 74.5, 76.4, 77.7, 78.4, 78.9, 79.2, 79.4, 79.5, 79.6, 79.7, 79.7, 79.8]
t8_sn = [42.1, 51.3, 58.2, 62.5, 64.8, 66.1, 66.8, 67.2, 67.4, 67.6, 67.7, 67.8, 67.9, 68.1, 68.2, 68.3]


def fit_sat(y, k0=1):
    y = np.array(y, float)
    kk = np.arange(k0, k0 + len(y), dtype=float)
    best = None
    for rho in np.linspace(0.3, 0.995, 1400):
        X = np.stack([np.ones_like(kk), rho**kk], 1)
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ coef - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, rho, coef)
    sse, rho, coef = best
    return {"rho": float(rho), "h_inf": float(coef[0]), "b": float(coef[1]), "rmse": math.sqrt(sse / len(y))}


R["table8_fit"] = {
    "MegaDepth": fit_sat(t8_md),
    "ScanNet": fit_sat(t8_sn),
    "note": "h(k) = h_inf + b * rho^k 최소제곱. k=16 이후 남은 이득 = h_inf - h(16)",
}
for name, y in (("MegaDepth", t8_md), ("ScanNet", t8_sn)):
    f = R["table8_fit"][name]
    f["remaining_gain_after_16"] = f["h_inf"] - y[-1]
    f["gain_from_8_to_16"] = y[-1] - y[7]
    f["gain_from_1_to_8"] = y[7] - y[0]
    f["dinov2_nn"] = 49.3 if name == "MegaDepth" else 40.2
    f["first_k_above_dinov2"] = next(i + 1 for i, v in enumerate(y) if v > f["dinov2_nn"])

# 표 6/8 표본 수가 없어 Wilson 구간은 문항 수를 가정한 민감도로만 준다 (MegaDepth-1500: 쌍 1500개, 쌍당 질의 수 미기재)
def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


R["table6_wilson_sensitivity"] = {
    "note": "질의 수 n을 논문이 적지 않아 가정값별 반폭만 보인다(질의는 같은 쌍 안에서 상관되므로 실제 구간은 더 넓다).",
    "p_megadepth_k16": 0.798,
    "halfwidth_pp_by_n": {str(n): round(100 * (wilson(0.798, n)[1] - wilson(0.798, n)[0]) / 2, 2) for n in [100, 1500, 10000, 100000]},
    "gap_k16_vs_dino_pp": 79.8 - 49.3,
}

# 기준 규모: 논문이 규정한 '피크 메모리' 및 매개변수 대비 성능 효율 (표 3)
R["table3_efficiency"] = {
    "ours_vs_DA3L": {"params_ratio_DA3L/ours": 356 / 117, "TFLOPs_ratio_ours/DA3L": 75.9 / 71.4, "IR_diff": 80.3 - 58.3, "AUC30_diff": 91.8 - 79.7},
    "ours_vs_Pi3": {"params_ratio": 959 / 117, "TFLOPs_ratio": 153.8 / 75.9, "IR_diff": 80.3 - 77.4, "AUC30_diff": 91.8 - 88.6},
    "ours_vs_VGGT": {"params_ratio": 1257 / 117, "TFLOPs_ratio": 190.0 / 75.9, "IR_diff": 80.3 - 66.0, "AUC30_diff": 91.8 - 84.0},
    "ours_vs_VGGTOmega": {"params_ratio": 1144 / 117, "TFLOPs_ratio": 99.8 / 75.9, "IR_diff": 80.3 - 74.8, "AUC30_diff": 91.8 - 90.7},
    "ours_vs_MASt3R_SfM_flops_ratio": 1150.1 / 75.9,
}

# 학습 비용 산술: 4,608장 x 200K + 40K 스텝(2단계는 깊이 디코더만 학습이라 비용이 훨씬 작음)
R["training_arithmetic"] = {
    "images_per_step_128gpu": 128 * 36,
    "images_per_step_paper": 4608,
    "tokens_per_step_code_20736x128": 20736 * 128,
    "tokens_per_step_paper_approx": 2.5e6,
    "tokens_ratio_code_over_paper": 20736 * 128 / 2.5e6,
    "stage1_images_seen_M": 4608 * 200_000 / 1e6,
    "ablation_100K_tokens_per_gpu_code": 21600,
    "mean_K_beta21_8_16": 8 + (2 / 3) * 8,
    "mean_K_beta21_rounded_note": "K = 8 + round(m*8), m~Beta(2,1)이므로 E[K]는 약 13.3",
    "decoupled_train_compute_vs_shared_variable_K": 16 / (8 + (2 / 3) * 8),
}
# Beta(2,1) 반올림 후 K 분포 (닫힌 식: m의 CDF = m^2)
pk = {}
for kk_ in range(8, 17):
    lo = max(0.0, (kk_ - 8 - 0.5) / 8)
    hi = min(1.0, (kk_ - 8 + 0.5) / 8)
    pk[kk_] = hi**2 - lo**2
R["training_arithmetic"]["K_distribution_beta21"] = {str(a): round(b, 4) for a, b in pk.items()}
R["training_arithmetic"]["E_K_exact"] = sum(a * b for a, b in pk.items())

# 데이터 혼합: 온도 0.5 표본 (부록 A.1)
mix = {"Aria": 13.77, "Spring": 0.40}
R["mixture_check"] = {
    "share_ratio_Aria_over_Spring_paper": mix["Aria"] / mix["Spring"],
    "Ni_ratio_from_text_11.8M_over_10k": 11.8e6 / 10e3,
    "sqrt_Ni_ratio": math.sqrt(11.8e6 / 10e3),
    "note": "p_i ∝ sqrt(N_i)이면 비는 약 34, 표 7은 34.4로 일치",
}
shares = [13.77, 9.32, 9.04, 8.84, 7.26, 6.23, 5.84, 5.73, 4.78, 4.75, 3.96, 2.76, 2.61, 2.16, 2.13,
          1.99, 1.35, 1.16, 0.95, 0.83, 0.69, 0.60, 0.52, 0.49, 0.49, 0.47, 0.44, 0.44, 0.40]
R["mixture_check"]["n_datasets"] = len(shares)
R["mixture_check"]["share_sum"] = round(sum(shares), 2)


# ---------------------------------------------------------------- 7. 그림 7(전체 모델, 5개 벤치 평균)에서 읽은 K별 정확도와 FLOPs 대응
fig7 = {  # K: (AUC@3, AUC@30, Rel L2)  -- "full decode (proper, K-step forward)" 실선, 그림에서 읽은 값
    8: (0.432, 0.886, 0.0366),
    10: (0.508, 0.906, 0.0328),
    12: (0.546, 0.913, 0.0313),
    14: (0.562, 0.917, 0.0307),
    16: (0.568, 0.918, 0.0305),
}
fig7_early = {8: (0.310, 0.871, 0.0404), 10: (0.420, 0.895, 0.0360), 12: (0.503, 0.908, 0.0333), 14: (0.550, 0.915, 0.0315), 16: (0.568, 0.918, 0.0305)}
tf = {r["K"]: r["TFLOPs_at_504x504_N24"] for r in R["flops_vs_K"]["rows"]}
for K_ in (10, 14):
    tf[K_] = ours_flops(N, 36 * 36, K_)[0] / 1e12
rows7 = []
for K_, (a3, a30, l2) in fig7.items():
    rows7.append({
        "K": K_, "TFLOPs": round(tf[K_], 1), "frac_flops": round(tf[K_] / tf[16], 3),
        "AUC3_full": a3, "AUC30_full": a30, "RelL2_full": l2,
        "AUC3_frac_of_K16": round(a3 / fig7[16][0], 3), "AUC30_frac_of_K16": round(a30 / fig7[16][1], 3),
        "AUC30_early_stop": fig7_early[K_][1], "AUC3_early_stop": fig7_early[K_][0],
        "early_stop_gap_AUC3_pp": round(100 * (a3 - fig7_early[K_][0]), 1),
    })
R["fig7_read_vs_flops"] = {
    "note": "그림 7에서 읽은 값(오차 약 ±0.003). TFLOPs는 504x504, N=24 산술. 이 모델은 표 3과 같은 최종 모델(K=16에서 AUC@30 0.918, AUC@3 0.568이 표 3·13과 일치).",
    "rows": rows7,
    "K8_vs_DA3L": {"ours_TFLOPs": round(tf[8], 1), "DA3L_TFLOPs": 71.4, "ours_AUC30": 88.6, "DA3L_AUC30": 79.7},
    "K12_vs_VGGTOmega": {"ours_TFLOPs": round(tf[12], 1), "VGGTOmega_TFLOPs": 99.8, "ours_AUC30": 91.3, "VGGTOmega_AUC30": 90.7},
    "K12_vs_Pi3": {"ours_TFLOPs": round(tf[12], 1), "Pi3_TFLOPs": 153.8, "ours_AUC30": 91.3, "Pi3_AUC30": 88.6},
}

# ---------------------------------------------------------------- 8. 매개변수 10.7배 감소의 출처 분해 (VGGT 구조 수는 이 저장소 vggt/ 03 §1의 닫힌 식 값)
vggt_parts = {"dino_vitl": 304_372_736, "trunk_AA48": 604_729_344, "camera_head": 216_174_610,
              "dpt_depth_point_track": 32_654_562 + 32_654_628 + 22_834_048 + 43_107_348, "tokens": 10_240}
vggt_total = sum(vggt_parts.values())
ours_parts = {"dino_vitb": dino, "loop_gated": looped_block, "camera_mlp": cam_head, "decoders_ray_depth": ray_dec + depth_dec_conv, "tokens": tokens}
ours_total = sum(ours_parts.values())
saving = vggt_total - ours_total
dec = {
    "vggt_total": vggt_total, "ours_total": ours_total, "saving": saving,
    "trunk_to_loop_saving": vggt_parts["trunk_AA48"] - looped_block,
    "encoder_saving": vggt_parts["dino_vitl"] - dino,
    "camera_head_saving": vggt_parts["camera_head"] - cam_head,
    "other_heads_saving": vggt_parts["dpt_depth_point_track"] - (ray_dec + depth_dec_conv),
}
for k_ in list(dec):
    if k_.endswith("saving"):
        dec[k_ + "_pct"] = 100 * dec[k_] / saving
dec["ours_decoupled_same_width_total_conv_head"] = total_conv_nofinalnorm - looped_block + decoupled_core
dec["factor_vs_vggt"] = vggt_total / ours_total
dec["factor_from_looping_alone"] = dec["ours_decoupled_same_width_total_conv_head"] / ours_total
R["param_saving_decomposition"] = dec

# 표 6 우연 기준(0.9%) 점검: 패치 격자 36x27=972에서 3x3 이웃 9칸 대 유클리드 반경 1의 5칸
R["chance_check"] = {"grid_36x27": 36 * 27, "chance_3x3_pct": 100 * 9 / (36 * 27), "chance_euclid_r1_5cells_pct": 100 * 5 / (36 * 27), "paper_chance_pct": 0.9}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float))
print("wrote", OUT)
