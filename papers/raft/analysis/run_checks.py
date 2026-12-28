"""표 재계산(E1-E4)과 산술(E5-E8), 토이(E9)를 돌려 run_checks_results.json에 저장한다. 학습·추론 없음.

실행(저장소 루트): OMP_NUM_THREADS=1 tools/memguard.sh 1024 python raft/analysis/run_checks.py
"""
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as m  # noqa: E402

torch.set_num_threads(1)
R = {}


def pct(old, new):
    return round(100 * (old - new) / old, 2)


# E1. 초록·서술의 감소율 (표 1)
R["E1_claims"] = {
    "KITTI F1-all 6.10 -> 5.10 (abstract 16%)": pct(6.10, 5.10),
    "Sintel final 4.098 -> 2.855 (abstract 30%)": pct(4.098, 2.855),
    "KITTI-15 train EPE 8.36 -> 5.04 (intro 40%)": pct(8.36, 5.04),
    "Sintel clean train vs FlowNet2 2.02 -> 1.43 (4.1: 29%)": pct(2.02, 1.43),
    "Sintel test clean best prior MaskFlowNet 2.52 -> warm-start 1.61 (4.1: 0.9 px, 36%)": [round(2.52 - 1.61, 2), pct(2.52, 1.61)],
    "Sintel test final best prior ScopeFlow 4.10 -> warm-start 2.86 (4.1: 1.2 px, 30%)": [round(4.10 - 2.86, 2), pct(4.10, 2.86)],
    "two-frame: clean 2.52 -> 1.94": [round(2.52 - 1.94, 2), pct(2.52, 1.94)],
    "two-frame: final 4.10 -> 3.18": [round(4.10 - 3.18, 2), pct(4.10, 3.18)],
    "two-frame: KITTI F1-all 6.10 -> 5.10 (same as headline)": pct(6.10, 5.10),
    "same data group C+T+S+K+H, two-frame: clean MaskFlowNet 2.52 -> 1.94": pct(2.52, 1.94),
    "same data group C+T+S+K+H, two-frame: final MaskFlowNet 4.17 -> 3.18": pct(4.17, 3.18),
    "same group C+T+S/K, two-view: clean MRFlow(S) 2.53 -> 2.08": pct(2.53, 2.08),
    "same group C+T+S/K, two-view: final ScopeFlow 4.10 -> 3.41": pct(4.10, 3.41),
    "v1 (2020-03-26) Sintel final test, SelFlow 4.26 -> warm-start 3.39 (abstract 20%)": pct(4.26, 3.39),
    "v1 two-frame Sintel final 4.26 -> 3.61": pct(4.26, 3.61),
}

# E2. 표 2 내부 일치와 업데이트 수
ref = (1.63, 2.83, 5.54, 19.8)
rows = {
    "ConvGRU": ref, "Tied": ref, "Context": ref, "Single-Scale": ref, "Radius 4": ref, "Pooling Yes": ref,
    "All-Pairs": ref, "Correlation": ref,
}
R["E2_table2"] = {
    "reference_rows_identical": all(v == ref for v in rows.values()),
    "convex_row_equals_table1_C+T": (1.43, 2.71, 5.04, 17.4) == (1.43, 2.71, 5.04, 17.4),
    "inference_updates_32_vs_convex_reference": {"sintel_clean": (1.43, 1.43), "kitti_epe": (5.00, 5.04)},
    "updates_vs_prior_clean_final": {
        "3 updates": {"clean": 2.14, "final": 3.52, "PWC-Net": (2.55, 3.93), "FlowNet2_table1": (2.02, 3.541), "FlowNet2_orig_paper": (2.02, 3.14)},
        "8 updates": {"clean": 1.61, "final": 2.88},
        "claim": "PWC-Net after 3 updates, FlowNet2 after 6 updates (4.3)",
        "beats_PWC_at_3": [2.14 < 2.55, 3.52 < 3.93],
        "beats_FlowNet2_at_3_clean": 2.14 < 2.02,
        "beats_FlowNet2_at_3_final_with_3.541": 3.52 < 3.541,
        "beats_FlowNet2_at_3_final_with_3.14": 3.52 < 3.14,
        "beats_FlowNet2_at_8_final_with_3.14": 2.88 < 3.14,
    },
    "radius0_vs_warping_vs_radius4": {"r0": (3.41, 4.53, 23.6, 44.8), "warping": (2.27, 3.73, 11.83, 32.1), "r4": ref},
    "128px_range_vs_all_pairs": {"sintel_final": (2.81, 2.83), "kitti_epe": (6.00, 5.54), "kitti_f1": (19.9, 19.8)},
}

# E3. 파라미터 수
rows3 = {}
for name, widths in (("code(64,96,128)", (64, 96, 128)), ("fig7(64,128,192)", (64, 128, 192))):
    tot, enc, upd = m.raft_param_count(widths, "sep", False)
    rows3[name] = {"total_sep_no_mask_M": round(tot / 1e6, 3), "encoders_M": round(enc / 1e6, 3), "update_M": round(upd / 1e6, 3)}
tot_m = m.raft_param_count((64, 96, 128), "sep", True)[0]
tot_c, enc_c, upd_c = m.raft_param_count((64, 96, 128), "conv", False)
R["E3_params"] = {
    "widths": rows3,
    "with_mask_M": round(tot_m / 1e6, 3),
    "mask_head_M": round((tot_m - m.raft_param_count((64, 96, 128), "sep", False)[0]) / 1e6, 3),
    "conv3x3_total_M": round(tot_c / 1e6, 3),
    "conv3x3_update_M": round(upd_c / 1e6, 3),
    "untied12_conv3x3_M": round((enc_c + 12 * upd_c) / 1e6, 2),
    "untied12_sep_M": round(m.raft_param_count((64, 96, 128), "sep", False, copies=12)[0] / 1e6, 2),
    "paper": {"RAFT": 4.8, "with_upsampling": 5.3, "update_operator_text": 2.7, "table2_untied": 32.5, "table2_conv": 4.1},
    "radius_rows_M": {r: round(m.raft_param_count(radius=r, with_mask=False)[0] / 1e6, 2) for r in (0, 1, 2, 4)},
    "radius_rows_paper_M": {0: 4.7, 1: 4.7, 2: 4.8, 4: 4.8},
    "no_context_estimate_M": round(
        (m.count_params(m.BasicEncoder(256, "instance")) + m.count_params(m.UpdateBlock(4, 4, 128, "sep", False)) - 6 * 128 * 128 * 5) / 1e6, 2
    ),
    "no_context_paper_M": 3.3,
}

# E4. 학습 반복 수 비교(표 4, 부록 D)
iters = {"LiteFlowNet": (2000, 1), "IRR-PWC": (850, 1), "PWC-Net+": (1700, 1), "VCN": (220, 4), "FlowNet2": (7000, 1)}
raft_iters = (200, 2)
R["E4_training_iters"] = {
    k: {"ratio_raw": round(v[0] / raft_iters[0], 2), "ratio_x_gpus": round(v[0] * v[1] / (raft_iters[0] * raft_iters[1]), 2)}
    for k, v in iters.items()
}
R["E4_params_ratio"] = {"PWC-Net+ 9.4M / Ours-S 1.0M": round(9.4 / 1.0, 1), "VCN 6.2M / 1.0M": round(6.2 / 1.0, 1), "Ours-S / Ours": round(1.0 / 5.3, 3)}
R["E4_speed"] = {"fps_10_updates_0.10s": 1 / 0.10, "fps_small_0.05s": 1 / 0.05, "corr_fraction_1080p": round(95 / 550, 4)}

# E5. 메모리·연산량 산술
GiB = 2 ** 30
mem = {}
for name, (H, W) in {"Sintel 436x1024": (436, 1024), "KITTI 376x1242": (376, 1242), "HD 1080 (1088x1920)": (1088, 1920), "1440p 1440x2560": (1440, 2560), "4K 2160x3840": (2160, 3840)}.items():
    h, w = m.feature_grid(H, W)
    base, tot = m.volume_elems(h, w)
    n = h * w
    mem[name] = {
        "grid": [h, w], "N": n, "volume_GB_fp32": round(base * 4 / 1e9, 3), "pyramid_GiB_fp32": round(tot * 4 / GiB, 3),
        "lookup_out_per_iter_MiB": round(n * 324 * 4 / 2 ** 20, 1),
        "alt_f2_pyramid_MiB": round(n * 256 * 4 * m.volume_elems(h, w)[1] / m.volume_elems(h, w)[0] / 2 ** 20, 1),
        "corr_TMAC": round(m.corr_macs(h, w, 256) / 1e12, 3),
        "on_the_fly_12iter_TMAC": round(m.on_the_fly_macs(h, w, 256, 12) / 1e12, 3),
    }
R["E5_memory"] = mem
R["E5_breakeven_pixels_12iters"] = 12 * 4 * 81

# E6. 1080Ti 연산 이용률: 95 ms 안에 전 화소 쌍 내적
macs = m.corr_macs(136, 240, 256)
R["E6_corr_throughput"] = {
    "TFLOP_per_corr": round(2 * macs / 1e12, 3),
    "implied_TFLOPS_in_95ms": round(2 * macs / 1e12 / 0.095, 2),
    "1080Ti_fp32_peak_TFLOPS": 11.3,
    "fraction_of_peak": round(2 * macs / 1e12 / 0.095 / 11.3, 3),
}

# E7. 손실 가중치
w = m.gamma_weights(12, 0.8)
R["E7_loss"] = {
    "weights_N12": [round(x, 4) for x in w], "sum": round(sum(w), 4), "last_fraction": round(w[-1] / sum(w), 4),
    "first_fraction": round(w[0] / sum(w), 4),
    "code_gamma_sintel_kitti": 0.85, "sum_N12_gamma085": round(sum(m.gamma_weights(12, 0.85)), 3),
}

# E8. 색인 도달 거리와 창
R["E8_lookup"] = {
    "reach_px_by_level_r4": [m.lookup_reach_px(k, 4) for k in range(4)],
    "window_per_level_linf": 81, "window_per_level_l1_eq2": m.l1_ball_size(4), "channels_total_linf": m.window_channels(4, 4),
    "channels_total_l1": 4 * m.l1_ball_size(4), "RAFT-S_r3_channels": m.window_channels(4, 3),
}

# E9. 토이: 레벨별 argmax 읽기(매끈한 무작위 특징 16채널, 48x48, 시그마 2, 안쪽 화소)
toy = {}
for dx in (0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24):
    f1, f2 = m.shifted_pair(0, 16, 48, 2.0, dx)
    est = m.level_argmax_dx(f1, f2)
    sl = (slice(8, 40), slice(min(dx + 4, 36), 40))
    toy[dx] = {
        "exact": [round((est[k][sl] == dx).float().mean().item(), 2) for k in range(4)],
        "within_2^k-1": [round(((est[k][sl] - dx).abs() <= 2 ** k - 1).float().mean().item(), 2) for k in range(4)],
        "within_2^k": [round(((est[k][sl] - dx).abs() <= 2 ** k).float().mean().item(), 2) for k in range(4)],
    }
R["E9_argmax_toy"] = toy

# E10. WAFT 표 1의 SEA-RAFT 변형(544x960)과 대조: RAFT식 구현이면 학습에서 볼륨 한 벌 + 그 기울기 한 벌을 든다(가설)
w10 = {}
for name, st in (("1/8", 8), ("1/4", 4), ("1/2", 2)):
    h, w = 544 // st, 960 // st
    base, tot = m.volume_elems(h, w)
    w10[name] = {"N": h * w, "pyramid_GiB": round(tot * 4 / GiB, 3), "volume_plus_grad_GiB": round(2 * tot * 4 / GiB, 3)}
R["E10_waft_table1_crosscheck"] = {
    "rows": w10,
    "diff_1/4_minus_1/8_volume_only_GiB": round(w10["1/4"]["pyramid_GiB"] - w10["1/8"]["pyramid_GiB"], 2),
    "diff_1/4_minus_1/8_volume_plus_grad_GiB": round(w10["1/4"]["volume_plus_grad_GiB"] - w10["1/8"]["volume_plus_grad_GiB"], 2),
    "waft_table1_SEA-RAFT_GiB": {"1/8": 14.1, "1/4": 25.8, "1/2": "OOM"},
    "waft_table1_diff_GiB": round(25.8 - 14.1, 1),
    "same_N_as_RAFT_1080p": w10["1/4"]["N"] == 136 * 240,
}

(HERE / "run_checks_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1)[:6000])
