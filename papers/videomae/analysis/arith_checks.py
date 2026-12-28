"""논문 수치의 산술 검산: GFLOPs 열, 파라미터, 사전학습 비용 분해, 마스킹 누출 닫힌 식, 표 사이 정합.
학습 없음, 모델 실행 없음(닫힌 식과 표 값 계산만). 실행: python arith_checks.py (수 초). 결과는 arith_results.json.
"""
import json
from pathlib import Path

import minimal_impl as M

OUT = Path(__file__).parent / "arith_results.json"
R = {}

# ---------------------------------------------------------------- 1. 표 5-7의 GFLOPs·파라미터 열
rows = [  # 이름, 시간 칸, 칸당 토큰, d, 깊이, 논문 GFLOPs(뷰 1개당), 논문 파라미터(M)
    ("ViT-S 16x224", 8, 196, 384, 12, 57, 22),
    ("ViT-B 16x224", 8, 196, 768, 12, 180, 87),
    ("ViT-L 16x224", 8, 196, 1024, 24, 597, 305),
    ("ViT-H 16x224", 8, 196, 1280, 32, 1192, 633),
    ("ViT-L 32x224 (SSv2)", 16, 196, 1024, 24, 1436, 305),
    ("ViT-L 32x320 (K400)", 16, 400, 1024, 24, 3958, 305),
    ("ViT-H 32x320 (K400)", 16, 400, 1280, 32, 7397, 633),
]
t = {}
for name, Tp, S, d, depth, g, pm in rows:
    mac = M.encoder_macs_all_tokens(Tp, S, d, depth) / 1e9
    par = M.count_params(d, depth, 0, 0, Tp, S) / 1e6
    t[name] = {"tokens": Tp * S, "paper_G": g, "mac_G": round(mac, 1), "ratio_mac_over_paper": round(mac / g, 4),
               "flops_G_(2xMAC)": round(2 * mac, 1), "paper_params_M": pm, "params_M": round(par, 1)}
R["table5_7_gflops_params"] = t

# ---------------------------------------------------------------- 2. 사전학습 순전파 비용 분해 (ViT-B, 디코더 4x384)
kw = dict(Tp=8, S=196, d=768, depth=12, dd=384, ddepth=4)
full_enc = M.videomae_pretrain_macs(ratio=0.9, visible_only=False, **kw)
tab = {}
for ratio in (0.5, 0.75, 0.9, 0.95):
    v = M.videomae_pretrain_macs(ratio=ratio, **kw)
    enc_all = M.block_macs(8 * 196, 768) * 12
    tab[str(ratio)] = {
        "N_visible": v["N_visible"],
        "actual_mask_fraction": round(1 - v["N_visible"] / v["N"], 4),
        "encoder_G": round(v["encoder"] / 1e9, 2),
        "decoder_G": round(v["decoder"] / 1e9, 2),
        "patch_embed_G": round(v["patch_embed"] / 1e9, 2),
        "total_G": round(v["total"] / 1e9, 2),
        "encoder_only_saving_x": round(enc_all / v["encoder"], 2),
        "total_saving_vs_mask_tokens_in_encoder_x": round(full_enc["total"] / v["total"], 2),
        "decoder_share_of_total": round(v["decoder"] / v["total"], 3),
    }
R["pretrain_cost_ViT_B_dec4x384"] = {"all_tokens_in_encoder_total_G": round(full_enc["total"] / 1e9, 2), "by_ratio": tab}

# 디코더 깊이(표 1a)에 따른 연산량
dd_tab = {}
for depth in (1, 2, 4, 8):
    v = M.videomae_pretrain_macs(Tp=8, S=196, d=768, depth=12, dd=384, ddepth=depth, ratio=0.9)
    dd_tab[str(depth)] = {"total_G": round(v["total"] / 1e9, 2), "decoder_G": round(v["decoder"] / 1e9, 2),
                          "decoder_share": round(v["decoder"] / v["total"], 3)}
R["table1a_decoder_depth_macs"] = dd_tab

# ---------------------------------------------------------------- 3. 표 3 속도 대 MoCo v3 (가정이 많은 어림)
# 가정: MoCo v3는 영상 하나당 두 뷰를 16프레임 ViT-B로 질의 인코더(순전파+역전파)와 모멘텀 인코더(순전파)에 통과시킨다.
# 논문은 MoCo v3의 프레임 수, 뷰 수, 예측 머리를 밝히지 않았으므로 이는 어림이다.
vm_fwd = M.videomae_pretrain_macs(ratio=0.9, **kw)["total"]
enc_full = M.encoder_macs_all_tokens(8, 196, 768, 12)
moco_per_sample = 2 * enc_full * 3 + 2 * enc_full  # 2뷰 x (순전파 + 역전파 2배) + 모멘텀 2뷰 순전파
vm_per_sample = 3 * vm_fwd
R["table3_speed"] = {
    "paper_hours": {"MoCo_v3": 61.7, "VideoMAE": 19.5},
    "paper_speedup_stated": 3.2,
    "paper_speedup_recomputed": round(61.7 / 19.5, 3),
    "per_sample_cost_ratio_assumed_G": round(moco_per_sample / vm_per_sample, 2),
    "epochs_ratio_moco_over_videomae": round(300 / 800, 3),
    "total_flops_ratio_assumed": round(moco_per_sample / vm_per_sample * 300 / 800, 2),
    "wallclock_over_flops_ratio": round((61.7 / 19.5) / (moco_per_sample / vm_per_sample * 300 / 800), 2),
    "assumption": "MoCo v3: 2 views x 16-frame ViT-B, query fwd+bwd (3x) plus momentum fwd; VideoMAE: 3x pretrain forward MACs",
}

# ---------------------------------------------------------------- 4. 마스킹이 누출시키는 정보 (닫힌 식)
N, T = 8 * 196, 8
leak = {}
for ratio in (0.75, 0.9, 0.95):
    Mn = int(ratio * N)
    leak[str(ratio)] = {
        "random_same_position_leak": round(float(M.p_same_position_leak_random(N, Mn, T)), 4),
        "random_adjacent_leak": round(float(M.p_adjacent_leak_random(N, Mn, T)), 4),
        "tube_same_position_leak": 0.0,
        "tube_adjacent_leak": 0.0,
        "frame_87.5_same_position_leak": 1.0,
    }
R["masking_leak_16x224"] = leak

# ---------------------------------------------------------------- 5. 논문 표 사이 정합과 서술 대조
T2 = {"K400": (240000, 68.8, 74.2, 80.0), "SSV2": (169000, 32.6, 54.2, 69.6), "UCF101": (9500, 51.4, 81.7, 91.3), "HMDB51": (3500, 18.0, 39.2, 62.6)}
gaps = {k: {"train_videos": n, "gap_vs_scratch": round(v - s, 1), "gap_vs_mocov3": round(v - m, 1)} for k, (n, s, m, v) in T2.items()}
order = sorted(T2, key=lambda k: -T2[k][0])
R["table2_gaps"] = {
    "gaps": gaps,
    "scratch_gap_monotone_in_smaller_dataset": all(gaps[a]["gap_vs_scratch"] < gaps[b]["gap_vs_scratch"] for a, b in zip(order, order[1:])),
    "mocov3_gap_monotone_in_smaller_dataset": all(gaps[a]["gap_vs_mocov3"] < gaps[b]["gap_vs_mocov3"] for a, b in zip(order, order[1:])),
    "text_says_HMDB_around_61_table_and_abstract_say": 62.6,
}
R["table4_vs_table2"] = {"MoCo_v3_K400_to_SSV2": 62.4, "MoCo_v3_SSV2_own": 54.2, "VideoMAE_K400_to_SSV2": 68.5, "VideoMAE_SSV2_own": 69.6,
                         "VideoMAE_K400_to_UCF": 96.1, "VideoMAE_UCF_own_75pct_3200ep": 91.3, "VideoMAE_K400_to_HMDB": 73.3, "VideoMAE_HMDB_own_75pct_4800ep": 62.6}

# 그림 4: 같은 반복 수(132k)로 사전학습 자료 비율을 줄인 실험
bs = 1024
ssv2 = 169000
R["figure4_epochs_vs_iterations"] = {
    "iters_800ep_on_full_ssv2": round(800 * ssv2 / bs),
    "paper_says_iters": 132000,
    "epochs_on_42k_with_132k_iters": round(132000 * bs / 42000),
    "epochs_on_84k_with_132k_iters": round(132000 * bs / 84000),
    "iters_800ep_on_k400_240k": round(800 * 240000 / bs),
    "reading": "42k videos at 132k iterations = about 3.2k epochs (3.2x more passes than the 800-epoch default); K400 baseline 68.5 uses about 187k iterations",
    "fig4_values": {"13k_iter_legend_but_caption_says_132k": {"25%": 68.7, "50%": 69.0, "75%": 69.2, "100%": 69.3},
                    "800_epochs": {"25%": 66.7, "50%": 67.9, "75%": 68.6, "100%": 69.6}},
    "note_100pct_points": "Fig 4: the 100% marker sits at 69.6 (= Table 1 default) but its label reads 69.3 (169k)",
}

# 표 1b: 프레임 마스킹 87.5%는 시간 칸 기준 14/16 프레임 = 칸 7/8
R["table1b_frame_masking"] = {"temporal_slots_masked": "7 of 8", "token_mask_fraction": 0.875,
                              "tube_90_encoder_tokens": 160, "frame_87.5_encoder_tokens": 196}

# 표 6: "같은 입력 해상도의 기존 방법보다 약 5% 높음" 대조 (SSv2)
R["table6_ssv2_gaps"] = {"VideoMAE_ViT-L_32f": 75.4, "vs_VideoSwin-B_IN21k+K400": round(75.4 - 69.6, 1), "vs_Motionformer-L": round(75.4 - 68.1, 1),
                         "vs_MaskFeat_up312_K600_labels": round(75.4 - 75.0, 1), "vs_BEVT_Swin-B_selfsup": round(75.4 - 70.6, 1)}


# ---------------------------------------------------------------- 6. 긴 영상에 같은 방식(시공간 결합 어텐션)을 쓰면
# 가정: 30 fps, 보폭 4(K400 설정)로 뽑아 큐브 2프레임씩 묶음. 클립 길이 3분(EgoSchema 클립 길이, 이 저장소 `egoschema/`).
fps, stride, secs = 30, 4, 180
sampled = fps * secs // stride
Tp_long = sampled // 2
N_long = Tp_long * 196
att = 12 * 2 * N_long**2 * 768  # ViT-B 12블록의 QK^T + AV
lin = 12 * 12 * N_long * 768**2
R["long_clip_joint_attention"] = {
    "assumption": "30 fps, stride 4, cube 2 frames, 180 s clip, ViT-B 12 blocks, joint space-time attention",
    "sampled_frames": sampled, "time_slots": Tp_long, "tokens": N_long,
    "attention_T_MAC": round(att / 1e12, 1), "linear_T_MAC": round(lin / 1e12, 2),
    "16x224_clip_G_MAC_for_reference": round(M.encoder_macs_all_tokens(8, 196, 768, 12) / 1e9, 1),
    "attention_over_16x224_total": round(att / M.encoder_macs_all_tokens(8, 196, 768, 12)),
    "tokens_visible_at_90pct": Tp_long * (196 - int(0.9 * 196)),
}

# 실제 마스킹 비율(int 버림)
R["actual_mask_fraction_S196"] = {str(r): round(M.n_masked_per_frame(r, 196) / 196, 4) for r in (0.75, 0.9, 0.95)}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
