"""VGGT 구조 산술: 파라미터 수(닫힌 식), 프레임 수 N에 따른 MAC·메모리 근사식, 논문 표 9와의 비교.

실행: python3 analysis/arch_cost.py   -> analysis/arch_cost_results.json
입력은 공식 저장소(facebookresearch/vggt 커밋 a288dd0f14786c93483e45524328726ab7b1b4ce)의 vggt/models, vggt/heads,
vggt/layers 를 손으로 옮긴 것이다. 코드를 import 하거나 실행하지 않았고 가중치도 받지 않았다.
체크포인트 크기는 HTTP HEAD 의 x-linked-size(5,026,874,952 바이트)만 읽었다.
식에 넣지 않은 것: 소프트맥스, RoPE, 보간, 활성함수(MAC 근사식), BatchNorm 류 없음.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("arch_cost_results.json")
R = {}

D = 1024            # 폭
L = 24              # 쌍의 수 (프레임 어텐션 24 + 전역 어텐션 24)
HEADS = 16
PATCH = 14
CKPT_BYTES = 5_026_874_952   # facebook/VGGT-1B model.pt 의 x-linked-size (2026-12-04, HEAD 요청)


def block(d, mlp=4, qk_norm=False, head_dim=None, ls=True):
    """layers/block.py Block: LN-attn(qkv, proj)-LayerScale, LN-MLP-LayerScale. 모든 선형층에 bias."""
    p = 2 * d                                   # norm1
    p += 3 * d * d + 3 * d + d * d + d          # qkv, proj
    if qk_norm:
        p += 2 * 2 * head_dim                   # q_norm, k_norm (LayerNorm over head_dim, 가중치+편향)
    p += 2 * d                                  # norm2
    p += d * mlp * d + mlp * d + mlp * d * d + d  # fc1, fc2
    if ls:
        p += 2 * d                              # ls1, ls2
    return p


def dino_vitl14_reg(img=518):
    """vggt/layers/vision_transformer.py vit_large(patch 14, register 4, init_values=1.0, qk_norm 없음)."""
    n = img // PATCH
    p = 3 * PATCH * PATCH * D + D               # patch_embed conv
    p += D                                      # cls_token
    p += 4 * D                                  # register_tokens
    p += (n * n + 1) * D                        # pos_embed (cls 포함, register 제외)
    p += D                                      # mask_token (requires_grad False, state_dict 에는 있음)
    p += 24 * block(D, qk_norm=False)
    p += 2 * D                                  # 마지막 norm
    return p


def dpt_head(dim_in, features, out_ch, out_dim, feature_only):
    """heads/dpt_head.py DPTHead."""
    f = features
    p = 2 * dim_in                                                   # norm
    p += sum(dim_in * oc + oc for oc in out_ch)                      # projects (1x1)
    p += out_ch[0] * out_ch[0] * 16 + out_ch[0]                      # ConvTranspose k4 s4
    p += out_ch[1] * out_ch[1] * 4 + out_ch[1]                       # ConvTranspose k2 s2
    p += out_ch[3] * out_ch[3] * 9 + out_ch[3]                       # Conv k3 s2
    p += sum(c * f * 9 for c in out_ch)                              # layerN_rn (3x3, bias 없음)
    rcu = 2 * (f * f * 9 + f)                                        # ResidualConvUnit
    fusion = lambda has_res: (f * f + f) + (rcu if has_res else 0) + rcu
    p += 3 * fusion(True) + fusion(False)                            # refinenet1-3 (잔차 있음), 4 (없음)
    if feature_only:
        p += f * f * 9 + f                                           # output_conv1: f -> f
    else:
        p += f * (f // 2) * 9 + f // 2                               # output_conv1: f -> f/2
        p += (f // 2) * 32 * 9 + 32 + 32 * out_dim + out_dim         # output_conv2
    return p


def mha(e):
    return 3 * e * e + 3 * e + e * e + e


def attn_block_small(h):            # tracker AttnBlock: norm1, norm2, MHA(batch_first), Mlp(h, 4h)
    return 4 * h + mha(h) + (h * 4 * h + 4 * h + 4 * h * h + h)


def cross_block_small(h):           # CrossAttnBlock: norm1, norm_context, norm2, MHA, Mlp
    return 6 * h + mha(h) + (h * 4 * h + 4 * h + 4 * h * h + h)


def tracker(latent=128, corr_levels=7, radius=4, hidden=384, depth=6):
    """heads/track_modules/base_track_predictor.py BaseTrackerPredictor + EfficientUpdateFormer."""
    cin = corr_levels * (2 * radius + 1) ** 2
    p = cin * hidden + hidden + hidden * latent + latent                 # corr_mlp
    tdim = 3 * latent + 4
    p += 2 * tdim                                                        # query_ref_token
    p += 2 * tdim + tdim * hidden + hidden                               # input_norm, input_transform
    p += 2 * hidden + hidden * (latent + 2) + (latent + 2)               # output_norm, flow_head
    p += 64 * hidden                                                     # virtual tracks
    p += depth * attn_block_small(hidden)                                # time_blocks
    p += depth * attn_block_small(hidden)                                # space_virtual_blocks
    p += 2 * depth * cross_block_small(hidden)                           # point2virtual, virtual2point
    p += 2 * latent + 2 * latent                                         # fmap_norm, ffeat_norm
    p += latent * latent + latent                                        # ffeat_updater
    p += (latent + 1) * 2                                                # vis, conf predictor
    return p


def camera_head(dim_in=2048, depth=4, tgt=9):
    p = depth * block(dim_in, qk_norm=False)
    p += 2 * dim_in * 2                                                  # token_norm, trunk_norm
    p += tgt                                                             # empty_pose_tokens
    p += tgt * dim_in + dim_in                                           # embed_pose
    p += dim_in * 3 * dim_in + 3 * dim_in                                # poseLN_modulation
    p += dim_in * (dim_in // 2) + dim_in // 2 + (dim_in // 2) * tgt + tgt  # pose_branch Mlp
    return p


# ------------------------------------------------------------------ 1. 파라미터 수
comp = {}
comp["DINOv2 ViT-L/14 + 4 register (patch_embed)"] = dino_vitl14_reg()
comp["프레임 어텐션 블록 24개 (qk_norm, layerscale)"] = L * block(D, qk_norm=True, head_dim=D // HEADS)
comp["전역 어텐션 블록 24개 (qk_norm, layerscale)"] = L * block(D, qk_norm=True, head_dim=D // HEADS)
comp["카메라 토큰 2개 + register 토큰 2x4개"] = 2 * D + 2 * 4 * D
agg = sum(comp.values())
comp["카메라 헤드 (4블록 x 폭 2048, 4회 반복 공유)"] = camera_head()
comp["깊이 DPT 헤드 (features 256, 출력 2)"] = dpt_head(2 * D, 256, [256, 512, 1024, 1024], 2, False)
comp["점 지도 DPT 헤드 (features 256, 출력 4)"] = dpt_head(2 * D, 256, [256, 512, 1024, 1024], 4, False)
trk_feat = dpt_head(2 * D, 128, [256, 512, 1024, 1024], 0, True)
trk = tracker()
comp["추적 헤드: DPT 특징 추출기 (features 128)"] = trk_feat
comp["추적 헤드: 추적기 (UpdateFormer 6+6, 폭 384)"] = trk
total = sum(comp.values())
R["params"] = {k: v for k, v in comp.items()}
R["params_summary"] = {
    "aggregator (DINO + 48 블록 + 토큰)": agg,
    "트렁크만 (48 블록)": 2 * L * block(D, qk_norm=True, head_dim=D // HEADS),
    "DINO 만": comp["DINOv2 ViT-L/14 + 4 register (patch_embed)"],
    "total": total,
    "total_B": round(total / 1e9, 4),
    "체크포인트 바이트 / 4 (fp32 가정)": CKPT_BYTES / 4,
    "닫힌 식 - 체크포인트/4": round(total - CKPT_BYTES / 4),
    "상대 차이 %": round((total - CKPT_BYTES / 4) / (CKPT_BYTES / 4) * 100, 4),
    "DINO 비중 % (전체)": round(comp["DINOv2 ViT-L/14 + 4 register (patch_embed)"] / total * 100, 1),
    "트렁크 48 블록 비중 % (전체)": round(2 * L * block(D, qk_norm=True, head_dim=D // HEADS) / total * 100, 1),
    "aggregator 비중 % (전체)": round(agg / total * 100, 1),
}
R["params_notes"] = ("닫힌 식 합이 체크포인트 바이트/4 와 얼마나 가까운지가 검산이다. 체크포인트 파일에는 pickle 오버헤드가 "
                     "조금 있고 fp32 저장을 가정했다. 논문의 '약 1.2B' 는 이 합(약 1.26B)과 맞는다. "
                     "논문 본문은 DINO 가 ViT-L 급 24층이라고 적지 않아서 '24층 x 2 x 폭 1024' 만 세면 약 0.6B 밖에 안 나온다.")

# ------------------------------------------------------------------ 2. N 프레임 MAC 근사식
def tokens_per_frame(h, w, special=5):
    return (h // PATCH) * (w // PATCH) + special


def macs(n, h=336, w=518):
    """한 번의 forward 에서 aggregator(DINO + 48 블록)의 MAC. 헤드는 제외."""
    P = tokens_per_frame(h, w)
    T = n * P
    lin = 12 * D * D                                  # 토큰당 qkv 3d^2 + proj d^2 + mlp 8d^2
    dino = 24 * (T * lin + n * 2 * P * P * D)
    frame = 24 * (T * lin + n * 2 * P * P * D)
    glob_lin = 24 * T * lin
    glob_att = 24 * 2 * T * T * D
    return dict(P=P, T=T, dino=dino, frame=frame, glob_lin=glob_lin, glob_att=glob_att,
                total=dino + frame + glob_lin + glob_att,
                linear_all=dino - 24 * n * 2 * P * P * D + frame - 24 * n * 2 * P * P * D + glob_lin,
                frame_dino_att=24 * n * 2 * P * P * D * 2)


R["macs_336x518"] = {}
for n in (1, 2, 4, 8, 10, 20, 50, 100, 200):
    m = macs(n)
    R["macs_336x518"][n] = {"tokens_per_frame": m["P"], "total_tokens": m["T"],
                            "GMACs_total": round(m["total"] / 1e9, 1),
                            "전역 어텐션 MAC 비율": round(m["glob_att"] / m["total"], 3),
                            "프레임·DINO 어텐션 비율": round(m["frame_dino_att"] / m["total"], 3),
                            "선형층 비율": round(m["linear_all"] / m["total"], 3)}

# 전역 어텐션 MAC = 모든 선형층 MAC 이 되는 N (336x518)
lo, hi = 1.0, 500.0
for _ in range(60):
    mid = (lo + hi) / 2
    m = macs(mid)
    lo, hi = (mid, hi) if m["glob_att"] < m["linear_all"] else (lo, mid)
R["crossover_N_global_att_eq_linear_336x518"] = round(lo, 1)
P = tokens_per_frame(336, 518)
R["crossover_formula"] = ("전역 블록 1개: 토큰당 선형 12 d^2, 전역 어텐션 2 (N P) d. 전체 선형은 72 d^2 (DINO 24 + 프레임 24 + 전역 24 블록), "
                          "전역 어텐션은 48 (N P) d 이므로 N P = 1.5 x 12 d = 18 d = 18432 토큰에서 같다 (P=893 이면 N=20.6).")

# 해상도 변화
R["macs_by_resolution_N10"] = {}
for (h, w) in ((224, 224), (336, 518), (518, 518), (1036, 1036)):
    m = macs(10, h, w)
    R["macs_by_resolution_N10"][f"{h}x{w}"] = {"P": m["P"], "TMACs": round(m["total"] / 1e12, 2),
                                               "전역 어텐션 비율": round(m["glob_att"] / m["total"], 3)}

# ------------------------------------------------------------------ 3. 논문 표 9 (H100, flash attn 3, 336x518, 백본만)
T9_N = [1, 2, 4, 8, 10, 20, 50, 100, 200]
T9_T = [0.04, 0.05, 0.07, 0.11, 0.14, 0.31, 1.04, 3.12, 8.75]
T9_M = [1.88, 2.07, 2.45, 3.23, 3.63, 5.58, 11.41, 21.15, 40.63]

# 시간: t = c0 + c1 * (선형층+프레임 어텐션 MAC) + c2 * (전역 어텐션 MAC). 절편은 0 이상으로 제한(음수 절편은 물리적이지 않음)
def fit_time(use_intercept):
    cols = [[(macs(n)["total"] - macs(n)["glob_att"]) / 1e12, macs(n)["glob_att"] / 1e12] for n in T9_N]
    X = np.array([[1.0] + c for c in cols]) if use_intercept else np.array(cols)
    y = np.array(T9_T)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return X, y, coef


X, y, coef = fit_time(True)
if coef[0] < 0:                                   # 절편이 음수면 0 으로 고정하고 다시 적합
    X, y, coef2 = fit_time(False)
    coef = np.array([0.0, coef2[0], coef2[1]])
    X = np.hstack([np.ones((len(T9_N), 1)), X])
pred = X @ coef
ss_res = float(np.sum((y - pred) ** 2))
ss_tot = float(np.sum((y - y.mean()) ** 2))
R["table9_time_fit"] = {
    "model": "t = c0 + c1 * TMAC(선형+프레임/DINO 어텐션) + c2 * TMAC(전역 어텐션), c0 >= 0 로 제한",
    "c0_s": round(float(coef[0]), 4), "c1_s_per_TMAC": round(float(coef[1]), 4), "c2_s_per_TMAC": round(float(coef[2]), 4),
    "implied_TFLOPs_linear": round(2 / float(coef[1]), 1) if coef[1] > 0 else None,
    "implied_TFLOPs_global_att": round(2 / float(coef[2]), 1) if coef[2] > 0 else None,
    "R2": round(1 - ss_res / ss_tot, 5),
    "max_rel_err_%": round(float(np.max(np.abs(pred - y) / y)) * 100, 1),
    "rows": [{"N": n, "측정_s": t, "모형_s": round(float(p), 3), "차이_s": round(float(p - t), 3)} for n, t, p in zip(T9_N, T9_T, pred)],
}
# 단순 비교: N=200 에서의 실효 TFLOPs (모든 MAC x 2 / 시간)
R["table9_effective_TFLOPs"] = {n: round(2 * macs(n)["total"] / 1e12 / t, 1) for n, t in zip(T9_N, T9_T)}

# 메모리: 선형 적합
A = np.vstack([np.ones(len(T9_N)), np.array(T9_N, float)]).T
mc, *_ = np.linalg.lstsq(A, np.array(T9_M), rcond=None)
mp = A @ mc
R["table9_memory_fit"] = {
    "intercept_GB": round(float(mc[0]), 3), "slope_GB_per_frame": round(float(mc[1]), 4),
    "R2": round(1 - float(np.sum((np.array(T9_M) - mp) ** 2) / np.sum((np.array(T9_M) - np.mean(T9_M)) ** 2)), 6),
    "max_abs_resid_GB": round(float(np.max(np.abs(np.array(T9_M) - mp))), 3),
    "rows": [{"N": n, "측정_GB": m, "선형모형_GB": round(float(p), 2)} for n, m, p in zip(T9_N, T9_M, mp)],
}
agg_params_bf16_GB = agg * 2 / 1e9
act_old = 24 * P * 2 * D * 2 / 1e6           # 옛 코드: 24개 층의 [P x 2048] bf16 출력을 모두 보관 (MB/프레임)
act_new = 4 * P * 2 * D * 2 / 1e6            # 2026-05-15 수정 후: 4개 층만 보관
R["memory_model"] = {
    "aggregator 가중치 bf16 GB": round(agg_params_bf16_GB, 2),
    "표 9 N=1 메모리 GB": 1.88,
    "옛 코드가 보관하는 연결 출력 MB/프레임 (24층, bf16, P=893)": round(act_old, 1),
    "수정 후 보관 MB/프레임 (4층)": round(act_new, 1),
    "표 9 적합 기울기 MB/프레임": round(float(mc[1]) * 1000, 1),
    "논문이 적은 DPT 헤드 GB/프레임": 0.2,
    "해석": ("직선 적합의 절편 1.68 GB 는 aggregator 가중치를 bf16 으로 둔 값(1.82 GB)보다 작다. 그래서 표 9 가 가중치 전체를 포함한 "
             "피크 메모리라고 단순히 읽을 수 없고, 측정 방식(가중치 포함 여부, 헤드 포함 여부)은 본문에 없다. 기울기 195 MB/프레임은 논문이 "
             "DPT 헤드 하나에 적은 0.2 GB/프레임과 거의 같고, 옛 코드의 층별 출력 보관(약 88 MB)으로는 절반만 설명된다. "
             "기울기가 N=1에서 200까지 정확히 직선(R2 1.0)이라는 점은 flash attention 으로 어텐션 행렬을 만들지 않았다는 뜻이다."),
}
R["memory_budget_from_fit"] = {
    f"{g} GB GPU 에서 336x518 최대 N (표 9 직선, 이 기울기 가정)": int((g - float(mc[0])) / float(mc[1])) for g in (16, 24, 48, 80)}
R["memory_budget_note"] = "해상도가 518x518 이면 토큰이 1.54배라서 기울기도 대략 1.5배 (선형 가정, 측정 아님)."

# 해상도 보정 추정 (기울기 ∝ 토큰 수)
P2 = tokens_per_frame(518, 518)
R["slope_518sq_GB_per_frame_est"] = round(float(mc[1]) * P2 / P, 3)

# 시간 1초 안에 들어오는 N (표 9 보간)
def interp_n(target, ns, ts):
    for i in range(1, len(ns)):
        if ts[i] >= target:
            f = (target - ts[i - 1]) / (ts[i] - ts[i - 1])
            return ns[i - 1] + f * (ns[i] - ns[i - 1])
R["table9_N_at_1s_backbone_only_linear_interp"] = round(interp_n(1.0, T9_N, T9_T), 1)
# DPT 헤드 하나(0.03 s/프레임)를 더하면
R["table9_with_one_dpt_head"] = {n: round(t + 0.03 * n, 2) for n, t in zip(T9_N, T9_T)}
R["table9_N_at_1s_with_one_dpt_head_est"] = round(interp_n(1.0, T9_N, [t + 0.03 * n for n, t in zip(T9_N, T9_T)]), 1)

# ------------------------------------------------------------------ 4. 학습 비용 (논문 §3.3, 부록 B)
gpu_hours = 64 * 9 * 24
R["train_cost"] = {"A100 GPU-시간 (64 x 9일)": gpu_hours}
# 프레임 수 2-24 균일 가정(평균 13), 해상도: 긴 변 518, 짧은 변 168-518 -> 평균 P 약 0.65 x 1374
p_mean = int(0.65 * 37 * 37) + 5
per_frame_fwd_macs = 72 * 12 * D * D * p_mean + 48 * 2 * p_mean * p_mean * D + 24 * 2 * (13 * p_mean) * p_mean * D
fwd_flops = 2 * per_frame_fwd_macs
frames_per_step_assump = {"GPU당 48 프레임 (코드 max_img_per_gpu=48)": 64 * 48, "전체 48 프레임": 48}
peak_a100 = 312e12
tot_peak = 64 * 9 * 86400 * peak_a100
out = {}
for k, fr in frames_per_step_assump.items():
    flops_needed = fr * 160_000 * fwd_flops * 4          # fwd + bwd(2) + 체크포인트 재계산(1)
    out[k] = {"스텝당 프레임": fr, "필요 FLOPs": f"{flops_needed:.2e}", "A100 bf16 피크 대비 %": round(flops_needed / tot_peak * 100, 2)}
R["train_cost"]["가정: 평균 토큰/프레임"] = p_mean
R["train_cost"]["가정: 프레임당 forward TFLOPs"] = round(fwd_flops / 1e12, 2)
R["train_cost"]["A100 피크 FLOPs (64 x 9일)"] = f"{tot_peak:.2e}"
R["train_cost"]["해석별 MFU 하한"] = out
R["train_cost"]["결론"] = ("48 프레임이 GPU당이면 A100 bf16 피크 대비 약 35% 가 필요하다(체크포인팅 재계산 포함, 평균 토큰 수 가정에 민감). "
                         "높은 편이지만 불가능하지는 않다. 전체 배치가 48 프레임이면 0.6% 라서 9일 학습 규모와 맞지 않는다. "
                         "그래서 부록 B 의 'constant total of 48 frames within each batch' 는 공식 학습 설정(max_img_per_gpu=48)처럼 GPU당 48 로 읽는 것이 "
                         "자연스럽다 (추정, 논문에 명시 없음).")

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("params_summary", "crossover_N_global_att_eq_linear_336x518", "table9_time_fit",
                                     "table9_memory_fit", "memory_model", "memory_budget_from_fit", "train_cost")},
                 ensure_ascii=False, indent=1)[:6000])
