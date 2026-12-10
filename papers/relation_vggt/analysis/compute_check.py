"""RelationVGGT 계산량·파라미터 산술. 모델 구성, 추론, 가중치 로드 없음(식과 공개 config 값만).

입력: repo/configs/relationvggt.yaml 의 값(하드코딩, 커밋 1e0cdd0), Pi3X 구조(repo/src/panst3r/model/pi3/models/pi3x.py: DINOv2-L reg + 36 블록 d=1024),
      README의 체크포인트 파일 크기 208,177,067 B, 논문 부록 B.2의 26 ms (L40S).
출력: compute_check_results.json
가정 표시: DPT 머리 구조는 VGGT식 표준 DPT로 가정(공식 코드의 DPTHead 본문은 읽지 않음), L40S 최대 BF16 밀집 연산은 제조사 사양 기억값(362 TFLOPS)이다.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "compute_check_results.json"
R = {}

d, heads, ff = 384, 6, 1536
depth, mixer_layers = 12, 3
in_dim = 3072
patch = 14
H, W = 336, 518                   # configs test_options.resolution [518, 336] -> [W, H]
P = (H // patch) * (W // patch)   # 24 x 37 = 888
R["tokens_per_view_P"] = P
R["paper_resolution_512x388_patch_grid"] = [512 / patch, 388 / patch]   # 정수가 아님

# ---- 학습 파라미터 ----
blk = 4 * d * d + 2 * d * ff                         # 어텐션 q,k,v,o + MLP (편향·정규화 제외)
sa_blocks = depth // 2
ca_blocks = depth // 2
decoder = (sa_blocks + ca_blocks) * blk
mixer = in_dim * d + mixer_layers * (4 * d * d + 2 * d * 4 * d)
# DPT(VGGT식): features=384, out_channels [96,192,384,384], output_dim 1024
feat, oc, odim = 384, [96, 192, 384, 384], 1024
proj = d * sum(oc)
resize = oc[0] * oc[0] * 16 + oc[1] * oc[1] * 4 + oc[3] * oc[3] * 9
layer_rn = 9 * feat * sum(oc)
rcu = 2 * 9 * feat * feat
refine = 3 * (2 * rcu + feat * feat) + (rcu + feat * feat)
out1 = 9 * feat * (feat // 2)
out2 = 9 * (feat // 2) * 32 + 32 * odim
dpt = proj + resize + layer_rn + refine + out1 + out2
total = decoder + mixer + dpt
ckpt_bytes = 208_177_067
R["params"] = {
    "relation_decoder_12_blocks_(6CA+6SA)": decoder, "input_mixer_3_blocks": mixer, "dpt_head_assumed": dpt, "total_estimate": total,
    "checkpoint_bytes": ckpt_bytes, "checkpoint_bytes_div4_fp32": ckpt_bytes / 4,
    "estimate_over_checkpoint": round(total / (ckpt_bytes / 4), 4),
    "ViT_S_12_layers_reference": 12 * (4 * 384 * 384 + 2 * 384 * 1536),
    "readme_trainable_params": 52e6,
}

# ---- 순전파 FLOPs (곱셈-덧셈 = 2 FLOPs), 시점 수 N=8(기준 1 + 대상 7, eval_benchmark.py) ----
def fl(N):
    L = N * P
    sa = 2 * L * (4 * d * d + 2 * d * ff) + 4 * L * L * d                      # 전역 자기어텐션 블록
    ca = 2 * (L * 2 * d * d + P * 2 * d * d + L * 8 * d * d) + 4 * L * P * d   # q,o: L, kv: P(기준 시점), MLP: L
    dec = sa_blocks * sa + ca_blocks * ca
    mix = 2 * L * in_dim * d + mixer_layers * (2 * L * (4 * d * d + 8 * d * d) + 4 * N * P * P * d)
    # DPT: 해상도 단계별 위치 수 (patch 격자의 0.5x, 1x, 2x, 4x), 3x3 합성곱이 지배
    pos = {"0.5x": (H // patch // 2) * (W // patch // 2), "1x": P, "2x": 4 * P, "4x": 16 * P}
    rcu_pos = pos["0.5x"] * 1 + pos["1x"] * 2 + pos["2x"] * 2 + pos["4x"] * 2
    dpt_f = N * (rcu_pos * 2 * rcu)                       # RCU당 합성곱 2개, 위치당 2*9*384*384
    dpt_f += N * pos["4x"] * 2 * out1 + N * (H * W) * 2 * (32 * odim)       # 출력 합성곱, 전해상도 1x1 (odim=1024)
    # Pi3X 줄기(동결): DINOv2-L(24층 d=1024) + 36 블록 d=1024 (프레임/전역 교대)
    D = 1024
    dino = 24 * (2 * L * 12 * D * D + 4 * N * P * P * D)
    dec36_lin = 36 * 2 * L * 12 * D * D
    dec36_att = 18 * 4 * N * P * P * D + 18 * 4 * L * L * D
    dino_sep = dino   # rfvggt.py: dino_encoder는 별도 DINOv2-L reg를 한 번 더 통과(Pi3X 내부 DINOv2와 별개)
    return {"N": N, "L_tokens": L, "relation_decoder_TF": dec / 1e12, "input_mixer_TF": mix / 1e12, "dpt_head_TF_assumed": dpt_f / 1e12,
            "head_side_total_TF": (dec + mix + dpt_f) / 1e12, "pi3x_dino_TF": dino / 1e12, "pi3x_decoder36_TF": (dec36_lin + dec36_att) / 1e12,
            "pi3x_trunk_TF": (dino + dec36_lin + dec36_att) / 1e12, "separate_dinov2_L_TF": dino_sep / 1e12,
            "frozen_backbones_TF": (dino + dec36_lin + dec36_att + dino_sep) / 1e12,
            "all_TF": (dec + mix + dpt_f + dino + dec36_lin + dec36_att + dino_sep) / 1e12}
R["flops"] = {f"N{N}": fl(N) for N in (2, 4, 8)}

# ---- 26 ms 검산 ----
PEAK = 362.0     # TFLOPS, L40S BF16 밀집(기억값)
t = {}
for N in (2, 4, 8):
    f = R["flops"][f"N{N}"]
    for name, key in [("head_side", "head_side_total_TF"), ("all", "all_TF")]:
        tf = f[key]
        t[f"N{N}_{name}"] = {"TFLOP": round(tf, 2), "ms_at_100pct_peak": round(tf / PEAK * 1e3, 1),
                              "ms_at_50pct": round(tf / (0.5 * PEAK) * 1e3, 1), "implied_util_if_26ms": round(tf / 0.026 / PEAK, 2)}
R["time_check_26ms"] = t
R["note"] = "시점 수 N=8은 공개 평가 코드(기준 1 + 대상 7)의 값이다. 논문 부록 B.2는 시점 수와 줄기 포함 여부를 적지 않았다."
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(R, ensure_ascii=False, indent=1))
