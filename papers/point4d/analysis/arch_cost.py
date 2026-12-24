"""Point4D(arXiv:2609.09145) 계산량·메모리 산술 검산. 모델을 돌리지 않고 공개 설정(configs/*.json, yaml)과 논문 값(해상도 294x518, 청크 48)에서 계산한다.
모든 값은 추정이며 측정이 아니다. 가정은 결과 JSON의 assumptions에 적는다. 결과: analysis/arch_cost_results.json
실행: python3 -I analysis/arch_cost.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = {}

# ---- 가정(공식 코드 설정에서 읽음, 정적 대조) ----
H, W, P = 294, 518, 14            # 논문 부록 B, longtrack.py LongTrackConfig.image_hw, 패치 14
D = 1536                          # DA3-giant(ViT-g) 임베딩 차원, 디코더 d_model = embed_dim
DEC_L, DEC_FF_RATIO = 8, 4.0      # configs/point4d_vitg_3door.yaml decoder_layers, da3_d4rt.py decoder_mlp_ratio
VIT_DEPTH, ALT_START = 40, 13     # da3_giant_backbone.json: vitg(40층), alt_start 13
VIT_FFN = 4096                    # DINOv2-g SwiGLU 은닉(관례값, 공식 코드의 dinov2 설정에서 확인 필요)
CHUNK, OVERLAP = 48, 8
CKPT_BYTES = 5_797_376_562        # HF minsikj/point4d point4d_final.pt (API 크기)
A = {
    "H,W,patch": [H, W, P], "embed_dim": D, "decoder_layers": DEC_L, "decoder_ffn_ratio": DEC_FF_RATIO,
    "vit_depth": VIT_DEPTH, "alt_attention_start_layer": ALT_START, "vit_swiglu_hidden": VIT_FFN,
    "chunk": CHUNK, "overlap": OVERLAP,
    "note": "ViT-g 은닉 4096과 전역 attention 층 수(약 13-14)는 관례·config에서 추정한 값이다. 카메라 토큰·특수 토큰은 무시했다.",
}
R["assumptions"] = A

tok_frame = (H // P) * (W // P)
tok_chunk = tok_frame * CHUNK
R["tokens"] = {"per_frame": tok_frame, "grid": [H // P, W // P], "per_chunk_48": tok_chunk,
               "H_divisible": H % P == 0, "W_divisible": W % P == 0}

# ---- 파라미터 ----
vit_block = 4 * D * D + 3 * D * VIT_FFN
vit = VIT_DEPTH * vit_block
dec_layer = 4 * D * D + 2 * D * int(D * DEC_FF_RATIO)   # 교차 attention(in_proj 3D^2 + out D^2) + FFN
dec = DEC_L * dec_layer
mlps = 3 * (D * 1024 + 1024 * D) + (9 * 9 * 3 * D + D * D)  # src/tgt/cam make_head(1024 은닉) + local_patch_mlp
listed = vit + dec + mlps
ckpt_params_fp32 = CKPT_BYTES / 4
R["params"] = {
    "vit_g_backbone": vit, "decoder_8_layers": dec, "query_mlps": mlps, "sum_listed": listed,
    "checkpoint_bytes": CKPT_BYTES, "checkpoint_params_if_fp32": ckpt_params_fp32,
    "unlisted_remainder_DPT_camera_heads_etc": ckpt_params_fp32 - listed,
    "decoder_share_of_listed_pct": round(100 * (dec + mlps) / listed, 1),
}

# ---- 청크당 인코더 FLOPs ----
lin = 2 * vit * tok_chunk
n_global = (VIT_DEPTH - ALT_START) // 2 + ((VIT_DEPTH - ALT_START) % 2)  # 13층 이후 교대, 대략 14
glob = n_global * 4 * (tok_chunk ** 2) * D
loc = VIT_DEPTH * 4 * CHUNK * (tok_frame ** 2) * D
enc = lin + glob + loc
R["encoder_flops_per_chunk"] = {"linear": lin, "global_attention": glob, "frame_local_attention_upper_bound": loc, "total": enc,
                                "n_global_layers_assumed": n_global}

# ---- 디코더: 질의 하나, 목표 프레임 하나 ----
xattn = DEC_L * 4 * tok_chunk * D
proj_ffn = DEC_L * (2 * D * D + 2 * D * D + 2 * 2 * D * int(D * DEC_FF_RATIO))  # q, out, ffn 2행렬 (K,V는 캐시)
per_decode = xattn + proj_ffn
R["decoder_flops_per_query_target"] = {"cross_attention": xattn, "proj_and_ffn": proj_ffn, "total": per_decode}

# 청크 하나에서 N개 질의를 청크 안 48개 프레임 모두에 디코딩(longtrack.py _build_queries)
def per_chunk_decode(N):
    return N * CHUNK * per_decode


rows = {}
for N in (100, 390, 1000, 5000, H * W):
    d = per_chunk_decode(N)
    rows[str(N)] = {"decode_flops_per_chunk": d, "ratio_to_encoder": round(d / enc, 3)}
R["decode_vs_encoder_per_chunk"] = rows
R["crossover_queries_decoder_equals_encoder"] = round(enc / (CHUNK * per_decode))
R["demo_default_grid_queries_stride20"] = len(range(0, H, 20)) * len(range(0, W, 20))
R["dense_all_pixels"] = H * W

# ---- 메모리(KV 캐시, 코드 정적 읽기) ----
kv_bf16 = DEC_L * 2 * tok_chunk * D * 2
R["decoder_kv_cache_per_chunk"] = {"bytes_bf16": kv_bf16, "GB_bf16": round(kv_bf16 / 1e9, 2), "GB_fp32": round(2 * kv_bf16 / 1e9, 2),
                                   "memory_tensor_GB_bf16": round(tok_chunk * D * 2 / 1e9, 3)}
# longtrack.py: tiled = patch_emb.repeat(1, n_local, 1) -> (1, N*n_local, 1536)
def tiled_gb(N, bytes_per=2):
    return N * CHUNK * D * bytes_per / 1e9


R["longtrack_tiled_patch_emb_GB"] = {str(N): {"bf16": round(tiled_gb(N, 2), 2), "fp32": round(tiled_gb(N, 4), 2)}
                                     for N in (390, 5000, 20000, H * W)}
# 결과 배열 traj (T,N,3) float32 + conf (T,N) 와 queries (N*48, 7) float32
def host_arrays_gb(N, T):
    return (T * N * 3 * 4 + T * N * 4 + N * CHUNK * 7 * 4 + N * CHUNK * 2 * 4) / 1e9


R["host_output_arrays_GB"] = {f"N{N}_T{T}": round(host_arrays_gb(N, T), 2) for N, T in [(5000, 200), (5000, 500), (H * W, 200)]}

# ---- 길이에 따른 비용 ----
def n_chunks(T):
    s = CHUNK - OVERLAP
    return math.ceil((T - CHUNK) / s) + 1 if T > CHUNK else 1


R["scaling_with_frames"] = {str(T): {"chunks": n_chunks(T), "encoder_flops": n_chunks(T) * enc,
                                     "decode_flops_5000_queries": n_chunks(T) * per_chunk_decode(5000)}
                            for T in (150, 200, 300, 500, 1000)}
R["encoder_cost_per_frame_ratio_vs_nonoverlap"] = round(CHUNK / (CHUNK - OVERLAP), 3)

(HERE / "arch_cost_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("tokens", "params", "encoder_flops_per_chunk", "decoder_flops_per_query_target",
                                    "decode_vs_encoder_per_chunk", "crossover_queries_decoder_equals_encoder",
                                    "demo_default_grid_queries_stride20", "decoder_kv_cache_per_chunk",
                                    "longtrack_tiled_patch_emb_GB", "host_output_arrays_GB")}, indent=1))
