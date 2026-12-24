"""OVGGT(arXiv:2603.05959) 'O(1)' 주장의 산술 검산: KV 캐시 크기와 어텐션 MAC 을 프레임 수 T 의 함수로 다시 계산한다.

실행: python3 -I analysis/cache_cost.py  -> analysis/cache_cost_results.json
입력: 논문 3.1절·4절·부록 C 의 수치와 공식 코드(VAISR/OVGGT 커밋 43304e4)의 기본값. 코드를 import 하거나 실행하지 않았다.
가정(추정): K, V 는 bf16(2바이트), 헤드 합 폭 1024, 해상도 518x392(M=1041 토큰/프레임), 전역 어텐션 24개 층.
식에 넣지 않은 것: DPT 헤드, 소프트맥스, RoPE, 퇴출 점수 계산(코사인 다양성, top-k, gather) 비용.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("cache_cost_results.json")
R = {}

D = 1024            # 헤드 합 폭 (16 헤드 x 64)
L = 24              # 전역 어텐션(=캐시를 가진) 층 수
BYTES = 2           # bf16 가정
M = 1 + 4 + (518 // 14) * (392 // 14)   # 1041 = 카메라 1 + 레지스터 4 + 패치 37x28
NP = M - 5
GB = 1e9

R["constants"] = {"M_tokens_per_frame": M, "Np_patches": NP, "D": D, "L_global_layers": L, "bytes": BYTES}

# ---------------------------------------------------------------- 1. KV 캐시 바이트
per_token_per_layer = 2 * D * BYTES                      # K 와 V
per_frame_full = L * M * per_token_per_layer             # StreamVGGT 가 프레임마다 더하는 바이트
R["kv_cache"] = {
    "bytes_per_token_per_layer": per_token_per_layer,
    "StreamVGGT_MB_per_frame": round(per_frame_full / 1e6, 1),
    "StreamVGGT_tokens_per_layer_at_100_frames": 100 * M,
    "StreamVGGT_GB_at_100_frames": round(100 * per_frame_full / GB, 2),
    "paper_claim_100_frames_GB": "~10 GB (3.1절), 토큰 > 10^5 / 층",
}
for T in (10, 50, 100, 200, 500, 1000, 10000):
    R["kv_cache"][f"StreamVGGT_GB_T={T}"] = round(T * per_frame_full / GB, 1)

# OVGGT: B 는 24개 층 예산의 '합'이다(3.2절 B = sum_l B^(l), 코드 aggregator._calculate_dynamic_budgets 가 total_budget 을 층 비율로 나눔)
ov = {}
for B in (100_000, 200_000, 400_000, 500_000, 750_000, 1_000_000):
    per_layer = B / L
    ov[str(B)] = {"cache_GB": round(B * per_token_per_layer / GB, 3), "avg_tokens_per_layer": round(per_layer),
                  "avg_frames_equiv_per_layer": round(per_layer / M, 2),
                  "frames_until_full": round(B / (L * M), 2)}
R["ovggt_cache_by_budget_B_total_over_layers"] = ov
R["paper_claims_to_check"] = {
    "B=200K 'occupying approximately 10 GB'": "산술로 0.82 GB. 10 GB 는 전체 예약 VRAM(그림 6: 할당 약 8.4, 예약 약 10)이고 캐시가 아니다.",
    "B=400K 'only ~1 GB overhead relative to default'": f"산술 +{round(200_000 * per_token_per_layer / GB, 2)} GB (일치)",
    "fits within 12 GB VRAM": "일치(그림 6 예약 약 10 GB)",
}

# 보호 토큰 (식 9): |P| <= M + Kmax * ceil(eta * Np), 층마다 같은 수
eta, kmax = 0.05, 3
P_paper = M + kmax * math.ceil(eta * NP)
P_code = M + kmax * int(M * eta)          # 코드: anchor_chunk = int(tokens_per_frame * keep_ratio) (특수 토큰 5개 포함)
B = 200_000
avg_layer = B / L
R["anchors"] = {"P_paper_eq9": P_paper, "P_code": P_code, "ceil_eta_Np": math.ceil(eta * NP), "int_M_eta": int(M * eta),
                "share_of_avg_layer_budget_200K_%": round(P_paper / avg_layer * 100, 1),
                "share_of_avg_layer_budget_100K_%": round(P_paper / (100_000 / L) * 100, 1),
                "share_of_total_200K_%": round(P_paper * L / B * 100, 1),
                "layer_proportion_below_which_layer_keeps_only_anchors_200K_%": round(P_paper / B * 100, 2),
                "uniform_layer_proportion_%": round(100 / L, 2),
                "note": "코드는 층 예산 <= 보호 토큰 수이면 앵커만 남긴다(attention.eviction). 층 비율이 0.6% 미만인 층이 있는지는 last_scores 값이 필요해 확인하지 못했다(워크스테이션 R)."}

# ---------------------------------------------------------------- 2. 어텐션 MAC 과 선형층 MAC
lin_per_token_per_block = 12 * D * D                  # qkv 3d^2 + proj d^2 + MLP 8d^2
lin_macs = 72 * M * lin_per_token_per_block           # DINO 24 + 프레임 24 + 전역 24 블록
frame_att_macs = 2 * 24 * 2 * M * M * D               # DINO 와 프레임 어텐션 (QK, AV)
fixed = lin_macs + frame_att_macs


def glob_att(ctx):
    """프레임 하나가 24개 전역 층에서 ctx 개 키와 하는 어텐션 MAC (QK + AV)."""
    return L * 2 * M * ctx * D


def stream_ctx(T):
    return T * M                                     # 현재 프레임 포함 전부


def ovggt_ctx(T, B=200_000):
    return min(T * M, B / L)                         # 코드: 연결 뒤에 퇴출하고 그 결과로 어텐션 (현재 프레임 토큰도 퇴출 대상)


R["macs"] = {"linear_GMAC_per_frame": round(lin_macs / 1e9, 1), "frame_and_dino_attention_GMAC_per_frame": round(frame_att_macs / 1e9, 1),
             "fixed_GMAC_per_frame": round(fixed / 1e9, 1), "global_attn_GMAC_per_cached_frame_StreamVGGT": round(glob_att(M) / 1e9, 1)}
cross = fixed / glob_att(M)
R["macs"]["crossover_T_global_attn_equals_fixed"] = round(cross, 1)
rows = {}
for T in (1, 8, 10, 20, 50, 100, 200, 500, 1000, 10000):
    sv = glob_att(stream_ctx(T))
    o2 = glob_att(ovggt_ctx(T, 200_000))
    o4 = glob_att(ovggt_ctx(T, 400_000))
    rows[T] = {"StreamVGGT_global_attn_GMAC": round(sv / 1e9, 1), "OVGGT200K_global_attn_GMAC": round(o2 / 1e9, 1),
               "OVGGT400K_global_attn_GMAC": round(o4 / 1e9, 1),
               "StreamVGGT_total_GMAC": round((sv + fixed) / 1e9, 1), "OVGGT200K_total_GMAC": round((o2 + fixed) / 1e9, 1),
               "attn_ratio": round(sv / o2, 1), "total_ratio": round((sv + fixed) / (o2 + fixed), 2)}
R["macs_by_T"] = rows
R["macs"]["OVGGT200K_steady_global_attn_GMAC"] = round(glob_att(200_000 / L) / 1e9, 1)
R["macs"]["OVGGT200K_global_attn_share_of_per_frame_%"] = round(glob_att(200_000 / L) / (glob_att(200_000 / L) + fixed) * 100, 1)

# ---------------------------------------------------------------- 3. 측정과의 대조 (그림 1, 6의 값을 그래프에서 읽음)
# 두 점(StreamVGGT T=10 에서 약 18.3 FPS, T=200 에서 3.65 FPS) 으로 t = t0 + c * G(T) 를 적합하고 OVGGT 의 상수 구간 시간을 예측한다.
fps_sv10, fps_sv200 = 18.3, 3.65
t10, t200 = 1 / fps_sv10, 1 / fps_sv200
G10, G200 = glob_att(stream_ctx(10)), glob_att(stream_ctx(200))
c = (t200 - t10) / (G200 - G10)
t0 = t10 - c * G10
pred_ov = t0 + c * glob_att(200_000 / L)
meas_ov = {"FPS_at_200(그림 1)": 14.20, "FPS_at_1000(그림 6 읽기)": 13.7}
R["timing_check"] = {
    "inputs": {"StreamVGGT FPS T=10 (그림 6 읽기, +-0.5)": fps_sv10, "StreamVGGT FPS T=200 (그림 1)": fps_sv200},
    "c_s_per_GMAC": round(c * 1e9, 5), "implied_effective_TFLOPs_attention": round(2 / c / 1e12, 1),
    "t0_s_nonattention_per_frame": round(t0, 4),
    "predicted_OVGGT_step_s": round(pred_ov, 4), "predicted_OVGGT_FPS": round(1 / pred_ov, 1),
    "measured_OVGGT_FPS": meas_ov,
    "implied_extra_overhead_ms_per_frame": [round((1 / f - pred_ov) * 1000, 1) for f in (14.20, 13.7)],
    "predicted_speedup_at_T200_arith": round((glob_att(stream_ctx(200)) + fixed) / (glob_att(200_000 / L) + fixed), 2),
    "measured_speedup_at_T200_FPS_ratio": round(14.20 / 3.65, 2),
    "note": "그래프 읽기 오차(+-0.5 FPS)에 민감한 추정이다. 의미: 산술 기대 속도비(어텐션과 선형층만)는 측정 속도비의 약 2배이고, 차이는 DPT 헤드·퇴출 연산·기타 상수 비용이다.",
}
# 민감도: T=10 의 FPS 를 17.5/19 로 바꿨을 때 예측 FPS
sens = {}
for f10 in (17.5, 18.3, 19.0):
    tt10 = 1 / f10
    cc = (t200 - tt10) / (G200 - G10)
    tt0 = tt10 - cc * G10
    sens[str(f10)] = round(1 / (tt0 + cc * glob_att(200_000 / L)), 1)
R["timing_check"]["predicted_OVGGT_FPS_if_StreamVGGT_T10_FPS"] = sens

# VRAM: 기저 + 캐시 모형. StreamVGGT 할당 VRAM(그림 6): T=10 약 8.0 GB
base = 8.0 - 10 * per_frame_full / GB
R["vram_check"] = {"StreamVGGT_alloc_T10_GB(그림 6 읽기)": 8.0, "implied_base_GB(가중치, 활성값 등)": round(base, 2),
                   "predicted_StreamVGGT_alloc_T200_GB": round(base + 200 * per_frame_full / GB, 1), "paper_OOM_marker_T200_GB": ">29.7",
                   "OVGGT_predicted_alloc_GB(base + 0.82)": round(base + 200_000 * per_token_per_layer / GB, 2), "OVGGT_alloc_flat_GB(그림 6 읽기)": 8.4,
                   "OVGGT_cache_share_of_alloc_%": round(200_000 * per_token_per_layer / GB / 8.4 * 100, 1),
                   "T_where_StreamVGGT_alloc_hits_29.7GB": round((29.7 - base) / (per_frame_full / GB), 0),
                   "note": "선형 모형이 그림 6 의 OOM 지점(>29.7 GB)보다 약 2 GB 낮다. 연결(cat) 임시 사본과 카메라 헤드 캐시 등을 넣지 않았다."}

# ---------------------------------------------------------------- 4. '상수가 아닌 것'
H, W = 392, 518
px = H * W
res_bytes = px * (3 + 1 + 1 + 1) * 4 + 9 * 4          # pts3d(3), conf, depth, depth_conf float32 가정 + 자세 9
img_bytes = 3 * px * 4                                  # 입력 프레임 사본 (processed_frames)
R["not_constant"] = {
    "host_RAM_per_frame_MB_if_cache_results(코드 기본 True, fp32 가정)": round((res_bytes + img_bytes) / 1e6, 2),
    "host_RAM_GB_at_1000_frames": round(1000 * (res_bytes + img_bytes) / GB, 1),
    "host_RAM_GB_at_10000_frames": round(10000 * (res_bytes + img_bytes) / GB, 1),
    "camera_head_cache_StreamVGGT_MB_at_10000_frames(토큰 1개/프레임, 폭 2048, 4층, bf16, 반복 공유 가정)": round(10000 * 1 * 4 * 2 * 2048 * BYTES / 1e6, 0),
    "ramp_frames_until_cache_full(B=200K)": round(200_000 / (L * M), 1),
    "per_step_global_attn_context_tokens_after_ramp": round(200_000 / L),
    "note": "코드의 inference(cache_results=True)가 프레임마다 결과와 입력을 CPU 에 쌓는다(frame_writer 로 바꿀 수 있음). 장기 실행의 호스트 메모리는 O(T)다. 값은 dtype·해상도 가정에 따른 추정이다.",
}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: R[k] for k in ("kv_cache", "ovggt_cache_by_budget_B_total_over_layers", "anchors", "macs", "timing_check", "vram_check", "not_constant")}, ensure_ascii=False, indent=1))
