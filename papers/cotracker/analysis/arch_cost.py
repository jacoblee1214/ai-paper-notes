"""CoTracker(2) 구조의 파라미터 수, 트랙 수 N에 따른 어텐션 계산량·메모리 근사. 표준 라이브러리만 쓴다.

실행: python3 -I analysis/arch_cost.py   -> analysis/arch_cost_results.json
입력은 공식 코드(`repo/`, facebookresearch/co-tracker main 82e02e8, CoTracker2 경로 `cotracker.py`,
`blocks.py`)의 구조와 논문 §3.1-3.2, 부록 D에서 옮긴 값이다. 모델은 만들지도 실행하지도 않는다.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("arch_cost_results.json")
R = {}

# ----------------------------------------------------------------------------- 1. 파라미터 수
D = 384          # hidden_size (cotracker.py EfficientUpdateFormer, build_cotracker 호출부)
H = 8            # num_heads, Attention 기본 dim_head=48 -> inner 384
MLP = 4 * D
IN_DIM, OUT_DIM = 456, 130
K = 64           # num_virtual_tracks 기본값
LAT = 128        # latent_dim


def lin(i, o, bias=True):
    return i * o + (o if bias else 0)


def conv(i, o, k, bias=True):
    return i * o * k * k + (o if bias else 0)


attn = lin(D, D) + lin(D, 2 * D) + lin(D, D)         # to_q, to_kv, to_out (qkv_bias=True)
mlp = lin(D, MLP) + lin(MLP, D)
attn_block = attn + mlp                              # LayerNorm(elementwise_affine=False): 0
cross_block = attn + mlp + 2 * D                     # norm_context 는 affine LayerNorm(D)

# BasicEncoder(output_dim=128, stride=4), InstanceNorm2d(affine=False): 0
enc = conv(3, 64, 7)


def resblock(i, o, stride):
    p = conv(i, o, 3) + conv(o, o, 3)
    if stride != 1:
        p += conv(i, o, 1)
    return p


enc += resblock(64, 64, 1) + resblock(64, 64, 1)
enc += resblock(64, 96, 2) + resblock(96, 96, 1)
enc += resblock(96, 128, 2) + resblock(128, 128, 1)
enc += resblock(128, 128, 2) + resblock(128, 128, 1)
enc += conv(128 * 3 + 128 // 4, 256, 3) + conv(256, 128, 1)

misc = 2 * LAT + lin(LAT, LAT) + lin(LAT, 1)         # GroupNorm(1,128) affine, track_feat_updater, vis_predictor
heads = lin(IN_DIM, D) + lin(D, OUT_DIM)             # input_transform, flow_head
virtual = K * D                                      # 학습되는 가상 트랙 토큰
cot2_former = 6 * attn_block + 6 * attn_block + 6 * cross_block + 6 * cross_block + heads + virtual
cot1_former = 6 * attn_block + 6 * attn_block + heads  # v1.0: 시간 6 + 공간(전체 자기어텐션) 6
R["params"] = {
    "attn_block": attn_block, "cross_block": cross_block, "feature_cnn": enc, "misc": misc,
    "updateformer_cotracker2 (6 time + 6 virt-self + 6 p2v + 6 v2p)": cot2_former,
    "updateformer_cotracker_v1 (6 time + 6 space self)": cot1_former,
    "total_cotracker2_M": round((enc + misc + cot2_former) / 1e6, 2),
    "total_cotracker_v1_M": round((enc + misc + cot1_former) / 1e6, 2),
}


# ----------------------------------------------------------------------------- 1b. 체크포인트 파일 크기와 대조 (HTTP HEAD 의 content-length, 파일은 받지 않음)
pos_emb_buf = (384 // 4) * (512 // 4) * IN_DIM       # CoTracker2 register_buffer("pos_emb"), 기본 persistent
time_emb_buf = 8 * IN_DIM                            # register_buffer("time_emb")
v2_floats = enc + misc + cot2_former + pos_emb_buf + time_emb_buf
v1_floats = enc + misc + cot1_former
R["checkpoint_size_check"] = {
    "cotracker2.pth actual bytes (HF, 2026-12-04)": 204396415,
    "cotracker2.pth predicted bytes (4 x (params + pos_emb + time_emb buffers))": 4 * v2_floats,
    "ratio actual/predicted (v2)": round(204396415 / (4 * v2_floats), 4),
    "cotracker_stride_4_wind_8.pth actual bytes (dl.fbaipublicfiles, v1)": 96660885,
    "predicted bytes v1 (4 x params)": 4 * v1_floats,
    "ratio actual/predicted (v1)": round(96660885 / (4 * v1_floats), 4),
    "pos_emb buffer floats": pos_emb_buf,
    "note": "파일 크기가 구조 계산의 파라미터 수와 0.1% 안에서 맞는다. 버퍼를 빼면(v2) 약 12% 어긋난다.",
}

# ----------------------------------------------------------------------------- 2. 토큰 차원 검산
S_levels, delta = 4, 3
R["token_dims"] = {
    "corr_dim (2*3+1)^2*4 = 196 (논문 §3.1)": (2 * delta + 1) ** 2 * S_levels,
    "flow_emb: 2 + 2*64 = 130": 2 + 2 * 64,
    "input_dim = 130 + 196 + 128 + 2 (mask, vis)": 130 + 196 + 128 + 2,
    "코드 input_dim": IN_DIM,
}

# ----------------------------------------------------------------------------- 3. 창 수
def n_windows_paper(Tp, T=8):
    return math.ceil(2 * Tp / T - 1)


def n_windows_code(Tp, S=8):
    step = S // 2
    return (Tp - S + step - 1) // step + 1


R["windows"] = {str(Tp): {"paper J=ceil(2T'/T-1)": n_windows_paper(Tp), "code": n_windows_code(Tp)}
                for Tp in (24, 56, 100, 300)}

# ----------------------------------------------------------------------------- 4. N에 따른 계산량 (창 1개, 반복 1회, T=8)
T = 8
HW0 = (384 // 4) * (512 // 4)           # 96x128 = 12,288 특징 위치 (stride 4, 384x512)
pyr = 1 + 1 / 4 + 1 / 16 + 1 / 64
d2 = D * D


def macs_per_iter(N, proxy):
    """한 창, 반복 1회에서 트랜스포머 6층(+상관 볼륨)의 곱셈-덧셈 수."""
    if proxy:
        lin_pt = 6 * (12 + 10 + 2) * d2 * T * N                 # 시간 12 + p2v 10 + v2p의 kv 2 (점당 토큰당)
        lin_vt = 6 * (12 + 10) * d2 * T * K                     # 가상 토큰: 자기어텐션 블록 12, v2p q·out·mlp 10
        att = 6 * T * (2 * N * K * D * 2 + 2 * K * K * D)       # p2v, v2p 의 QK+AV 와 가상 자기어텐션
        att_time = 6 * N * 2 * T * T * D
    else:
        lin_pt = 6 * (12 + 12) * d2 * T * N
        lin_vt = 0
        att = 6 * T * 2 * N * N * D
        att_time = 6 * N * 2 * T * T * D
    corr = N * T * LAT * HW0 * pyr
    return dict(linear=lin_pt + lin_vt, attention=att + att_time, corr=corr,
                total=lin_pt + lin_vt + att + att_time + corr)


Ns = [1, 90, 1000, 2154, 4641, 9409, 10000, 69169]
tab = {}
for N in Ns:
    a = macs_per_iter(N, proxy=False)
    b = macs_per_iter(N, proxy=True)
    tab[str(N)] = {
        "full_GMAC": round(a["total"] / 1e9, 1), "proxy_GMAC": round(b["total"] / 1e9, 1),
        "full/proxy": round(a["total"] / b["total"], 2),
        "full_attention_share": round(a["attention"] / a["total"], 3),
        "proxy_attention_share": round(b["attention"] / b["total"], 3),
        "proxy_corr_share": round(b["corr"] / b["total"], 3),
    }
R["macs_per_window_iter"] = tab
# 점당·토큰당 비교: 선형 24*D^2 (시간 12 + 공간 12), 전체 자기어텐션 2*N*D -> 같아지는 N = 12*D
R["crossover_N_full_attention_equals_linear"] = 12 * D

# ----------------------------------------------------------------------------- 5. 메모리 근사 (80 GB, fp32, 배치 1)
GB = 1e9


def mem_bytes(N, proxy, fused_attention=False):
    corr = T * N * HW0 * pyr * 4 + T * N * HW0 * 4          # 피라미드 + 레벨0 나눗셈 임시본
    tok = N * T * (IN_DIM + D + 3 * D + 2 * MLP) * 4        # 입력·x·qkv·MLP 은닉 (수 개 동시 생존한다고 본 거친 값)
    if proxy:
        att = 2 * 2 * T * H * N * K * 4                      # p2v, v2p 의 (유사도, softmax) 두 벌
    elif fused_attention:
        att = 0
    else:
        att = 2 * T * H * N * N * 4                          # 명시적 sim + softmax 두 벌
    return corr + tok + att, dict(corr=corr, tokens=tok, attention=att)


def max_n(proxy, fused=False, budget=80 * GB):
    lo, hi = 1, 10 ** 7
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mem_bytes(mid, proxy, fused)[0] <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


R["memory_model_80GB"] = {
    "assumptions": "fp32, B=1, T=8, 384x512 stride 4 (HW=12,288), 상관 볼륨 N x HW 를 4 레벨 모두 저장, "
                   "CoTracker2 `Attention`은 sim 과 softmax 결과를 명시적으로 만든다(blocks.py). 활성값은 거친 값.",
    "N=9409 full-attention GB": round(mem_bytes(9409, False)[0] / GB, 1),
    "N=69169 proxy GB": round(mem_bytes(69169, True)[0] / GB, 1),
    "N=69169 proxy breakdown GB": {k: round(v / GB, 1) for k, v in mem_bytes(69169, True)[1].items()},
    "max N full attention (explicit sim)": max_n(False),
    "max N full attention (fused/flash, 어텐션 메모리 0)": max_n(False, fused=True),
    "max N proxy K=64": max_n(True),
    "per-track MB proxy": round(mem_bytes(10 ** 4, True)[0] / 10 ** 4 / 1e6, 3),
    "paper Table 6 max tracks": {"0 proxies": 9409, "proxies": 69169, "ratio": round(69169 / 9409, 2)},
    "grid sides": {"97^2": 97 ** 2, "263^2": 263 ** 2, "265^2 (README)": 265 ** 2},
}
R["table6_time_ratio"] = {"207.3/27.9": round(207.3 / 27.9, 2), "207.3/26.8": round(207.3 / 26.8, 2),
                          "207.3/30.1": round(207.3 / 30.1, 2)}

# ----------------------------------------------------------------------------- 6. 한 질의의 비용 (TAP-Vid 평가 방식)
# 평가는 질의 점마다 따로 돌리고(single_point=True) 지원 점 25(전역 5x5) + 64(국소 8x8)를 붙인다.
N_eval = 1 + 25 + 64
R["eval_cost_per_query"] = {
    "tracks per forward": N_eval,
    "GMAC per window-iter (proxy)": round(macs_per_iter(N_eval, True)["total"] / 1e9, 2),
    "overhead vs N=1 per target point": N_eval,
    "windows for 100 frames x iters(6) x forward+backward(strided: x2)": n_windows_code(100) * 6,
}
tot = macs_per_iter(N_eval, True)["total"] * n_windows_code(100) * 6
R["eval_cost_per_query"]["TMAC per query on a 100-frame DAVIS video (first, 6 iters)"] = round(tot / 1e12, 2)


# ----------------------------------------------------------------------------- 7. 표 6 시간 열의 시나리오 (가정: 50프레임 영상, 384x512, M=6)
# 논문은 표 6의 영상 길이와 N을 적지 않았다. 부록 B 그림 10이 50프레임 영상을 쓰므로 그 길이를 가정해 본다.
w50 = n_windows_code(50) * 6
sc = {}
for label, N, proxy, secs in (("proxy N=69169 (27.9 s)", 69169, True, 27.9), ("full N=9409 (207.3 s)", 9409, False, 207.3)):
    pflop = 2 * macs_per_iter(N, proxy)["total"] * w50 / 1e15
    sc[label] = {"PFLOP": round(pflop, 3), "effective TFLOP/s": round(pflop * 1e3 / secs, 1)}
sc["window-iterations"] = w50
sc["proxy N=9409 PFLOP (같은 N 비교)"] = round(2 * macs_per_iter(9409, True)["total"] * w50 / 1e15, 3)
R["table6_time_scenario_50frames"] = sc

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R, ensure_ascii=False, indent=1))
