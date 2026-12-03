"""Mamba-2 / SSD 수치 검산과 산술. 결과는 results.json. CPU 한 스레드, 수 초, 메모리 < 1 GB. 학습·가중치 없음.

1. 세 알고리즘 오차(float64, float32), 청크 크기별
2. 구간합(segsum) 두 방식의 float32 오차 (원문 Listing 1의 누적합 차 대 안정한 구간합)
3. 반분리 랭크
4. 파라미터: 모델 크기 이름 대비, 원문 Table 4·5의 파라미터 칸 재계산
5. FLOPs: SSD 청크 알고리즘 대 재귀 대 2차 형태, 2차 형태와 교차하는 길이, 2.7B 블록에서 SSD가 차지하는 몫
6. 추론 상태 메모리: N = 16/64/128/256, KV 캐시와의 교차 길이, 하이브리드
"""
import json
import math
import os

import torch
import torch.nn.functional as F

import minimal_impl as mi

torch.set_num_threads(1)
R = {}


def rnd(b, T, H, P, N, dtype, seed=0, hb=1, hc=1):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64).to(dtype)
    dt = F.softplus(torch.randn(b, T, H, generator=g, dtype=torch.float64) - 3)  # Δ 약 0.01-0.2
    A = -torch.empty(H, dtype=torch.float64).uniform_(1, 16, generator=g)
    return r(b, T, H, P), (dt * A).to(dtype), r(b, T, hb, N), r(b, T, hc, N)


# 1. 오차 -------------------------------------------------------------------------------------------
err = {}
for dtype in (torch.float64, torch.float32):
    X, loga, B, C = rnd(2, 512, 4, 16, 16, dtype)
    y0, h0 = mi.ssd_linear(X, loga, B, C)
    y1, h1 = mi.ssd_quadratic(X, loga, B, C)
    scale = float(y0.abs().max())
    row = {"quadratic_vs_linear_max_abs": float((y0 - y1).abs().max()), "scale": scale}
    for Q in (16, 64, 128, 256, 512):
        y2, h2 = mi.ssd_chunked(X, loga, B, C, chunk=Q)
        row[f"chunked{Q}_vs_linear_max_abs"] = float((y0 - y2).abs().max())
        row[f"chunked{Q}_final_state_max_abs"] = float((h0 - h2).abs().max())
    err[str(dtype).replace("torch.", "")] = row
R["agreement_B2_T512_H4_P16_N16"] = err

# 2. 구간합 두 방식의 float32 오차 -----------------------------------------------------------------------
seg = {}
for amag, name in ((1.0, "dt*A in [0, -2] 정도(초기값 범위)"), (4.0, "더 강한 감쇠")):
    for Q in (64, 256):
        torch.manual_seed(0)
        T = 512
        X, loga, B, C = rnd(1, T, 4, 16, 16, torch.float64, seed=1)
        loga = loga * amag
        ref, _ = mi.ssd_chunked(X, loga, B, C, chunk=Q)
        out = {}
        for nm, naive in (("stable", False), ("naive_cumsum_diff", True)):
            y, _ = mi.ssd_chunked(X.float(), loga.float(), B.float(), C.float(), chunk=Q, naive_segsum=naive)
            out[nm] = float((y.double() - ref).abs().max() / ref.abs().max())
        out["max_abs_loga"] = float(loga.abs().max())
        out["max_chunk_cumsum_abs"] = float(loga.reshape(1, T // Q, Q, 4).sum(2).abs().max())
        seg[f"amag{amag}_Q{Q}"] = out
R["segsum_float32_relative_error_vs_float64"] = seg

# 3. 반분리 랭크 ----------------------------------------------------------------------------------------
rk = {}
for N in (1, 4, 16):
    _, loga, B, C = rnd(1, 48, 1, 1, N, torch.float64, seed=N)
    loga = loga * 0.01  # 감쇠를 약하게(강하면 특이값이 수치 랭크 임계 아래로 내려간다)
    M = mi.ssd_matrix(loga, B, C)[0, 0]
    rk[f"N={N}"] = {"semiseparable_order": mi.semiseparable_order(M), "L_order": mi.semiseparable_order(mi.semiseparable_mask(loga)[0, 0])}
R["ranks_T48"] = rk

# 4. 파라미터 -------------------------------------------------------------------------------------------
# 이름 대비: HF state-spaces/mamba2-*의 config.json(작은 JSON, 가중치 아님)에서 (n_layer, d_model), 어휘 50277을 16의 배수로 50288
SIZES = {"130M": (24, 768), "370M": (48, 1024), "780M": (48, 1536), "1.3B": (48, 2048), "2.7B": (64, 2560)}
V = 50288
names = {"130M": 130e6, "370M": 370e6, "780M": 780e6, "1.3B": 1.3e9, "2.7B": 2.7e9}
sz = {}
for k, (nl, d) in SIZES.items():
    row = {"n_layer": nl, "d_model": d}
    for N in (16, 64, 128):
        p = mi.mamba2_lm_params(V, d, nl, N=N, P=64)
        row[f"params_N{N}"] = p
        row[f"ratio_to_name_N{N}"] = round(p / names[k], 3)
    blk = mi.mamba2_block_params(d, N=128, P=64)
    row["block_N128"] = blk
    row["linear_share_N128"] = round((blk["in_proj"] + blk["out_proj"]) / blk["total"], 4)
    row["mamba1_params_N16"] = V * d + nl * (mi.mamba1_block_params(d)["total"] + d) + d
    sz[k] = row
R["param_counts_by_size"] = sz

# 하이브리드(mamba2attn-2.7b config: 6개 attention 층, num_heads 30, head_dim 128, d_model 2560). 파라미터가 같다는 §9.2.3 서술 확인
d, nl = 2560, 64
attn_inner = 30 * 128
attn_layer = d * attn_inner * 3 + attn_inner * d + 0  # qkv + out (bias 없음)
ssd = mi.mamba2_block_params(d, N=128, P=64)["total"]
hyb = mi.mamba2_lm_params(V, d, nl, N=128, P=64) - 6 * ssd + 6 * attn_layer
R["hybrid_2.7B"] = {"attn_layer_params": attn_layer, "ssd_layer_params": ssd, "pure_params": mi.mamba2_lm_params(V, d, nl, N=128, P=64),
                    "hybrid_params": hyb, "hybrid_over_pure": round(hyb / mi.mamba2_lm_params(V, d, nl, N=128, P=64), 4),
                    "kv_elems_per_token_hybrid": 6 * 2 * attn_inner, "note": "attention 층 폭은 HF config.json(mamba2attn-2.7b)의 num_heads 30 x head_dim 128, 원문에는 없는 값"}

# 원문 Table 4·5의 파라미터 칸(GPT-2 어휘 50257 또는 8의 배수 50264, 50304)
def lm(vocab, d, nl, **kw):
    return mi.mamba2_lm_params(vocab, d, nl, **kw)

t4 = {}
for v in (50257, 50264, 50304):
    t4[f"vocab{v}"] = {"mamba1_N16_24layers_d768": (v * 768 + 24 * (mi.mamba1_block_params(768)["total"] + 768) + 768) / 1e6,
                       "mamba2_N64_P64_24layers_d768": lm(v, 768, 24, N=64, P=64) / 1e6}
t4["paper"] = {"mamba1": 129.3, "mamba2_parallel_with_norm": 126.5, "mamba2_parallel_no_norm": 126.5, "mamba1_with_norm": 129.3}
R["table4_params_M"] = t4


def t5(d, H, rows, vocab):
    out = {}
    for name, hx, hb, hc, nl in rows:
        out[name] = round(lm(vocab, d, nl, N=64, P=64, hx=hx, hb=hb, hc=hc) / 1e6, 2)
    return out


rows125 = [("MIS", 24, 1, 1, 24), ("MCS", 1, 1, 24, 24), ("MES", 1, 24, 1, 24), ("MHS", 24, 24, 24, 15), ("MSS", 1, 1, 1, 36)]
paper125 = {"MIS": 126.5, "MCS": 126.5, "MES": 126.5, "MHS": 127.6, "MSS": 129.6}
rows360_as_printed = [("MIS", 32, 1, 1, 48), ("MCS", 1, 1, 32, 48), ("MES", 1, 32, 1, 48), ("MHS", 1, 1, 1, 70), ("MSS", 32, 32, 32, 29)]
rows360_swapped = [("MIS", 32, 1, 1, 48), ("MCS", 1, 1, 32, 48), ("MES", 1, 32, 1, 48), ("MHS", 32, 32, 32, 29), ("MSS", 1, 1, 1, 70)]
paper360 = {"MIS": 361.8, "MCS": 361.8, "MES": 361.8, "MHS": 361.3, "MSS": 357.3}
T5 = {"paper_125M": paper125, "paper_360M": paper360}
for v in (50257, 50304):
    T5[f"125M_vocab{v}"] = t5(768, 24, rows125, v)
    T5[f"360M_as_printed_vocab{v}"] = t5(1024, 32, rows360_as_printed, v)
    T5[f"360M_MHS_MSS_head_columns_swapped_vocab{v}"] = t5(1024, 32, rows360_swapped, v)
R["table5_params_M"] = T5

# 5. FLOPs ----------------------------------------------------------------------------------------------
fl = {}
for N, P in ((64, 64), (128, 64)):
    for Q in (16, 32, 64, 128, 256):
        f = mi.ssd_flops(1, Q, N, P)  # 토큰당
        rec = mi.recurrence_flops(1, N, P)
        fl[f"N{N}_P{P}_Q{Q}"] = {"ssd_per_token_per_head": f["total"], "ssd_over_recurrence": round(f["total"] / rec, 2),
                                 "diag_share": round(f["diag"] / f["total"], 3), "recurrence_per_token_per_head": rec}
R["ssd_flops_per_token_per_head"] = fl
cross = {}
for N, P, Q in ((64, 64, 64), (128, 64, 256), (128, 64, 64)):
    T = 1
    while mi.quadratic_flops(T, N, P) < mi.ssd_flops(T, Q, N, P)["total"] and T < 10 ** 6:
        T += 1
    cross[f"N{N}_P{P}_Q{Q}"] = T
R["flops_crossover_T_quadratic_equals_ssd"] = cross

# 2.7B 블록(d 2560, E 2, P 64, N 128)의 토큰당 FLOPs: 선형 투영 대 SSD 대 재귀
d, E, N, P = 2560, 2, 128, 64
di = E * d
H = di // P
proj = 2 * (d * (2 * di + 2 * N + H) + di * d)
sh = {}
for Q in (64, 256):
    ssd_tok = H * mi.ssd_flops(1, Q, N, P)["total"]
    sh[f"Q{Q}"] = {"projections_per_token": proj, "ssd_per_token": ssd_tok, "ssd_share_of_block": round(ssd_tok / (proj + ssd_tok), 3),
                   "recurrence_per_token": H * mi.recurrence_flops(1, N, P)}
R["mamba2_2.7B_block_flops_per_token"] = sh
m1 = {"projections_per_token": 2 * (2 * di * d + di * (160 + 32) + 160 * di + di * d), "scan_per_token": 8 * di * 16}
R["mamba1_2.8B_block_flops_per_token(77번 방식)"] = {**m1, "scan_share": round(m1["scan_per_token"] / (m1["scan_per_token"] + m1["projections_per_token"]), 3)}

# 6. 추론 상태 메모리 ------------------------------------------------------------------------------------
mem = {}
for N in (16, 64, 128, 256):
    e = mi.mamba2_state_elems(2560, 64, N=N)
    mem[f"N{N}"] = {"elems": e, "bf16_MB": round(e * 2 / 1e6, 1), "fp32_MB": round(e * 4 / 1e6, 1), "ssm_part_elems": 64 * di * N,
                    "vs_N16": round(e / mi.mamba2_state_elems(2560, 64, N=16), 2)}
R["mamba2_state_2.7B_shape_d2560_64layers"] = mem
m1e = mi.mamba1_state_elems(2560, 64, N=16)
R["mamba1_2.8B_state_elems"] = {"elems": m1e, "bf16_MB": round(m1e * 2 / 1e6, 1), "note": "64층, E 2, N 16, K 4 (77번 산술과 같은 식)"}
kv_tok = mi.kv_cache_elems(2560, 32, 1)  # Transformer++ 2.7B: attention 32층(원문 §9.2.3), d 2560, MHA 가정
cr = {}
for N in (16, 64, 128, 256):
    cr[f"N{N}"] = round(mi.mamba2_state_elems(2560, 64, N=N) / kv_tok, 1)
R["kv_per_token_elems_Transformer++_2.7B"] = kv_tok
R["crossover_context_length_state_equals_KV"] = cr
Ls = (512, 2048, 8192, 32768, 131072)
R["inference_memory_bf16_MB_by_context"] = {
    str(L): {"Transformer++_KV": round(kv_tok * L * 2 / 1e6, 1),
             "Mamba-2_N128": round(mi.mamba2_state_elems(2560, 64, N=128) * 2 / 1e6, 1),
             "Mamba-1_N16": round(m1e * 2 / 1e6, 1),
             "hybrid_6attn_58ssd": round((58 * (di * 128 + (di + 256) * 4) + 6 * 2 * attn_inner * L) * 2 / 1e6, 1)} for L in Ls}

# 디코딩 한 단계의 바이트: 가중치(bf16) 한 번 + 배치 B개 시퀀스의 상태 읽기·쓰기. 상태 트래픽이 가중치 트래픽과 같아지는 배치 B* = W / (2 S).
bt = {}
W = mi.mamba2_lm_params(V, 2560, 64, N=128, P=64) * 2
W1 = (V * 2560 + 64 * (mi.mamba1_block_params(2560)["total"] + 2560) + 2560) * 2
for nm, S, Wt in (("Mamba-1 N16", m1e * 2, W1), ("Mamba-2 N64", mi.mamba2_state_elems(2560, 64, N=64) * 2, W), ("Mamba-2 N128", mi.mamba2_state_elems(2560, 64, N=128) * 2, W),
                  ("Mamba-2 N256", mi.mamba2_state_elems(2560, 64, N=256) * 2, W)):
    bt[nm] = {"weights_GB_bf16": round(Wt / 1e9, 2), "state_MB_bf16": round(S / 1e6, 1), "batch_where_state_traffic_equals_weight_traffic": round(Wt / (2 * S), 1),
              "bytes_ratio_vs_weights_at_batch1": round(1 + 2 * S / Wt, 3), "bytes_ratio_vs_weights_at_batch64": round(1 + 64 * 2 * S / Wt, 2)}
R["decode_bytes_model_2.7B_shape"] = bt

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as f:
    json.dump(R, f, indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))

try:
    import resource
    import sys
    print("ru_maxrss MB:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3))
except Exception:
    pass
