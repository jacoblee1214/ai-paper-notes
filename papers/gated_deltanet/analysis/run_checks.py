"""Gated DeltaNet 검산 스크립트. 학습 없음, CPU, 시드 고정. 결과는 results.json.

실행: python3 run_checks.py   (analysis 폴더에서, torch 필요)
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    chunk_delta_rule, chunk_flops, chunk_gated_delta, delta_rule_recurrent, gated_delta_recurrent,
    gated_linear_attention_recurrent, kv_cache_elems_per_token, layer_param_count,
    recurrent_flops_per_token, state_elems, transition_matrix,
)

DT = torch.float64
OUT = {}


def rand_inputs(B, H, T, dk, dv, seed, dtype=DT, alpha_lo=0.5, beta_hi=1.0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(B, H, T, dk, generator=g, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, H, T, dk, generator=g, dtype=dtype), dim=-1)
    v = torch.randn(B, H, T, dv, generator=g, dtype=dtype)
    al = alpha_lo + (1 - alpha_lo) * torch.rand(B, H, T, generator=g, dtype=dtype)
    be = beta_hi * torch.rand(B, H, T, generator=g, dtype=dtype)
    return q, k, v, al, be


# 1. 순환형 대 청크형 오차 (float64, float32)
rows = []
for dtype in (torch.float64, torch.float32):
    for T, C, dk, dv in [(64, 16, 16, 32), (256, 64, 64, 64), (512, 64, 128, 128), (512, 16, 64, 128), (500, 64, 32, 64)]:
        q, k, v, al, be = rand_inputs(1, 2, T, dk, dv, T + C, dtype)
        o1, S1 = gated_delta_recurrent(q, k, v, al, be)
        o2, S2 = chunk_gated_delta(q, k, v, al, be, C)
        rows.append(dict(dtype=str(dtype).split(".")[-1], T=T, C=C, dk=dk, dv=dv,
                         out_scale=float(o1.abs().max()), out_err=float((o1 - o2).abs().max()),
                         state_err=float((S1 - S2).abs().max())))
OUT["recurrent_vs_chunk"] = rows

# 2. 인쇄된 청크 식(Gamma 생략)의 오차: alpha 하한에 따라
rows = []
for lo in (1.0, 0.99, 0.9, 0.7, 0.5, 0.2):
    q, k, v, al, be = rand_inputs(1, 2, 128, 16, 32, 7, alpha_lo=lo)
    o, _ = gated_delta_recurrent(q, k, v, al, be)
    op, _ = chunk_gated_delta(q, k, v, al, be, 32, paper_as_printed=True)
    oc, _ = chunk_gated_delta(q, k, v, al, be, 32)
    rows.append(dict(alpha_min=lo, err_with_gamma=float((o - oc).abs().max()), err_printed=float((o - op).abs().max()),
                     out_scale=float(o.abs().max())))
OUT["printed_formula_without_gamma"] = rows

# 3. 특수 경우
q, k, v, al, be = rand_inputs(1, 2, 96, 16, 32, 11)
ones, zeros = torch.ones_like(al), torch.zeros_like(be)
og, _ = gated_delta_recurrent(q, k, v, ones, be)
od, _ = delta_rule_recurrent(q, k, v, be)
oc, _ = chunk_delta_rule(q, k, v, be, 16)
S0 = torch.randn(1, 2, 32, 16, generator=torch.Generator().manual_seed(1), dtype=DT)
_, Sz, st = gated_delta_recurrent(q, k, v, al, zeros, S0=S0, return_states=True)
gamma = torch.cumprod(al, -1)
Qm, _ = torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(2), dtype=DT))
kk = Qm.expand(1, 2, 16, 16).contiguous()
qq, vv, aa, bb = q[:, :, :16], v[:, :, :16], al[:, :, :16], be[:, :, :16]
o_gd, _ = gated_delta_recurrent(qq, kk, vv, aa, bb)
o_m2, _ = gated_linear_attention_recurrent(qq, kk, bb[..., None] * vv, aa)
o_gd2, _ = gated_delta_recurrent(q[:, :, :16], k[:, :, :16], vv, aa, bb)
o_m22, _ = gated_linear_attention_recurrent(q[:, :, :16], k[:, :, :16], bb[..., None] * vv, aa)
OUT["special_cases"] = dict(
    alpha1_vs_sgd_form=float((og - od).abs().max()), alpha1_vs_chunk_delta=float((og - oc).abs().max()),
    beta0_state_vs_gamma_S0=float((st - gamma[..., None, None] * S0[:, :, None]).abs().max()),
    orthonormal_keys_vs_mamba2_form=float((o_gd - o_m2).abs().max()),
    random_keys_vs_mamba2_form=float((o_gd2 - o_m22).abs().max()))

# 4. 전이 행렬의 스펙트럼
g = torch.Generator().manual_seed(3)
spec = []
for d in (4, 16, 64, 128):
    k = F.normalize(torch.randn(d, generator=g, dtype=DT), dim=0)
    for a, b in [(0.9, 0.0), (0.9, 0.5), (0.9, 1.0), (0.9, 1.5), (0.9, 2.0), (0.99, 1.0)]:
        ev = torch.linalg.eigvalsh(transition_matrix(k, a, b))
        spec.append(dict(d=d, alpha=a, beta=b, eig_min=float(ev.min()), eig_max=float(ev.max()),
                         spectral_norm=float(torch.linalg.matrix_norm(transition_matrix(k, a, b), 2)),
                         predicted_min=min(a, a * (1 - b)), predicted_max=max(a, a * (1 - b))))
OUT["transition_spectrum"] = spec
bad = []
for n2 in (1.0, 2.0, 3.0, 5.0, 10.0):
    k = torch.zeros(8, dtype=DT); k[0] = n2 ** 0.5
    for a, b in [(0.9, 0.5), (0.9, 0.9), (0.99, 1.0)]:
        bad.append(dict(key_norm_sq=n2, alpha=a, beta=b,
                        spectral_norm=float(torch.linalg.matrix_norm(transition_matrix(k, a, b), 2)),
                        formula=a * max(1.0, abs(1 - b * n2))))
OUT["unnormalized_key_spectral_norm"] = bad

# 5. 산술: 공식 config (정적으로 읽은 값), 헤드 기본값 9
def gdn_dims(n_embd, H=9, ek=0.75, ev=1.5):
    kd, vd = int(n_embd * ek), int(n_embd * ev)
    return H, kd // H, vd // H, kd, vd

cfgs = {
    "GatedDeltaNet_0.4B": dict(n_layer=11, n_head=12, n_embd=1536, inter=6144, gdn_every=1),
    "GatedDeltaNet_H1_0.4B": dict(n_layer=12, n_head=12, n_embd=1536, inter=6144, gdn_every=2),
    "GatedDeltaNet_1.3B": dict(n_layer=16, n_head=16, n_embd=2400, inter=5888, gdn_every=1),
    "GatedDeltaNet_H1_1.3B": dict(n_layer=18, n_head=18, n_embd=2304, inter=6144, gdn_every=2),
}
vocab = 32000
arith = {}
for name, c in cfgs.items():
    H, dk, dv, kd, vd = gdn_dims(c["n_embd"])
    n_gdn = sum(1 for i in range(c["n_layer"]) if i % c["gdn_every"] == 0)
    n_attn = c["n_layer"] - n_gdn
    p_gdn = layer_param_count(c["n_embd"], H, dk, dv, 4) + H  # 공식 클래스는 쓰지 않는 D(헤드당 1개)도 만든다
    d = c["n_embd"]
    p_attn = 4 * d * d  # q,k,v,o (MHA, bias 없음)
    p_mlp = 3 * d * c["inter"]
    p_norm = 2 * d * c["n_layer"]
    emb = vocab * d
    nonemb = n_gdn * p_gdn + n_attn * p_attn + c["n_layer"] * p_mlp + p_norm + d
    S = state_elems(H, dk, dv, 4)
    kv_tok = kv_cache_elems_per_token(c["n_head"], d // c["n_head"])
    arith[name] = dict(n_gdn_layers=n_gdn, n_attn_layers=n_attn, heads=H, head_k_dim=dk, head_v_dim=dv,
                       gdn_layer_params=p_gdn, mlp_layer_params=p_mlp, nonembedding_params=nonemb,
                       total_params_tied_embedding=nonemb + emb, state_elems_per_gdn_layer=S,
                       state_S_only=H * dk * dv, kv_elems_per_token_per_attn_layer=kv_tok,
                       break_even_tokens_S_only=H * dk * dv / kv_tok,
                       total_state_bytes_bf16=2 * n_gdn * S)
OUT["official_config_arithmetic"] = arith

# FLOPs
fl = []
for dk, dv in [(64, 64), (128, 256), (200, 400)]:
    r = {k: recurrent_flops_per_token(dk, dv, k) for k in ("gated_linear", "delta", "gated_delta")}
    r.update(dk=dk, dv=dv, chunk={C: chunk_flops(C, dk, dv) / C for C in (16, 32, 64, 128)})
    fl.append(r)
OUT["flops_per_token_per_head"] = fl

# 6. 원문 표 재계산
t3 = {  # LMB.acc PIQA Hella Wino ARC-e ARC-c SIQA BoolQ, Avg
    "RetNet": ([40.52, 70.07, 49.16, 54.14, 67.34, 33.78, 40.78, 60.39], 52.02),
    "HGRN2": ([39.54, 70.45, 49.53, 52.80, 69.40, 35.32, 40.63, 56.66], 51.79),
    "Mamba": ([43.98, 71.32, 52.91, 52.95, 69.52, 35.40, 37.76, 61.13], 53.12),
    "Mamba2": ([45.66, 71.87, 55.67, 55.24, 72.47, 37.88, 40.20, 60.13], 54.89),
    "DeltaNet": ([42.46, 70.72, 50.93, 53.35, 68.47, 35.66, 40.22, 55.29], 52.14),
    "Gated DeltaNet": ([46.65, 72.25, 55.76, 57.45, 71.21, 38.39, 40.63, 60.24], 55.32),
    "Transformer++": ([42.60, 70.02, 50.23, 53.51, 68.83, 35.10, 40.66, 57.09], 52.25),
    "Samba": ([44.94, 70.94, 53.42, 55.56, 68.81, 36.17, 39.96, 62.11], 54.00),
    "Gated DeltaNet-H1": ([47.73, 72.57, 56.53, 58.40, 71.75, 40.10, 41.40, 63.21], 56.40),
    "Gated DeltaNet-H2": ([48.76, 72.19, 56.88, 57.77, 71.33, 39.07, 41.91, 61.55], 56.18),
}
t4 = {  # SWDE SQD FDA TQA NQ Drop, Avg
    "RetNet": ([14.0, 28.5, 7.0, 54.4, 16.2, 17.3], 22.9), "HGRN2": ([8.3, 25.3, 4.8, 51.2, 14.2, 16.9], 20.1),
    "Mamba": ([9.8, 25.8, 3.7, 54.3, 14.9, 17.4], 21.0), "Mamba2": ([19.1, 33.6, 25.3, 61.0, 20.8, 19.2], 29.8),
    "DeltaNet": ([17.9, 30.9, 18.4, 53.9, 17.3, 18.6], 26.2), "Gated DeltaNet": ([25.4, 34.8, 23.7, 60.0, 20.0, 19.8], 30.6),
    "Transformer++": ([29.5, 38.0, 52.2, 58.3, 22.5, 21.6], 37.0), "Samba": ([33.0, 39.2, 50.5, 57.7, 23.5, 20.2], 37.3),
    "Gated DeltaNet-H1": ([35.6, 39.7, 52.0, 60.1, 24.6, 22.2], 39.0), "Gated DeltaNet-H2": ([38.2, 40.4, 50.7, 63.3, 24.8, 23.3], 40.1),
}
t5 = {  # 14 tasks, Avg
    "RetNet": ([12.1, 10.7, 19.1, 10.7, 18.0, 5.8, 4.8, 15.8, 7.9, 19.0, 18.0, 12.8, 14.1, 17.9], 13.2),
    "HGRN2": ([10.7, 12.1, 19.1, 11.3, 15.7, 6.0, 5.2, 15.1, 9.2, 16.0, 15.8, 10.3, 18.6, 20.8], 13.5),
    "Mamba": ([13.0, 10.1, 20.4, 10.1, 16.7, 6.0, 7.2, 15.9, 8.4, 23.1, 21.9, 11.2, 17.9, 19.0], 14.6),
    "DeltaNet": ([12.9, 10.8, 21.5, 10.9, 13.2, 5.1, 6.5, 13.5, 7.2, 15.5, 23.3, 11.6, 17.6, 20.3], 13.6),
    "Mamba2": ([11.1, 11.3, 18.6, 11.8, 15.1, 6.7, 6.7, 14.5, 7.4, 13.0, 23.6, 8.4, 17.9, 20.6], 13.5),
    "Gated DeltaNet": ([14.1, 14.0, 23.3, 13.7, 14.4, 5.8, 7.5, 16.4, 7.9, 30.0, 22.4, 23.0, 18.7, 22.1], 16.6),
    "Transformer++": ([11.8, 9.3, 10.0, 10.9, 4.2, 6.1, 7.4, 15.8, 6.6, 16.9, 13.5, 3.9, 17.2, 18.7], 11.0),
    "Samba": ([12.5, 12.9, 25.4, 11.2, 19.7, 6.8, 9.1, 15.7, 11.0, 20.0, 22.7, 22.8, 18.1, 21.1], 15.9),
    "Gated DeltaNet-H1": ([14.5, 12.3, 26.6, 12.6, 23.6, 6.1, 9.1, 16.1, 12.8, 33.5, 23.9, 26.8, 15.5, 19.2], 17.8),
    "Gated DeltaNet-H2": ([12.7, 13.0, 27.1, 12.7, 20.6, 7.5, 10.4, 16.2, 13.0, 40.5, 22.7, 27.9, 19.9, 22.1], 18.4),
}
recalc = {}
for nm, tab in (("table3_acc8", t3), ("table4", t4), ("table5", t5)):
    recalc[nm] = {m: dict(printed=a, recomputed=round(sum(x) / len(x), 3), diff=round(sum(x) / len(x) - a, 3))
                  for m, (x, a) in tab.items()}
    recalc[nm]["max_abs_diff"] = max(abs(v["diff"]) for v in recalc[nm].values() if isinstance(v, dict))
OUT["table_recompute"] = recalc

# 표 3: 8개 정확도 항목 평균의 z (표본 수는 우리의 가정: 공개 평가 분할 크기)
n_items = [5153, 1838, 10042, 1267, 2376, 1172, 1954, 3270]  # LMB, PIQA, Hella, Wino, ARC-e, ARC-c(test), SIQA(dev), BoolQ(dev)
def mean_se(accs):
    var = sum((a / 100) * (1 - a / 100) / n for a, n in zip(accs, n_items))
    return math.sqrt(var) / len(accs) * 100
pairs = [("Gated DeltaNet", "Mamba2"), ("Gated DeltaNet", "DeltaNet"), ("Gated DeltaNet", "Transformer++"),
         ("Gated DeltaNet-H1", "Gated DeltaNet"), ("Gated DeltaNet-H1", "Samba"), ("Gated DeltaNet-H2", "Gated DeltaNet-H1"),
         ("Mamba2", "Mamba")]
zs = []
for a, b in pairs:
    xa, xb = t3[a][0], t3[b][0]
    d = sum(xa) / 8 - sum(xb) / 8
    se = math.sqrt(mean_se(xa) ** 2 + mean_se(xb) ** 2)
    zs.append(dict(a=a, b=b, avg_diff=round(d, 3), se_unpaired=round(se, 3), z=round(d / se, 2)))
OUT["table3_avg_z_unpaired_assumed_n"] = dict(n_items_assumed=n_items, pairs=zs)

# 표 3 ppl, 표 2 S-NIAH 한 줄 요약: 표본 수 가정 500 문항 (RULER 기본)
niah = {"DeltaNet": [97.4, 96.8, 99.0, 98.8, 98.4, 45.6, 18.6, 14.4, 85.2, 47.0, 22.4],
        "Mamba2": [99.2, 98.8, 65.4, 30.4, 99.4, 98.8, 56.2, 17.0, 64.4, 47.6, 4.6],
        "Gated DeltaNet": [98.4, 88.4, 91.4, 91.8, 100.0, 99.8, 92.2, 29.6, 86.6, 84.2, 27.6]}
cols = ["1-1K", "1-2K", "1-4K", "1-8K", "2-1K", "2-2K", "2-4K", "2-8K", "3-1K", "3-2K", "3-4K"]
nz = []
n = 500
for i, c in enumerate(cols):
    for other in ("Mamba2", "DeltaNet"):
        p1, p2 = niah["Gated DeltaNet"][i] / 100, niah[other][i] / 100
        se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        nz.append(dict(col=c, vs=other, diff=round((p1 - p2) * 100, 1), z=round((p1 - p2) / se, 2) if se > 0 else None))
OUT["table2_sniah_z_assumed_n500"] = nz

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)
print("ok")
