"""DeepSeek-V2 MLA 검산 스크립트: 산술 표, 표 9·8 z 검정, 두 경로의 수치 일치 오차. 학습 없음, CPU, float64.

실행(analysis 폴더에서): python3 run_checks.py  -> results.json
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    DEEPSEEK_67B, DEEPSEEK_V2, DEEPSEEK_V2_LITE, MLA, MLAConfig, absorbed_matrix, coupled_rope_scores_direct,
    coupled_rope_scores_single_absorbed, coupled_rope_scores_via_matrices, decode_flops_absorbed, decode_flops_naive,
    deepseek_moe_params, gqa_as_mla, gqa_forward, gqa_kv_elems_dense_llama, kv_gqa, kv_mha, kv_mla, kv_mla_expanded,
    mla_attention_params, mla_kv_elems_model,
)

torch.set_default_dtype(torch.float64)
OUT = {}


def phi_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2))


# ---------------------------------------------------------------------------
# 1. KV 캐시
# ---------------------------------------------------------------------------
v2 = mla_kv_elems_model(DEEPSEEK_V2)
b67 = gqa_kv_elems_dense_llama(DEEPSEEK_67B)
mha_v2 = kv_mha(128, 128) * 60
elems_ratio = v2 / b67
OUT["kv_cache"] = {
    "per_token_per_layer": {"MHA(128x128)": kv_mha(128, 128), "GQA-8": kv_gqa(8, 128), "MQA": 256, "MLA(512+64)": kv_mla(512, 64),
                            "HF 참조 구현(펼친 k, v)": kv_mla_expanded(128, 128, 64, 128)},
    "gqa_equivalent_groups": (512 + 64) / (2 * 128),
    "v2_per_token_all_layers": {"MLA": v2, "MHA였다면": mha_v2, "MLA/MHA": v2 / mha_v2},
    "deepseek_67b_per_token_all_layers_elems": b67,
    "bf16_bytes": {"67B": b67 * 2, "V2_bf16": v2 * 2, "V2_6bit": v2 * 6 / 8},
    "v2_over_67b_elems": elems_ratio,
    "reduction_elems_only_pct": 100 * (1 - elems_ratio),
    "reduction_with_6bit_pct": 100 * (1 - elems_ratio * 6 / 16),
    "reduction_if_67b_were_6bit_too_pct": 100 * (1 - elems_ratio),
    "paper_claim_pct": 93.3,
    "table9": {
        "small_mha": kv_mha(16, 128) * 27, "small_mla": kv_mla(512, 64) * 27,
        "small_ratio_pct": 100 * kv_mla(512, 64) * 27 / (kv_mha(16, 128) * 27),
        "large_mha_if_nhdh_7168": 2 * 7168 * 60, "large_mla": kv_mla(512, 64) * 60,
        "large_ratio_pct": 100 * kv_mla(512, 64) * 60 / (2 * 7168 * 60),
    },
}
# 고정 메모리에서 담을 수 있는 토큰 수(어림): 8 x 80 GB, 가중치 67B BF16(134 GB) vs V2 FP8(236 GB), 나머지를 모두 KV에 쓴다고 가정
cap = lambda w_gb, per_tok_bytes: (640 - w_gb) * 1e9 / per_tok_bytes
OUT["kv_capacity_assumption"] = {
    "67B_tokens_in_cache": cap(134, b67 * 2), "V2_tokens_in_cache": cap(236, v2 * 6 / 8),
    "ratio": cap(236, v2 * 6 / 8) / cap(134, b67 * 2), "measured_throughput_ratio": 5.76,
}

# ---------------------------------------------------------------------------
# 2. 파라미터
# ---------------------------------------------------------------------------
p2, pl = deepseek_moe_params(DEEPSEEK_V2), deepseek_moe_params(DEEPSEEK_V2_LITE)
a2 = mla_attention_params(DEEPSEEK_V2)
OUT["params"] = {
    "v2": p2, "v2_lite": pl, "v2_attention_parts": a2,
    "hf_safetensors_total_bytes": {"v2": 471_482_869_760, "lite": 31_412_968_448},
    "hf_total_params_from_api": 235_741_434_880,
    "mha_attention_per_layer": 4 * 128 * 128 * 5120,
    "mla_over_mha_attention": a2["total"] / (4 * 128 * 128 * 5120),
    "attention_share_of_total": 60 * a2["total"] / p2["total"],
    "merged_vs_separate": {
        "q_merged": 128 * 512 * 1536, "q_separate": 128 * 128 * 1536 + 128 * 128 * 512,
        "o_merged": 128 * 5120 * 512, "o_separate": 128 * 128 * 5120 + 128 * 128 * 512,
    },
    "train_cost_saving_pct": 100 * (1 - 172.8 / 300.6),
}

# ---------------------------------------------------------------------------
# 3. 디코딩 연산량과 읽는 양 (층당, 질의 1개)
# ---------------------------------------------------------------------------
V2_ATTN = MLAConfig(d_model=5120, n_heads=128, d_head=128, d_c=512, d_rope=64, d_cq=1536)
rows = []
for L in (4096, 32768, 131072):
    fa, fn_rec, fn_exp = decode_flops_absorbed(V2_ATTN, L), decode_flops_naive(V2_ATTN, L, True), decode_flops_naive(V2_ATTN, L, False)
    rows.append({"L": L, "absorbed": fa, "naive_recompute": fn_rec, "naive_expanded_cache_core": fn_exp,
                 "recompute_over_absorbed": fn_rec / fa, "absorbed_over_expanded_core": fa / fn_exp,
                 "read_elems_absorbed": L * 576, "read_elems_expanded": L * 40960, "read_elems_mha": L * 32768,
                 "flop_per_elem_absorbed": fa / (L * 576)})
OUT["decode_per_layer"] = rows

# ---------------------------------------------------------------------------
# 4. 부록 D 표 9, 8: 단일 실행 차이의 표본 오차(표준 분할 문항 수 가정, 비짝 정규근사)
# ---------------------------------------------------------------------------
N_ASSUMED = {"BBH": 6511, "MMLU": 14042, "C-Eval": 1346, "CMMLU": 11582}
T9 = {
    "small": {"BBH": (37.9, 39.0), "MMLU": (48.7, 50.0), "C-Eval": (51.6, 50.9), "CMMLU": (52.3, 53.4)},
    "large": {"BBH": (46.6, 50.7), "MMLU": (57.5, 59.0), "C-Eval": (57.9, 59.2), "CMMLU": (60.7, 62.5)},
}
T8 = {"MHA_vs_GQA8": {"BBH": (37.0, 35.6), "MMLU": (45.2, 41.2), "C-Eval": (42.9, 37.7), "CMMLU": (43.5, 38.4)},
      "MHA_vs_MQA": {"BBH": (37.0, 33.2), "MMLU": (45.2, 37.9), "C-Eval": (42.9, 30.0), "CMMLU": (43.5, 34.6)}}


def ztests(table):
    res = {}
    for k, (a, b) in table.items():           # 차이 = b - a (표 9: MLA - MHA, 표 8: 두 번째 - 첫 번째)
        n = N_ASSUMED[k]
        p1, p2_ = a / 100, b / 100
        se = math.sqrt(p1 * (1 - p1) / n + p2_ * (1 - p2_) / n)
        d = p2_ - p1
        res[k] = {"n": n, "diff_pts": 100 * d, "se_pts": 100 * se, "z": d / se, "p": phi_two_sided(d / se),
                  "ci95": [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)]}
    order = sorted(res, key=lambda x: res[x]["p"])
    m = len(order)
    prev = 0.0
    for r, k in enumerate(order):                  # Holm
        adj = min(1.0, (m - r) * res[k]["p"])
        prev = max(prev, adj)
        res[k]["p_holm"] = prev
    return res


OUT["table9_z"] = {s: ztests(t) for s, t in T9.items()}
OUT["table8_z"] = {s: ztests(t) for s, t in T8.items()}
OUT["table9_activated_params_gap"] = {
    "small_pct": 100 * (2.4 / 2.5 - 1), "large_pct": 100 * (21.5 / 25.0 - 1),
    "total_small": [15.8, 15.7], "total_large": [250.8, 247.4],
}
OUT["table9_avg"] = {s: {"mha": sum(v[0] for v in t.values()) / 4, "mla": sum(v[1] for v in t.values()) / 4} for s, t in T9.items()}

# ---------------------------------------------------------------------------
# 5. 수치 일치 (흡수형 = 원래형, RoPE와 흡수, GQA 포함, 위치 이동)
# ---------------------------------------------------------------------------
cfgs = {
    "V2형(질의 압축, d=64)": MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8, d_cq=32),
    "Lite형(질의 비압축)": MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8),
    "d_v != d_h": MLAConfig(d_model=48, n_heads=6, d_head=8, d_c=16, d_rope=4, d_cq=20, d_v=12),
    "RoPE 경로 없음": MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=0, d_cq=32),
    "d=256, 길이 512": MLAConfig(d_model=256, n_heads=8, d_head=32, d_c=64, d_rope=16, d_cq=96),
}
errs = {}
for name, cfg in cfgs.items():
    N = 512 if cfg.d_model == 256 else 40
    row = {}
    for ln in (False, True):
        m = MLA(cfg, latent_norm=ln, seed=1)
        g = torch.Generator().manual_seed(2)
        h = torch.randn(1, N, cfg.d_model, generator=g)
        pos = torch.arange(N)
        a, _ = m.forward_naive(h, pos)
        row[f"latent_norm={ln}"] = {
            "absorbed_runtime": (a - m.forward_absorbed(h, pos)[0]).abs().max().item(),
            "absorbed_merged": (a - m.forward_absorbed(h, pos, merge=True)[0]).abs().max().item(),
            "out_abs_mean": a.abs().mean().item(),
            "shift_1000_naive": (a - m.forward_naive(h, pos + 1000)[0]).abs().max().item(),
            "shift_1000_absorbed": (a - m.forward_absorbed(h, pos + 1000)[0]).abs().max().item(),
        }
    errs[name] = row
OUT["absorbed_vs_naive"] = errs

# RoPE를 k^C에 직접 걸었을 때
dh, dq, dc = 8, 20, 14
g = torch.Generator().manual_seed(0)
w_uq_h, w_uk_h = torch.randn(dh, dq, generator=g) / math.sqrt(dq), torch.randn(dh, dc, generator=g) / math.sqrt(dc)
g = torch.Generator().manual_seed(3)
c_q, c_kv = torch.randn(32, dq, generator=g), torch.randn(32, dc, generator=g)
pos = torch.arange(32)
direct = coupled_rope_scores_direct(c_q, c_kv, w_uq_h, w_uk_h, pos, pos)
via = coupled_rope_scores_via_matrices(c_q, c_kv, w_uq_h, w_uk_h, pos, pos)
single = coupled_rope_scores_single_absorbed(c_q, c_kv, w_uq_h, w_uk_h)
tri = torch.tril(torch.ones(32, 32, dtype=torch.bool))
stack = torch.stack([absorbed_matrix(w_uq_h, w_uk_h, float(d), 30.0).flatten() for d in range(48)])
s = torch.linalg.svdvals(stack)
OUT["coupled_rope"] = {
    "via_matrices_vs_direct_max_abs": (direct - via).abs().max().item(),
    "single_matrix_rel_err_all": ((single - direct).norm() / direct.norm()).item(),
    "single_matrix_rel_err_causal": ((single - direct)[tri].norm() / direct[tri].norm()).item(),
    "single_matrix_diag_max_abs": (single - direct).diagonal().abs().max().item(),
    "family_singular_values(base=30, dh=8, delta=0..47)": s.tolist(),
    "family_rank": int((s > s[0] * 1e-9).sum()),
    "distinct_matrices_needed_for_L_positions": "L (서로 다른 delta = j - t마다 d_q x d_c 행렬 하나)",
}

# GQA ⊂ MLA
gq = {}
for H, G in [(4, 4), (4, 2), (4, 1), (6, 3), (8, 2)]:
    d, dh_, N = 48, 8, 17
    g = torch.Generator().manual_seed(H * 10 + G)
    w_q, w_o = torch.randn(H * dh_, d, generator=g) / 7, torch.randn(d, H * dh_, generator=g) / 7
    w_k, w_v = torch.randn(G * dh_, d, generator=g) / 7, torch.randn(G * dh_, d, generator=g) / 7
    h = torch.randn(2, N, d, generator=g)
    ref = gqa_forward(h, w_q, w_k, w_v, w_o, H, G, dh_)
    m = gqa_as_mla(w_q, w_k, w_v, w_o, H, G, dh_, d)
    gq[f"H={H},G={G}"] = {"max_abs_err": (ref - m.forward_naive(h, torch.arange(N))[0]).abs().max().item(),
                          "d_c": 2 * G * dh_, "gqa_cache_elems": kv_gqa(G, dh_)}
OUT["gqa_as_mla"] = gq

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("kv_cache", "kv_capacity_assumption", "table9_z", "table8_z", "coupled_rope")}, ensure_ascii=False, indent=1)[:6000])
