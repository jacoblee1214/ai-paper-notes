"""식 검산과 수치 확인을 모아 results.json 으로 저장한다. CPU, 학습 없음, 수 초.
실행: python3 run_checks.py
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

torch.set_num_threads(1)
D64 = torch.float64
out = {}

# ---- 1. 장거리 감쇠 상한 (논문 Fig. 2, 식 35-37)
rel = torch.arange(0, 2049)
pts = [0, 1, 5, 10, 25, 50, 100, 150, 200, 250]
dec = {}
for d in (32, 64, 128, 256):
    b = M.decay_bound(d, rel)
    dec[str(d)] = {
        "at": {str(p): round(b[p].item(), 3) for p in pts},
        "non_monotone_steps_0_255": int((b[1:256] > b[:255]).sum()),
        "mean_0_15": round(b[:16].mean().item(), 3),
        "mean_100_115": round(b[100:116].mean().item(), 3),
        "mean_240_255": round(b[240:256].mean().item(), 3),
    }
out["decay_bound_vs_d"] = dec
# 논문 Fig. 2를 눈으로 읽은 값(어림, 70 dpi 렌더): 거리 10에서 약 20, 50에서 약 12, 100에서 약 10, 200에서 약 8-9, 250에서 약 7
out["fig2_eyeball"] = {"10": 20, "50": 12, "100": 10, "200": 8.5, "250": 7}

# base 를 키우면 상한이 느리게 준다 (d=128, 거리 1000 / 2000 에서)
bb = {}
for base in (10000.0, 100000.0, 500000.0, 1000000.0):
    b = M.decay_bound(128, rel, base)
    bb[str(int(base))] = {"at_100": round(b[100].item(), 2), "at_1000": round(b[1000].item(), 2), "at_2000": round(b[2000].item(), 2)}
out["decay_bound_vs_base_d128"] = bb

# ---- 2. 상한은 실제 점수가 아니다: 무작위 q, k 에서 |점수| 대 상한 (식 37)
g = torch.Generator().manual_seed(0)
d = 128
n_pairs = 400
q = torch.randn(n_pairs, d, generator=g, dtype=D64)
k = torch.randn(n_pairs, d, generator=g, dtype=D64)
tight, abs_scores = {}, {}
for r in (0, 10, 50, 100, 200, 250):
    s, b1, b2 = [], [], []
    for i in range(n_pairs):
        lhs, _, x1, x2 = M.abel_terms(q[i], k[i], r)
        s.append(lhs.real.abs().item())
        b1.append(x1.item())
        b2.append(x2.item())
    s, b1, b2 = map(torch.tensor, (s, b1, b2))
    tight[str(r)] = {"mean_abs_score": round(s.mean().item(), 2), "mean_bound_eq37_first": round(b1.mean().item(), 1),
                     "mean_bound_eq37_last": round(b2.mean().item(), 1), "score_over_bound_last": round((s / b2).mean().item(), 4)}
out["score_vs_bound_random_qk_d128"] = tight

# q = k = 같은 벡터(모든 쌍의 h_i 가 같은 크기)일 때 점수 = sum_i |q_i|^2 cos(r theta_i)
qk = torch.ones(d, dtype=D64)
sc = {}
for r in (0, 1, 2, 5, 10, 50, 100, 250, 500, 1000, 2000):
    sc[str(r)] = round(M.rope_interleaved(qk[None], torch.tensor([r]))[0].dot(qk).item(), 2)
out["score_q_equals_k_ones_d128"] = sc
# 같은 설정의 거리 100–2000 구간 평균과 표준편차
vals = torch.tensor([M.rope_interleaved(qk[None], torch.tensor([r]))[0].dot(qk).item() for r in range(100, 2001)])
out["score_q_equals_k_ones_d128_r100_2000"] = {"mean": round(vals.mean().item(), 2), "std": round(vals.std().item(), 2),
                                                "min": round(vals.min().item(), 2), "max": round(vals.max().item(), 2)}

# ---- 3. 실수형 효율 (식 34) 계산량·메모리
eff = {}
for d in (64, 128):
    N = 4096
    eff[str(d)] = {
        "flops_dense_Rx": M.flops_dense_rotation(d),
        "flops_eq34": M.flops_elementwise_rotation(d),
        "ratio": round(M.flops_dense_rotation(d) / M.flops_elementwise_rotation(d), 1),
        "rope_flops_per_head_QK_N4096": 2 * N * M.flops_elementwise_rotation(d),
        "qkT_flops_per_head_N4096": 2 * N * N * d,
        "rope_over_qkT": 2 * N * M.flops_elementwise_rotation(d) / (2 * N * N * d),   # = 3/N
        "cos_sin_table_floats_N4096": 2 * N * (d // 2),
        "dense_R_floats_per_position": d * d,
        "nonzeros_in_R": 2 * d,
    }
out["efficiency"] = eff

# ---- 4. 위치 보간·base 조정이 각도를 바꾸는 방식 (d=128, L=4096 -> L'=32768, s=8)
d, L, s = 128, 4096, 8.0
Lp = int(L * s)
th = M.thetas(d)
methods = {
    "none (extrapolate)": th,
    "PI": th / s,
    "NTK-aware": M.ntk_aware_theta(d, s),
    "NTK-by-parts (alpha=1, beta=32)": M.ntk_by_parts_theta(d, s, L),
}


def n_unseen(theta_new):
    """학습 때 본 위상 범위 [0, min(theta_pre*L, 2pi)] 를 L' 에서 min(theta_new*L', 2pi) 가 넘어서는 차원 수."""
    seen = torch.clamp(th * L, max=2 * math.pi)
    new = torch.clamp(theta_new * Lp, max=2 * math.pi)
    return int((new > seen + 1e-9).sum())


tab = {}
for name, tn in methods.items():
    tab[name] = {
        "unseen_phase_dims": n_unseen(tn),
        "dim0_theta": round(tn[0].item(), 6),
        "last_dim_theta_ratio_to_original": round((tn[-1] / th[-1]).item(), 5),
        "dims_with_ratio_1": int(((tn / th) > 1 - 1e-9).sum()),
        "dims_with_ratio_1_over_s": int(((tn / th) < 1 / s + 1e-9).sum()),
        "theta_ratio_at_dims_0_16_32_48_63": [round((tn[i] / th[i]).item(), 4) for i in (0, 16, 32, 48, 63)],
    }
out["extension_angles_d128_L4096_to_32768"] = tab
out["cycles_in_L_selected_dims"] = {str(i): round(M.full_cycles(th, L)[i].item(), 4) for i in (0, 16, 32, 44, 45, 46, 63)}
out["dims_with_less_than_one_cycle_in_L"] = int((M.full_cycles(th, L) < 1).sum())
out["yarn_mscale_s8"] = round(M.yarn_mscale(8.0), 4)
out["ntk_base_prime_s8_d128"] = round(10000.0 * s ** (d / (d - 2)), 1)

# ---- 5. 배치 동등성 수치
x = torch.randn(4, 512, 128, generator=torch.Generator().manual_seed(1), dtype=D64)
pos = torch.arange(512)
perm = M.interleaved_to_split_perm(128)
out["layout_equivalence_max_abs_diff"] = {
    "complex_vs_interleaved": (M.rope_complex(x, pos) - M.rope_interleaved(x, pos)).abs().max().item(),
    "split_vs_interleaved_permuted": (M.rope_split(x[..., perm], pos) - M.rope_interleaved(x, pos)[..., perm]).abs().max().item(),
    "split_vs_interleaved_unpermuted": (M.rope_split(x, pos) - M.rope_interleaved(x, pos)).abs().max().item(),
}

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
