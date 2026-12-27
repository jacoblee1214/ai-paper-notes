"""RMSNorm 확인 스크립트: 결과를 run_checks_results.json에 저장한다. 학습 없음, 표본 추출 없음, float64 CPU.
실행: python3 run_checks.py  (수 초)"""
import json
import math
import os
import sys

import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

DT = torch.float64


def rnd(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=DT)


R = {}

# --- A. 표 1 불변성(측정): 칸마다 최대 절대 차이
W, x = rnd(32, 16), rnd(4, 16, seed=1)
gam, c = rnd(16, seed=3), rnd(16, seed=4)
rowd = torch.ones(32, 1, dtype=DT)
rowd[0] = 5.0
norms = {"LayerNorm": M.layer_norm, "RMSNorm": M.rms_norm, "pRMSNorm(6.25%)": lambda a: M.prms_norm(a, 0.0625)}
cases = {
    "가중치 행렬 재척도(W -> 7W)": lambda f: (f(x @ (7 * W).T) - f(x @ W.T)).abs().max(),
    "가중치 행렬 재중심(W -> W + 1 gamma^T)": lambda f: (f(x @ (W + torch.ones(32, 1, dtype=DT) * gam).T) - f(x @ W.T)).abs().max(),
    "가중치 벡터 재척도(한 행만 5배)": lambda f: (f(x @ (rowd * W).T) - f(x @ W.T)).abs().max(),
    "데이터 재척도(x -> 7x)": lambda f: (f((7 * x) @ W.T) - f(x @ W.T)).abs().max(),
    "데이터 재중심(x -> x + c)": lambda f: (f((x + c) @ W.T) - f(x @ W.T)).abs().max(),
    "한 표본 재척도(x[0] -> 7x[0])": lambda f: (f((torch.cat([7 * x[:1], x[1:]])) @ W.T) - f(x @ W.T)).abs().max(),
}
tbl = {}
for cname, fn in cases.items():
    tbl[cname] = {n: {"max_abs_diff": float(fn(f)), "invariant": bool(fn(f) < 1e-9)} for n, f in norms.items()}
R["A_table1_measured"] = tbl

# --- B. 평균 0에서 LN과 RMSNorm의 일치, 평균 대 표준편차 비에 따른 차이
a = rnd(4, 128)
a0 = a - a.mean(-1, keepdim=True)
R["B_mean_zero_max_abs_diff"] = float((M.rms_norm(a0) - M.layer_norm(a0)).abs().max())
base = a[:1] - a[:1].mean()
base = base / base.pow(2).mean().sqrt()
R["B_rms_vs_ln_by_mu_over_sigma"] = {
    str(m): {"rms_error_per_coord": float((M.rms_norm(base + m) - M.layer_norm(base + m)).norm() / math.sqrt(128)),
             "closed_form": math.sqrt((1 - 1 / math.sqrt(1 + m * m)) ** 2 + (m / math.sqrt(1 + m * m)) ** 2),
             "rmsnorm_output_mean": float(M.rms_norm(base + m).mean())}
    for m in (0.0, 0.1, 0.5, 1.0, 3.0, 10.0)}

# --- C. 기울기: 식 (9), 배율 의존, 직교성, 유효 학습률
def loss(W_, x_, g_, b_, wo):
    return (torch.tanh(M.rms_norm(x_ @ W_.T) * g_ + b_) * wo).sum()


def grads(W_, x_, g_, b_, wo):
    W_, g_, b_ = (t.clone().requires_grad_(True) for t in (W_, g_, b_))
    return torch.autograd.grad(loss(W_, x_, g_, b_, wo), (W_, g_, b_))


W, x, g, b, wo = rnd(24, 16), rnd(4, 16, seed=1), rnd(24, seed=2) + 1.0, rnd(24, seed=3), rnd(4, 24, seed=4)
gW, gg, gb = grads(W, x, g, b, wo)
rows = {}
for d in (0.25, 0.5, 2.0, 4.0, 8.0):
    gW_x, gg_x, _ = grads(W, d * x, g, b, wo)
    gW_w, gg_w, _ = grads(d * W, x, g, b, wo)
    rows[str(d)] = {
        "gradW_ratio_input_scale": float(gW_x.norm() / gW.norm()),
        "gradW_ratio_weight_scale": float(gW_w.norm() / gW.norm()),
        "gradW_weight_scale_times_delta": float(gW_w.norm() / gW.norm() * d),
        "grad_g_max_diff_input": float((gg_x - gg).abs().max()),
        "grad_g_max_diff_weight": float((gg_w - gg).abs().max()),
        "relative_step_ratio_weight_scale": float((gW_w.norm() / (d * W).norm()) / (gW.norm() / W.norm())),
        "one_over_delta_sq": 1 / d ** 2,
    }
R["C_gradient_scaling"] = rows
x1, wo1 = x[0], wo[0]
Wr = W.clone().requires_grad_(True)
v = M.rms_norm(Wr @ x1) * g + b
auto = torch.autograd.grad((torch.tanh(v) * wo1).sum(), Wr)[0]
dLdv = (1 - torch.tanh(v.detach()) ** 2) * wo1
R["C_eq9_vs_autograd_max_abs_diff"] = float((M.grad_W_eq9(W, x1, g, dLdv) - auto).abs().max())
R["C_euler_inner_product_W_gradW"] = float((W * gW).sum())
R["C_gradW_norm"] = float(gW.norm())
lr = 0.1
W1 = W - lr * gW
R["C_one_sgd_step_norm_sq_growth"] = {"before": float((W ** 2).sum()), "after": float((W1 ** 2).sum()),
                                      "lr2_gradnorm2": lr ** 2 * float((gW ** 2).sum())}
Jr = M.rms_jacobian(rnd(32, seed=7))  # 같은 a에서 J a를 확인
R["C_jacobian_kernel"] = {"J_a_norm": float((Jr @ rnd(32, seed=7)).norm()),
                          "J_ones_norm_rms": float((Jr @ torch.ones(32, dtype=DT)).norm())}

# --- D. pRMSNorm: 가우시안 가정에서 통계(닫힌 식), k 선택
D = {}
for n in (256, 512, 1024):
    D[f"k(n={n}, p=6.25%)"] = M.partial_k(n, 0.0625)
    D[f"k(n={n}, p=12.5%)"] = M.partial_k(n, 0.125)
D["k(n=100, p=6.25%) ceil/floor"] = [M.partial_k(100, 0.0625), int(100 * 0.0625)]
R["D_partial_k"] = D
R["D_prms_gauss_stats"] = {
    str(k): {"E_rms_k": M.expected_prms_gauss(k),
             "E_inv_rms_k": (None if k == 1 else M.expected_inv_prms_gauss(k)),
             "P_rms_k_lt_0.1": M.prob_prms_below(k, 0.1), "P_rms_k_lt_0.5": M.prob_prms_below(k, 0.5)}
    for k in (1, 2, 4, 16, 32, 64)}

# --- D2. L2-Norm = RMSNorm(gain / sqrt(n))
a = rnd(4, 64)
gg_ = rnd(64, seed=1) + 1.0
R["D2_l2norm_equals_rmsnorm_gain_over_sqrt_n_max_abs_diff"] = float((a / a.norm(dim=-1, keepdim=True) * gg_ - M.rms_norm(a, gg_ / math.sqrt(64))).abs().max())
R["D2_output_norm_with_gain_1"] = {"L2": 1.0, "RMS": math.sqrt(64)}

# --- D3. spike가 있을 때 나머지 좌표의 크기
n = 64
base = rnd(1, n)
base[0, 0] = 0.0
D3 = {}
for amp in (0.0, 3.0, 10.0, 100.0, 1000.0):
    sp = base.clone()
    sp[0, 0] = amp
    y = M.rms_norm(sp)
    D3[str(amp)] = {"spike_coord_output": float(y[0, 0]), "others_norm_ratio_vs_no_spike": float(y[0, 1:].norm() / M.rms_norm(base)[0, 1:].norm())}
R["D3_spike_suppression_n64"] = D3
R["D3_coordinate_bound_sqrt_n"] = math.sqrt(n)

# --- H. 논문 표의 품질 차이(RMSNorm - LayerNorm), 단일 실행 값
bleu = {"표 2 Test14": (22.4, 22.6), "표 2 Test17": (23.7, 23.6), "표 3 Th Test14": (22.5, 22.3), "표 3 Th Test17": (23.2, 23.8),
        "표 3 Py Test14": (22.9, 23.2), "표 3 Py Test17": (24.5, 24.3), "표 4 Test14": (26.8, 26.6), "표 4 Test17": (27.7, 27.7)}
d = {k: round(v[0] - v[1], 2) for k, v in bleu.items()}
vals = list(d.values())
R["H_bleu_rmsnorm_minus_layernorm"] = {"per_cell": d, "mean": round(sum(vals) / len(vals), 3), "min": min(vals), "max": max(vals), "n_cells": len(vals)}
oe = {"R@1 cap": (48.7, 47.9), "R@5 cap": (79.7, 79.5), "R@10 cap": (89.5, 89.2), "mean r cap": (5.3, 5.3),
      "R@1 img": (39.0, 38.4), "R@5 img": (74.8, 74.6), "R@10 img": (86.3, 86.7), "mean r img": (7.5, 7.5)}
R["H_order_embedding_rmsnorm_minus_layernorm_table7"] = {k: round(v[0] - v[1], 2) for k, v in oe.items()}
R["H_cifar10_test_error_table10"] = {"baseline": 8.96, "BatchNorm": 8.25, "WeightNorm": 8.28, "LayerNorm": 10.49, "RMSNorm": 8.83, "pRMSNorm": 10.37}

# --- D4. pRMS 경계 위반
a = rnd(1, 64)
a[0, 40] = 1000.0
R["D4_prms_spike_outside_first_k"] = {"rms_output_at_spike": float(M.rms_norm(a)[0, 40]), "prms_output_at_spike_p6.25": float(M.prms_norm(a, 0.0625)[0, 40]), "sqrt_n": 8.0}

# --- E. eps
a = rnd(4, 64)
a = a / M.rms(a)
R["E_eps_inside_scale_factor"] = {
    str(d): {"measured_out_over_ref": float(M.rms_norm(d * a, eps=1e-6).norm() / M.rms_norm(a).norm()),
             "closed_form": d / math.sqrt(d * d + 1e-6)} for d in (1.0, 1e-1, 1e-2, 1e-3, 1e-4)}
R["E_eps_outside_official_torch_eps1e-8_scale_factor"] = {
    str(d): float(M.rms_norm_official_torch(d * a, torch.ones(64, dtype=DT), eps=1e-8).norm() / M.rms_norm(a).norm())
    for d in (1.0, 1e-2, 1e-4, 1e-6)}

# --- F. 연산 수
F = {}
for n in (256, 512, 1024, 4096):
    ln_nb, ln_b = M.ops_layer_norm(n, bias=False), M.ops_layer_norm(n, bias=True)
    F[str(n)] = {"LN(g)": ln_nb, "LN(g,b)": ln_b, "RMS(g)": M.ops_rms_norm(n),
                 "pRMS(g, 6.25%)": M.ops_prms_norm(n, 0.0625),
                 "RMS_saving_vs_LN(g)": 1 - M.ops_rms_norm(n) / ln_nb, "RMS_saving_vs_LN(g,b)": 1 - M.ops_rms_norm(n) / ln_b,
                 "pRMS_saving_vs_LN(g)": 1 - M.ops_prms_norm(n, 0.0625) / ln_nb}
R["F_op_counts"] = F
R["F_params"] = {"LN": "2n (g, b)", "RMS": "n (g)", "pRMS": "n (g)"}

# --- G. 논문 시간 표 재계산
G = {}
for name, rows_ in M.PAPER_TIMES.items():
    t_ln, s_ln = rows_["LN"][0], rows_["LN"][1]
    entry = {}
    for k in ("RMS", "pRMS"):
        t, s, printed = rows_[k]
        e = {"printed_pct": printed, "recomputed_pct": round(100 * M.time_reduction(t_ln, t), 2), "speed_ratio_LN_over_x": round(t_ln / t, 3)}
        if "baseline" in rows_:
            e["overhead_removed_frac"] = round(M.overhead_removed(rows_["baseline"][0], t_ln, t), 3)
        # Welch t (n = 3 실행; 표의 +-를 표본 표준편차로 가정, 모집단 표준편차이면 sqrt(3/2)배)
        for tag, mult in (("sample_sd", 1.0), ("population_sd", math.sqrt(1.5))):
            se2 = (s_ln * mult) ** 2 / 3 + (s * mult) ** 2 / 3
            if se2 > 0:
                tt = (t_ln - t) / math.sqrt(se2)
                df = se2 ** 2 / (((s_ln * mult) ** 2 / 3) ** 2 / 2 + ((s * mult) ** 2 / 3) ** 2 / 2)
                e[f"welch_t_{tag}"] = round(tt, 2)
                e[f"welch_p_two_sided_{tag}"] = float(2 * stats.t.sf(abs(tt), df))
        entry[k] = e
    if "baseline" in rows_:
        entry["LN_slowdown_vs_baseline_pct"] = round(100 * (rows_["LN"][0] / rows_["baseline"][0] - 1), 1)
        entry["RMS_slowdown_vs_baseline_pct"] = round(100 * (rows_["RMS"][0] / rows_["baseline"][0] - 1), 1)
    # pRMS 대 RMS
    t_r, s_r = rows_["RMS"][0], rows_["RMS"][1]
    t_p, s_p = rows_["pRMS"][0], rows_["pRMS"][1]
    se = math.sqrt(s_r ** 2 / 3 + s_p ** 2 / 3)
    entry["pRMS_vs_RMS_time_diff"] = round(t_r - t_p, 3)
    entry["pRMS_vs_RMS_welch_t_sample_sd"] = round((t_r - t_p) / se, 2) if se > 0 else None
    G[name] = entry
R["G_paper_time_tables"] = G
rms_pcts = [r["RMS"][2] for r in M.PAPER_TIMES.values()]
prms_pcts = [r["pRMS"][2] for r in M.PAPER_TIMES.values()]
R["G_abstract_range"] = {"RMSNorm_min": min(rms_pcts), "RMSNorm_max": max(rms_pcts), "pRMSNorm_min": min(prms_pcts), "pRMSNorm_max": max(prms_pcts)}
# Transformer: LN 비중 가설(정규화가 바꾼 시간 = LN 비중 s에 (1-c)를 곱한 것). c는 연산 수 비 2/3 가정
R["G_transformer_implied_LN_share_if_cost_ratio_2over3"] = 0.069 / (1 - 2 / 3)
# 본문 문장 대조
R["G_text_claims"] = {
    "6.4절 'RMSNorm surpassing Baseline by 0.013%'(표 10: 8.96 - 8.83)": round(8.96 - 8.83, 3),
    "6.4절 'LayerNorm degenerating test error by 1.53%'(10.49 - 8.96)": round(10.49 - 8.96, 3),
    "6.4절 'pRMSNorm ... sacrificing test accuracy of 1.54%'(10.37 - 8.83, RMSNorm 대비) / (10.37 - 8.96, 기준선 대비)": [round(10.37 - 8.83, 3), round(10.37 - 8.96, 3)],
    "6.1절 'LayerNorm slower than Baseline by about 67%'(665/399 - 1)": round(100 * (665 / 399 - 1), 1),
    "6.1절 RNNSearch '약 25% 향상'(표 2 24.7)": 24.7,
    "표 8 LN 대 baseline 배수(12.02/2.11)": round(12.02 / 2.11, 2),
    "6.3절 'speeds 40%~64% compared with LayerNorm'(RMSNorm 40.8, pRMSNorm 63.9)": [40.8, 63.9],
}
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_checks_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("A_table1_measured",)}, ensure_ascii=False, indent=1)[:3000])
print("done")
