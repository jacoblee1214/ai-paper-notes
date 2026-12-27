"""GAE 편향·분산을 이진 트리(깊이 3)에서 정확히 열거해 results.json에 저장한다. 표본 추출 없음, CPU 수 초.
실행: python3 run_checks.py  (analysis/ 안에서)"""
import json
from pathlib import Path

import torch

from minimal_impl import DT, TreeMDP

LAMS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
GAMMA = 0.95


def noisy(tree, gamma, scale, seed):
    V, _ = tree.exact_values(gamma)
    g = torch.Generator().manual_seed(seed)
    n = torch.randn_like(V, generator=g) * scale
    n[tree.n_int:] = 0.0
    return V + n


def sweep(tree, V, gamma):
    g_true = tree.true_discounted_gradient(gamma)
    rows = []
    for lam in LAMS:
        mean, var, _ = tree.estimator_moments(tree.gae_adv_fn(V, gamma, lam))
        rows.append({"lambda": lam, "bias_norm": float((mean - g_true).norm()), "total_var": float(var)})
    return rows, float(g_true.norm())


out = {"gamma": GAMMA, "depth": 3, "lambdas": LAMS}
tree = TreeMDP(depth=3, seed=1)
for name, scale in (("exact_V", 0.0), ("noisy_V_0.5", 0.5), ("noisy_V_2.0", 2.0)):
    rows, gn = sweep(tree, noisy(tree, GAMMA, scale, 11), GAMMA)
    out[f"seed1_{name}"] = {"true_grad_norm": gn, "rows": rows}

# 트리 40개(시드 0..39)에서 방향성이 얼마나 일관된지: 정확한 V의 분산, 부정확한 V의 편향
stats = {"n_trees": 40, "var_lam0_lt_lam1_exactV": 0, "var_monotone_in_lambda_exactV": 0,
         "bias_lam0_gt_bias_lam1_noisyV": 0, "bias_monotone_decreasing_in_lambda_noisyV": 0,
         "var_lam0_lt_lam1_noisyV": 0, "bias_lam1_max": 0.0}
for s in range(40):
    t = TreeMDP(depth=3, seed=100 + s)
    rows_e, _ = sweep(t, noisy(t, GAMMA, 0.0, s), GAMMA)
    rows_n, _ = sweep(t, noisy(t, GAMMA, 1.0, s), GAMMA)
    ve = [r["total_var"] for r in rows_e]
    bn = [r["bias_norm"] for r in rows_n]
    vn = [r["total_var"] for r in rows_n]
    stats["var_lam0_lt_lam1_exactV"] += ve[0] < ve[-1]
    stats["var_monotone_in_lambda_exactV"] += all(ve[i] <= ve[i + 1] + 1e-12 for i in range(len(ve) - 1))
    stats["bias_lam0_gt_bias_lam1_noisyV"] += bn[0] > bn[-1]
    stats["bias_monotone_decreasing_in_lambda_noisyV"] += all(bn[i] >= bn[i + 1] - 1e-12 for i in range(len(bn) - 1))
    stats["var_lam0_lt_lam1_noisyV"] += vn[0] < vn[-1]
    stats["bias_lam1_max"] = max(stats["bias_lam1_max"], bn[-1])
out["forty_trees"] = stats

# gamma < 1 의 편향 (정확한 V, lambda = 1): g^gamma 대 undiscounted 기울기
gam = {}
for g_ in (1.0, 0.99, 0.95, 0.9, 0.8, 0.5):
    V, _ = tree.exact_values(g_)
    mean, _, _ = tree.estimator_moments(tree.gae_adv_fn(V, g_, 1.0))
    gam[str(g_)] = float((mean - tree.autograd_gradient(1.0)).norm())
out["gamma_bias_vs_undiscounted_grad_norm"] = gam

# 식 (6)(바깥 gamma^t 없음) 대 할인 목적의 기울기 대 undiscounted 기울기 (노름)
eq6 = {}
for g_ in (0.99, 0.95, 0.9, 0.8):
    e6, ad, g1 = tree.true_discounted_gradient(g_), tree.autograd_gradient(g_), tree.autograd_gradient(1.0)
    eq6[str(g_)] = {"eq6_vs_discounted_objective_grad": float((e6 - ad).norm()),
                    "eq6_vs_undiscounted_grad": float((e6 - g1).norm()),
                    "discounted_objective_grad_vs_undiscounted_grad": float((ad - g1).norm()),
                    "undiscounted_grad_norm": float(g1.norm())}
out["eq6_vs_discounted_objective"] = eq6

# 논문 6.3 실시간 환산
days = lambda dt, steps, iters: dt * steps * iters / 86400
out["paper_real_time_days"] = {
    "biped_locomotion_50000x1000 (paper: 5.8)": days(0.01, 50000, 1000),
    "biped_standing_200000x500 (not stated)": days(0.01, 200000, 500),
    "quadruped_200000x1000 (not stated)": days(0.01, 200000, 1000)}

Path("run_checks_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k in ("seed1_exact_V", "seed1_noisy_V_0.5", "seed1_noisy_V_2.0"):
    print(k)
    for r in out[k]["rows"]:
        print(f"  lam={r['lambda']:<5} bias={r['bias_norm']:.4f} var={r['total_var']:.4f}")
print(stats); print(gam); print(out["paper_real_time_days"])
