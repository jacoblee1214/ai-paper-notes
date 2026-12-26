"""DMD 닫힌 식 점검을 한 번에 돌려 theory_results.json 에 저장한다(약 10초). 학습·표본 평균 없음.
실행: python theory_check.py"""
import json
import math

import torch

import minimal_impl as M

torch.set_num_threads(1)
DT = M.DTYPE
out = {}

# 1. 식 (7)의 기댓값(닫힌 식)과 정확한 KL 기울기: d=3, 비가환 공분산, 비대칭 L
g = torch.Generator().manual_seed(0)
D = 3
A = torch.randn(D, D, generator=g, dtype=DT)
Cr = 0.5 * A @ A.T + 0.5 * torch.eye(D, dtype=DT)
mr = torch.tensor([0.5, -1.0, 0.3], dtype=DT)
L = 0.6 * torch.randn(D, D, generator=g, dtype=DT)
mu = torch.tensor([-0.2, 0.4, 1.0], dtype=DT)
rows = []
for t in [0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]:
    a, s = M.alpha_sigma(t)
    mu_ = mu.clone().requires_grad_(True)
    L_ = L.clone().requires_grad_(True)
    M.diffused_kl(mu_, L_, mr, Cr, a, s).backward()
    gm, gL = M.dm_grad_closed(mu, L, mr, Cr, a, s)
    rows.append({"t": t, "KL_t": float(M.diffused_kl(mu, L, mr, Cr, a, s)),
                 "max_err_mu": float((mu_.grad - gm).abs().max()), "max_err_L": float((L_.grad - gL).abs().max()),
                 "norm_g_mu": float(gm.norm()), "norm_g_L": float(gL.norm())})
out["eq7_vs_exact_kl_d3"] = rows

# 2. 식 (7) 구현(대리 손실, 구적)과 정확한 KL 기울기, 1차원
rows = []
for t in [0.1, 0.5, 0.9]:
    a, s = M.alpha_sigma(t)
    gs = M.dm_surrogate_grad_1d(0.7, 0.9, 1.2, 0.64, a, s)
    m_ = M.T([0.7]).requires_grad_(True)
    L_ = M.T([[0.9]]).requires_grad_(True)
    M.diffused_kl(m_, L_, M.T([1.2]), M.T([[0.64]]), a, s).backward()
    rows.append({"t": t, "err_mu": abs(float(gs[0]) - float(m_.grad)), "err_L": abs(float(gs[1]) - float(L_.grad))})
out["eq7_surrogate_1d"] = rows

# 3. 혼합 진짜 분포 (0.5 N(-2, .5^2) + 0.5 N(2, .5^2)), 생성기 N(mu, .5^2): 분포 일치 기울기의 영점
WS, MS, SS = [0.5, 0.5], [-2.0, 2.0], [0.5, 0.5]
rows = []
for t in [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.95]:
    a, s = M.alpha_sigma(t)
    zs = M.zeros_of(lambda m: M.mixture_grad_mu(m, 0.5, WS, MS, SS, a, s), -4, 4)
    rows.append({"t": t, "zeros": zs, "KL_t_at_zeros": [float(M.mixture_kl(z, 0.5, WS, MS, SS, a, s)) for z in zs]})
out["mixture_stationary_points"] = rows
grid = torch.linspace(-4, 4, 161, dtype=DT)
out["mixture_grad_curves"] = {str(t): [float(M.mixture_grad_mu(m, 0.5, WS, MS, SS, *M.alpha_sigma(t))) for m in grid]
                              for t in (0.05, 0.3, 0.8)}
out["mixture_grid"] = [float(x) for x in grid]

# 4. 가중별 기댓값 기울기 크기: 날카로운 진짜 분포(s_r=0.01)와 폭이 있는 진짜 분포(s_r=1), |mu - m| = 1
rows = []
for sr in (0.01, 1.0):
    for t in [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95]:
        a, s = M.alpha_sigma(t)
        af, sf_ = float(a), float(s)
        base = af * af / (af * af * sr * sr + sf_ * sf_)          # |g_mu| (w = 1), |mu - m| = 1
        N = M.expected_norm_1d(1.0, 0.5, 0.0, sr, a, s)
        rows.append({"s_r": sr, "t": t, "none": base, "sigma/alpha": base * sf_ / af, "sigma^3/alpha": base * sf_ ** 3 / af,
                     "sigma^2/alpha": base * sf_ ** 2 / af, "eq8 (expected N)": base * sf_ ** 2 / af / N, "N": N})
out["weights"] = rows

# 5. 오래된 가짜 점수의 편향 (식 7 의 s_fake 를 mu_old 로)
rows = []
for t in [0.1, 0.4, 0.8]:
    a, s = M.alpha_sigma(t)
    for mu_old in (0.7, 0.5, 0.0):
        fresh = float(M.dm_surrogate_grad_1d(0.7, 0.9, 1.2, 0.64, a, s)[0])
        stale = float(M.dm_surrogate_grad_1d(0.7, 0.9, 1.2, 0.64, a, s, mu_fake=mu_old, L_fake=0.9)[0])
        rows.append({"t": t, "mu_old": mu_old, "fresh": fresh, "stale": stale, "bias": stale - fresh})
out["stale_fake_bias"] = rows

# 6. 가우스 확률 흐름 ODE 사상 (회귀 목표)
z = torch.linspace(-2, 2, 9, dtype=DT)
y = M.pf_ode_map(z, 1.0, 0.5)
out["pf_ode_map_max_err"] = float((y - (1.0 + 0.5 * z)).abs().max())

# 7. 보고 수치 산술
out["arithmetic"] = {
    "latency_ratio_SD_over_DMD": 2.59 / 0.09, "fps_from_latency_0.09s": 1 / 0.09,
    "FID_gap_to_teacher_imagenet": 2.62 - 2.32, "FID_gap_to_SD15": 11.49 - 8.78,
    "CM_over_DMD_FID_imagenet": 6.20 / 2.62,
    "imagenet_pair_cost_NFE": 25000 * 511, "imagenet_train_samples": 350000 * 336,
    "laion6.25_pair_cost_NFE_with_cfg": 500000 * 50 * 2, "laion6.25_train_samples": 20000 * 2304,
    "laion6_pair_cost_NFE_with_cfg": 12_000_000 * 50 * 2,
    "teacher_cost_over_train_forward_equiv_imagenet_assume_11x": 25000 * 511 / (350000 * 336 * 11),
    "GPU_hours_laion6.25": 72 * 36,
}
json.dump(out, open("theory_results.json", "w"), indent=1)
print("saved theory_results.json")
print(json.dumps(out["arithmetic"], indent=1))
print([(r["t"], r["zeros"]) for r in out["mixture_stationary_points"]])
print(max(r["max_err_mu"] for r in out["eq7_vs_exact_kl_d3"]), max(r["max_err_L"] for r in out["eq7_vs_exact_kl_d3"]))
print(max(r["err_mu"] for r in out["eq7_surrogate_1d"]), out["pf_ode_map_max_err"])
for r in out["weights"]:
    print(r["s_r"], r["t"], *(f"{r[k]:.3g}" for k in ("none", "sigma/alpha", "sigma^3/alpha", "sigma^2/alpha", "eq8 (expected N)")))
for r in out["stale_fake_bias"]: print(r)
