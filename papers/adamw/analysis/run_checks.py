"""AdamW(arXiv:1711.05101) 식 검산의 수치를 모아 results.json으로 저장한다. 학습 없음, CPU, float64, 수 초.
실행: python run_checks.py   (analysis/ 안에서)
"""
import json
import math
from pathlib import Path

import torch

import minimal_impl as mi

D = torch.float64
OUT = Path(__file__).with_name("results.json")
res = {}


def quad(d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(d, d, generator=g, dtype=D)
    A = X @ X.T / d + 0.5 * torch.eye(d, dtype=D)
    b = torch.randn(d, generator=g, dtype=D)
    return (lambda th: A @ th - b), torch.randn(d, generator=g, dtype=D)


grad_fn, th0 = quad()
alpha, lam = 0.05, 0.02

# ---- 명제 1: 모멘텀 없음 / 있음
def sgd_run(beta, decoupled, lam_use, steps=10, etas=None):
    th, m = th0.clone(), torch.zeros_like(th0)
    for t in range(steps):
        th, m = mi.sgd_step(th, grad_fn(th), m, alpha, beta, lam_use, 1.0 if etas is None else etas[t], decoupled)
    return th

lp = mi.l2_coefficient_for_sgd_wd(lam, alpha)
res["prop1"] = {
    "beta0_maxdiff": (sgd_run(0.0, False, lp) - sgd_run(0.0, True, lam)).abs().max().item(),
    "beta0.9_maxdiff_lam_over_alpha": (sgd_run(0.9, False, lp) - sgd_run(0.9, True, lam)).abs().max().item(),
    "beta0.9_maxdiff_lam_1mbeta_over_alpha": (sgd_run(0.9, False, lp * 0.1) - sgd_run(0.9, True, lam)).abs().max().item(),
    "beta0.9_dist_to_origin_wd": sgd_run(0.9, True, lam).norm().item(),
    "beta0.9_dist_to_origin_l2_lam_over_alpha": sgd_run(0.9, False, lp).norm().item(),
    "note": "알고리즘 1의 L2는 감쇠 항이 모멘텀 버퍼에 들어가 ~1/(1-beta1)배로 쌓인다. 명제 1(모멘텀 없음)은 정확하다.",
}

# ---- torch와 대조
def torch_run(cls, etas, wd, **kw):
    p = th0.clone().requires_grad_(True)
    opt = cls([p], lr=1e-2, weight_decay=wd, **kw)
    for eta in etas:
        opt.param_groups[0]["lr"] = 1e-2 * eta
        p.grad = grad_fn(p.detach()).clone()
        opt.step()
    return p.detach()

def adam_run(decoupled, lam_use, etas):
    th, st = th0.clone(), mi.AdamState.zeros_like(th0)
    for eta in etas:
        th, st = mi.adam_step(th, grad_fn(th), st, alpha=1e-2, lam=lam_use, eta=eta, decoupled=decoupled)
    return th

fixed = [1.0] * 10
sched = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1]
lam_paper = 0.2
res["torch_match"] = {
    "adamw_vs_torch_adamw_wd=lam/alpha_fixed": (adam_run(True, lam_paper, fixed) - torch_run(torch.optim.AdamW, fixed, lam_paper / 1e-2)).abs().max().item(),
    "adamw_vs_torch_adamw_wd=lam/alpha_sched": (adam_run(True, lam_paper, sched) - torch_run(torch.optim.AdamW, sched, lam_paper / 1e-2)).abs().max().item(),
    "adamw_vs_torch_adamw_wd=lam_(no_conversion)": (adam_run(True, lam_paper, fixed) - torch_run(torch.optim.AdamW, fixed, lam_paper)).abs().max().item(),
    "adam_l2_vs_torch_adam_fixed": (adam_run(False, lam_paper, fixed) - torch_run(torch.optim.Adam, fixed, lam_paper)).abs().max().item(),
    "adam_l2_vs_adamw_same_lam": (adam_run(False, lam_paper, fixed) - adam_run(True, lam_paper, fixed)).abs().max().item(),
}

# ---- 한 스텝 반례 (명제 2)
theta = torch.ones(2, dtype=D)
grad = torch.tensor([10.0, 0.001], dtype=D)
a_, _ = mi.adam_step(theta, grad, mi.AdamState.zeros_like(theta), alpha=1e-3, lam=0.1, decoupled=False)
n_, _ = mi.adam_step(theta, grad, mi.AdamState.zeros_like(theta), alpha=1e-3, lam=0.0, decoupled=False)
w_, _ = mi.adam_step(theta, grad, mi.AdamState.zeros_like(theta), alpha=1e-3, lam=1e-4, decoupled=True)
res["prop2_one_step"] = {
    "theta": theta.tolist(), "grad_f": grad.tolist(), "alpha": 1e-3, "lam_l2": 0.1, "lam_wd(eta*lam)": 1e-4,
    "adam_l2_step_displacement": (theta - a_).tolist(),
    "adam_no_reg_step_displacement": (theta - n_).tolist(),
    "adamw_displacement_total": (theta - w_).tolist(),
    "adamw_decay_part": (n_ - w_).tolist(),
}
g = torch.Generator().manual_seed(1)
thetas = torch.randn(200, 8, generator=g, dtype=D)
s = torch.exp(torch.randn(8, generator=g, dtype=D))
res["prop2_best_l2_residual"] = {
    "s_lognormal_sigma1": mi.best_l2_residual(1 / s, 0.1, 0.01, thetas)[1],
    "s_uniform": mi.best_l2_residual(torch.full((8,), 4.0, dtype=D), 0.1, 0.01, thetas)[1],
    "s_ratio_max_min": (s.max() / s.min()).item(),
}

# ---- 잡음 지배 기울기에서 L2 감쇠 기여 대 AdamW
Tn = 20000
sigma = torch.tensor([0.3, 3.0, 30.0], dtype=D)
xi = torch.randn(Tn, 3, generator=torch.Generator().manual_seed(3), dtype=D) * sigma
th1 = torch.ones(3, dtype=D)

def mean_step(reg):
    st, tot = mi.AdamState.zeros_like(th1), torch.zeros(3, dtype=D)
    for t in range(Tn):
        gt = xi[t] + reg * th1
        st.t += 1
        st.m = 0.9 * st.m + 0.1 * gt
        st.v = 0.999 * st.v + 0.001 * gt * gt
        if t >= 5000:
            tot += 1e-3 * (st.m / (1 - 0.9 ** st.t)) / (torch.sqrt(st.v / (1 - 0.999 ** st.t)) + 1e-8)
    return tot / (Tn - 5000)

eff = mean_step(0.01) - mean_step(0.0)
res["adam_l2_effective_decay"] = {
    "sigma": sigma.tolist(), "alpha": 1e-3, "lam_prime": 0.01,
    "measured_mean_displacement_from_L2": eff.tolist(),
    "predicted_alpha_lam_theta_over_sigma": (1e-3 * 0.01 * th1 / sigma).tolist(),
    "ratio_measured_over_predicted": (eff / (1e-3 * 0.01 * th1 / sigma)).tolist(),
    "adamw_decay_per_step_for_lam=1e-4": [1e-4, 1e-4, 1e-4],
}

# ---- 명제 3과 식 (2)의 α
gg = torch.Generator().manual_seed(6)
d = 7
s7 = torch.exp(torch.randn(d, generator=gg, dtype=D))
t7 = torch.randn(d, generator=gg, dtype=D)
g7 = torch.randn(d, generator=gg, dtype=D)
w3 = mi.fixed_precond_step(t7, g7, s7, alpha, lam, "wd")
res["prop3"] = {
    "alpha": alpha, "lam": lam,
    "appendix_form_(lam'/2)_maxdiff": (w3 - mi.fixed_precond_step(t7, g7, s7, alpha, lam, "sreg_proof")).abs().max().item(),
    "main_text_eq2_(lam'/(2alpha))_maxdiff": (w3 - mi.fixed_precond_step(t7, g7, s7, alpha, lam, "sreg_eq2")).abs().max().item(),
    "main_text_eq2_expected_gap_(lam/alpha-lam)*|theta|max": ((lam / alpha - lam) * t7).abs().max().item(),
    "plain_l2_maxdiff": (w3 - mi.fixed_precond_step(t7, g7, s7, alpha, lam, "l2")).abs().max().item(),
}

# ---- 정규화된 weight decay
res["normalized_wd"] = {
    "cifar10_b128_B50000_T100_lamnorm0.025": mi.normalized_wd(0.025, 128, 50_000, 100),
    "imagenet32_B1.2M_same": mi.normalized_wd(0.025, 128, 1_200_000, 100),
    "ratio_cifar_over_imagenet": mi.normalized_wd(0.025, 128, 50_000, 100) / mi.normalized_wd(0.025, 128, 1_200_000, 100),
    "sqrt24": math.sqrt(24),
    "batch_passes_cifar_T100": mi.num_batch_passes(128, 50_000, 100),
    "tau_steps_cifar": 1 / mi.normalized_wd(0.025, 128, 50_000, 100),
    "tau_epochs_cifar": (1 / mi.normalized_wd(0.025, 128, 50_000, 100)) / math.ceil(50_000 / 128),
    "torch_weight_decay_at_lr1e-3": mi.paper_lam_to_torch_wd(1e-3, mi.normalized_wd(0.025, 128, 50_000, 100)),
    "lam_by_T(100,400,1800)": {T: mi.normalized_wd(0.025, 128, 50_000, T) for T in (100, 400, 1800)},
}

# ---- EMA 시간 상수 표 (스텝당 감쇠 d = eta*lam)
res["ema_timescale"] = {
    "torch_default_lr1e-3_wd1e-2": {"d": 1e-5, "tau_steps": 1e5},
    "lr1e-3_wd0.1": {"d": 1e-4, "tau_steps": 1e4},
    "independent_1e-4": {"d": 1e-4, "tau_steps": 1e4},
    "muon_moonlight_lr4.2e-4_wd0.1": {"d": 4.2e-5, "tau_steps": 1 / 4.2e-5},
    "coupled_0.1_at_eta_3e-4/1e-3/1e-2": {str(e): {"d": e * 0.1, "tau_steps": 1 / (e * 0.1)} for e in (3e-4, 1e-3, 1e-2)},
}

# ---- warm restart
res["warm_restart_T0_100_Tmult_2"] = {
    "eta_just_before_restart": {e: mi.warm_restart_multiplier(e - 1e-9, 100, 2) for e in (100, 300, 700, 1500)},
    "eta_at_restart": {e: mi.warm_restart_multiplier(e, 100, 2) for e in (100, 300, 700, 1500)},
    "eta_at_epoch_50_150_500": {e: mi.warm_restart_multiplier(e, 100, 2) for e in (50, 150, 500)},
}

# ---- 공식 코드(Lua)의 eps 위치: 첫 스텝 변위(alpha=1e-3)
rows = {}
for gs in (1e-8, 1e-6, 1e-3, 1.0):
    t0 = torch.zeros(1, dtype=D)
    gg1 = torch.tensor([gs], dtype=D)
    a1, _ = mi.adam_step_lua_eps(t0, gg1, mi.AdamState.zeros_like(t0), lr_t=1e-3)
    b1, _ = mi.adam_step(t0, gg1, mi.AdamState.zeros_like(t0), alpha=1e-3)
    rows[str(gs)] = {"code_order": (-a1).item(), "algorithm2": (-b1).item()}
res["code_eps_first_step"] = {"eps_eff_over_eps_at_t1": 1 / math.sqrt(1 - 0.999), "displacement_by_grad_scale": rows}

# ---- 모멘텀 SGDW: 논문 8행 대 코드 순서 (eta 변화 일정)
def sgdw(code_style, etas):
    th, m = th0.clone(), torch.zeros_like(th0)
    for eta in etas:
        if code_style:
            th, m = mi.sgd_step_buffer_style(th, grad_fn(th), m, alpha * eta, 0.9, 0.0, eta * lam)
        else:
            th, m = mi.sgd_step(th, grad_fn(th), m, alpha, 0.9, lam, eta, decoupled=True)
    return th
res["sgdw_alg1_vs_code_order"] = {
    "constant_eta_maxdiff": (sgdw(True, fixed) - sgdw(False, fixed)).abs().max().item(),
    "cosine_like_eta_maxdiff": (sgdw(True, sched) - sgdw(False, sched)).abs().max().item(),
}

OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])
