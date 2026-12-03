"""Adam 논문(arXiv:1412.6980)의 식 확인 결과를 results.json에 모은다. 학습 없음(순수 산술 + 갱신 10스텝).
실행: python3 run_checks.py  (수 초)"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (AdaMaxState, AdamState, adamax_step, adamax_worst_ratio, adam_step, adam_step_nobias,  # noqa: E402
                          inf_norm_explicit, lp_norm_second_moment, one_spike_ratio, reddi_run, run_scalar_adam,
                          worst_case_limit, worst_case_ratio)

out = {}
DT = torch.float64

# 1. torch.optim과 10스텝 비교
gen = torch.Generator().manual_seed(0)
gs = [torch.randn(1000, generator=gen, dtype=DT) for _ in range(10)]
th0 = torch.randn(1000, generator=gen, dtype=DT)
p = torch.nn.Parameter(th0.clone())
opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
th, st = th0.clone(), AdamState.zeros_like(th0)
diffs = []
for g in gs:
    p.grad = g.clone(); opt.step()
    th = adam_step(th, g, st)
    diffs.append((th - p.detach()).abs().max().item())
out["torch_adam_max_abs_diff_per_step"] = diffs
p = torch.nn.Parameter(th0.clone())
opt = torch.optim.Adamax([p], lr=2e-3, eps=0.0)
th, st2 = th0.clone(), AdaMaxState.zeros_like(th0)
dm = []
for g in gs:
    p.grad = g.clone(); opt.step()
    th = adamax_step(th, g, st2)
    dm.append((th - p.detach()).abs().max().item())
out["torch_adamax_max_abs_diff_per_step"] = dm
# torch.optim.Adamax 기본 eps=1e-8은 |g|에 더해진다: 기울기가 작을 때만 차이
g_small = torch.full((3,), 1e-9, dtype=DT)
p = torch.nn.Parameter(torch.zeros(3, dtype=DT)); o = torch.optim.Adamax([p], lr=2e-3); p.grad = g_small.clone(); o.step()
ours = adamax_step(torch.zeros(3, dtype=DT), g_small, AdaMaxState.zeros_like(g_small))
out["torch_adamax_default_eps_effect_g1e-9"] = {"torch_step": p.detach()[0].item(), "ours_step": ours[0].item()}

# 2. 편향 보정
rows = []
for b2 in (0.9, 0.95, 0.99, 0.999, 0.9999):
    rows.append({"beta2": b2,
                 "v_hat_factor_t1": 1 / (1 - b2),
                 "first_step_ratio_no_bias_corr": (1 - 0.9) / math.sqrt(1 - b2),
                 "t_for_bias_below_5pct": math.ceil(math.log(0.05) / math.log(b2)),
                 "t_half": math.log(0.5) / math.log(b2)})
out["bias_correction"] = rows

# 3. 스텝 크기 상한
rows = []
for b1, b2 in [(0.9, 0.999), (0.9, 0.99), (0.9, 0.95), (0.9, 0.98), (0.9, 0.9), (0.5, 0.999), (0.0, 0.999), (0.95, 0.95)]:
    spike = [one_spike_ratio(b1, b2, t) for t in range(1, 20001)]
    rows.append({"beta1": b1, "beta2": b2,
                 "paper_bound": max((1 - b1) / math.sqrt(1 - b2), 1.0),
                 "one_spike_sup_t<=20000": max(spike),
                 "worst_case_limit": worst_case_limit(b1, b2),
                 "worst_case_t100": worst_case_ratio(b1, b2, 100)[0],
                 "worst_case_t500": worst_case_ratio(b1, b2, 500)[0],
                 "forward_growth_factor_of_worst_sequence": (b2 / b1 if b1 > 0 else None)})
out["step_bound"] = rows
sup, g = worst_case_ratio(0.9, 0.999, 500)
out["step_bound_check_run"] = {"closed_form": sup, "algorithm1_run": run_scalar_adam(g, 1.0, 0.9, 0.999)[-1],
                               "g_first_last": [g[0], g[-1]], "g_ratio_last_to_first": g[-1] / g[0]}
# 실제로 일어날 법한 수열: 증가율이 제한된 기울기 (매 스텝 최대 r배)
rows = []
for growth in (1.0, 1.001, 1.01):
    gg = [growth ** k for k in range(500)]
    rows.append({"growth_per_step": growth, "max_ratio_t500": run_scalar_adam(gg, 1.0, 0.9, 0.999)[-1]})
out["step_bound_geometric_growth"] = rows
# iid N(0,1) 잡음에서의 |Delta| rms (닫힌 식 근사 0.23)
gen = torch.Generator().manual_seed(11)
gl = torch.randn(5000, generator=gen, dtype=DT).tolist()
d = run_scalar_adam(gl, 1.0, 0.9, 0.999)[1000:]
out["iid_noise_delta_rms"] = {"measured": math.sqrt(sum(x * x for x in d) / len(d)), "closed_form_sqrt((1-b1)/(1+b1))": math.sqrt(0.1 / 1.9)}

# 4. 스케일 불변성과 eps
rows = []
for c in (1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
    base = adam_step(torch.zeros(1, dtype=DT), torch.tensor([1.0], dtype=DT), AdamState.zeros_like(torch.zeros(1, dtype=DT)), alpha=1.0, eps=0.0)
    o = adam_step(torch.zeros(1, dtype=DT), torch.tensor([c], dtype=DT), AdamState.zeros_like(torch.zeros(1, dtype=DT)), alpha=1.0, eps=1e-8)
    rows.append({"grad_scale_c": c, "update_over_alpha": abs(o.item()), "relative_error": abs(abs(o.item()) / abs(base.item()) - 1)})
out["eps_invariance_break"] = rows

# 5. AdaMax
gen = torch.Generator().manual_seed(2)
g = (torch.randn(40, generator=gen, dtype=DT) * 3).tolist()
tgt = inf_norm_explicit(g, 0.999)
out["adamax_limit"] = {"target_u_t": tgt,
                       "by_p": [{"p": p_, "v_t^{1/p}": lp_norm_second_moment(g, 0.999, p_),
                                 "rel_err": abs(lp_norm_second_moment(g, 0.999, p_) - tgt) / tgt} for p_ in (2, 4, 8, 32, 128, 512, 2048)]}
out["adamax_step_bound"] = {"limit_default": adamax_worst_ratio(0.9, 0.999, 5000), "closed_form": 0.1 / (1 - 0.9 / 0.999)}

# 6. Reddi 반례
rows = []
for C in (3.0, 10.0):
    for b2, label in ((None, "1/(1+C^2)"), (0.99, "0.99"), (0.999, "0.999")):
        for meth in ("adam", "adam_debias", "amsgrad"):
            T = 3000
            xs, reg = reddi_run(C=C, T=T, alpha=0.9, beta2=b2, method=meth)
            rows.append({"C": C, "beta2": label, "method": meth, "x_last3": xs[-3:],
                         "avg_regret_T/10": reg[T // 10 - 1] / (T // 10), "avg_regret_T": reg[-1] / T,
                         "regret_lower_bound_per_step_(2C-4)/3": (2 * C - 4) / 3})
out["reddi_counterexample"] = rows
# b2 스캔: 어느 b2부터 같은 수열에서 Adam이 맞는 쪽으로 가는가 (C=3, 10; b1 = 0, 0.9)
scan = []
for C in (3.0, 10.0):
    for b1 in (0.0, 0.9):
        for b2 in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999):
            T = 6000
            xs, reg = reddi_run(C=C, T=T, alpha=0.9, beta1=b1, beta2=b2, method="adam")
            xa, ra = reddi_run(C=C, T=T, alpha=0.9, beta1=b1, beta2=b2, method="amsgrad")
            scan.append({"C": C, "beta1": b1, "beta2": b2, "adam_avg_regret": reg[-1] / T, "adam_x_mean_last3": sum(xs[-3:]) / 3,
                         "amsgrad_avg_regret": ra[-1] / T})
out["reddi_beta2_scan"] = scan

# 6b. 증명의 Gamma_t 부호 (Reddi 외가 지적한 가정): sqrt(v_hat_t)/alpha_t - sqrt(v_hat_{t-1})/alpha_{t-1}, alpha_t = alpha/sqrt(t)
def gamma_neg(grad_fn, beta2, T=3000):
    v, prev, neg, tot = 0.0, 0.0, 0, 0
    for t in range(1, T + 1):
        g = grad_fn(t)
        v = beta2 * v + (1 - beta2) * g * g
        cur = math.sqrt(v / (1 - beta2 ** t)) * math.sqrt(t)
        if t > 1:
            tot += 1
            neg += cur < prev
        prev = cur
    return {"negative_steps": neg, "steps": tot}
gen = torch.Generator().manual_seed(3)
noise = torch.randn(3001, generator=gen, dtype=DT).tolist()
out["gamma_t_sign"] = {
    "reddi_C3_beta2=0.1": gamma_neg(lambda t: 3.0 if t % 3 == 1 else -1.0, 0.1),
    "reddi_C3_beta2=0.999": gamma_neg(lambda t: 3.0 if t % 3 == 1 else -1.0, 0.999),
    "iid_noise_beta2=0.999": gamma_neg(lambda t: noise[t], 0.999),
    "constant_gradient_beta2=0.999": gamma_neg(lambda t: 1.0, 0.999),
    "adagrad_like_cumsum": "v_t = sum g^2 / t * t = sum g^2 is nondecreasing, so Gamma_t >= 0 by construction",
}

# 7. 메모리 산술
n = 7_000_000_000
out["memory"] = {"adam_state_fp32_GB_7B": 2 * n * 4 / 1e9, "adam_state_bf16_GB_7B": 2 * n * 2 / 1e9,
                 "amsgrad_extra_GB_7B_fp32": n * 4 / 1e9,
                 "adafactor_4096x4096_floats": {"adam_v": 4096 * 4096, "factored": 4096 + 4096, "ratio": 4096 * 4096 / 8192}}

json.dump(out, open(os.path.join(os.path.dirname(__file__), "results.json"), "w"), indent=1, ensure_ascii=False)
print("ok")
