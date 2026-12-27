"""BYOL 확인 스크립트. 학습 없음(갱신은 많아야 10스텝), CPU, float64, 수 초.

실행: python3 run_checks.py  → run_checks_results.json
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

DT = M.DT
OUT = {}


def views(seed, B=4, d=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, d, generator=g, dtype=DT), torch.randn(B, d, generator=g, dtype=DT)


# 1. 예측기 유무와 stop-gradient 기울기 구조 (ξ = θ, 20 시드, 배치 4)
rows = {"no_predictor": [], "predictor": []}
for seed in range(20):
    v1, v2 = views(seed)
    for key, use_pred in (("no_predictor", False), ("predictor", True)):
        net = M.make_net(seed, use_predictor=use_pred)
        g_sg = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
        g_full = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "none"), net)
        cos = (g_sg @ g_full / (g_sg.norm() * g_full.norm())).item()
        rows[key].append(dict(
            seed=seed, cos=cos, norm_ratio=(g_sg.norm() / g_full.norm()).item(),
            max_abs_dev_from_half=(g_sg - 0.5 * g_full).abs().max().item(),
        ))
OUT["sg_vs_full_gradient"] = {
    k: dict(
        cos_min=min(r["cos"] for r in v), cos_max=max(r["cos"] for r in v),
        norm_ratio_min=min(r["norm_ratio"] for r in v), norm_ratio_max=max(r["norm_ratio"] for r in v),
        max_dev_from_half=max(r["max_abs_dev_from_half"] for r in v),
    )
    for k, v in rows.items()
}

# 2. 식 (5) 계열: 5개 점의 모든 분할 52개와 세분 쌍
bad_pointwise = None
w, zt = (lambda g: (g / g.sum(), None))(torch.rand(5, 3, generator=torch.Generator().manual_seed(4), dtype=DT))
zt = torch.randn(5, 3, 2, generator=torch.Generator().manual_seed(5), dtype=DT)
parts = list(M.set_partitions(range(5)))
cv = [M.expected_cond_var(w, zt, p).item() for p in parts]
pairs = violations = 0
for a, ca in zip(parts, cv):
    for b, cb in zip(parts, cv):
        if M.refines(a, b):
            pairs += 1
            violations += ca > cb + 1e-12
total_var = M.expected_cond_var(w, zt, [[0, 1, 2, 3, 4]]).item()
OUT["cond_variance_enumeration"] = dict(
    n_partitions=len(parts), refinement_pairs=pairs, violations=int(violations),
    finest=min(cv), coarsest=max(cv), total_variance=total_var,
)
xs = torch.tensor([0.0, 5.0, -5.0], dtype=DT)
p = torch.tensor([0.9, 0.05, 0.05], dtype=DT)
var_y = ((p * xs.pow(2)).sum() - (p * xs).sum() ** 2).item()
pz = p[1:] / p[1:].sum()
var_z1 = ((pz * xs[1:].pow(2)).sum() - (pz * xs[1:]).sum() ** 2).item()
OUT["pointwise_counterexample"] = dict(var_X_given_Y=var_y, var_X_given_Y_Z1=var_z1, expected_var_given_YZ=float(p[1:].sum() * var_z1))

# 3. 포락선 정리 (부록 H) : 최적 선형 예측기에서 두 기울기의 최대 차이
errs, errs_nonopt = [], []
for seed in range(20):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4, 5, generator=g, dtype=DT)
    Zt = torch.randn(4, 3, generator=g, dtype=DT)
    W = torch.randn(5, 3, generator=g, dtype=DT).requires_grad_(True)
    gs = []
    for det in (True, False):
        W.grad = None
        Z = X @ W
        M.linear_predictor_loss(Z, Zt, M.optimal_linear_predictor(Z, Zt, det)).backward()
        gs.append(W.grad.clone())
    errs.append((gs[0] - gs[1]).abs().max().item())
    Z = X @ W
    Q = M.optimal_linear_predictor(Z, Zt, False)
    Qn = Q + 0.5 * torch.randn(3, 3, generator=g, dtype=DT)
    a = torch.autograd.grad(M.linear_predictor_loss(Z, Zt, Qn.detach()), W, retain_graph=True)[0]
    b = torch.autograd.grad(M.linear_predictor_loss(Z, Zt, Qn), W)[0]
    errs_nonopt.append((a - b).abs().max().item())
OUT["envelope"] = dict(max_abs_diff_optimal=max(errs), min_abs_diff_nonoptimal=min(errs_nonopt))

# 4. 동역학 야코비안 (유클리드 계량)
dims, tau = (4, 4, 3), 0.9
P = M.tiny_n_params(*dims)
g = torch.Generator().manual_seed(0)
u = 0.5 * torch.randn(2 * P, generator=g, dtype=DT)
v1, v2 = views(0, 4, 4)
asym = {}
for use_pred in (True, False):
    J = torch.autograd.functional.jacobian(lambda x: M.tiny_field(x, v1, v2, dims, tau, use_pred), u)
    Jtx, Jxt = J[:P, P:], J[P:, :P]
    asym["predictor" if use_pred else "no_predictor"] = dict(
        global_rel_asym=((J - J.T).norm() / J.norm()).item(),
        offdiag_rel_asym=((Jtx - Jxt.T).norm() / Jxt.norm()).item(),
        J_theta_xi_fro=Jtx.norm().item(), J_xi_theta_fro=Jxt.norm().item(),
    )
OUT["jacobian_asymmetry"] = asym

# 5. 최대 10스텝 SGD 기록 (고정 텐서, lr 0.05)
rec = {}
for name, use_pred, tau_, same in (("predictor_ema0.99", True, 0.99, False), ("no_predictor_copy_tau0", False, 0.0, True)):
    v1, v2 = views(0)
    on = M.make_net(0, use_predictor=use_pred)
    tg = M.make_target(on, same_init=same, seed=7)
    losses, thetas, xis = M.sgd_steps(on, tg, v1, v2, lr=0.05, tau=tau_, steps=10)
    gap = [math.sqrt(sum((a - b).pow(2).sum().item() for a, b in zip(x, t))) for x, t in zip(xis, thetas)]
    with torch.no_grad():
        z = M.l2_normalize(on(v1)["z"])
        spread = (z - z.mean(0)).pow(2).sum(-1).mean().item()  # 정규화 투영의 표본 간 흩어짐
    rec[name] = dict(loss_first=losses[0], loss_last=losses[-1], target_online_gap_last=gap[-1], proj_spread_after=spread)
OUT["ten_step_records"] = rec

# 6. EMA·일정 산술
steps_per_epoch = 1281167 / 4096
K = int(1000 * 1281167 / 4096)
OUT["ema_arithmetic"] = dict(
    steps_per_epoch=steps_per_epoch, total_steps_1000ep=K,
    horizon_steps={str(t): 1 / (1 - t) for t in (0.9, 0.99, 0.996, 0.999, 0.9995)},
    horizon_epochs_0996=1 / (1 - 0.996) / steps_per_epoch,
    tau_at_fraction={str(f): M.tau_schedule(int(f * K), K, 0.996) for f in (0, 0.25, 0.5, 0.75, 0.9, 1.0)},
    frac_of_training_tau_above_0999=sum(M.tau_schedule(k, K, 0.996) > 0.999 for k in range(0, K + 1, 100)) / len(range(0, K + 1, 100)),
    batch_to_steps_batch512_1000ep=int(1000 * 1281167 / 512),
)

# 7. 매개변수·계산 산술 (ResNet-50 1×)
enc = 25_557_032 - 2_049_000  # torchvision ResNet-50 전체 − fc(2048×1000+1000)
proj = M.mlp_params(2048, 4096, 256, False)
pred = M.mlp_params(256, 4096, 256, False)
online = enc + proj + pred
OUT["params"] = dict(
    encoder=enc, projector=proj, predictor=pred, online_total=online, online_plus_target=2 * online,
    kept_after_training=enc,
    heads_fraction_of_online=(proj + pred) / online,
    train_cost_vs_supervised_fwdbwd_units=(2 * 3 + 2 * 1) / 3,
    imgs_per_s_total=1000 * 1281167 / (8 * 3600), imgs_per_s_per_core=1000 * 1281167 / (8 * 3600) / 512,
    imgs_per_core_per_step=4096 / 512,
)

# 8. 논문 표 재계산 (손으로 옮긴 값: 인용 위치는 03에 있음)
T19 = {  # (predictor, target) → top-1, β=1 행
    ("no_pred", "theta"): 69.4, ("no_pred", "sg"): 69.2, ("no_pred", "xi"): 70.7,
    ("pred", "theta"): 69.0, ("pred", "sg"): 70.1, ("pred", "xi"): 70.9,
}
OUT["table19_decomposition_beta1"] = {
    "no_predictor": dict(sg_effect=T19[("no_pred", "sg")] - T19[("no_pred", "theta")], ema_effect=T19[("no_pred", "xi")] - T19[("no_pred", "sg")]),
    "predictor": dict(sg_effect=T19[("pred", "sg")] - T19[("pred", "theta")], ema_effect=T19[("pred", "xi")] - T19[("pred", "sg")]),
    "seed_noise_note": "부록 F: 3시드 반범위가 0.25 이하면 ±를 생략. 즉 ±가 없는 칸의 반범위는 ≤0.25",
}
OUT["table_inconsistencies"] = [
    dict(item="ResNet-200 2x top-5", table1=94.8, table9=94.9),
    dict(item="predictor, target=θ, β=1 (SimCLR+predictor) top-1", table5b=69.1, table19=69.0),
    dict(item="SimCLR(β=1, no pred, no target) top-1, 300ep", table5b_table19=69.4, appendixF5=69.2, table16_table17_fig3=67.9),
    dict(item="predictor + stop-gradient of online, τ=0 (β=0) top-1", table5a_dagger=0.3, table19=5.5),
]
sup = {"R50x1": (74.3, 76.5, 76.4), "R50x2": (77.4, 77.8, 79.9), "R50x4": (78.6, 78.9, 80.7), "R200x2": (79.6, None, 80.1)}
OUT["gap_to_supervised"] = {
    k: dict(vs_SimCLR_paper_baseline=(None if v[1] is None else round(v[1] - v[0], 2)), vs_own_RandAugment_baseline=round(v[2] - v[0], 2))
    for k, v in sup.items()
}
OUT["fewer_params_claim"] = dict(R200x2=250, R50x4=375, fewer_fraction_vs_R50x4=1 - 250 / 375)
se = lambda p: math.sqrt(p * (1 - p) / 50000) * 100  # 50,000 ImageNet 검증 이미지, 표본 추출 오차만
OUT["binomial_se_pp"] = dict(at_74_3=se(0.743), diff_74_3_vs_73_0=math.sqrt(2) * se(0.743), z_diff=1.3 / (math.sqrt(2) * se(0.743)))
OUT["batch_size_table16"] = dict(
    BYOL_drop_4096_to_256=72.5 - 71.8, SimCLR_drop_4096_to_256=67.9 - 64.3, BYOL_drop_4096_to_128=72.5 - 69.6, SimCLR_drop_4096_to_128=67.9 - 63.6,
)
OUT["augmentation_table17"] = dict(
    remove_color=dict(BYOL=72.5 - 63.4, SimCLR=67.9 - 45.7), crop_only=dict(BYOL=72.5 - 59.4, SimCLR=67.9 - 40.3),
    simclr_crop_only_relative_loss=(67.9 - 40.3) / 67.9,
)

# 9. 표 3 승패 재계산 (12개 분류 데이터: Food101 CIFAR10 CIFAR100 Birdsnap SUN397 Cars Aircraft VOC2007 DTD Pets Caltech-101 Flowers)
names = "Food101 CIFAR10 CIFAR100 Birdsnap SUN397 Cars Aircraft VOC2007 DTD Pets Caltech101 Flowers".split()
T3 = {
    "lin": {"BYOL": [75.3, 91.3, 78.4, 57.2, 62.2, 67.8, 60.6, 82.5, 75.5, 90.4, 94.2, 96.1],
            "SimCLR_repro": [72.8, 90.5, 74.4, 42.4, 60.6, 49.3, 49.8, 81.4, 75.7, 84.6, 89.3, 92.6],
            "SimCLR": [68.4, 90.6, 71.6, 37.4, 58.8, 50.3, 50.3, 80.5, 74.5, 83.6, 90.3, 91.2],
            "Sup": [72.3, 93.6, 78.3, 53.7, 61.9, 66.7, 61.0, 82.8, 74.9, 91.5, 94.5, 94.7]},
    "ft": {"BYOL": [88.5, 97.8, 86.1, 76.3, 63.7, 91.6, 88.1, 85.4, 76.2, 91.7, 93.8, 97.0],
           "SimCLR_repro": [87.5, 97.4, 85.3, 75.0, 63.9, 91.4, 87.6, 84.5, 75.4, 89.4, 91.7, 96.6],
           "SimCLR": [88.2, 97.7, 85.9, 75.9, 63.5, 91.3, 88.1, 84.1, 73.2, 89.2, 92.1, 97.0],
           "Sup": [88.3, 97.5, 86.4, 75.8, 64.3, 92.1, 86.0, 85.0, 74.6, 92.1, 93.3, 97.6]},
}
res = {}
for mode, d in T3.items():
    for other in ("SimCLR_repro", "SimCLR", "Sup"):
        diffs = [round(a - b, 1) for a, b in zip(d["BYOL"], d[other])]
        res[f"{mode}_BYOL_vs_{other}"] = dict(wins=sum(x > 0 for x in diffs), ties=sum(x == 0 for x in diffs), losses=sum(x < 0 for x in diffs),
                                              loss_datasets=[(n, x) for n, x in zip(names, diffs) if x < 0])
OUT["table3_wins"] = res

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_checks_results.json"), "w") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
