"""03의 수치를 만드는 스크립트. 결과는 results.json. 학습·가중치·몬테카를로 없음, 고정 시드만.

실행(저장소 루트가 아니라 analysis/ 에서): python3 run_checks.py
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (DT, LN_RATE, F, cluster_setup, consensus_rates, discrete_layers, field_general,  # noqa: E402
                          field_hom, first_token_equilibria, first_token_field, fit_rate, fit_rate_band, gen,
                          hom_a, hom_coeffs, integrate, mixed_init, pair_vars, pd_matrix, phi_rate_2d,
                          phi_rate_2d_paper, positive_angle_init, randn, s6_closed_form, s6_recurrence,
                          sink_importance, sorted_real_eigs, tangent_jacobian, unit)

R = {}

# 1. S6 재귀 = 닫힌 꼴, 동질 = 일반(variant j)
g = gen(1)
D, N, L = 6, 4, 10
X = unit(randn(g, L, D)); SB, SC = randn(g, N, D), randn(g, N, D)
Sd = 0.7 * randn(g, D, D); a = torch.rand(D, generator=g, dtype=DT) + 0.3
R["s6_recurrence_vs_closed_form_maxabs"] = float((s6_recurrence(X, SB, SC, Sd, a) - s6_closed_form(X, SC.T @ SB, Sd, a)).abs().max())
alpha = 0.5 * randn(g, D); S = (lambda M: (M + M.T) / 2)(randn(g, D, D))
Sd2 = alpha[:, None].repeat(1, D); a2 = torch.full((D,), 0.6, dtype=DT)
fg = field_general(X, S, Sd2, a2)
R["hom_variant_j_vs_general_maxabs"] = float((field_hom(X, S, alpha, 0.6, "j") - fg).abs().max())
R["hom_variant_l_vs_general_maxabs"] = float((field_hom(X, S, alpha, 0.6, "l") - fg).abs().max())

# 2. 이산 층 -> 흐름
g = gen(4)
D, N, L = 8, 4, 6
X0 = unit(randn(g, L, D)); SB, SC = 0.7 * randn(g, N, D), 0.7 * randn(g, N, D)
Sd = 0.5 * randn(g, D, D); a = torch.rand(D, generator=g, dtype=DT) + 0.3
SBC = SC.T @ SB
_, tr, _ = integrate(lambda X, t: field_general(X, SBC, Sd, a), X0, 2.0, 0.01)
errs = {n: float((discrete_layers(X0, 2.0 / n, n, SBC, Sd, a) - tr[-1]).abs().max()) for n in (32, 64, 128, 256)}
R["discrete_layers_error_by_n"] = errs
ks = list(errs)
R["discrete_layers_error_ratios"] = [errs[ks[i]] / errs[ks[i + 1]] for i in range(3)]

# 3. 첫 토큰
Dn = 6
S6 = pd_matrix(Dn, 11, 0.5)
y0 = torch.tensor([0.9, 0.5, 0.7, 0.2, 0.4, 0.3], dtype=DT); y0 = y0 / y0.norm()
I = torch.eye(Dn, dtype=DT)
ts, tr, dr = integrate(lambda y, t: first_token_field(y, S6, I), y0, 40.0, 0.025)
R["thm35_limit_err_vs_e_d0"] = float((tr[-1] - I[int(y0.argmax())]).abs().max())
R["thm35_fit_rate"] = fit_rate_band(ts, tr[:, 1].abs(), hi=1e-2, lo=1e-9)
R["thm35_pred_rate_S_d0d0_times_ln((1+e)/2)"] = float(S6[0, 0]) * LN_RATE
R["thm35_norm_drift"] = dr
_, tr, _ = integrate(lambda y, t: first_token_field(y, S6, I), -y0, 80.0, 0.025)
R["neg_orthant_Sdelta_I_limit"] = tr[-1].tolist()
R["neg_orthant_equal_point"] = -1 / math.sqrt(Dn)
_, tr, _ = integrate(lambda y, t: first_token_field(y, S6, -I), -y0, 40.0, 0.025)
R["neg_orthant_Sdelta_minusI_limit"] = tr[-1].tolist()
yt = torch.tensor([1, 1, 0.3, 0.2, 0.1, 0.05], dtype=DT); yt = yt / yt.norm()
_, tr, _ = integrate(lambda y, t: first_token_field(y, S6, I), yt, 40.0, 0.025)
R["tie_limit"] = tr[-1].tolist()
Sdr = randn(gen(5), 3, 3)
eq = first_token_equilibria(Sdr)
R["equilibria_D3_count"] = len(eq)
R["equilibria_D3_max_field_norm"] = max(float(first_token_field(e, pd_matrix(3, 1), Sdr).abs().max()) for e in eq)

# 4. D = 2
lam = torch.tensor([1.0, 2.0], dtype=DT); Sd22 = torch.tensor([[0.8, 0.1], [-0.3, 0.9]], dtype=DT)
n = 400000
phi = (torch.arange(n, dtype=DT) + 0.5) * (2 * math.pi / n)
Fv = phi_rate_2d(phi, lam, Sd22)
s = torch.sign(Fv); idx = (s != torch.roll(s, -1)).nonzero().flatten().tolist()
zs = [(float(phi[i]) + math.pi / n) for i in idx]
R["d2_zero_angles_deg"] = [round(math.degrees(z), 3) for z in zs]
R["d2_zero_stable"] = [bool(Fv[i] > 0) and bool(Fv[(i + 1) % n] < 0) for i in idx]
pr, br = phi_rate_2d_paper(phi[::5000], lam, Sd22)
ref = phi_rate_2d(phi[::5000], lam, Sd22)
R["d2_printed_formula_maxdev"] = float((pr - ref).abs().max())
R["d2_bracketed_formula_maxdev"] = float((br - ref).abs().max())

# 5. 동질 흐름 (D = 8, L = 5)
cfg = cluster_setup(); S, alpha, a, x1, D, L = cfg["S"], cfg["alpha"], cfg["a"], cfg["x1"], cfg["D"], cfg["L"]
gam = float(x1 @ S @ x1)
R["cluster_gamma"] = gam
R["cluster_opnorm_S"] = float(torch.linalg.matrix_norm(S, 2))
X0, kinit = positive_angle_init(cfg)
R["cluster_positive_init_seed_index"] = kinit
for v in ("j", "l"):
    ts, tr, dr = integrate(lambda X, t: field_hom(X, S, alpha, a, v), X0, 40.0, 0.025)
    U = tr @ S @ tr.transpose(1, 2)
    lm = consensus_rates(S, alpha, x1, a, [1] * L, v)
    d2 = (tr[:, 1] - x1).norm(dim=-1)
    R[f"cluster_{v}"] = dict(lambda_i=lm.tolist(), fit_rate_token2=fit_rate_band(ts, d2), min_U=float(U.min()),
                             max_U=float(U.max()), final_dist_sum=float((tr[-1] - x1).norm(dim=-1).sum()),
                             norm_drift=dr)
    # 정합 상태 선형화
    errs = {}
    for signs in ([1] * L, [1, -1, 1, 1, -1], [1, -1, -1, -1, -1]):
        Xs = torch.stack([sg * x1 for sg in signs])
        f = lambda Xq, v=v: field_hom(Xq, S, alpha, a, v)
        ev = sorted_real_eigs(tangent_jacobian(f, Xs, list(range(1, L))))
        pred = torch.sort(-consensus_rates(S, alpha, x1, a, signs, v).repeat_interleave(D - 1)).values
        errs[str(signs)] = dict(max_eig_err=float((ev - pred).abs().max()),
                                lambda_i=consensus_rates(S, alpha, x1, a, signs, v).tolist())
    R[f"consensus_spectrum_{v}"] = errs
    # 안장점
    u = unit(S @ x1); w = randn(gen(7), D); xi = unit(w - (w @ u) * u)
    sad = {}
    for Lc in (3, 5):
        Xs = torch.stack([x1] * (Lc - 1) + [xi])
        f = lambda Xq, v=v: field_hom(Xq, S, alpha, a, v)
        ev = sorted_real_eigs(tangent_jacobian(f, Xs, list(range(1, Lc))))
        aL = hom_a(Xs, alpha, a, v)[Lc - 1, : Lc - 1]
        sad[str(Lc)] = dict(max_eig=float(ev[-1]), gamma_sum_a_Lj=gam * float(aL.sum()), a_L1=float(aL[0]),
                            gamma_a_L1=gam * float(aL[0]), n_zero=int((ev.abs() < 1e-9).sum()), n_pos=int((ev > 1e-9).sum()))
    R[f"saddle_{v}"] = sad
    # 혼합 부호
    Xm, km = mixed_init(cfg)
    ts, tr, _ = integrate(lambda X, t: field_hom(X, S, alpha, a, v), Xm, 60.0, 0.025)
    sf = torch.sign(tr[-1] @ x1)
    dist = (tr - sf[None, :, None] * x1).norm(dim=-1)
    lmm = consensus_rates(S, alpha, x1, a, sf.tolist(), v)
    R[f"mixed_{v}"] = dict(final_signs=sf.tolist(), lambda_i=lmm.tolist(), fit_token2=fit_rate_band(ts, dist[:, 1]),
                           fit_sum=fit_rate_band(ts, dist.sum(-1)), final_dist_max=float(dist[-1].max()))

# 6. Lemma B.10 잔차
XB = unit(randn(gen(12), 6, D))
res = 0.0
for v in ("j", "l"):
    Fv_ = field_hom(XB, S, alpha, a, v)
    Xd = Fv_ @ XB.T + XB @ Fv_.T; Ud = Fv_ @ S @ XB.T + XB @ S @ Fv_.T
    XX, U = pair_vars(XB, S); aij = hom_a(XB, alpha, a, v)
    for i in range(6):
        for j in range(i + 1):
            rx = sum(aij[i, k] * U[i, k] * (XX[k, j] - XX[i, k] * XX[i, j]) for k in range(i)) + \
                 sum(aij[j, k] * U[j, k] * (XX[k, i] - XX[j, k] * XX[j, i]) for k in range(j))
            ru = sum(aij[i, k] * U[i, k] * (U[k, j] - XX[i, k] * U[i, j]) for k in range(i)) + \
                 sum(aij[j, k] * U[j, k] * (U[k, i] - XX[j, k] * U[j, i]) for k in range(j))
            res = max(res, abs(float(Xd[i, j] - rx)), abs(float(Ud[i, j] - ru)))
R["lemma_B10_max_residual"] = res

# 7. 양의 각 조건 위반: U_31 부호 반전
D3 = 3; S3 = torch.eye(D3, dtype=DT); al3 = torch.tensor([0.5, 0.2, 0.0], dtype=DT)
pt = lambda d: torch.tensor([math.cos(math.radians(d)), math.sin(math.radians(d)), 0.0], dtype=DT)
ts, tr, _ = integrate(lambda X, t: field_hom(X, S3, al3, 0.5, "j"), torch.stack([pt(0), pt(25.8), pt(-87)]), 30.0, 0.025)
U3 = tr @ S3 @ tr.transpose(1, 2)
R["flip_U31_initial"] = float(U3[0, 2, 0]); R["flip_U32_initial"] = float(U3[0, 2, 1]); R["flip_U31_final"] = float(U3[-1, 2, 0])
R["flip_final_inner_with_x1"] = [float(tr[-1, i] @ tr[0, 0]) for i in range(3)]

# 8. 예외 집합
u = unit(S @ x1); w = randn(gen(9), D); xi = unit(w - (w @ u) * u)
f2 = lambda X, t: field_hom(X, S, alpha, a, "j")
_, trs, _ = integrate(f2, torch.stack([x1, xi]), 10.0, 0.025)
R["stuck_displacement"] = float((trs[-1, 1] - xi).norm())
ts, trp, _ = integrate(f2, torch.stack([x1, unit(xi + 1e-3 * u)]), 60.0, 0.025)
dl = F.softplus(torch.stack([x1, xi]) @ alpha)
R["departure_growth_fit"] = -fit_rate(ts, (trp[:, 1] @ S @ x1).abs(), 0.0, 4.0)
R["departure_growth_pred_gamma_a21"] = gam * float(dl[0] * torch.exp(-a * dl[1]))

# 9. 시간 의존
Sinf = pd_matrix(D, 21, 0.6); avec = 0.6 * unit(randn(gen(31), D)); ainf = 0.4
Sf = lambda t: Sinf + (S - Sinf) * math.exp(-t)
alf = lambda t: avec + (alpha - avec) * math.exp(-t)
af = lambda t: ainf + (a - ainf) * math.exp(-t)
ts, tr, _ = integrate(lambda X, t: field_hom(X, Sf(t), alf(t), af(t), "j"), X0, 50.0, 0.025)
R["time_dependent"] = dict(fit=fit_rate_band(ts, (tr[:, 1] - x1).norm(dim=-1)),
                           pred=float(consensus_rates(Sinf, avec, x1, ainf, [1] * L, "j")[0]),
                           x1_const=float((tr[:, 0] - x1).abs().max()))

# 10. 은닉 어텐션 sink 중요도(합의 상태)
T = 16
Xc = x1[None].repeat(T, 1)
A = hom_coeffs(Xc, S, alpha, a, "j") + torch.eye(T, dtype=DT) * gam * float(F.softplus(alpha @ x1))
R["consensus_sink_importance_T16"] = sink_importance(A).tolist()

# 11. D = 64, 토큰 32
cl = cluster_setup(D=64, L=32, seed=5, a=0.3, shift=1.0)
XL, kl = positive_angle_init(cl, spread=0.06)
ts, tr, dr = integrate(lambda X, t: field_hom(X, cl["S"], cl["alpha"], cl["a"], "j"), XL, 60.0, 0.05)
lm = consensus_rates(cl["S"], cl["alpha"], cl["x1"], cl["a"], [1] * 32, "j")
R["large_D64_L32"] = dict(lambda_2=float(lm[0]), fit=fit_rate_band(ts, (tr[:, 1] - cl["x1"]).norm(dim=-1)),
                          final_dist_sum=float((tr[-1] - cl["x1"]).norm(dim=-1).sum()), norm_drift=dr, gamma=float(cl["x1"] @ cl["S"] @ cl["x1"]))

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as fh:
    json.dump(R, fh, indent=1, ensure_ascii=False)
print("ok", len(R), "keys")
