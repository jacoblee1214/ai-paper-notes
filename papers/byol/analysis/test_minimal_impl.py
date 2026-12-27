"""BYOL 최소 구현의 성질 테스트. 학습 없음, float64, CPU. 가중치 갱신은 많아야 10스텝."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

DT = M.DT


def views(seed=0, B=4, d=16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, d, generator=g, dtype=DT), torch.randn(B, d, generator=g, dtype=DT)


# ---- 1. 손실 식 (식 2) -----------------------------------------------------------------


def test_loss_is_2_minus_2cos():
    g = torch.Generator().manual_seed(1)
    p, z = torch.randn(7, 8, generator=g, dtype=DT), torch.randn(7, 8, generator=g, dtype=DT)
    assert torch.allclose(M.regression_loss(p, z), M.regression_loss_cos(p, z), atol=1e-12)
    assert (M.regression_loss(p, z) >= -1e-12).all() and (M.regression_loss(p, z) <= 4 + 1e-12).all()


def test_loss_extremes():
    a = torch.tensor([[1.0, 0.0]], dtype=DT)
    assert M.regression_loss(a, 3 * a).item() == pytest.approx(0, abs=1e-12)
    assert M.regression_loss(a, torch.tensor([[0.0, 2.0]], dtype=DT)).item() == pytest.approx(2, abs=1e-12)
    assert M.regression_loss(a, -a).item() == pytest.approx(4, abs=1e-12)


def test_loss_scale_invariant_and_gradient_structure():
    g = torch.Generator().manual_seed(2)
    p = torch.randn(5, 6, generator=g, dtype=DT).requires_grad_(True)
    z = torch.randn(5, 6, generator=g, dtype=DT)
    M.regression_loss(p, z).sum().backward()
    grad = p.grad.clone()
    assert torch.allclose(M.regression_loss(7 * p.detach(), 0.1 * z), M.regression_loss(p.detach(), z), atol=1e-12)
    # 기울기는 p에 직교하고(정규화), p를 c배 하면 1/c배가 된다(차수 −1 동차)
    assert (grad * p.detach()).sum(-1).abs().max() < 1e-12
    p2 = (3 * p.detach()).requires_grad_(True)
    M.regression_loss(p2, z).sum().backward()
    assert torch.allclose(p2.grad, grad / 3, atol=1e-12)


def test_pseudocode_loss_differs_by_constant_same_gradient():
    g = torch.Generator().manual_seed(3)
    p = torch.randn(5, 6, generator=g, dtype=DT).requires_grad_(True)
    z = torch.randn(5, 6, generator=g, dtype=DT)
    a, b = M.regression_loss(p, z), M.regression_loss_pseudocode(p, z)
    assert torch.allclose(a - b, torch.full_like(a, 2.0), atol=1e-12)
    ga = torch.autograd.grad(a.sum(), p)[0]
    gb = torch.autograd.grad(b.sum(), p)[0]
    assert torch.allclose(ga, gb, atol=1e-12)


# ---- 2. 대칭화 (식 3) -----------------------------------------------------------------


def test_symmetric_loss_invariant_to_swapping_views():
    on, tg = M.make_net(0), M.make_net(1)
    v1, v2 = views()
    assert M.byol_loss(on, tg, v1, v2).item() == pytest.approx(M.byol_loss(on, tg, v2, v1).item(), abs=1e-12)


def test_symmetric_loss_is_sum_of_two_directions_and_asymmetric_one_is_not_swap_invariant():
    on, tg = M.make_net(0), M.make_net(1)
    v1, v2 = views()
    with torch.no_grad():
        o1, o2, t1, t2 = on(v1), on(v2), tg(v1), tg(v2)
        d12 = M.regression_loss(o1["p"], t2["z"]).mean().item()
        d21 = M.regression_loss(o2["p"], t1["z"]).mean().item()
    assert M.byol_loss(on, tg, v1, v2).item() == pytest.approx(d12 + d21, abs=1e-12)
    assert abs(d12 - d21) > 1e-6  # 한 방향만 쓰면 뷰를 바꿀 때 값이 달라진다


# ---- 3. stop-gradient: 타깃 쪽 기울기 0 -------------------------------------------------------


@pytest.mark.parametrize("mode", ["no_grad", "detach"])
def test_stop_gradient_gives_no_gradient_to_target(mode):
    on, tg = M.make_net(0), M.make_net(1)
    v1, v2 = views()
    M.byol_loss(on, tg, v1, v2, target_mode=mode).backward()
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in tg.parameters())
    assert M.flat_grad(on).abs().max() > 0


def test_without_stop_gradient_target_gets_gradient():
    on, tg = M.make_net(0), M.make_net(1)
    v1, v2 = views()
    M.byol_loss(on, tg, v1, v2, target_mode="none").backward()
    assert M.flat_grad(tg).abs().max() > 1e-6


def test_no_grad_and_detach_give_same_online_gradient():
    v1, v2 = views()
    on1, tg1 = M.make_net(0), M.make_net(1)
    on2, tg2 = M.make_net(0), M.make_net(1)
    g1 = M.grad_of(lambda: M.byol_loss(on1, tg1, v1, v2, "no_grad"), on1)
    g2 = M.grad_of(lambda: M.byol_loss(on2, tg2, v1, v2, "detach"), on2)
    assert torch.allclose(g1, g2, atol=1e-12)


def test_separate_target_copy_equals_online_with_stop_gradient():
    """ξ = θ인 복사본 타깃과, 같은 모듈에 stop-gradient를 건 것은 온라인 기울기가 같다."""
    v1, v2 = views()
    on = M.make_net(0)
    tg = M.make_target(on, same_init=True)
    g_copy = M.grad_of(lambda: M.byol_loss(on, tg, v1, v2, "no_grad"), on)
    g_same = M.grad_of(lambda: M.byol_loss(on, on, v1, v2, "no_grad"), on)
    assert torch.allclose(g_copy, g_same, atol=1e-12)


# ---- 4. EMA 식 (식 1) -------------------------------------------------------------------


def test_ema_one_step_value():
    on, tg = M.make_net(0), M.make_net(1)
    tau = 0.996
    xi0 = [p.detach().clone() for p in tg.parameters()]
    th = [p.detach().clone() for p in on.parameters()]
    M.ema_update(tg, on, tau)
    for p, x, t in zip(tg.parameters(), xi0, th):
        assert torch.allclose(p, tau * x + (1 - tau) * t, atol=1e-14)
    # 온라인은 그대로, 타깃은 θ 쪽으로 (1−τ) 비율만큼 이동
    for p, t in zip(on.parameters(), th):
        assert torch.equal(p, t)


def test_ema_limits_and_pseudocode_form_and_no_gradient_needed():
    on, tg = M.make_net(0), M.make_net(1)
    xi0 = [p.detach().clone() for p in tg.parameters()]
    M.ema_update(tg, on, 1.0)  # τ=1: 타깃 불변
    assert all(torch.equal(p, x) for p, x in zip(tg.parameters(), xi0))
    M.ema_update(tg, on, 0.0)  # τ=0: 복사
    assert all(torch.allclose(p, q) for p, q in zip(tg.parameters(), on.parameters()))
    a, b = M.make_net(5), M.make_net(6)
    a2 = M.make_net(5)
    M.ema_update(a, on, 0.9)
    M.ema_update_pseudocode(a2, on, 0.9)
    assert all(torch.allclose(p, q, atol=1e-14) for p, q in zip(a.parameters(), a2.parameters()))
    assert all(not p.requires_grad or p.grad is None for p in a.parameters())  # EMA는 기울기를 쓰지 않는다


def test_ema_constant_theta_converges_geometrically_in_10_steps():
    on, tg = M.make_net(0), M.make_net(1)
    xi0 = [p.detach().clone() for p in tg.parameters()]
    tau = 0.9
    for _ in range(10):
        M.ema_update(tg, on, tau)
    for p, x, t in zip(tg.parameters(), xi0, on.parameters()):
        assert torch.allclose(p, t + tau**10 * (x - t), atol=1e-12)


def test_ema_is_exponential_average_of_theta_history():
    """θ가 매 스텝 변할 때 ξ_n = τⁿξ_0 + (1−τ)Σ τ^{n−1−k}θ_k (순수 산술, 10스텝)."""
    g = torch.Generator().manual_seed(0)
    xi = torch.randn(5, generator=g, dtype=DT)
    xi0 = xi.clone()
    thetas = [torch.randn(5, generator=g, dtype=DT) for _ in range(10)]
    tau = 0.97
    for t in thetas:
        xi = tau * xi + (1 - tau) * t
    assert torch.allclose(xi, M.ema_closed_form(xi0, thetas, tau), atol=1e-13)


def test_tau_schedule():
    K, tb = 1000, 0.996
    assert M.tau_schedule(0, K, tb) == pytest.approx(tb, abs=1e-15)
    assert M.tau_schedule(K, K, tb) == pytest.approx(1.0, abs=1e-15)
    assert M.tau_schedule(K // 2, K, tb) == pytest.approx(1 - (1 - tb) / 2, abs=1e-12)
    taus = [M.tau_schedule(k, K, tb) for k in range(K + 1)]
    assert all(b >= a - 1e-15 for a, b in zip(taus, taus[1:]))


def test_sgd_steps_target_tracks_ema_of_online_history():
    """10스텝: 온라인은 SGD로만 움직이고 타깃은 식 (1)의 재귀를 정확히 따른다."""
    v1, v2 = views()
    on = M.make_net(0)
    tg = M.make_target(on, same_init=False, seed=7)
    xi0 = [p.detach().clone() for p in tg.parameters()]
    tau = 0.99
    losses, thetas, xis = M.sgd_steps(on, tg, v1, v2, lr=0.05, tau=tau, steps=10)
    assert all(math.isfinite(x) for x in losses)
    for j, x0 in enumerate(xi0):
        hist = [th[j] for th in thetas]
        assert torch.allclose(xis[-1][j], M.ema_closed_form(x0, hist, tau), atol=1e-11)
    with pytest.raises(AssertionError):
        M.sgd_steps(on, tg, v1, v2, lr=0.05, tau=tau, steps=11)


# ---- 5. 예측기 유무에 따른 기울기 구조 ------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_predictor_and_xi_equals_theta_sg_gradient_is_exactly_half_of_full_gradient(seed):
    """예측기가 없고 ξ=θ이면 대칭 stop-gradient 손실의 기울기는 전체 기울기의 정확히 절반이다(손실이 두 인수에서 대칭이므로)."""
    v1, v2 = views(seed)
    net = M.make_net(seed, use_predictor=False)
    g_sg = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
    g_full = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "none"), net)
    assert g_full.abs().max() > 1e-6
    assert torch.allclose(g_sg, 0.5 * g_full, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_with_predictor_sg_gradient_is_not_proportional_to_full_gradient(seed):
    v1, v2 = views(seed)
    net = M.make_net(seed, use_predictor=True)
    g_sg = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
    g_full = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "none"), net)
    cos = (g_sg @ g_full / (g_sg.norm() * g_full.norm())).item()
    assert cos < 0.999
    assert not torch.allclose(g_sg, 0.5 * g_full, atol=1e-6)


def test_collapsed_encoder_is_stationary_without_predictor():
    """인코더가 상수를 내면(가중치 0) 예측기 없는 손실은 0이고 기울기도 0이다: 붕괴는 전역 최소이자 정류점."""
    net = M.make_net(0, use_predictor=False)
    with torch.no_grad():
        net.encoder[0].weight.zero_()
    v1, v2 = views()
    g = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
    assert M.byol_loss(net, net, v1, v2).item() == pytest.approx(0, abs=1e-12)
    assert g.abs().max() < 1e-8


def test_collapsed_encoder_is_stationary_with_matching_predictor_but_not_with_random_one():
    """예측기가 있어도 붕괴 상태는 정류점이 될 수 있다(논문 3.2절도 바람직하지 않은 평형이 있다고 인정한다)."""
    v1, v2 = views()
    net = M.make_net(0, use_predictor=True)
    with torch.no_grad():
        net.encoder[0].weight.zero_()
    # 상수 입력 → BN 출력은 β=0 → 예측기 출력은 마지막 bias. 임의 bias에서는 손실이 0이 아니고 예측기 기울기가 0이 아니다.
    loss_rand = M.byol_loss(net, net, v1, v2).item()
    g_rand = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
    assert loss_rand > 1e-3 and g_rand.abs().max() > 1e-6
    with torch.no_grad():
        z = net(v1)["z"][0]
        net.predictor.net[3].bias.copy_(z)  # 예측기 출력 = 타깃 투영 = 상수 c
    g = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
    assert M.byol_loss(net, net, v1, v2).item() == pytest.approx(0, abs=1e-12)
    assert g.abs().max() < 1e-8


def test_byol_dynamics_not_conservative_in_euclidean_metric():
    """F(θ,ξ)=(−∇θL, −(1−τ)(ξ−θ))의 야코비안은 대칭이 아니다: 어떤 L의 유클리드 경사 하강이 아님.
    (3.2절의 가설은 모든 L에 대한 주장이고, 이 테스트는 유클리드 계량에서의 확인일 뿐이다.)"""
    dims = (4, 4, 3)
    P = M.tiny_n_params(*dims)
    g = torch.Generator().manual_seed(0)
    u = 0.5 * torch.randn(2 * P, generator=g, dtype=DT)
    v1, v2 = views(0, 4, 4)
    tau = 0.9
    J = torch.autograd.functional.jacobian(lambda x: M.tiny_field(x, v1, v2, dims, tau), u)
    asym = (J - J.T).norm() / J.norm()
    assert asym > 0.1
    # 블록: J_ξθ = (1−τ)I 인데 J_θξ = −∂²L/∂θ∂ξ 는 (1−τ)I가 아니다
    assert torch.allclose(J[P:, :P], (1 - tau) * torch.eye(P, dtype=DT), atol=1e-12)
    assert (J[:P, P:] - (1 - tau) * torch.eye(P, dtype=DT)).norm() > 1e-3


# ---- 6. 최적 예측기와 조건부 분산 (식 4, 5, 부록 H, I.2) -----------------------------------------


def make_joint(n=5, m=3, d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(n, m, generator=g, dtype=DT)
    w = w / w.sum()
    zt = torch.randn(n, m, d, generator=g, dtype=DT)
    return w, zt


def test_optimal_predictor_is_conditional_mean_and_mse_equals_expected_conditional_variance():
    w, zt = make_joint()
    part = [[0, 1], [2], [3, 4]]
    q_star = [M.cell_stats(w, zt, c)[1] for c in part]
    mse = M.mse_of_predictor(w, zt, part, q_star)
    assert mse.item() == pytest.approx(M.expected_cond_var(w, zt, part).item(), abs=1e-13)
    # 피타고라스: 어떤 q든 E||q−z'||² = E||q*−z'||² + E||q−q*||²
    g = torch.Generator().manual_seed(9)
    q = [qs + torch.randn(2, generator=g, dtype=DT) for qs in q_star]
    extra = sum(M.cell_stats(w, zt, c)[0] * (qq - qs).pow(2).sum() for c, qq, qs in zip(part, q, q_star))
    assert M.mse_of_predictor(w, zt, part, q).item() == pytest.approx(mse.item() + extra.item(), abs=1e-12)


def test_finer_partition_never_increases_expected_conditional_variance_all_52_partitions():
    """정보를 버리면(분할을 거칠게 하면) E[Σ Var(z'|z_θ)]는 줄지 않는다. 5개 점의 모든 분할 52개, 모든 세분 쌍을 열거."""
    w, zt = make_joint(5, 3, 2, seed=4)
    parts = list(M.set_partitions(range(5)))
    assert len(parts) == 52
    cv = [M.expected_cond_var(w, zt, p).item() for p in parts]
    pairs = 0
    for a, ca in zip(parts, cv):
        for b, cb in zip(parts, cv):
            if M.refines(a, b):
                pairs += 1
                assert ca <= cb + 1e-12
    assert pairs > 52
    coarsest = [p for p in parts if len(p) == 1][0]
    assert max(cv) == pytest.approx(M.expected_cond_var(w, zt, coarsest).item(), abs=1e-12)  # 상수 투영이 최악


def test_conditional_variance_monotonicity_holds_in_expectation_but_not_pointwise():
    """논문 3.2절의 'Var(X|Y,Z) ≤ Var(X|Y)'는 기댓값으로만 성립한다. 점별 반례: Y는 상수, Z가 X의 꼬리를 가린다."""
    # Z=0 (확률 0.9): X=0, Z=1 (확률 0.1): X = ±5 반반
    xs = torch.tensor([0.0, 5.0, -5.0], dtype=DT)
    p = torch.tensor([0.9, 0.05, 0.05], dtype=DT)
    var_y = (p * xs.pow(2)).sum() - ((p * xs).sum()) ** 2  # Var(X|Y): Y 상수
    pz1 = p[1:] / p[1:].sum()
    var_z1 = (pz1 * xs[1:].pow(2)).sum() - ((pz1 * xs[1:]).sum()) ** 2  # Var(X|Y, Z=1)
    assert var_z1 > var_y  # 점별로는 커진다
    exp_var_yz = p[0] * 0 + p[1:].sum() * var_z1  # E[Var(X|Y,Z)]
    assert exp_var_yz <= var_y + 1e-12  # 기댓값으로는 작거나 같다


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_envelope_theorem_for_optimal_linear_predictor(seed):
    """부록 H: 예측기가 최적이면 Q*의 θ 의존을 무시한 기울기(BYOL 방향)가 전체 기울기와 같다.
    닫힌 식의 최적 선형 예측기(부록 I.2, B=4, F=3)로 정확히 확인한다."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4, 5, generator=g, dtype=DT)
    Zt = torch.randn(4, 3, generator=g, dtype=DT)
    W = torch.randn(5, 3, generator=g, dtype=DT).requires_grad_(True)

    def grad_with(detach):
        W.grad = None
        Z = X @ W
        M.linear_predictor_loss(Z, Zt, M.optimal_linear_predictor(Z, Zt, detach)).backward()
        return W.grad.clone()

    assert torch.allclose(grad_with(True), grad_with(False), atol=1e-10)
    # 정규 방정식: Q*에서 ∂L/∂Q = 0
    Z = (X @ W).detach()
    Q = M.optimal_linear_predictor(Z, Zt, True).clone().requires_grad_(True)
    gq = torch.autograd.grad(M.linear_predictor_loss(Z, Zt, Q), Q)[0]
    assert gq.abs().max() < 1e-10
    # 손실값 = 잔차 ||(I−P_Z)Z'||²
    P = Z @ torch.linalg.solve(Z.T @ Z, Z.T)
    assert M.linear_predictor_loss(Z, Zt, Q).item() == pytest.approx(((torch.eye(4, dtype=DT) - P) @ Zt).pow(2).sum().item(), abs=1e-10)


def test_envelope_identity_fails_for_non_optimal_predictor():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4, 5, generator=g, dtype=DT)
    Zt = torch.randn(4, 3, generator=g, dtype=DT)
    W = torch.randn(5, 3, generator=g, dtype=DT).requires_grad_(True)
    Z = X @ W
    Qs = M.optimal_linear_predictor(Z, Zt, False)
    Q = Qs + 0.5 * torch.randn(3, 3, generator=g, dtype=DT)  # Q*에서 벗어난 예측기
    # Q가 θ에 의존하지 않는 상수일 때의 기울기와, Q = Q* + 상수 오프셋으로 θ에 의존할 때의 기울기는 다르다
    g_const = torch.autograd.grad(M.linear_predictor_loss(Z, Zt, Q.detach()), W, retain_graph=True)[0]
    g_dep = torch.autograd.grad(M.linear_predictor_loss(Z, Zt, Q), W)[0]
    assert (g_const - g_dep).abs().max() > 1e-3


# ---- 7. InfoNCE^{α,β}와 BYOL의 관계 (식 6–8, 부록 F.4) -----------------------------------------------


def sims(B=4, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    a, b = torch.randn(B, d, generator=g, dtype=DT), torch.randn(B, d, generator=g, dtype=DT)
    return M.cosine_matrix(a, a), M.cosine_matrix(a, b), a, b


def test_byol_loss_is_two_minus_infonce_with_beta_zero():
    S_vv, S_vvp, p, zt = sims()
    one_direction = M.regression_loss(p, zt).mean()
    assert one_direction.item() == pytest.approx(2 - M.infonce_alpha_beta(S_vv, S_vvp, 0.1, 0.0).item(), abs=1e-12)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 2.0])
def test_eq8_equals_scaled_eq11_and_eq13(alpha):
    S_vv, S_vvp, _, _ = sims(seed=3)
    B = S_vv.shape[0]
    eq8 = M.infonce_alpha_beta(S_vv, S_vvp, alpha, 1.0)
    assert eq8.item() == pytest.approx(2 * alpha * (M.infonce_eq11(S_vv, S_vvp, alpha) - math.log(B)).item(), abs=1e-11)
    assert eq8.item() / (2 * alpha) == pytest.approx(M.infonce_eq13(S_vv, S_vvp, alpha).item(), abs=1e-11)
    assert M.infonce_eq11(S_vv, S_vvp, alpha).item() <= math.log(B) + 1e-12  # InfoNCE 상한 ln B
    assert eq8.item() < 0


# ---- 8. 매개변수 산술 ------------------------------------------------------------------------


def test_param_count_formula_matches_torch():
    net = M.make_net(0, d_in=16, d_enc=32, d_hid=64, d_proj=8, bias_last=True)
    enc = 16 * 32 + 32
    assert M.n_params(net) == enc + M.mlp_params(32, 64, 8, True) + M.mlp_params(8, 64, 8, True)
    net2 = M.make_net(0, bias_last=False)
    assert M.n_params(net) - M.n_params(net2) == 8 + 8
    # ResNet-50(1×) 사영기·예측기 (2048→4096→256, 256→4096→256), 마지막 bias 없음(공식 코드)
    assert M.mlp_params(2048, 4096, 256, False) == 9_449_472
    assert M.mlp_params(256, 4096, 256, False) == 2_109_440
