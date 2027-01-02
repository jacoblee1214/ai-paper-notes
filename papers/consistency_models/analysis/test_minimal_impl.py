"""minimal_impl.py 성질 테스트. 학습 없음, 몬테카를로 없음(구적법, 분위수 격자, 결정적 이분법)."""
import math

import pytest
import torch

from minimal_impl import (
    DT, EPS, GMM1D, T, T_MAX, CDFixedPoint, TabFixedPoint, TinyNet, cd_loss, cd_pair_loss, cm_param, cm_time_grid,
    consistency_from_F, ct_mu_code, ct_mu_paper, ct_pair_loss, ct_scales_code, ct_scales_paper, ct_variance_term,
    exact_consistency, expected_over_y_n, gauss_consistency, gauss_hermite, hard_switch, lipschitz_on_grid,
    mixture_quantiles, multistep_law, normal_quantiles, oracle_F, pf_velocity, quantile_grid, rk4_flow, solver_step,
    theorem1_step, w2_to_gmm,
)

TOY_A = GMM1D([0.5, 0.5], [-0.5, 0.5], [0.1, 0.1])
TOY_B = GMM1D([0.6, 0.3, 0.1], [-0.4, 0.3, 0.9], [0.15, 0.05, 0.3])
TOY_G = GMM1D([1.0], [0.3], [0.4])


def rms(e):
    return float(torch.sqrt((e ** 2).mean()))


def log2_slope(a, b, na, nb):
    return math.log2(b / a) / math.log2(nb / na)


# ---- 1. 정확한 일관성 함수 ---------------------------------------------------------
@pytest.mark.parametrize("t", [0.01, 0.5, 5.0, 80.0])
def test_quantile_map_equals_gaussian_closed_form(t):
    sd = math.sqrt(0.16 + t ** 2)
    x = 0.3 + sd * normal_quantiles(33)[2:-2]
    assert float((exact_consistency(TOY_G, x, t) - gauss_consistency(x, t, 0.3, 0.4)).abs().max()) < 1e-12


@pytest.mark.parametrize("g", [TOY_A, TOY_B, TOY_G])
def test_boundary_condition_of_exact_function(g):
    x = g.noisy_quantile(quantile_grid(65), EPS)
    assert float((exact_consistency(g, x, EPS) - x).abs().max()) < 1e-11


@pytest.mark.parametrize("g", [TOY_A, TOY_B])
def test_exact_function_is_constant_along_pf_ode_trajectories(g):
    """PF ODE를 RK4로 독립 적분한 끝점과 분위수 사상이 같다(1차원 단조 사상의 유일성)."""
    x = g.noisy_quantile(quantile_grid(9), 80.0)
    ref = rk4_flow(g, x, 80.0, EPS, 1500)
    assert float((ref - exact_consistency(g, x, 80.0)).abs().max()) < 1e-8


def test_self_consistency_between_two_times():
    g = TOY_A
    x = g.noisy_quantile(quantile_grid(9), 5.0)
    xm = rk4_flow(g, x, 5.0, 0.5, 600)
    assert float((exact_consistency(g, x, 5.0) - exact_consistency(g, xm, 0.5)).abs().max()) < 1e-9


def test_lemma1_score_is_minus_posterior_mean_of_noise_over_t():
    g = TOY_A
    xs = torch.linspace(-6, 7, 200001, dtype=DT)
    pd = (g.w * torch.exp(-0.5 * ((xs[:, None] - g.m) / g.s) ** 2) / (g.s * math.sqrt(2 * math.pi))).sum(-1)
    for t in (0.3, 1.0):
        for xt in (-0.4, 0.1, 0.9):
            lik = torch.exp(-0.5 * ((xt - xs) / t) ** 2)
            num = torch.trapezoid(pd * lik * (xt - xs) / t ** 2, xs)
            den = torch.trapezoid(pd * lik, xs)
            assert float(-num / den) == pytest.approx(float(g.score(T(xt), t)), abs=1e-8)


def test_derivative_of_exact_function_is_density_ratio_and_gaussian_lipschitz_below_one():
    """f*'(x, t) = p_t(x) / p_eps(f*(x, t)). 가우시안에서는 상수 sqrt((s^2 + eps^2) / (s^2 + t^2)) <= 1."""
    r = math.sqrt((0.16 + EPS ** 2) / (0.16 + 1.0))
    x = T([-0.3, 0.2, 0.5])
    h = 1e-6
    d = (exact_consistency(TOY_G, x + h, 1.0) - exact_consistency(TOY_G, x - h, 1.0)) / (2 * h)
    assert float((d - r).abs().max()) < 1e-6


def test_lipschitz_constant_of_exact_function_explodes_for_bimodal_data_at_the_gap():
    """대칭 두 봉우리에서 x = 0의 도함수는 p_t(0) / p_eps(0) = sqrt((s^2+eps^2)/(s^2+t^2)) exp(m^2/2 (1/(s^2+eps^2) - 1/(s^2+t^2)))."""
    t = 1.0
    s2, m = 0.01, 0.5
    pred = math.sqrt((s2 + EPS ** 2) / (s2 + t ** 2)) * math.exp(0.5 * m ** 2 * (1 / (s2 + EPS ** 2) - 1 / (s2 + t ** 2)))
    h = 1e-8
    d = (exact_consistency(TOY_A, T(h), t) - exact_consistency(TOY_A, T(-h), t)) / (2 * h)
    assert float(d) == pytest.approx(pred, rel=1e-3)
    assert pred > 1e4


# ---- 2. 매개화 --------------------------------------------------------------------
def test_boundary_condition_for_random_network_and_skip_coefficients():
    net = TinyNet(8, 32, seed=1)
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(0), dtype=DT)
    for v in ("paper", "full_shift"):
        p = cm_param(v, 0.5)
        assert float(p.c_skip(T(EPS))) == 1.0 and float(p.c_out(T(EPS))) == 0.0
        assert float((consistency_from_F(p, net, x, T(EPS)) - x).abs().max()) == 0.0
    assert float((consistency_from_F(cm_param("edm", 0.5), net, x, T(EPS)) - x).abs().max()) > 1e-3  # EDM 원식은 경계 조건을 깬다


def test_eq4_switch_is_discontinuous_but_eq5_is_continuous_at_eps():
    net = TinyNet(8, 32, seed=1)
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(0), dtype=DT)
    p = cm_param("paper", 0.5)
    d = 1e-6
    assert float((hard_switch(net, x, T(EPS + d)) - x).abs().max()) > 0.1
    assert float((consistency_from_F(p, net, x, T(EPS + d)) - x).abs().max()) < 1e-4


def test_time_derivative_of_eq5_at_eps_is_c_out_prime_times_F():
    net = TinyNet(8, 32, seed=1)
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(0), dtype=DT)
    p = cm_param("paper", 0.5)
    t = T(EPS).clone().requires_grad_(True)
    (dft,) = torch.autograd.grad(consistency_from_F(p, net, x, t).sum(), t)
    manual = (0.5 / math.sqrt(0.25 + EPS ** 2) * net(p.c_in(T(EPS)) * x, T(EPS))).sum()
    assert float(dft) == pytest.approx(float(manual), rel=1e-10)


def test_exact_function_time_derivative_at_eps_is_minus_velocity():
    t = T(EPS).clone().requires_grad_(True)
    x = T([0.0, 0.3, 0.7])
    (dtf,) = torch.autograd.grad(gauss_consistency(x, t, 0.3, 0.4).sum(), t)
    assert float(dtf) == pytest.approx(-float(pf_velocity(TOY_G, x, EPS).sum()), rel=1e-9)


def test_printed_c_out_denominator_is_immaterial():
    ts = torch.exp(torch.linspace(math.log(EPS * 1.0001), math.log(80.0), 500, dtype=DT))
    a, b = cm_param("paper", 0.5).c_out(ts), cm_param("full_shift", 0.5).c_out(ts)
    assert float(((a - b).abs() / b).max()) < 0.0025


def test_input_second_moment_is_one_but_target_F_is_not_unit_variance_at_small_t():
    g = TOY_A
    sd = math.sqrt(float(g.second_moment()))
    p = cm_param("paper", sd)
    for t, lo, hi in ((0.01, 0.0, 0.01), (80.0, 0.95, 1.05)):
        tt = T(t)
        m_in = expected_over_y_n(lambda y, n: (p.c_in(tt) * (y + n)) ** 2, g, tt, 32)
        m_F = expected_over_y_n(lambda y, n: oracle_F(p, g, y + n, tt) ** 2, g, tt, 32)
        assert float(m_in) == pytest.approx(1.0, abs=1e-12)
        assert lo <= float(m_F) <= hi


# ---- 3. 시간 격자, 솔버 ------------------------------------------------------------
def test_time_grid_endpoints_and_monotone():
    ts = cm_time_grid(18)
    assert float(ts[0]) == pytest.approx(EPS, rel=1e-12) and float(ts[-1]) == pytest.approx(80.0, rel=1e-12)
    assert bool((ts[1:] > ts[:-1]).all())


def test_solver_step_order_on_gaussian():
    """한 스텝 국소 오차: 오일러 h^2, 헌 h^3 (가우시안, t = 1 근방)."""
    g = TOY_G
    x = T([0.5])
    errs = {1: [], 2: []}
    for h in (0.1, 0.05):
        ref = rk4_flow(g, x, 1.0, 1.0 - h, 200)
        for order in (1, 2):
            errs[order].append(float((solver_step(g, x, 1.0, 1.0 - h, order) - ref).abs()))
    assert math.log2(errs[1][0] / errs[1][1]) == pytest.approx(2.0, abs=0.35)
    assert math.log2(errs[2][0] / errs[2][1]) == pytest.approx(3.0, abs=0.5)


# ---- 4. 증류 손실과 정리 1 ---------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
def test_cd_loss_is_exactly_zero_at_the_fixed_point(order):
    ts = cm_time_grid(8)
    assert float(cd_loss(CDFixedPoint(TOY_A, ts, order), TOY_A, ts, order, n_nodes=16)) == 0.0


def test_cd_loss_at_exact_function_scales_as_h_to_the_2p_plus_2():
    """l2 손실은 (국소 오차)^2이다: 오일러 N^-4, 헌 N^-6 (가우시안)."""
    g = TOY_G
    fs = lambda x, t: exact_consistency(g, x, t)
    for order, expect in ((1, -4.0), (2, -6.0)):
        a = float(cd_loss(fs, g, cm_time_grid(80), order, n_nodes=24))
        b = float(cd_loss(fs, g, cm_time_grid(160), order, n_nodes=24))
        assert log2_slope(a, b, 80, 160) == pytest.approx(expect, abs=0.3)


def test_fixed_point_error_order_matches_theorem1():
    """정리 1: sup 오차 O(dt^p). 오일러 p = 1, 헌 p = 2 (가우시안)."""
    g = TOY_G
    for order, expect in ((1, -1.0), (2, -2.0)):
        errs = []
        for N in (32, 64):
            ts = cm_time_grid(N)
            xT = g.noisy_quantile(quantile_grid(129), ts[-1])
            errs.append(float((CDFixedPoint(g, ts, order)(xT, ts[-1]) - exact_consistency(g, xT, ts[-1])).abs().max()))
        assert log2_slope(errs[0], errs[1], 32, 64) == pytest.approx(expect, abs=0.15)


def test_one_evaluation_of_the_fixed_point_equals_the_teacher_rollout():
    ts = cm_time_grid(7)
    x = 80.0 * normal_quantiles(17)
    y = x.clone()
    for k in range(len(ts) - 1, 0, -1):  # EDM 알고리즘 1 스타일로 독립 전사
        t, tn = ts[k], ts[k - 1]
        d = (y - TOY_A.denoise(y, t)) / t
        yn = y + (tn - t) * d
        d2 = (yn - TOY_A.denoise(yn, tn)) / tn
        y = y + (tn - t) * (0.5 * d + 0.5 * d2)
    assert float((CDFixedPoint(TOY_A, ts, 2)(x, ts[-1]) - y).abs().max()) == 0.0


def test_theorem1_recursion_inequality_holds_step_by_step():
    g, order, N = TOY_A, 2, 8
    ts = cm_time_grid(N)
    fp = CDFixedPoint(g, ts, order)
    for n in range(1, N):
        x_hi = g.noisy_quantile(quantile_grid(65), ts[n])
        x_lo, x_hat, e_hi, e_lo = theorem1_step(g, fp, ts[n], ts[n - 1], x_hi, order)
        lo = float(torch.minimum(x_lo, x_hat).min()) - 1e-3
        hi = float(torch.maximum(x_lo, x_hat).max()) + 1e-3
        L = lipschitz_on_grid(lambda z: fp.at_index(z, n - 1), lo, hi, 4001)
        assert float((e_hi.abs() - (e_lo.abs() + L * (x_hat - x_lo).abs())).max()) < 1e-12
        # e_{n+1} = f_theta(x_hat, t_n) - f*(x_n, t_n): CD 손실이 0이라는 조건이 쓰이는 곳
        assert float((e_hi - (fp.at_index(x_hat, n - 1) - exact_consistency(g, x_lo, ts[n - 1]))).abs().max()) < 1e-8


# ---- 5. 학습 손실, 정리 2, CT 고정점 -----------------------------------------------
def _model_1d(seed):
    net = TinyNet(1, 16, seed=seed)
    p = cm_param("paper", 0.5)

    def f(x, t):
        sh = x.shape
        return consistency_from_F(p, net, x.reshape(-1, 1), t).reshape(sh)

    def fdx(x, t):
        xx = x.reshape(-1).clone().requires_grad_(True)
        (d,) = torch.autograd.grad(f(xx, t).sum(), xx)
        return d.reshape(x.shape)
    return f, fdx


@pytest.mark.parametrize("g", [TOY_A, TOY_G])
def test_ct_minus_cd_second_order_coefficient_is_variance_term(g):
    """l2에서 L_CT - L_CD = dt^2 E[(df/dx)^2 Var(z | x_t)] + o(dt^2). 정리 2의 o(dt)는 두 손실이 모두 O(dt^2)라 2차에서야 정보를 준다."""
    f, fdx = _model_1d(3)
    t, h = 1.0, 1e-3
    tl = t * (1 - h)
    pred = float(ct_variance_term(fdx, g, T(t)))
    diff = float(ct_pair_loss(f, g, T(t), T(tl)) - cd_pair_loss(f, g, T(t), T(tl), 1))
    assert diff / (t - tl) ** 2 == pytest.approx(pred, rel=0.02)


@pytest.mark.parametrize("g", [TOY_A, TOY_G])
def test_theorem2_holds_nontrivially_when_target_network_differs_from_online(g):
    """theta^- != theta이면 두 손실이 O(1)이고 L_CT - L_CD = o(dt) (실제로는 O(dt^2))."""
    f, _ = _model_1d(3)
    fm, _ = _model_1d(4)
    t = 0.5
    rat = []
    for h in (0.05, 0.025):
        tl = t * (1 - h)
        lct = float(ct_pair_loss(f, g, T(t), T(tl), n_nodes=64, f_target=fm))
        lcd = float(cd_pair_loss(f, g, T(t), T(tl), 1, n_nodes=64, f_target=fm))
        assert lct > 1e-3 and lcd > 1e-3
        rat.append((lct - lcd) / (t - tl))
    assert rat[1] == pytest.approx(rat[0] / 2, rel=0.2)


def test_pair_losses_at_exact_function_have_different_orders_in_h():
    g = TOY_G
    fs = lambda x, t: exact_consistency(g, x, t)
    sq = lambda a, b: (a - b) ** 2
    ab = lambda a, b: (a - b).abs()
    h1, h2 = 0.025, 0.0125
    for metric, s_ct, s_cd in ((sq, -2.0, -4.0), (ab, -1.0, -2.0)):
        ct = [float(ct_pair_loss(fs, g, T(1.0), T(1.0 - h), metric, 64)) for h in (h1, h2)]
        cd = [float(cd_pair_loss(fs, g, T(1.0), T(1.0 - h), 1, metric, 64)) for h in (h1, h2)]
        assert math.log2(ct[1] / ct[0]) == pytest.approx(s_ct, abs=0.1)
        assert math.log2(cd[1] / cd[0]) == pytest.approx(s_cd, abs=0.15)
        assert ct[1] > 100 * cd[1]  # 정확한 f*에서 CT 손실은 CD 손실보다 훨씬 크다


@pytest.mark.parametrize("kind,order", [("cd1", 1), ("cd2", 2)])
def test_tabulated_fixed_point_reproduces_rollout(kind, order):
    ts = cm_time_grid(8)
    z = 80.0 * normal_quantiles(33)
    tab = TabFixedPoint(TOY_A, ts, kind, M=4001)
    assert float((tab(z, ts[-1]) - CDFixedPoint(TOY_A, ts, order)(z, ts[-1])).abs().max()) < 1e-3


def test_ct_fixed_point_matches_independent_nested_quadrature():
    """N = 3 격자에서 f_3(y) = E_{x|y}[ f_2(a y + (1-a) x) ], f_2(u) = E_{x'|u}[ a' u + (1-a') x' ] (f_1 = 항등)을 보간 없이 직접 계산한다."""
    g = TOY_B
    ts = cm_time_grid(3)
    a_nodes, w_nodes = gauss_hermite(40)

    def posterior_nodes(y, t):
        r, v = g._posterior(y, t)
        mu = g.m + g.s ** 2 / v * (y[:, None] - g.m)
        nu = g.s ** 2 * t ** 2 / v
        xs = mu[..., None] + math.sqrt(2.0) * torch.sqrt(nu)[None, :, None] * a_nodes
        return r, xs

    def f2(u):
        a2 = float(ts[0] / ts[1])
        return a2 * u + (1 - a2) * g.denoise(u, ts[1])   # f_1 = id이고 x의 조건부 평균만 필요

    y = T([-3.0, -0.5, 0.0, 1.0, 4.0]) * float(ts[2]) / 4
    a = float(ts[1] / ts[2])
    r, xs = posterior_nodes(y, ts[2])
    arg = a * y[:, None, None] + (1 - a) * xs
    direct = ((f2(arg) * w_nodes).sum(-1) * r).sum(-1)
    tab = TabFixedPoint(g, ts, "ct", M=8001)
    assert float((tab(y, ts[2]) - direct).abs().max()) < 1e-5


def test_ct_fixed_point_equals_cd_euler_for_gaussian_but_not_for_bimodal():
    """가우시안에서는 f_n이 선형이라 E[f(a y + (1-a) x)] = f(a y + (1-a) E x). 다봉 데이터에서는 옌센 간극이 남는다."""
    ts = cm_time_grid(8)
    for g, same in ((TOY_G, True), (TOY_A, False)):
        xT = g.noisy_quantile(quantile_grid(65), ts[-1])
        ct = TabFixedPoint(g, ts, "ct", M=4001)(xT, ts[-1])
        cd = CDFixedPoint(g, ts, 1)(xT, ts[-1])
        assert (rms(ct - cd) < 1e-5) == same


def test_ct_fixed_point_error_decays_slower_than_cd_euler_on_bimodal_data():
    g = TOY_A
    e_ct, e_cd = [], []
    for N in (32, 64):
        ts = cm_time_grid(N)
        xT = g.noisy_quantile(quantile_grid(129), ts[-1])
        ref = exact_consistency(g, xT, ts[-1])
        e_ct.append(rms(TabFixedPoint(g, ts, "ct", M=4001)(xT, ts[-1]) - ref))
        e_cd.append(rms(CDFixedPoint(g, ts, 1)(xT, ts[-1]) - ref))
    assert e_ct[1] > 3 * e_cd[1]
    assert log2_slope(e_ct[0], e_ct[1], 32, 64) > log2_slope(e_cd[0], e_cd[1], 32, 64) + 0.3


# ---- 6. 다단계 표집 ----------------------------------------------------------------
def test_mixture_quantiles_of_a_single_atom_is_the_normal_quantile():
    q = quantile_grid(9)
    x = mixture_quantiles(T([0.7]), 0.4, q)
    assert float((x - (0.7 + 0.4 * torch.special.ndtri(q))).abs().max()) < 1e-9


def test_exact_function_gives_exact_law_for_any_number_of_steps():
    fstar = lambda x, t: exact_consistency(TOY_A, x, t)
    for taus in ([], [T(1.0)], [T(5.0), T(0.3)]):
        assert w2_to_gmm(multistep_law(fstar, taus, n_atoms=512), TOY_A) < 1e-4


def test_prior_mismatch_of_nonzero_mean_data_has_closed_form_and_multistep_shrinks_it():
    m, s = 0.3, 0.4
    fG = lambda x, t: exact_consistency(TOY_G, x, t)
    rT = math.sqrt((s ** 2 + EPS ** 2) / (s ** 2 + T_MAX ** 2))
    pred1 = math.sqrt((m * rT) ** 2 + (rT * T_MAX - math.sqrt(s ** 2 + EPS ** 2)) ** 2)
    w1 = w2_to_gmm(multistep_law(fG, [], n_atoms=512), TOY_G)
    assert w1 == pytest.approx(pred1, rel=1e-3)
    w2 = w2_to_gmm(multistep_law(fG, [T(1.0)], n_atoms=512), TOY_G)
    assert w2 < w1 / 2


def test_two_step_sampling_beats_one_step_for_imperfect_consistency_model():
    g = TOY_A
    ts = cm_time_grid(12)
    f = CDFixedPoint(g, ts, 1)
    w1 = w2_to_gmm(multistep_law(f, [], n_atoms=512), g)
    w2 = min(w2_to_gmm(multistep_law(f, [ts[i]], n_atoms=512), g) for i in (2, 3, 4))
    assert w2 < 0.8 * w1


# ---- 7. 연속 시간 -------------------------------------------------------------------
def test_continuous_time_residual_vanishes_for_exact_function_only():
    from torch.func import jvp
    xg = T([-0.4, 0.0, 0.3, 0.9, 2.0])
    for t in (0.01, 0.3, 2.0, 40.0):
        x = xg * (1 + t)
        v = pf_velocity(TOY_G, x, t)
        _, gg = jvp(lambda xx, tt: gauss_consistency(xx, tt, 0.3, 0.4), (x, T(t)), (v, T(1.0)))
        assert float(gg.abs().max()) < 1e-12
    f, _ = _model_1d(5)
    x = T([-0.4, 0.0, 0.3, 0.9])
    _, gg = jvp(f, (x, T(0.5)), (pf_velocity(TOY_A, x, 0.5), T(1.0)))
    assert rms(gg) > 0.05


# ---- 8. 일정 산술 ---------------------------------------------------------------------
def test_ct_schedule_endpoints():
    K, s0, s1 = 800_000, 2, 150
    assert ct_scales_paper(0, K, s0, s1) == s0
    assert ct_scales_paper(K, K, s0, s1) == s1 + 1
    assert ct_scales_code(0, K, s0, s1) == s0 and ct_scales_code(K, K, s0, s1) == s1 + 1
    ns = [ct_scales_paper(int(K * f), K, s0, s1) for f in (0, 0.25, 0.5, 0.75, 1.0)]
    assert ns == sorted(ns)


def test_official_code_ema_start_differs_from_paper_formula():
    """논문: mu(0) = exp(s0 log mu0 / N(0)) = mu0. 공식 코드는 분모에 +1 하기 전의 scales를 써서 mu(0) = mu0^s0."""
    K, s0, s1, mu0 = 800_000, 2, 150, 0.9
    assert ct_mu_paper(0, K, s0, s1, mu0) == pytest.approx(mu0)
    assert ct_mu_code(0, K, s0, s1, mu0) == pytest.approx(mu0 ** s0)
    for f in (0.25, 0.5, 1.0):  # 뒤로 갈수록 차이가 거의 사라진다
        k = int(K * f)
        assert abs(ct_mu_paper(k, K, s0, s1, mu0) - ct_mu_code(k, K, s0, s1, mu0)) < 1e-4
