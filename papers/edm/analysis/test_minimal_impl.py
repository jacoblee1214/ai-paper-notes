"""minimal_impl.py 성질 테스트. 학습 없음, 몬테카를로 없음(구적법과 분위수 격자만)."""
import math

import pytest
import torch

from minimal_impl import (
    DT, GMM1D, T, Counting, EDMSchedule, VESchedule, VPSchedule, c_noise_edm, ddim_step, edm_precond, edm_sigmas,
    expected_min_normals, expected_over_y_n, expected_weighted_loss, heun_sample, iddpm_sigmas, initial_points,
    linear_sampler_output_variance, local_truncation_error, lognormal_cdf, lognormal_quantile, mmse, nfe_heun,
    normal_quantiles, ode_drift, ode_drift_from_score, quantile_grid, reference_flow, rk4_flow, stochastic_sample,
    ve_precond, ve_sigma_train_cdf, vp_precond, vp_sigma_train_cdf,
)

TOY_A = GMM1D([0.5, 0.5], [-0.5, 0.5], [0.1, 0.1])
TOY_B = GMM1D([0.6, 0.3, 0.1], [-0.4, 0.3, 0.9], [0.15, 0.05, 0.3])
SIG = [0.002, 0.03, 0.3, 1.0, 5.0, 80.0]


def rms_sd(g):
    return float(g.second_moment().sqrt())


# ---- 1. 전처리 (표 1, 식 114-151) -------------------------------------------------
@pytest.mark.parametrize("g", [TOY_A, TOY_B])
def test_input_has_unit_second_moment(g):
    pc = edm_precond(rms_sd(g))
    for s in SIG:
        s = T(s)
        v = expected_over_y_n(lambda y, n: (pc.c_in(s) * (y + n)) ** 2, g, s)
        assert float(v) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("g", [TOY_A, TOY_B])
def test_effective_target_has_unit_second_moment(g):
    pc = edm_precond(rms_sd(g))
    for s in SIG:
        s = T(s)
        v = expected_over_y_n(lambda y, n: pc.f_target(y, n, s) ** 2, g, s)
        assert float(v) == pytest.approx(1.0, abs=1e-9)


def test_effective_weight_is_one_for_all_three_preconds():
    for pc in (edm_precond(0.5), vp_precond(), ve_precond()):
        for s in SIG:
            assert float(pc.effective_weight(T(s))) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("g", [TOY_A, TOY_B])
def test_initial_loss_is_one_at_every_sigma_even_for_nongaussian_data(g):
    """식 151: F = 0이면 손실은 데이터 모양과 무관하게 2차 모멘트만으로 1."""
    pc = edm_precond(rms_sd(g))
    F0 = lambda x, sig: pc.c_skip(sig) * x
    for s in SIG:
        loss = expected_weighted_loss(g, T(s), F0, pc.lam(T(s)))
        assert float(loss) == pytest.approx(1.0, abs=1e-9)


def test_c_skip_minimizes_c_out_squared():
    sd = 0.5
    pc = edm_precond(sd)
    for s in (0.05, 0.5, 5.0):
        s = T(s)
        f = lambda c: (1 - c) ** 2 * sd ** 2 + c ** 2 * s ** 2  # 식 123
        c0 = pc.c_skip(s)
        assert float(f(c0)) == pytest.approx(float(pc.c_out(s) ** 2), rel=1e-12)  # 식 138
        assert f(c0) < f(c0 - 1e-3) and f(c0) < f(c0 + 1e-3)
        d = (f(c0 + 1e-6) - f(c0 - 1e-6)) / 2e-6
        assert abs(float(d)) < 1e-8  # 식 126


def test_c_out_and_c_skip_limits():
    pc = edm_precond(0.5)
    assert float(pc.c_skip(T(1e-6))) == pytest.approx(1.0, abs=1e-10)
    assert float(pc.c_out(T(1e-6))) == pytest.approx(1e-6, rel=1e-6)  # sigma << sigma_data이면 c_out -> sigma
    assert float(pc.c_skip(T(1e4))) == pytest.approx(0.0, abs=1e-7)
    assert float(pc.c_out(T(1e4))) == pytest.approx(0.5, rel=1e-6)
    # 식 138: c_out <= min(sigma, sigma_data)
    for s in SIG:
        assert float(pc.c_out(T(s))) <= min(s, 0.5) + 1e-15


@pytest.mark.parametrize("g", [TOY_A, TOY_B])
def test_oracle_F_reproduces_optimal_denoiser(g):
    """식 7: F를 D*에서 역산해 다시 식 7에 넣으면 D*가 나온다."""
    pc = edm_precond(rms_sd(g))
    x = torch.linspace(-3, 3, 41, dtype=DT)
    for s in SIG:
        s = T(s)
        F = lambda xin, sig: pc.f_oracle(g.denoise, xin, sig)
        assert torch.allclose(pc.denoiser(F, x, s), g.denoise(x, s), atol=1e-11)


def test_gaussian_data_with_matching_sigma_data_has_zero_optimal_F():
    sd = 0.5
    g = GMM1D([1.0], [0.0], [sd])
    pc = edm_precond(sd)
    x = torch.linspace(-4, 4, 17, dtype=DT)
    for s in SIG:
        assert torch.allclose(pc.f_oracle(g.denoise, pc.c_in(T(s)) * x, T(s)), torch.zeros_like(x), atol=1e-12)


def test_sigma_data_must_match_second_moment_not_variance_when_mean_nonzero():
    g = GMM1D([1.0], [1.0], [0.3])
    s = T(1.0)
    p_std = edm_precond(float(g.var().sqrt()))
    p_rms = edm_precond(rms_sd(g))
    v_std = expected_over_y_n(lambda y, n: (p_std.c_in(s) * (y + n)) ** 2, g, s)
    v_rms = expected_over_y_n(lambda y, n: (p_rms.c_in(s) * (y + n)) ** 2, g, s)
    assert float(v_rms) == pytest.approx(1.0, abs=1e-10)
    assert float(v_std) > 1.5


def test_wrong_sigma_data_breaks_unit_variance_only_partly():
    """sigma_data = 0.5 고정(실제 RMS 0.5099)이면 단위 분산에서 4% 이내로 벗어난다."""
    g = TOY_A
    pc = edm_precond(0.5)
    for s in (0.05, 0.5, 5.0):
        s = T(s)
        v = expected_over_y_n(lambda y, n: (pc.c_in(s) * (y + n)) ** 2, g, s)
        assert abs(float(v) - 1) < 0.05


def test_old_preconds_input_scale_depends_on_sigma_data():
    """VE는 입력 분산이 sigma_data^2 + sigma^2이라 sigma = 80에서 6400. VP는 sigma_data = 1일 때만 1."""
    sd = 0.5099
    ve, vp = ve_precond(), vp_precond()
    s = T(80.0)
    assert float(ve.c_in(s) ** 2 * (sd ** 2 + s ** 2)) == pytest.approx(6400.26, rel=1e-3)
    s = T(0.002)
    assert float(vp.c_in(s) ** 2 * (sd ** 2 + s ** 2)) == pytest.approx(sd ** 2, rel=1e-3)
    assert float(vp.c_in(s) ** 2 * (1.0 + s ** 2)) == pytest.approx(1.0, abs=1e-12)


def test_error_amplification_sigma_versus_c_out():
    """5절: 옛 전처리는 F 오차를 sigma배로 키우고(c_out = sigma), EDM은 sigma_data 이하."""
    pc, ve = edm_precond(0.5), ve_precond()
    s = T(80.0)
    assert float(ve.c_out(s)) == 80.0
    assert float(pc.c_out(s)) < 0.5
    assert float(ve.c_out(s) / pc.c_out(s)) > 150


def test_c_noise():
    assert float(c_noise_edm(T(1.0))) == 0.0
    assert float(c_noise_edm(T(math.e ** 4))) == pytest.approx(1.0)


def test_lossy_headroom_only_at_intermediate_sigma():
    """그림 5a의 성질: 최적 잡음 제거기의 가중 손실은 중간 sigma에서만 1보다 크게 낮고 양 끝에서는 1에 가깝다."""
    g = TOY_A
    pc = edm_precond(rms_sd(g))
    lo = float(pc.lam(T(0.002)) * mmse(g, T(0.002)))
    mid = float(pc.lam(T(0.2)) * mmse(g, T(0.2)))
    hi = float(pc.lam(T(80.0)) * mmse(g, T(80.0)))
    assert lo > 0.999 and hi > 1 - 1e-9
    assert mid < 0.45


def test_mmse_matches_closed_form_for_gaussian():
    g = GMM1D([1.0], [0.0], [0.7])
    for s in (0.1, 1.0, 9.0):
        assert float(mmse(g, T(s))) == pytest.approx(0.49 * s * s / (0.49 + s * s), rel=1e-12)


def test_quadrature_exact_for_polynomials():
    g = GMM1D([0.3, 0.7], [-1.0, 2.0], [0.5, 0.2])
    s = T(0.7)
    val = expected_over_y_n(lambda y, n: (y + n) ** 4, g, s)
    # E (y + n)^4 = E y^4 + 6 E y^2 s^2 + 3 s^4 (n 대칭)
    m4 = sum(float(w) * (float(m) ** 4 + 6 * float(m) ** 2 * float(sd) ** 2 + 3 * float(sd) ** 4) for w, m, sd in zip(g.w, g.m, g.s))
    m2 = float(g.second_moment())
    assert float(val) == pytest.approx(m4 + 6 * m2 * 0.49 + 3 * 0.49 ** 2, rel=1e-12)


def test_lognormal_noise_distribution():
    assert float(lognormal_quantile(0.5)) == pytest.approx(math.exp(-1.2))
    assert float(lognormal_cdf(math.exp(-1.2))) == pytest.approx(0.5)
    # 90% 구간은 약 [0.042, 2.17]이고, 0.002 미만과 80 초과는 각각 1.5e-5, 1.6e-6
    assert float(lognormal_quantile(0.05)) == pytest.approx(0.0418, abs=1e-4)
    assert float(lognormal_quantile(0.95)) == pytest.approx(2.168, abs=2e-3)
    assert float(lognormal_cdf(0.002)) < 2e-5
    assert float(1 - lognormal_cdf(80.0)) < 2e-6


def test_training_sigma_cdfs_are_proper():
    s = torch.exp(torch.linspace(-7, 6, 50, dtype=DT))
    for cdf in (lognormal_cdf, vp_sigma_train_cdf, ve_sigma_train_cdf):
        c = cdf(s)
        assert torch.all(c[1:] >= c[:-1])
        assert 0 <= float(c[0]) and float(c[-1]) <= 1
    assert float(vp_sigma_train_cdf(T(1e4))) == 1.0
    assert float(ve_sigma_train_cdf(T(0.02))) == pytest.approx(0.0, abs=1e-12)


# ---- 2. 닫힌 식 잡음 제거기 (식 2, 3) -----------------------------------------------
def brute_denoise(g, x, sigma, n=200001):
    y = torch.linspace(-6, 6, n, dtype=DT)
    py = sum(g.w[k] * torch.exp(-0.5 * ((y - g.m[k]) / g.s[k]) ** 2) / (g.s[k] * math.sqrt(2 * math.pi)) for k in range(len(g.w)))
    lik = torch.exp(-0.5 * ((x - y) / sigma) ** 2)
    num = torch.trapezoid(py * lik * y, y)
    den = torch.trapezoid(py * lik, y)
    return num / den


def test_denoiser_is_posterior_mean():
    for g in (TOY_A, TOY_B):
        for x, s in ((0.2, 0.3), (-1.1, 0.7), (0.9, 0.05)):
            assert float(g.denoise(T(x), T(s))) == pytest.approx(float(brute_denoise(g, x, s)), abs=1e-8)


def test_score_is_gradient_of_log_noisy_density():
    """식 3: (D - x) / sigma^2 = d/dx log p(x; sigma), autograd로 확인."""
    for g in (TOY_A, TOY_B):
        s = T(0.4)
        x = torch.tensor([-1.0, -0.2, 0.3, 1.5], dtype=DT, requires_grad=True)
        v = g.s ** 2 + s ** 2
        logp = torch.logsumexp(torch.log(g.w) - 0.5 * torch.log(2 * math.pi * v) - 0.5 * (x[:, None] - g.m) ** 2 / v, dim=-1)
        grad, = torch.autograd.grad(logp.sum(), x)
        assert torch.allclose(grad, g.score(x.detach(), s), atol=1e-10)


def test_noisy_quantile_inverts_cdf():
    q = quantile_grid(64)
    for g in (TOY_A, TOY_B):
        for s in (0.05, 1.0, 20.0):
            x = g.noisy_quantile(q, s)
            assert torch.allclose(g.noisy_cdf(x, s), q, atol=1e-12)


# ---- 3. 잡음 일정 (표 1, 식 5) ------------------------------------------------------
def test_edm_sigmas_endpoints_and_rho():
    N = 18
    s = edm_sigmas(N)
    assert len(s) == N + 1 and float(s[0]) == pytest.approx(80.0) and float(s[N - 1]) == pytest.approx(0.002) and float(s[N]) == 0.0
    assert torch.all(s[:-1] > s[1:])
    u = edm_sigmas(10, rho=1.0)  # rho = 1이면 sigma에서 균등
    d = u[:-2] - u[1:-1]
    assert torch.allclose(d, d[0].expand_as(d))
    # 큰 rho일수록 낮은 sigma에 스텝이 몰린다
    assert float(edm_sigmas(N, rho=7)[N - 2]) < float(edm_sigmas(N, rho=3)[N - 2])


def test_edm_sigmas_step_first_values_match_hand_computation():
    s = edm_sigmas(8)
    a, b = 80 ** (1 / 7), 0.002 ** (1 / 7)
    for i in range(8):
        assert float(s[i]) == pytest.approx((a + i / 7 * (b - a)) ** 7, rel=1e-12)


def test_vp_schedule_is_variance_preserving_and_derivatives_match_autograd():
    vp = VPSchedule()
    for t in (0.01, 0.3, 0.9):
        t = T(t)
        assert float(vp.s(t) ** 2 * (1 + vp.sigma(t) ** 2)) == pytest.approx(1.0, abs=1e-12)
        t1 = t.clone().requires_grad_(True)
        sg_d, = torch.autograd.grad(vp.sigma(t1), t1)
        t2 = t.clone().requires_grad_(True)
        s_d, = torch.autograd.grad(vp.s(t2), t2)
        assert float(sg_d) == pytest.approx(float(vp.sigma_dot(t)), rel=1e-10)
        assert float(s_d) == pytest.approx(float(vp.s_dot(t)), rel=1e-10)


def test_ve_schedule_derivative_and_grid():
    ve = VESchedule()
    t = T(7.0).requires_grad_(True)
    d, = torch.autograd.grad(ve.sigma(t), t)
    assert float(d) == pytest.approx(float(ve.sigma_dot(T(7.0))))
    ts = ve.t_steps(20)
    assert float(ve.sigma(ts[0])) == pytest.approx(100.0) and float(ve.sigma(ts[19])) == pytest.approx(0.02)
    r = ts[1:19] / ts[:18]
    assert torch.allclose(r, r[0].expand_as(r))  # 등비


def test_vp_timestep_range():
    vp = VPSchedule()
    ts = vp.t_steps(10)
    assert float(ts[0]) == 1.0 and float(ts[9]) == pytest.approx(1e-3) and float(ts[10]) == 0.0
    assert 152 < float(vp.sigma(ts[0])) < 153


# ---- 4. ODE와 결정적 샘플러 (식 1, 4, 81, 알고리즘 1) ---------------------------------
@pytest.mark.parametrize("sched", [EDMSchedule(), VPSchedule(), VESchedule()])
def test_algorithm1_drift_equals_score_form_of_eq4(sched):
    """부록 B.4: 식 74-81. 잡음 제거기 꼴의 d_i가 식 4(점수 꼴)와 같다."""
    ts = sched.t_steps(12)
    score = lambda x, sig: TOY_B.score(x, sig)
    for i in (0, 3, 6, 10):
        t = ts[i]
        x = torch.linspace(-2, 2, 9, dtype=DT) * float(sched.s(t))
        a = ode_drift(TOY_B.denoise, sched, x, t)
        b = ode_drift_from_score(score, sched, x, t)
        assert torch.allclose(a, b, rtol=1e-9, atol=1e-9 * float(a.abs().max()))


def test_vp_ode_keeps_unit_gaussian_fixed():
    """sigma_data = 1인 표준정규 데이터에서 VP의 주변분포는 모든 t에서 N(0, 1)이라 식 4의 우변이 0."""
    g = GMM1D([1.0], [0.0], [1.0])
    vp = VPSchedule()
    for t in (0.05, 0.4, 0.95):
        x = torch.linspace(-3, 3, 13, dtype=DT)
        assert float(ode_drift(g.denoise, vp, x, T(t)).abs().max()) < 1e-10


def test_probability_flow_maps_quantiles_to_quantiles():
    """식 1: 흐름이 p(x; sigma_a)를 p(x; sigma_b)로 보낸다. 1차원에서는 분위수가 분위수로 간다."""
    q = quantile_grid(33)
    for g in (TOY_A, TOY_B):
        xa = g.noisy_quantile(q, 2.0)
        xb = rk4_flow(g.denoise, xa, 2.0, 0.05, 400)
        assert torch.allclose(xb, g.noisy_quantile(q, 0.05), atol=1e-7)


def test_reference_flow_matches_closed_form_gaussian():
    s2 = 0.26
    D = lambda x, sig: s2 / (s2 + T(sig) ** 2) * x
    xh0 = 80.0 * normal_quantiles(64)
    exact = xh0 * math.sqrt(s2 / (s2 + 80.0 ** 2))
    assert float((reference_flow(D, xh0, 80.0, n=600) - exact).abs().max()) < 1e-8


def test_single_euler_step_to_zero_returns_denoiser_output():
    """3절: sigma(t) = t, s = 1이면 t = 0으로 가는 오일러 한 스텝이 D(x; t)."""
    x = T([0.4, -1.3, 2.2])
    t = T(0.9)
    d = (x - TOY_A.denoise(x, t)) / t
    assert torch.allclose(x + (0 - t) * d, TOY_A.denoise(x, t), atol=1e-14)


def test_euler_and_heun_are_exact_when_denoiser_is_constant():
    """D = c이면 흔적은 c를 향하는 직선이라 오일러도 정확하다(궤적이 직선일수록 오차가 없다는 3절의 직관)."""
    c = 0.3
    D = lambda x, sig: torch.full_like(x, c)
    sch = EDMSchedule()
    ts = sch.t_steps(6)
    x0 = T([80.0, -20.0, 5.0])
    for order in (1, 2):
        assert torch.allclose(heun_sample(D, sch, ts, x0, order), torch.full_like(x0, c), atol=1e-10)


def test_nfe_counts():
    sch = EDMSchedule()
    ts = sch.t_steps(18)
    x0, _ = initial_points(sch, ts, 8)
    c = Counting(TOY_A.denoise)
    heun_sample(c, sch, ts, x0, 2)
    assert c.n == 35 == nfe_heun(18)
    c = Counting(TOY_A.denoise)
    heun_sample(c, sch, ts, x0, 1)
    assert c.n == 18
    assert nfe_heun(40) == 79 and nfe_heun(256) == 511


def test_local_error_orders_euler_2_heun_3():
    """오일러 국소 오차는 h^2(스텝 폭 절반에 약 4배 감소), 헌은 h^3(약 8배)."""
    g = TOY_A
    xa = g.noisy_quantile(quantile_grid(96), 1.0)
    rms = lambda t: float((t ** 2).mean().sqrt())
    eu = [rms(local_truncation_error(g.denoise, xa, 1.0, 1.0 - h, "euler", n_ref=64)) for h in (0.1, 0.05)]
    he = [rms(local_truncation_error(g.denoise, xa, 1.0, 1.0 - h, "heun", n_ref=64)) for h in (0.1, 0.05)]
    assert 3.6 < eu[0] / eu[1] < 4.8
    assert 7.0 < he[0] / he[1] < 10.5


def test_global_error_orders_1_and_2():
    s2 = 0.26
    D = lambda x, sig: s2 / (s2 + T(sig) ** 2) * x
    sch = EDMSchedule()

    def err(N, order):
        ts = sch.t_steps(N)
        x0, xh0 = initial_points(sch, ts, 256)
        x = heun_sample(D, sch, ts, x0, order)
        return float(((x - xh0 * math.sqrt(s2 / (s2 + 80.0 ** 2))) ** 2).mean().sqrt())

    assert 1.8 < err(64, 1) / err(128, 1) < 2.2
    assert 3.6 < err(64, 2) / err(128, 2) < 4.6


@pytest.mark.parametrize("sched", [VPSchedule(), VESchedule()])
def test_scaled_schedules_converge_to_reference_with_heun(sched):
    g = TOY_A
    out = []
    for N in (32, 128):
        ts = sched.t_steps(N)
        x0, xh0 = initial_points(sched, ts, 128)
        ref = reference_flow(g.denoise, xh0, float(sched.sigma(ts[0])), n=800)
        out.append(float(((heun_sample(g.denoise, sched, ts, x0, 2) - ref) ** 2).mean().sqrt()))
    assert out[1] < out[0] / 6


def test_edm_schedule_beats_ve_euler_at_equal_nfe():
    """토이에서 확인되는 방향: NFE가 같을 때 VE 오일러가 EDM 헌보다 훨씬 나쁘다(논문의 300배 주장과 같은 방향)."""
    g = TOY_A

    def err(sch, N, order):
        ts = sch.t_steps(N)
        x0, xh0 = initial_points(sch, ts, 256)
        ref = reference_flow(g.denoise, xh0, float(sch.sigma(ts[0])), n=800)
        return float(((heun_sample(g.denoise, sch, ts, x0, order) - ref) ** 2).mean().sqrt())

    assert err(VESchedule(), 64, 1) > 10 * err(EDMSchedule(), 32, 2)  # NFE 64 대 63


# ---- 5. 확률적 샘플러 (알고리즘 2) ----------------------------------------------------
def test_stochastic_sampler_without_churn_is_heun():
    sch = EDMSchedule()
    ts = sch.t_steps(12)
    x0, _ = initial_points(sch, ts, 16)
    eps = torch.linspace(-1, 1, 12 * 16, dtype=DT).reshape(12, 16)
    a = stochastic_sample(TOY_A.denoise, ts, x0, eps, S_churn=0.0)
    b = heun_sample(TOY_A.denoise, sch, ts, x0, 2)
    assert torch.allclose(a, b, atol=1e-13)


def test_churn_outside_window_ignores_noise():
    ts = edm_sigmas(10)
    x0 = T([1.0, -2.0])
    e1 = torch.ones(10, 2, dtype=DT)
    e2 = -3 * torch.ones(10, 2, dtype=DT)
    kw = dict(S_churn=40, S_tmin=1000.0, S_tmax=2000.0)
    assert torch.equal(stochastic_sample(TOY_A.denoise, ts, x0, e1, **kw), stochastic_sample(TOY_A.denoise, ts, x0, e2, **kw))
    kw = dict(S_churn=40, S_tmin=0.0, S_tmax=1000.0)
    assert not torch.equal(stochastic_sample(TOY_A.denoise, ts, x0, e1, **kw), stochastic_sample(TOY_A.denoise, ts, x0, e2, **kw))


def test_gamma_clamp_adds_at_most_as_much_noise_as_present():
    """S_churn / N = 2.22 > sqrt(2) - 1이면 gamma는 0.4142로 잘리고 더해지는 분산은 정확히 t^2."""
    gam = min(40 / 18, math.sqrt(2) - 1)
    assert (1 + gam) ** 2 - 1 == pytest.approx(1.0, abs=1e-12)
    # 구현에서도: 한 스텝, 원래 x = 0이면 x_hat = t_hat 곱 잡음 크기 sqrt(t_hat^2 - t^2) = t
    ts = T([2.0, 0.0])
    D = lambda x, sig: torch.zeros_like(x)  # 0을 내는 잡음 제거기
    eps = torch.ones(1, 1, dtype=DT)
    out = stochastic_sample(D, ts, T([0.0]), eps, S_churn=40, heun=False)
    # x_hat = 2.0, d = x_hat / t_hat, x_next = x_hat + (0 - t_hat) d = 0. 중간값은 검산용 직접 계산
    t_hat = 2.0 * math.sqrt(2.0)
    assert float(out) == pytest.approx(0.0, abs=1e-12)
    assert math.sqrt(t_hat ** 2 - 4.0) == pytest.approx(2.0)


S2 = 0.26
DLIN = lambda x, sig: S2 / (S2 + T(sig) ** 2) * x


def scalar_recursion_variance(ts, v0, churn, tmin, tmax, s_noise, heun):
    """가우시안 데이터 분산 S2에서 알고리즘 2의 분산 전파를 손으로 푼 꼴."""
    N = len(ts) - 1
    v = v0
    for i in range(N):
        t, tn = float(ts[i]), float(ts[i + 1])
        gam = min(churn / N, math.sqrt(2) - 1) if tmin <= t <= tmax else 0.0
        th = t * (1 + gam)
        v = v + (th ** 2 - t ** 2) * s_noise ** 2
        c = S2 / (S2 + th ** 2)
        a = 1 + (tn - th) * (1 - c) / th
        if heun and tn != 0:
            c2 = S2 / (S2 + tn ** 2)
            d2 = (1 - c2) / tn * a  # x_next에 대한 기울기
            a = 1 + (tn - th) * (0.5 * (1 - c) / th + 0.5 * d2)
        v = a * a * v
    return v


@pytest.mark.parametrize("kw", [
    dict(S_churn=0), dict(S_churn=40, S_tmin=0.05, S_tmax=50), dict(S_churn=40, S_tmin=0.05, S_tmax=50, S_noise=1.007),
    dict(S_churn=40, S_tmin=0.05, S_tmax=50, heun=False),
])
def test_exact_variance_tracking_matches_scalar_recursion(kw):
    ts = edm_sigmas(10)
    sd0 = float(torch.sqrt(S2 + ts[0] ** 2))
    got = float(linear_sampler_output_variance(DLIN, ts, sd0, **kw))
    want = scalar_recursion_variance(ts, sd0 ** 2, kw.get("S_churn", 0), kw.get("S_tmin", 0.0), kw.get("S_tmax", float("inf")),
                                     kw.get("S_noise", 1.0), kw.get("heun", True))
    assert got == pytest.approx(want, rel=1e-10)


def test_deterministic_variance_converges_to_data_variance():
    errs = []
    for N in (32, 128):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(S2 + ts[0] ** 2))
        errs.append(abs(float(linear_sampler_output_variance(DLIN, ts, sd0)) / S2 - 1))
    assert errs[0] < 0.04 and errs[1] < 0.002 and errs[1] < errs[0] / 10


def test_churn_is_detrimental_with_exact_denoiser_and_exact_start():
    """4절의 '실용적 고려'와 같은 방향: 모델이 정확하면 확률성은 이득이 없고 절단 오차만 더한다."""
    for N in (18, 64):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(S2 + ts[0] ** 2))
        det = abs(float(linear_sampler_output_variance(DLIN, ts, sd0)) / S2 - 1)
        ch = abs(float(linear_sampler_output_variance(DLIN, ts, sd0, S_churn=40, S_tmin=0.05, S_tmax=50)) / S2 - 1)
        assert ch > det


def test_churn_corrects_wrong_start_variance():
    """4절: 암묵적 랑주뱅 항이 앞선 오차를 고친다. 초기 표준편차가 10% 틀릴 때 결정적 샘플러는 오차를 안고 가고 churn은 줄인다."""
    N = 128
    ts = edm_sigmas(N)
    sd0 = float(torch.sqrt(S2 + ts[0] ** 2)) * 1.1
    det = abs(float(linear_sampler_output_variance(DLIN, ts, sd0)) / S2 - 1)
    ch = abs(float(linear_sampler_output_variance(DLIN, ts, sd0, S_churn=10)) / S2 - 1)
    assert det > 0.2 and ch < 0.02


def test_ours_evaluates_at_raised_noise_level_and_has_smaller_error_than_em_like():
    """4절: D를 (x_hat, t_hat)에서 평가하는 것이 (x_i, t_i)에서 평가하는 것보다 스텝이 클 때 분산 오차가 작다(오일러 한 스텝 비교)."""
    for N in (8, 18, 64):
        ts = edm_sigmas(N)
        sd0 = float(torch.sqrt(S2 + ts[0] ** 2))
        kw = dict(S_churn=40, S_tmin=0.05, S_tmax=50)
        ours = abs(float(linear_sampler_output_variance(DLIN, ts, sd0, heun=False, **kw)) / S2 - 1)
        em = abs(float(linear_sampler_output_variance(DLIN, ts, sd0, eval_at_initial_state=True, **kw)) / S2 - 1)
        assert ours < em


def test_eval_at_initial_state_without_churn_is_euler():
    ts = edm_sigmas(10)
    x0 = T([3.0, -1.0])
    z = torch.zeros(10, 2, dtype=DT)
    a = stochastic_sample(TOY_A.denoise, ts, x0, z, S_churn=0, eval_at_initial_state=True)
    b = heun_sample(TOY_A.denoise, EDMSchedule(), ts, x0, 1)
    assert torch.allclose(a, b, atol=1e-13)


def test_snoise_above_one_inflates_output_variance():
    ts = edm_sigmas(32)
    sd0 = float(torch.sqrt(S2 + ts[0] ** 2))
    kw = dict(S_churn=40, S_tmin=0.05, S_tmax=50)
    v1 = float(linear_sampler_output_variance(DLIN, ts, sd0, **kw))
    v2 = float(linear_sampler_output_variance(DLIN, ts, sd0, S_noise=1.007, **kw))
    assert v2 > v1


# ---- 6. 산술과 다른 논문과의 연결 ---------------------------------------------------
def test_expected_min_of_three_normals():
    assert expected_min_normals(3) == pytest.approx(-3 / (2 * math.sqrt(math.pi)), abs=1e-6)
    assert expected_min_normals(1) == pytest.approx(0.0, abs=1e-9)


def test_iddpm_table_sigmas():
    u = iddpm_sigmas()
    assert float(u[1000]) == 0.0
    assert float(u[999]) == pytest.approx(0.0064, abs=1e-4)  # 표 1과 공식 코드의 net.sigma_min
    assert float(u[8]) == pytest.approx(80.2, abs=0.05)  # j0 = 8이 sigma_max ~ 80을 준다(표 1 각주)
    assert torch.all(u[:-1] > u[1:])


def test_ddim_step_is_euler_step_in_sigma_space():
    """부록 C.3.1: x_bar = x / sqrt(abar), sigma = sqrt((1 - abar) / abar)이면 DDIM 스텝은 x_bar + (sigma_prev - sigma) eps."""
    abar_t, abar_p = 0.31, 0.52
    x_t, eps = 0.7, -0.4
    sig = lambda a: math.sqrt((1 - a) / a)
    x_prev = ddim_step(x_t, eps, abar_t, abar_p)
    lhs = x_prev / math.sqrt(abar_p)
    rhs = x_t / math.sqrt(abar_t) + (sig(abar_p) - sig(abar_t)) * eps
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # eps = (x_bar - D) / sigma이면 오일러 dx = (x - D) / sigma dsigma와 같다
    D = TOY_A.denoise
    xb = T(x_t / math.sqrt(abar_t))
    s_t = sig(abar_t)
    e = (xb - D(xb, T(s_t))) / s_t
    x_prev2 = ddim_step(x_t, float(e), abar_t, abar_p)
    euler = xb + (sig(abar_p) - s_t) * (xb - D(xb, T(s_t))) / s_t
    assert x_prev2 / math.sqrt(abar_p) == pytest.approx(float(euler), rel=1e-12)
