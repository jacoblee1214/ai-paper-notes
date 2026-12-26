"""Stochastic interpolants 최소 구현의 결정적 성질 확인. 학습·가중치·데이터·표본 평균 없음. 실행: pytest stochastic_interpolants/analysis -q"""
import math

import pytest
import torch

import minimal_impl as M

torch.set_num_threads(1)
D = 3
DT = M.DTYPE


def make_pair(seed=3):
    g = torch.Generator().manual_seed(seed)
    A0 = torch.randn(D, D, generator=g, dtype=DT)
    A1 = torch.randn(D, D, generator=g, dtype=DT)
    C0 = 0.5 * A0 @ A0.T + 0.5 * torch.eye(D, dtype=DT)
    C1 = 0.3 * A1 @ A1.T + 0.3 * torch.eye(D, dtype=DT)
    m0 = torch.tensor([0.5, -1.0, 0.3], dtype=DT)
    m1 = torch.tensor([-0.4, 0.8, 1.5], dtype=DT)
    X = torch.randn(4, D, generator=g, dtype=DT)
    return m0, C0, m1, C1, X


m0, C0, m1, C1, X = make_pair()
I3 = torch.eye(D, dtype=DT)

TWO_SIDED = {
    "linear2": M.linear(2.0), "linear1": M.linear(1.0), "linear_nolatent": M.linear_no_latent(),
    "trig": M.trig(), "encdec": M.enc_dec(),
}
LATENT = ["linear2", "linear1", "trig", "encdec"]  # γ > 0 (정리 6, 8)
TS = [0.15, 0.3, 0.7, 0.85]                         # enc-dec 의 꺾임 t = 1/2 를 피한다


def gi_of(name):
    return M.GaussianInterpolant(m0, C0, m1, C1, TWO_SIDED[name])


def one_sided(sched):
    return M.GaussianInterpolant(torch.zeros(D, dtype=DT), I3, m1, C1, sched)


# ------------------------------------------------------------------ 경계 조건(정의 1, 식 4.2)과 계수
@pytest.mark.parametrize("name", list(TWO_SIDED))
def test_boundary_conditions(name):
    gi = gi_of(name)
    s = gi.s
    for t, (a, b) in ((0.0, (1.0, 0.0)), (1.0, (0.0, 1.0))):
        assert float(s.alpha(M._t(t))) == pytest.approx(a, abs=1e-15)
        assert float(s.beta(M._t(t))) == pytest.approx(b, abs=1e-15)
        assert float(s.gamma2(M._t(t))) == pytest.approx(0.0, abs=1e-15)
    assert torch.allclose(gi.cov(0.0), C0, atol=1e-14) and torch.allclose(gi.cov(1.0), C1, atol=1e-14)
    assert torch.allclose(gi.mean(0.0), m0) and torch.allclose(gi.mean(1.0), m1)


def test_mirror_and_one_sided_boundaries():
    mi = M.GaussianInterpolant(m1, C1, m1, C1, M.mirror(2.0))
    assert torch.allclose(mi.cov(0.0), C1) and torch.allclose(mi.cov(1.0), C1)
    for sched in (M.one_sided_linear(), M.one_sided_vp()):
        gi = one_sided(sched)
        assert torch.allclose(gi.cov(0.0), I3, atol=1e-14) and torch.allclose(gi.cov(1.0), C1, atol=1e-14)
        assert torch.allclose(gi.mean(1.0), m1) and torch.allclose(gi.mean(0.0), torch.zeros(D, dtype=DT))


@pytest.mark.parametrize("name", list(TWO_SIDED))
def test_schedule_derivatives_match_finite_differences(name):
    s = TWO_SIDED[name]
    h = 1e-6
    for t in (0.3, 0.7):
        t_ = M._t(t)
        for f, df in ((s.alpha, s.alpha_dot), (s.beta, s.beta_dot), (s.gamma2, s.gamma2_dot)):
            fd = (f(t_ + h) - f(t_ - h)) / (2 * h)
            assert float(df(t_)) == pytest.approx(float(fd), abs=1e-7)


# ------------------------------------------------------------------ 속도장·점수·잡음 예측기의 관계(식 2.14, 2.27, 4.4, 4.5, A.7)
@pytest.mark.parametrize("name", LATENT)
@pytest.mark.parametrize("t", TS)
def test_regression_identity_and_velocity_factorization(name, t):
    gi = gi_of(name)
    s = gi.s
    tt = M._t(t)
    lhs = s.alpha(tt) * gi.eta0(t, X) + s.beta(tt) * gi.eta1(t, X) + s.gamma(tt) * gi.etaz(t, X)
    assert torch.allclose(lhs, X, atol=1e-12)                              # 식 (4.5)
    assert torch.allclose(gi.b(t, X), gi.b_from_etas(t, X), atol=1e-11)    # 식 (4.4) = 식 (A.7)
    gg = s.gamma(tt) * s.gamma_dot(tt)
    assert torch.allclose(gi.b(t, X), gi.v(t, X) - gg * gi.score(t, X), atol=1e-11)   # 식 (2.27)
    assert torch.allclose(gi.score(t, X), -gi.etaz(t, X) / s.gamma(tt), atol=1e-12)   # 식 (2.14)


@pytest.mark.parametrize("name", LATENT)
def test_score_is_gradient_of_log_density(name):
    gi = gi_of(name)
    for t in TS:
        for x in X:
            g = torch.func.grad(lambda y: gi.log_rho(t, y))(x)
            assert torch.allclose(g, gi.score(t, x), atol=1e-11)


# ------------------------------------------------------------------ 수송 방정식과 Fokker-Planck 방정식(정리 6, 따름정리 10)
def residual(gi, t, x, drift, sign, eps):
    """∂t ρ + ∇·(drift ρ) - sign*eps Δρ 를 ρ 로 나눈 값(로그 형태)."""
    dlogrho_dt = torch.func.jvp(lambda tt: gi.log_rho(tt, x), (M._t(t),), (torch.ones((), dtype=DT),))[1]
    div = torch.trace(torch.func.jacrev(lambda y: drift(t, y))(x))
    grad = torch.func.grad(lambda y: gi.log_rho(t, y))(x)
    lap = torch.trace(torch.func.hessian(lambda y: gi.log_rho(t, y))(x)) + grad @ grad
    return dlogrho_dt + div + drift(t, x) @ grad - sign * eps * lap


@pytest.mark.parametrize("name", LATENT)
def test_continuity_equation(name):
    gi = gi_of(name)
    for t in TS:
        for x in X:
            assert abs(float(residual(gi, t, x, gi.b, 0, 0.0))) < 1e-10


@pytest.mark.parametrize("eps", [0.3, 2.0])
@pytest.mark.parametrize("name", ["linear2", "trig", "encdec"])
def test_forward_and_backward_fokker_planck(name, eps):
    gi = gi_of(name)
    for t in (0.3, 0.7):
        for x in X[:2]:
            assert abs(float(residual(gi, t, x, lambda tt, y: gi.bF(tt, y, eps), +1, eps))) < 1e-10   # 식 (2.20)
            assert abs(float(residual(gi, t, x, lambda tt, y: gi.bB(tt, y, eps), -1, eps))) < 1e-10   # 식 (2.22)


# ------------------------------------------------------------------ 확률 흐름 ODE·SDE 의 끝 분포(따름정리 18, 부록 A 식 A.10-A.13), 결정적 적분기
@pytest.mark.parametrize("name", LATENT + ["linear_nolatent"])
def test_ode_end_law_forward_and_backward(name):
    gi = gi_of(name)
    f = M.moments(M.affine_drift(gi, 0.0), 0.0, m0, C0, 0.0, 1.0, 240)
    assert torch.allclose(f[-1][0], m1, atol=1e-8) and torch.allclose(f[-1][1], C1, atol=1e-8)
    b = M.moments(M.affine_drift(gi, 0.0), 0.0, m1, C1, 1.0, 0.0, 240)       # 시간을 거꾸로
    assert torch.allclose(b[-1][0], m0, atol=1e-8) and torch.allclose(b[-1][1], C0, atol=1e-8)


@pytest.mark.parametrize("eps", [0.2, 1.0, 4.0])
@pytest.mark.parametrize("name", ["linear2", "trig", "encdec"])
def test_forward_sde_marginals_equal_interpolant_for_every_eps(name, eps):
    gi = gi_of(name)
    n = 240
    nodes = M.moments(M.affine_drift(gi, eps, "F"), eps, m0, C0, 0.0, 1.0, n)
    for k in (n // 4, n // 2 + 1, 3 * n // 4, n):
        t = k / n
        assert torch.allclose(nodes[k][0], gi.mean(t), atol=1e-7)
        assert torch.allclose(nodes[k][1], gi.cov(t), atol=1e-7)


@pytest.mark.parametrize("eps", [0.2, 3.0])
def test_backward_sde_end_law(eps):
    gi = gi_of("trig")
    drift = M.affine_drift(gi, eps, "B")
    # Z_tau = X^B_{1-tau}:  dZ = -b_B(1-tau, Z) dtau + sqrt(2 eps) dW   (식 2.35)
    def rev(tau):
        a, A = drift(1.0 - tau)
        return -a, -A
    nodes = M.moments(rev, eps, m1, C1, 0.0, 1.0, 240)
    assert torch.allclose(nodes[-1][0], m0, atol=1e-7) and torch.allclose(nodes[-1][1], C0, atol=1e-7)


def test_eps_changes_paths_not_marginals():
    """ODE 는 x0 마다 한 점으로 보내고(조건부 공분산 0), SDE 의 조건부 공분산은 eps 와 함께 커진다(4.3절)."""
    gi = gi_of("trig")
    tr = []
    for eps in (0.0, 0.5, 2.0):
        nodes = M.moments(M.affine_drift(gi, eps, "F"), eps, m0, torch.zeros(D, D, dtype=DT), 0.0, 1.0, 400)
        Sc = nodes[-1][1]
        tr.append(float(torch.trace(Sc)))
        if eps > 0:
            assert float(torch.linalg.eigvalsh(Sc).min()) > 0
    assert tr[0] == pytest.approx(0.0, abs=1e-12) and tr[0] < tr[1] < tr[2]


# ------------------------------------------------------------------ 우도 공식(보조정리 25, 식 2.52)
@pytest.mark.parametrize("name", LATENT)
def test_change_of_variables_along_flow(name):
    gi = gi_of(name)
    Mx, c, ld = M.flow_map(M.affine_drift(gi, 0.0), D, n=240)
    assert float(ld) == pytest.approx(0.5 * float(torch.logdet(C1) - torch.logdet(C0)), abs=1e-9)   # ∫div b dt
    for x0 in X:
        x1 = Mx @ x0 + c
        assert float(gi.log_rho(1.0, x1) - gi.log_rho(0.0, x0)) == pytest.approx(-float(ld), abs=1e-8)


# ------------------------------------------------------------------ 우도 제어: 보조정리 21·22, 정리 23 (4절 논문 2.4)
def test_lemma21_kl_identity():
    gi = gi_of("linear2")
    r = M.lemma21_experiment(gi, 0.05)
    assert r["KL"] == pytest.approx(r["lemma21_rhs_2.39"], rel=1e-6)


@pytest.mark.parametrize("eps", [0.1, 1.0, 3.0])
def test_lemma22_identity_and_bound(eps):
    r = M.fp_kl_experiment(gi_of("linear2"), eps, 0.05, 0.05)
    assert r["KL"] == pytest.approx(r["lemma22_rhs_2.41"], rel=1e-6)    # 식 (2.41)
    assert r["KL"] <= r["bound_2.42"]                                   # 식 (2.42)


def test_loss_excess_equals_half_squared_error():
    r = M.fp_kl_experiment(gi_of("trig"), 1.0, 0.1, 0.1)
    assert r["dLb"] == pytest.approx(r["half_int_E_db2"], rel=1e-8)     # L_b[b̂]-L_b[b] = ½∫E|b̂-b|²
    assert r["dLs"] == pytest.approx(r["half_int_E_ds2"], rel=1e-8)     # L_s[ŝ]-L_s[s] = ½∫E|ŝ-s|²


@pytest.mark.parametrize("eps", [0.05, 0.3, 1.0, 3.0, 10.0])
@pytest.mark.parametrize("kb,ks", [(0.05, 0.05), (0.1, 0.0), (0.0, 0.1)])
def test_theorem23_derived_bound_holds(eps, kb, ks):
    r = M.fp_kl_experiment(gi_of("linear2"), eps, kb, ks)
    assert r["KL"] <= r["bound_2.45_derived"] * (1 + 1e-9)


def test_printed_bound_2_45_is_violated_and_not_consistent_with_2_49():
    """논문에 인쇄된 식 (2.45)는 (B.44)에서 나오지 않는다. 이 가우스 사례에서는 실제로 깨진다."""
    r = M.fp_kl_experiment(gi_of("linear2"), 3.0, 0.05, 0.05)
    assert r["KL"] > r["bound_2.45_printed"]
    assert r["KL"] <= r["bound_2.45_derived"]
    # 인쇄식에서 L_s 항은 eps 를 상쇄해 eps 에 대해 단조 감소 -> 식 (2.49)의 내부 최솟값 eps* 가 없다.
    dLb, dLs = 0.7, 1.9
    printed = lambda e: (dLb + e / 2 * dLs) / (2 * e)
    derived = lambda e: (dLb + e * e * dLs) / e
    grid = [0.01 * k for k in range(1, 2000)]
    assert min(grid, key=printed) == grid[-1]
    assert min(grid, key=derived) == pytest.approx(math.sqrt(dLb / dLs), abs=0.01)   # 식 (2.49)


# ------------------------------------------------------------------ 다른 틀과의 계수 대응(3.2, 4절 표 1, 5절)
@pytest.mark.parametrize("t", [0.2, 0.5, 0.8])
def test_rectified_flow_and_flow_matching_are_gamma0_linear(t):
    gi = gi_of("linear_nolatent")
    # b = E[x1 - x0 | x] = η1 - η0
    assert torch.allclose(gi.b(t, X), gi.eta1(t, X) - gi.eta0(t, X), atol=1e-12)


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_sd3_rectified_flow_target_is_eta1_minus_etaz(t):
    gi = one_sided(M.one_sided_linear())
    # xt = (1-t) z + t x1, ẋ = x1 - z, b = E[x1 - z | xt]
    assert torch.allclose(gi.b(t, X), gi.eta1(t, X) - gi.eta0(t, X), atol=1e-12)
    s = gi.s
    tt = M._t(t)   # 식 (4.19): b = β̇/β x + (α̇ - α β̇/β) η_z
    rhs = s.beta_dot(tt) / s.beta(tt) * X + (s.alpha_dot(tt) - s.alpha(tt) * s.beta_dot(tt) / s.beta(tt)) * gi.etaz_os(t, X)
    assert torch.allclose(gi.b(t, X), rhs, atol=1e-11)


@pytest.mark.parametrize("t", [0.1, 0.5, 0.9])
def test_sbdm_vp_probability_flow_is_one_sided_vp_interpolant(t):
    gi = one_sided(M.one_sided_vp())
    s = gi.score(t, X)
    # OU 의 확률 흐름 dZ/dτ = -Z - ∇log p, t = e^{-τ} 로 바꾸면 dX/dt = (X + s)/t  (식 5.6, 5.10)
    assert torch.allclose(gi.b(t, X), (X + s) / t, atol=1e-11)
    assert torch.allclose(gi.b(t, X), t * s + gi.eta1(t, X), atol=1e-11)                      # 식 (5.6)
    assert torch.allclose(X / t + s / t, t * s + gi.eta1(t, X), atol=1e-11)                  # 식 (5.10)
    # 식 (5.12): η1 = β^{-1}(x - α η_z)  (DDPM 의 x0-예측과 ε-예측의 관계)
    tt = M._t(t)
    assert torch.allclose(gi.eta1(t, X), (X - gi.s.alpha(tt) * gi.etaz_os(t, X)) / gi.s.beta(tt), atol=1e-11)
    # OU 주변분포: N(e^{-τ} m1, e^{-2τ} C1 + (1 - e^{-2τ}) I)
    assert torch.allclose(gi.cov(t), t * t * C1 + (1 - t * t) * I3, atol=1e-13)


def test_ddim_form_of_equation_5_14():
    gi = one_sided(M.one_sided_vp())
    for t, s_ in ((0.3, 0.31), (0.6, 0.65)):
        assert float(M.ddim_form_gap(gi, t, s_, X)) < 1e-11


@pytest.mark.parametrize("sched", [M.one_sided_linear(), M.one_sided_vp()])
def test_theorem45_scheme_is_consistent_first_order(sched):
    gi = one_sided(sched)
    errs = []
    for N in (20, 40, 80, 160):
        m, S = M.ddim_scheme_final(gi, N)
        errs.append(float((m - m1).abs().max() + (S - C1).abs().max()))
    assert all(a > b for a, b in zip(errs, errs[1:]))          # N 이 커지면 오차가 준다
    assert errs[0] / errs[-1] > 5                               # 대략 1/N (8배 근처)
    assert errs[-1] < 0.05


def test_rectification_keeps_the_map_and_straightens_the_path():
    for name in ("linear2", "trig"):
        d_map, d_straight = M.rectified_check(gi_of(name))
        assert d_map < 1e-8 and d_straight < 1e-8


# ------------------------------------------------------------------ 식 (4.8), (4.9), (4.11), (4.14)와 논문 표기 점검
def test_variance_preserving_choices_and_encdec_violation():
    Iz, z = I3, torch.zeros(D, dtype=DT)
    for sched in (M.linear(2.0), M.trig()):
        gi = M.GaussianInterpolant(z, Iz, z, Iz, sched)
        for t in (0.1, 0.25, 0.5, 0.9):
            assert torch.allclose(gi.cov(t), Iz, atol=1e-13)                                      # 식 (4.8) 성립
    gi = M.GaussianInterpolant(z, Iz, z, Iz, M.enc_dec())
    dev = float(1 - gi.cov(0.25)[0, 0])
    assert dev == pytest.approx(0.5, abs=1e-12)                                                    # (4.11)은 (4.8)을 만족하지 않는다
    assert float(gi.cov(0.5)[0, 0]) == pytest.approx(1.0, abs=1e-13)                              # 단 t=1/2 에서는 N(0, I)


def test_printed_eq_4_9_swaps_alpha_and_beta():
    printed = M.Schedule("printed (4.9)", lambda t: t, lambda t: 1 - t, lambda t: 2 * t * (1 - t))
    gi = M.GaussianInterpolant(m0, C0, m1, C1, printed)
    assert torch.allclose(gi.cov(0.0), C1, atol=1e-14)       # t=0 에서 ρ0 가 아니라 ρ1
    assert not torch.allclose(gi.cov(0.0), C0)
    z = torch.zeros(D, dtype=DT)
    vp = M.GaussianInterpolant(z, I3, z, I3, printed)        # 식 (4.8) 자체는 만족한다
    assert torch.allclose(vp.cov(0.3), I3, atol=1e-13)


@pytest.mark.parametrize("a", [1.0, 2.0, 5.0])
def test_remark42_endpoint_limits(a):
    s = M.linear(a)
    # γ^2 = a t(1-t) 일 때 γγ̇ = (γ^2)'/2 -> +a/2 (t=0), -a/2 (t=1)  (식 4.14)
    assert float(s.gamma2_dot(M._t(0.0))) / 2 == pytest.approx(a / 2)
    assert float(s.gamma2_dot(M._t(1.0))) / 2 == pytest.approx(-a / 2)
    gi = M.GaussianInterpolant(m0, C0, m1, C1, s)
    # 식 (4.12): b(0,x) = α̇(0)x + β̇(0)E[x1] - lim γγ̇ ∇log ρ0(x) = m1 - x + (a/2) C0^{-1}(x - m0)
    want = m1 - X + (a / 2) * torch.linalg.solve(C0, (X - m0).T).T
    assert torch.allclose(gi.b(0.0, X), want, atol=1e-12)


def test_mirror_velocity_is_gamma_dot_times_denoiser():
    gi = M.GaussianInterpolant(m1, C1, m1, C1, M.mirror(2.0))
    for t in (0.2, 0.5, 0.8):
        assert torch.allclose(gi.b(t, X), gi.s.gamma_dot(M._t(t)) * gi.etaz(t, X), atol=1e-11)   # 식 (3.33)
        assert torch.allclose(gi.cov(t), C1 + 2 * t * (1 - t) * I3, atol=1e-13)


# ------------------------------------------------------------------ 확산 보간(3.1절, 정리 31)
@pytest.mark.parametrize("a", [0.5, 1.0, 2.0])
def test_diffusive_drift_u_relation(a):
    """γ^2 = 2a t(1-t)에서 FPE ∂tρ + ∇·(uρ) = aΔρ 의 u 는 u - a s = b 다(논문 3.9 줄은 a 를 빼고 u - s = b 로 적음)."""
    gi = M.GaussianInterpolant(m0, C0, m1, C1, M.linear(2 * a))
    for t in (0.2, 0.6):
        u = gi.u_diffusive(t, X, a)
        assert torch.allclose(u - a * gi.score(t, X), gi.b(t, X), atol=1e-11)
        if a != 1.0:
            assert not torch.allclose(u - gi.score(t, X), gi.b(t, X), atol=1e-6)
        for x in X[:2]:
            assert abs(float(residual(gi, t, x, lambda tt, y: gi.u_diffusive(tt, y, a), +1, a))) < 1e-9


def test_point_mass_base_drift_is_finite_with_known_endpoints():
    a = 1.0
    x0 = m0
    gi = M.GaussianInterpolant(x0, torch.zeros(D, D, dtype=DT), m1, C1, M.linear(2 * a))
    u0 = gi.u_diffusive(1e-9, x0, a)
    assert torch.allclose(u0, m1 - x0, atol=1e-6)                          # 식 (3.12): E_{x1} ∂t I(0, x0, x1)
    x = X[0]
    u1 = gi.u_diffusive(1 - 1e-8, x, a)
    want = (x - x0) + 2 * a * (-torch.linalg.solve(C1, x - m1))            # 식 (3.13): ∂t I(1,x0,x) + 2a ∇log ρ1(x)
    assert torch.allclose(u1, want, atol=1e-4)
    assert float(torch.linalg.eigvalsh(gi.cov(1e-9)).min()) > 0           # t>0 에서 공분산은 가역(t=0 에서만 퇴화)
