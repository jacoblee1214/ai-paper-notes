"""minimal_impl.py 성질 테스트. 학습 없음, 몬테카를로 없음(분위수 격자와 구적법만)."""
import math

import pytest
import torch

from minimal_impl import (
    DT, GaussCoupling, Mix1D, T, bures_w2sq, coupling_cost, coupling_interp_straightness, euler_path, flow, gauss, gh_nodes, hermite_grid,
    indep_cost, marginal, nw_velocity, pushforward_w2, quantile_grid, rectify_gaussian, rf_interp, rk4_path,
    simpson_weights, straightness, subvp_interp, theorem_37_bound, V_indep, ve_interp, velocity, velocity_eq4,
    vp_alpha_beta, vp_const_speed_interp, vp_interp, _vp_alpha,
)

TOYS = {
    "GAUSS": (gauss(0.0, 1.0), gauss(2.0, 0.5)),
    "BIMODAL": (gauss(0.0, 1.0), Mix1D([0.5, 0.5], [-1.0, 1.0], [0.1, 0.1])),
    "MIXMIX": (Mix1D([0.5, 0.5], [-1.0, 1.0], [0.3, 0.3]), Mix1D([0.5, 0.3, 0.2], [-2.0, 0.0, 2.5], [0.2, 0.2, 0.2])),
}
COSTS = {
    "abs": lambda x: x.abs(), "sq": lambda x: x ** 2, "abs1.5": lambda x: x.abs() ** 1.5, "abs3": lambda x: x.abs() ** 3,
    "huber": lambda x: torch.where(x.abs() < 1, 0.5 * x ** 2, x.abs() - 0.5), "exp": lambda x: torch.exp(0.5 * x),
}


def rot(th):
    return T([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


# ---- 0. 구적법과 분포 ---------------------------------------------------------------
def test_simpson_and_hermite_weights():
    w = simpson_weights(10)
    ts = torch.arange(11, dtype=DT) / 10
    assert abs(float(w.sum()) - 1) < 1e-14
    assert abs(float((w * ts ** 3).sum()) - 0.25) < 1e-14  # 3차까지 정확
    z, wz = gh_nodes(64)
    assert abs(float(wz.sum()) - 1) < 1e-12
    assert abs(float((wz * z ** 4).sum()) - 3) < 1e-10  # E Z^4 = 3


@pytest.mark.parametrize("name", list(TOYS))
def test_quantile_cdf_roundtrip_and_grid(name):
    pi = TOYS[name][1]
    u = torch.tensor([1e-4, 0.01, 0.3, 0.5, 0.77, 0.999], dtype=DT)
    assert float((pi.cdf(pi.quantile(u)) - u).abs().max()) < 1e-12
    x, w, _ = quantile_grid(pi, 4096)
    assert abs(float(w.sum()) - 1) < 1e-12 and bool((x[1:] > x[:-1]).all())
    assert abs(float((w * x).sum()) - pi.mean) < 2e-3


# ---- 1. 속도장 (식 2, 식 4, 식 5) -----------------------------------------------------
def test_velocity_at_t0_is_mean_minus_x_for_independent_coupling():
    """독립 결합이면 v(x, 0) = E[X1] - x라서 오일러 한 스텝은 E[X1]에 도착한다 (그림 5, 2.2절)."""
    for name, (p0, p1) in TOYS.items():
        x0, _, _ = quantile_grid(p0, 256)
        z1 = x0 + velocity(x0, 0.0, p0, p1, rf_interp())
        assert float((z1 - p1.mean).abs().max()) < 1e-12, name


@pytest.mark.parametrize("name", ["GAUSS", "BIMODAL"])
def test_eq4_matches_conditional_gaussian_formula(name):
    p0, p1 = TOYS[name]
    xg = torch.linspace(-3, 3, 121, dtype=DT)
    for t in (0.05, 0.3, 0.6, 0.8):
        a = velocity(xg, t, p0, p1, rf_interp())
        b = velocity_eq4(xg, t, p0, p1)
        assert float((a - b).abs().max()) < 1e-10, (name, t)


def test_nadaraya_watson_converges_quadratically_in_h():
    p0, p1 = TOYS["BIMODAL"]
    zg = torch.linspace(-2, 2, 81, dtype=DT)
    exact = velocity(zg, 0.4, p0, p1, rf_interp())
    errs = [float(torch.sqrt(((nw_velocity(zg, 0.4, h, p0, p1) - exact) ** 2).mean())) for h in (0.1, 0.05, 0.025)]
    assert errs[0] > errs[1] > errs[2]
    slope = math.log(errs[0] / errs[2]) / math.log(4)
    assert 1.9 < slope < 2.1


def test_time_symmetry_of_objective():
    """X0와 X1을 바꾸면 v~(x, t) = -v(x, 1 - t) (2.1절)."""
    xg = torch.linspace(-3, 3, 61, dtype=DT)
    for name, (p0, p1) in TOYS.items():
        for t in (0.2, 0.5, 0.9):
            a = velocity(xg, t, p1, p0, rf_interp())
            b = -velocity(xg, 1 - t, p0, p1, rf_interp())
            assert float((a - b).abs().max()) < 1e-10


def test_reverse_flow_recovers_start():
    p0, p1 = TOYS["GAUSS"]
    x0, _, _ = quantile_grid(p0, 128)
    P = flow(x0, p0, p1, rf_interp(), 200)
    z = P[-1].clone()
    h = 1 / 200
    f = lambda z, t: -velocity(z, 1 - t, p0, p1, rf_interp())
    for i in range(200):
        t = i * h
        k1 = f(z, t); k2 = f(z + h / 2 * k1, t + h / 2); k3 = f(z + h / 2 * k2, t + h / 2); k4 = f(z + h * k3, t + h)
        z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert float((z - x0).abs().max()) < 1e-8


# ---- 2. 정리 3.3: 주변분포 보존, 1차원 단조성 (보조정리 3.9, 정리 3.10) ---------------------
@pytest.mark.parametrize("name", list(TOYS))
def test_marginals_preserved_along_flow(name):
    p0, p1 = TOYS[name]
    ip = rf_interp()
    x0, _, u = quantile_grid(p0, 512)
    P = flow(x0, p0, p1, ip, 200)
    for i in (0, 40, 100, 160, 200):
        assert float((marginal(i / 200, p0, p1, ip).cdf(P[i]) - u).abs().max()) < 1e-6, (name, i)


@pytest.mark.parametrize("name", list(TOYS))
def test_flow_endpoint_is_the_monotone_map_and_paths_do_not_cross(name):
    p0, p1 = TOYS[name]
    x0, _, _ = quantile_grid(p0, 512)
    P = flow(x0, p0, p1, rf_interp(), 200)
    Tq = p1.quantile(p0.cdf(x0))
    assert float((P[-1] - Tq).abs().max()) < 1e-5
    assert all(bool((P[i][1:] > P[i][:-1]).all()) for i in range(P.shape[0]))


# ---- 3. 정리 3.5: 모든 볼록 비용이 줄어든다 --------------------------------------------------
@pytest.mark.parametrize("name", list(TOYS))
@pytest.mark.parametrize("cname", list(COSTS))
def test_rectification_does_not_increase_convex_costs(name, cname):
    p0, p1 = TOYS[name]
    c = COSTS[cname]
    x0, w0, _ = quantile_grid(p0, 2048)
    P = flow(x0, p0, p1, rf_interp(), 200)
    assert coupling_cost(x0, P[-1], w0, c) <= indep_cost(p0, p1, c) + 1e-9
    # 1차원에서 1-rectified coupling은 모든 볼록 c의 최적인 단조 결합과 같다
    Tq = p1.quantile(p0.cdf(x0))
    assert abs(coupling_cost(x0, P[-1], w0, c) - coupling_cost(x0, Tq, w0, c)) < 1e-6


def test_gaussian_closed_forms_for_S_V_and_eq13():
    """1차원 가우시안: S = int sigma_dot^2 - (s1-s0)^2, V = s0^2 + s1^2 - int sigma_dot^2, S + V = 2 s0 s1 (식 13)."""
    p0, p1 = gauss(0.0, 1.0), gauss(2.0, 0.5)
    ip = rf_interp()
    xs, ws = hermite_grid(p0, 64)
    P = flow(xs, p0, p1, ip, 200)
    S = straightness(P, ws, lambda z, t: velocity(z, t, p0, p1, ip))
    V = V_indep(p0, p1)
    assert abs(S + V - 2 * 1.0 * 0.5) < 1e-8
    assert abs(S - 0.2146018340) < 1e-7  # 닫힌 식의 수치 적분값
    assert abs(V - math.pi / 4) < 1e-9


@pytest.mark.parametrize("name", ["BIMODAL", "MIXMIX"])
def test_eq13_for_mixtures(name):
    p0, p1 = TOYS[name]
    ip = rf_interp()
    x0, w0, _ = quantile_grid(p0, 4096)
    P = flow(x0, p0, p1, ip, 200)
    S = straightness(P, w0, lambda z, t: velocity(z, t, p0, p1, ip))
    V = V_indep(p0, p1)
    gap = indep_cost(p0, p1, COSTS["sq"]) - coupling_cost(x0, P[-1], w0, COSTS["sq"])
    assert abs(S + V - gap) < 1e-3 * gap


def test_identical_gaussians_give_zero_cost_but_curved_paths():
    """N(0,1) -> N(0,1): 끝점 결합은 항등(비용 0)인데 1-rectified 경로는 직선이 아니다 (S > 0, sigma_t가 t = 1/2에서 1/sqrt(2))."""
    p = gauss(0.0, 1.0)
    xs, ws = hermite_grid(p, 64)
    P = flow(xs, p, p, rf_interp(), 200)
    assert float((P[-1] - xs).abs().max()) < 1e-9
    S = straightness(P, ws, lambda z, t: velocity(z, t, p, p, rf_interp()))
    assert S > 0.4
    assert abs(float(torch.sqrt((ws * P[100] ** 2).sum())) - 1 / math.sqrt(2)) < 1e-9


# ---- 4. 직선 흐름과 한 스텝 오일러 (2.2절) ----------------------------------------------------
def test_straight_coupling_is_simulated_exactly_by_one_euler_step():
    p0, p1 = TOYS["BIMODAL"]
    x0, w0, _ = quantile_grid(p0, 1024)
    z1 = flow(x0, p0, p1, rf_interp(), 400)[-1]
    import numpy as np

    def v2(x, t):
        g = (1 - t) * x0 + t * z1
        return torch.as_tensor(np.interp(x.numpy(), g.numpy(), (z1 - x0).numpy()), dtype=DT)

    assert pushforward_w2(euler_path(v2, x0, 1)[-1], w0, p1) < 1e-6
    assert straightness(rk4_path(v2, 0.5 * (x0[1:] + x0[:-1]), 200), torch.full((1023,), 1 / 1023, dtype=DT), v2) < 1e-20


def test_one_euler_step_of_first_rectified_flow_gives_the_mean_not_the_data():
    p0, p1 = TOYS["BIMODAL"]
    x0, w0, _ = quantile_grid(p0, 1024)
    vf = lambda z, t: velocity(z, t, p0, p1, rf_interp())
    assert abs(pushforward_w2(euler_path(vf, x0, 1)[-1], w0, p1) - math.sqrt(p1.var)) < 1e-4   # 분위수 격자 1024점의 격자 오차
    # 스텝이 늘면 줄어든다 (오일러 1차)
    e = [pushforward_w2(euler_path(vf, x0, n)[-1], w0, p1) for n in (5, 10, 20, 100)]
    assert e[0] > e[1] > e[2] > e[3]


# ---- 5. 보간 곡선 비교 (2.3절, 그림 4, 5, 명제 3.11) ------------------------------------------
def test_vp_schedule_and_proposition_311_identities():
    a, b = 19.9, 0.1
    al0, be0 = vp_alpha_beta(0.0)
    assert abs(al0 - math.exp(-a / 4 - b / 2)) < 1e-15 and be0 > 0.99997
    ts = torch.linspace(0.0, 0.999, 500, dtype=DT)
    al, dal = _vp_alpha(ts)
    be = torch.sqrt(1 - al ** 2)
    bdot = -al * dal / be
    sig2 = 2 * be ** 2 * (dal / al - bdot / be)  # 명제 3.11 증명의 sigma_t^2
    eta = -dal / al
    assert float((sig2 - 2 * dal / al).abs().max()) < 1e-10              # VP이면 sigma^2 = 2 alpha'/alpha
    assert float((eta + 0.5 * sig2).abs().max()) < 1e-12                 # VP SDE: eta = -sigma^2 / 2
    assert float((sig2 - (a * (1 - ts) + b)).abs().max()) < 1e-10        # 논문 식 (7)의 beta(s) = b + a s


def test_interp_velocity_is_finite_at_both_ends():
    p0, p1 = TOYS["BIMODAL"]
    x = torch.linspace(-2, 2, 9, dtype=DT)
    for ip in (rf_interp(), vp_interp(), subvp_interp(), vp_const_speed_interp(), ve_interp()):
        for t in (0.0, 0.5, 1.0):
            assert bool(torch.isfinite(velocity(x, t, p0, p1, ip)).all()), (ip.name, t)


def test_nonlinear_interpolants_preserve_marginals_too():
    """정리 3.3은 보간이 직선이 아니어도 성립한다 (3.1절)."""
    p0, p1 = TOYS["BIMODAL"]
    for ip in (vp_interp(), subvp_interp(), vp_const_speed_interp()):
        m0 = marginal(0.0, p0, p1, ip)
        x0, _, u = quantile_grid(m0, 512)
        P = flow(x0, p0, p1, ip, 200)
        for i in (50, 100, 150, 200):
            # VP 상수 속도는 beta = sqrt(1 - t^2)가 t = 1에서 제곱근 특이라 균일 RK4 200스텝의 오차가 1e-4 수준
            assert float((marginal(i / 200, p0, p1, ip).cdf(P[i]) - u).abs().max()) < 2e-4, (ip.name, i)


def test_rectified_flow_is_straighter_and_faster_than_vp_family_on_bimodal_toy():
    """이 토이에서 S의 순서 (RF < sub-VP < VP < VP 상수 속도)와 한 스텝 오일러의 성격 (RF는 평균, VP는 잡음 그대로)."""
    p0, p1 = TOYS["BIMODAL"]
    S, w2_1, w2_5 = {}, {}, {}
    for ip in (rf_interp(), vp_interp(), subvp_interp(), vp_const_speed_interp()):
        m0 = marginal(0.0, p0, p1, ip)
        x0, w0, _ = quantile_grid(m0, 1024)
        vf = lambda z, t, ip=ip: velocity(z, t, p0, p1, ip)
        S[ip.name] = straightness(flow(x0, p0, p1, ip, 200), w0, vf)
        w2_1[ip.name] = pushforward_w2(euler_path(vf, x0, 1)[-1], w0, p1)
        w2_5[ip.name] = pushforward_w2(euler_path(vf, x0, 5)[-1], w0, p1)
    assert S["RF"] < S["subVP"] < S["VP"] < S["VP_const_speed"]
    assert w2_1["RF"] > 0.99 and w2_1["VP"] < 0.6        # 평균 한 점 대 노이즈가 그대로 남은 분포
    assert w2_5["RF"] < w2_5["VP"]                        # 5스텝에서는 RF가 더 낫다


def test_vp_barely_moves_before_half_time():
    """그림 5의 서술: VP는 초반에 느리다. 변위 기준 t = 0.5까지 이동이 전체의 1%도 안 된다 (이 토이)."""
    p0, p1 = TOYS["BIMODAL"]
    ip = vp_interp()
    m0 = marginal(0.0, p0, p1, ip)
    x0, w0, _ = quantile_grid(m0, 1024)
    P = flow(x0, p0, p1, ip, 200)
    frac = float((w0 * (P[100] - P[0]).abs()).sum() / (w0 * (P[-1] - P[0]).abs()).sum())
    assert frac < 0.01


# ---- 6. 다차원 가우시안의 reflow (행렬 ODE) ---------------------------------------------------
def gauss_cases():
    S0 = T([[1.0, 0.0], [0.0, 0.05]])
    nc = (T([0.0, 0.0]), T([1.0, 0.5]), S0, rot(0.9) @ S0 @ rot(0.9).T)
    cm = (T([0.0, 0.0]), T([1.0, 0.5]), S0, T([[0.2, 0.0], [0.0, 1.5]]))
    return {"noncommuting": nc, "commuting": cm}


@pytest.mark.parametrize("case", ["noncommuting", "commuting"])
def test_gaussian_rectify_preserves_marginals_and_eq13(case):
    m0, m1, S0, S1 = gauss_cases()[case]
    gc = GaussCoupling.independent(m0, m1, S0, S1)
    r = rectify_gaussian(gc)
    assert float((r["coupling"].S1 - S1).abs().max()) < 1e-9           # 정리 3.3: Z1 ~ pi1
    assert abs((gc.mean_cost2() - r["cost"]) - (r["S"] + r["V"])) < 1e-9   # 식 (13)
    assert r["cost"] < gc.mean_cost2()


@pytest.mark.parametrize("case", ["noncommuting", "commuting"])
def test_gaussian_second_reflow_is_fixed_point_and_straight(case):
    """정리 3.6: 한 번 rectify한 가우시안 결합은 V = 0, S(Z^2) = 0이고 더 줄지 않는다."""
    m0, m1, S0, S1 = gauss_cases()[case]
    r1 = rectify_gaussian(GaussCoupling.independent(m0, m1, S0, S1))
    r2 = rectify_gaussian(r1["coupling"])
    assert abs(r1["coupling"].V()) < 1e-12 and r2["S"] < 1e-18
    assert abs(r2["cost"] - r1["cost"]) < 1e-10
    assert float((r2["T"] - r1["T"]).abs().max()) < 1e-9


def test_straight_is_not_optimal_in_two_dimensions_but_is_in_one():
    """정리 3.8의 역이 성립하지 않는 예: 비가환 공분산의 직선 결합은 W2 최적보다 비싸다 (3.4절)."""
    m0, m1, S0, S1 = gauss_cases()["noncommuting"]
    r = rectify_gaussian(GaussCoupling.independent(m0, m1, S0, S1))
    w2 = bures_w2sq(m0, m1, S0, S1)
    assert r["cost"] > 1.15 * w2                      # 약 21% 비싸다
    assert float((r["T"] - r["T"].T).norm()) > 1.0     # T가 대칭이 아니다(회전 성분)
    m0c, m1c, S0c, S1c = gauss_cases()["commuting"]
    rc = rectify_gaussian(GaussCoupling.independent(m0c, m1c, S0c, S1c))
    assert abs(rc["cost"] - bures_w2sq(m0c, m1c, S0c, S1c)) < 1e-8   # 가환이면 최적


def test_bures_matches_one_dimensional_formula():
    assert abs(bures_w2sq([1.0], [3.0], [[4.0]], [[0.25]]) - ((3 - 1) ** 2 + (0.5 - 2) ** 2)) < 1e-12


def test_theorem_37_bound_and_V_zero_for_perfectly_correlated_1d():
    m0, m1, S0, S1 = gauss_cases()["noncommuting"]
    gc = GaussCoupling.independent(m0, m1, S0, S1)
    r1 = rectify_gaussian(gc)
    total = r1["S"] + r1["V"] + rectify_gaussian(r1["coupling"])["S"] + r1["coupling"].V()
    assert total <= gc.mean_cost2() + 1e-12
    assert theorem_37_bound(4, gc.mean_cost2()) == gc.mean_cost2() / 5
    # 1차원 완전 상관 결합은 직선이다 (V = 0)
    g1 = GaussCoupling(T([0.0]), T([2.0]), T([[1.0]]), T([[0.25]]), T([[0.5]]))
    assert abs(g1.V()) < 1e-12


# ---- 7. 논문 표 산술 -----------------------------------------------------------------------------
def test_intro_claim_does_not_match_a_single_table_row():
    rows = {"2-RF": (4.85, 0.50), "3-RF": (5.21, 0.51), "1-RF": (6.18, 0.45)}   # 표 1(a) 증류 행 (FID, 재현율)
    assert (4.85, 0.51) not in rows.values()
    assert abs((3.36 / 2.58 - 1) - 0.3023) < 1e-3 and abs((3.96 / 3.36 - 1) - 0.1786) < 1e-3
    z = (69.2 - 68.7) / math.hypot(0.5, 0.3)        # OfficeHome: Ours 대 CORAL, ±를 표준오차로 볼 때
    assert z < 1.0


def test_reflow_with_nonlinear_interpolation_does_not_straighten():
    """같은 단조 결합을 선형 보간으로 다시 이으면 S = 0, sub-VP 보간으로 잇으면 S > 0 (2.3절: 비선형 보간은 직선화 효과가 없다)."""
    p0, p1 = TOYS["BIMODAL"]
    x0, w0, _ = quantile_grid(p0, 1024)
    z1 = flow(x0, p0, p1, rf_interp(), 200)[-1]
    assert coupling_interp_straightness(x0, z1, w0, rf_interp()) < 1e-20
    s_sub = coupling_interp_straightness(x0, z1, w0, subvp_interp())
    assert 0.3 < s_sub < 0.6
