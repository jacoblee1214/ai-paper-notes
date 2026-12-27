"""minimal_impl.py 성질 시험. 작은 고정 시드 행렬만 쓰고 학습은 없다.

실행: PYTHONDONTWRITEBYTECODE=1 python -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider
"""
import math

import pytest
import torch

from minimal_impl import (F64, fast_rect_iterate, flops_fast_rect, JORDAN, NS3, NS5, PAPER, PAPER_RAW, YOU, MatmulCounter, apply_safety, exact_polar,
                          flops_per_iter, gaussian_matrix, lower_bounds, minimax_lp, optimal_composition,
                          optimal_cubic, optimal_quintic, polar_iterate, poly, scalar_error, scalar_map,
                          spectral_error, synthetic_matrix)

PAPER_CUSHION = 0.02407327424182761


# ------------------------------------------------------------------ 계수 유도
@pytest.mark.parametrize("l", [1e-4, 1e-3, 1e-2, 0.1, 0.3, 0.6, 0.9])
def test_quintic_remez_matches_independent_lp(l):
    """식 (13)의 최소최대 해: Algorithm 2(Remez)와 격자 선형계획이 같은 계수와 오차를 낸다."""
    co, E = optimal_quintic(l, 1.0, True)
    lp_co, lp_E = minimax_lp(l, 1.0, 5)
    assert E == pytest.approx(lp_E, rel=1e-5)
    for a, b in zip(co, lp_co):
        assert a == pytest.approx(b, rel=1e-6)


@pytest.mark.parametrize("l", [1e-3, 0.1, 0.5])
def test_quintic_equioscillates_on_four_points(l):
    """Lemma C.1: q + 2 = 4개 점에서 1 - p가 +E, -E, +E, -E. 구간 안의 어떤 점도 E를 넘지 않는다."""
    co, E = optimal_quintic(l, 1.0, True)
    x = torch.linspace(l, 1.0, 400001, dtype=F64)
    e = 1 - poly(co, x)
    assert float(e.abs().max()) == pytest.approx(E, rel=1e-9)
    # p(l) = 1 - E (최솟값), p(u) = 1 + E (최댓값): 정리 3.1 증명의 Lemma C.2
    assert float(poly(co, torch.tensor(l, dtype=F64))) == pytest.approx(1 - E, abs=1e-12)
    assert float(poly(co, torch.tensor(1.0, dtype=F64))) == pytest.approx(1 + E, abs=1e-12)
    # 구간 안쪽 극점(x1 < x2)에서도 |e| = E
    d = e[1:] - e[:-1]
    interior = (torch.nonzero(d[1:] * d[:-1] < 0).flatten() + 1).tolist()  # 안쪽 극값 위치
    assert len(interior) == 2
    for i in interior:
        assert abs(float(e[i])) == pytest.approx(E, rel=1e-8)


@pytest.mark.parametrize("l", [1e-3, 0.1, 0.5])
def test_cubic_closed_form_eq17(l):
    """식 (17): p = beta * p_NS(alpha x), E = beta - 1, 극점이 x = 1/alpha. LP와도 일치."""
    a, b = optimal_cubic(l, 1.0)
    alpha = math.sqrt(3 / (1 + l + l * l))
    beta = 4 / (2 + l * (l + 1) * alpha**3)
    assert -a / (3 * b) == pytest.approx(1 / alpha**2, rel=1e-12)  # 극점 x^2 = -a/(3b) = 1/alpha^2
    t = lambda x: float(poly((a, b), torch.tensor(x, dtype=F64)))
    assert 1 - t(l) == pytest.approx(beta - 1, abs=1e-12)
    assert t(1 / alpha) - 1 == pytest.approx(beta - 1, abs=1e-12)
    assert 1 - t(1.0) == pytest.approx(beta - 1, abs=1e-12)
    (la, lb), lE = minimax_lp(l, 1.0, 3)
    assert beta - 1 == pytest.approx(lE, rel=1e-6)
    assert a == pytest.approx(la, rel=1e-6) and b == pytest.approx(lb, rel=1e-6)


def test_degenerate_interval_returns_pade_newton_schulz():
    """l/u가 1 - eps^(1/3) 이상이면 (15, -10, 3)/8 (Algorithm 2 첫 분기). u로 스케일."""
    a, b, c = optimal_quintic(1.0, 1.0)
    assert (a, b, c) == pytest.approx((15 / 8, -10 / 8, 3 / 8))
    a, b, c = optimal_quintic(2.0, 2.0)
    assert (a, b, c) == pytest.approx((15 / 16, -10 / 64, 3 / 256))


# ------------------------------------------------------------------ 정리 3.1
def test_theorem31_bounds_images_and_error_formula():
    """식 (10): l_{t+1} = p_t(l_t), u_{t+1} = 2 - l_{t+1}, 구간 [l_t, u_t]의 상은 [l_{t+1}, u_{t+1}],
    합성 오차 = 1 - l_{T+1} (식 9)."""
    l0 = 1e-3
    co = optimal_composition(l0, 8, 5)
    ls = lower_bounds(co, l0, 8)
    u = 1.0
    for t in range(6):
        x = torch.cat([torch.linspace(ls[t], u, 20001, dtype=F64), torch.logspace(math.log10(ls[t]), math.log10(u), 20001, dtype=F64)])
        y = poly(co[t], x)
        assert float(y.min()) == pytest.approx(ls[t + 1], rel=1e-9)
        assert float(y.max()) == pytest.approx(2 - ls[t + 1], rel=1e-9, abs=1e-12)
        u = 2 - ls[t + 1]
    for T in range(1, 7):
        assert scalar_error(co, l0, 1.0, T) == pytest.approx(1 - ls[T], rel=1e-9, abs=1e-12)


def test_greedy_is_optimal_for_two_steps():
    """정리 3.1의 귀납 단계 확인: p1을 최적 계수 주위에서 교란하고 p2를 최적으로 고르면
    (홀수 다항식 공간의 스케일 불변성으로 [a, b] -> [a/b, 1]) 오차가 탐욕 해보다 작아지지 않는다."""
    l = 1e-3
    g = torch.Generator().manual_seed(0)
    base = optimal_composition(l, 1, 5)[0]
    x = torch.cat([torch.linspace(l, 1.0, 5001, dtype=F64), torch.logspace(math.log10(l), 0, 5001, dtype=F64)])

    def obj(c):
        y = poly(tuple(c), x)
        a, b = float(y.min()), float(y.max())
        return 1.0 if a <= 0 else optimal_quintic(a / b, 1.0, True)[1]

    ref = obj(base)
    greedy = 1 - lower_bounds(optimal_composition(l, 2, 5), l, 2)[2]
    assert ref == pytest.approx(greedy, rel=1e-9)
    for _ in range(150):
        s = 10 ** (-3 + 3 * float(torch.rand(1, generator=g)))
        c = [v * (1 + s * float(torch.randn(1, generator=g))) for v in base]
        assert obj(c) >= ref - 1e-9


def test_matrix_error_equals_scalar_error_appendix_e():
    """식 (5) = (6): 특이값이 [l, 1]을 덮는 행렬의 스펙트럴 오차는 스칼라 오차와 같다. 직교 인자는 UVᵀ."""
    n = 64
    M = synthetic_matrix(n, 1e-3, 1.0, seed=0)
    co = optimal_composition(1e-3, 5, 5)
    X = polar_iterate(M, co, 5, normalize="none")
    P = exact_polar(M)
    s = torch.linalg.svdvals(M)
    expect = float((1 - scalar_map(co, s, 5)).abs().max())
    assert spectral_error(X, P) == pytest.approx(expect, rel=1e-8)
    assert expect <= 1 - lower_bounds(co, 1e-3, 5)[5] + 1e-9  # 식 (11)


def test_polynomial_matrix_action_matches_svd():
    """p(M) = U p(Σ) Vᵀ: 행렬 반복이 특이값 위 스칼라 사상과 같다(정방, 가로·세로 직사각 모두)."""
    for (m, n) in [(48, 48), (48, 20), (20, 48)]:
        M = gaussian_matrix(m, n, seed=m + n)
        M = M / torch.linalg.matrix_norm(M, ord=2)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        co = PAPER
        want = U @ torch.diag(scalar_map(co, S, 5)) @ Vh
        got = polar_iterate(M, co, 5, normalize="none")
        assert torch.allclose(got, want, atol=1e-10, rtol=1e-10)


# ------------------------------------------------------------------ 논문 계수와 안정화
def test_implementation1_coefficients_regenerate_with_implementation2_cushion():
    """부록 A: Implementation 2의 기본 쿠션(0.02407...)으로 l = 1e-3, 8단계를 다시 만들면 Implementation 1의
    계수가 6단계까지 1e-14 안에서 맞는다(7·8단계는 논문이 'numerically equal'로 정리한 값)."""
    reg = optimal_composition(1e-3, 8, 5, 0.0, PAPER_CUSHION)
    for t in range(6):
        for a, b in zip(PAPER_RAW[t], reg[t]):
            assert a == pytest.approx(b, rel=1e-13)
    for a, b in zip(PAPER_RAW[6], reg[6]):
        assert a == pytest.approx(b, rel=1e-9)
    assert reg[7] == pytest.approx((15 / 8, -10 / 8, 3 / 8), rel=1e-7)


def test_repo_default_cushion_does_not_reproduce_paper_listing():
    """공식 저장소의 coeffs_list는 cushion = 0.02로 만들어 논문 Implementation 1과 첫 단계 계수가 1% 넘게 다르다."""
    reg = optimal_composition(1e-3, 8, 5, 0.0, 0.02)
    rel = max(abs(a - b) / abs(a) for a, b in zip(PAPER_RAW[0], reg[0]))
    assert 5e-3 < rel < 3e-2


def test_cushion_bounds_p_over_x_but_not_overshoot():
    """3.4절/부록 G: 쿠션은 p(x)/x의 하한을 올리고(0.010 -> 0.24), 안전 계수는 구간 위 초과(sigma > 1)에 대한
    내성을 만든다. 두 장치는 독립이다."""
    x = torch.logspace(-6, math.log10(1.01), 100001, dtype=F64)
    raw = optimal_composition(1e-3, 8, 5, 0.0, 0.0)
    cush = optimal_composition(1e-3, 8, 5, 0.0, PAPER_CUSHION)
    assert float((poly(raw[0], x) / x).min()) < 0.02
    assert float((poly(cush[0], x) / x).min()) == pytest.approx(0.236, abs=0.01)  # 그림 7의 0.236
    # 1을 조금 넘는 특이값: 안전 계수가 없으면 곧 발산
    for name, co, should_survive in [("raw", raw, False), ("cushion", cush, False),
                                      ("paper", PAPER, True)]:
        y = scalar_map(co + [co[-1]] * 20, torch.tensor(1.005, dtype=F64), 28)
        ok = bool(torch.isfinite(y)) and abs(float(y)) < 3
        assert ok == should_survive, name


def test_paper_text_ratio_rule_is_not_the_source_of_0_236():
    """부록 G 본문은 'l_t >= u_t/10이면 p_t(x)/x >= 0.236'이라고 쓰지만, 최적 5차식의 최솟값은
    l/u = 0.1에서 0.65이고 0.236이 되는 l/u는 약 0.026(= Implementation 2의 쿠션)이다."""
    xx = torch.linspace(1e-6, 1.0, 100001, dtype=F64)
    r = lambda l: float((poly(optimal_quintic(l, 1.0), xx) / xx).min())
    assert r(0.1) == pytest.approx(0.653, abs=0.01)
    assert r(0.026) == pytest.approx(0.236, abs=0.005)


# ------------------------------------------------------------------ 고정점, 수렴 범위
def test_orthogonal_fixed_point():
    """직교 Q(특이값 전부 1): Newton-Schulz와 Pade 꼬리를 가진 Polar Express는 Q를 유지한다. Jordan 계수는 f(1) = 0.70이라 Q에서 벗어난다."""
    g = torch.Generator().manual_seed(7)
    Q, _ = torch.linalg.qr(torch.randn(128, 128, generator=g, dtype=F64))
    assert spectral_error(polar_iterate(Q, NS5, 8, normalize="none"), Q) < 1e-13
    assert spectral_error(polar_iterate(Q, NS3, 8, normalize="none"), Q) < 1e-13
    last = PAPER[-1]
    assert last == pytest.approx((15 / 8, -10 / 8, 3 / 8))
    one = torch.tensor(1.0, dtype=F64)
    assert float(poly(last, one)) == pytest.approx(1.0, abs=1e-15)
    assert spectral_error(polar_iterate(Q, PAPER, 8, normalize="none"), Q) < 1e-12
    assert spectral_error(polar_iterate(Q, JORDAN, 8, normalize="none"), Q) > 0.05
    # 안전 계수가 들어간 앞 다항식은 1을 1로 보내지 않는다(p_t(1)은 1.76, 1.72, ...)
    assert float(poly(PAPER[0], one)) == pytest.approx(1.764, abs=1e-3)
    assert spectral_error(polar_iterate(Q, PAPER[:5], 5, normalize="none"), Q) > 0.02


def test_normalized_routine_is_scale_invariant_and_q_is_not_fixed():
    """Implementation 1은 X0 = M / (||M||_F * 1.01)로 시작한다. 직교 Q의 ||Q||_F = sqrt(n)이므로 X0의 특이값은
    1/(1.01 sqrt(n)) = 0.087이고, 5단계 뒤에도 Q로 돌아오지 않는다(오차 0.12). 출력은 입력의 스케일에 무관하다."""
    g = torch.Generator().manual_seed(7)
    Q, _ = torch.linalg.qr(torch.randn(128, 128, generator=g, dtype=F64))
    X = polar_iterate(Q, PAPER, 5, normalize="fro", scale_eps=0.01)
    assert spectral_error(X, Q) > 0.05
    X3 = polar_iterate(3.0 * Q, PAPER, 5, normalize="fro", scale_eps=0.01)
    assert torch.allclose(X, X3, atol=1e-5)


def test_singular_value_map_after_five_steps_matches_figure9_bottom():
    """그림 9 아래 패널: 5단계 합성은 sigma >= 1e-3을 1 근처로, sigma <= 1e-4를 0 근처로 보낸다."""
    x = torch.logspace(-3, 0, 20001, dtype=F64)
    y = scalar_map(PAPER, x, 5)
    assert float(y.min()) == pytest.approx(0.846, abs=1e-3)  # sigma = 1e-3
    assert float(y.max()) < 1.13
    small = scalar_map(PAPER, torch.tensor([1e-5, 1e-4], dtype=F64), 5)
    assert float(small[0]) < 0.01 and float(small[1]) < 0.1
    # 6단계 뒤에는 [1e-3, 1] 전체가 1 +- 0.006
    y6 = scalar_map(PAPER, x, 6)
    assert float((y6 - 1).abs().max()) < 0.006


def test_convergence_range_and_blowup_edge():
    """수렴 범위: 안전 계수 있는 Implementation 1 계수는 sigma0 <= 1.01까지 유한, 1.02에서는 발산.
    안전 계수 없는 순수 최적 계수는 1 + 4e-6에서 이미 발산한다."""
    def bounded(co, s):
        y = scalar_map(co + [co[-1]] * 40, torch.tensor(s, dtype=F64), 48)
        return bool(torch.isfinite(y)) and abs(float(y)) < 3

    assert bounded(PAPER, 1.0) and bounded(PAPER, 1.009) and not bounded(PAPER, 1.02)
    raw = optimal_composition(1e-3, 8, 5)
    assert bounded(raw, 1.0) and not bounded(raw, 1.0 + 1e-4)
    # 구간 아래쪽: 0 < sigma 이면 어떤 sigma도 부호를 유지하고 0으로 가지 않는다(수렴은 하한 l에 따라 늦을 뿐)
    s = torch.logspace(-8, 0, 2001, dtype=F64)
    y = scalar_map(PAPER, s, 20)
    assert float(y.min()) > 0.1 and float(y.max()) < 1.01
    assert float(scalar_map(PAPER, torch.tensor(1e-3, dtype=F64), 8)) == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------ Newton-Schulz 대비
def test_newton_schulz_slow_start_and_polar_express_is_about_twice_as_fast():
    """l = 1e-3, 1e-6에서 NS5가 같은 오차에 도달하는 반복 횟수는 Polar Express의 약 2배(논문 3.1절)."""
    for l, ratio_lo, ratio_hi in [(1e-3, 1.7, 2.4), (1e-6, 2.0, 2.5)]:
        pe = optimal_composition(l, 40, 5)
        ls = lower_bounds(pe, l, 40)
        t_pe = next(t for t in range(1, 41) if 1 - ls[t] <= 1e-3)
        t_ns = next(t for t in range(1, 60) if scalar_error(NS5, l, 1.0, t, n=3001) <= 1e-3)
        assert ratio_lo <= t_ns / t_pe <= ratio_hi
    # NS5는 l = 1e-6에서 17단계가 지나도 오차 0.95 이상(논문 4.1절 "almost no progress for the first 17 iterations")
    assert scalar_error(NS5, 1e-6, 1.0, 17, n=3001) > 0.95


def test_polar_express_error_is_never_worse_than_any_fixed_poly_on_the_interval():
    """정리 3.1의 결론: 구간 [l, 1] 최악 오차는 같은 단계 수의 Newton-Schulz, Jordan, You(6단계)보다 작거나 같다."""
    l = 1e-3
    pe = optimal_composition(l, 6, 5)
    for T in range(1, 7):
        e_pe = scalar_error(pe, l, 1.0, T)
        for co in (NS5, JORDAN, YOU):
            assert e_pe <= scalar_error(co, l, 1.0, T) + 1e-12


def test_jordan_plateaus_near_0_3():
    """1.2절: Jordan의 다항식은 수렴하지 않고 오차 약 0.3에서 멈춘다(0.318)."""
    e = scalar_error(JORDAN, 1e-3, 1.0, 30)
    assert e == pytest.approx(0.318, abs=0.005)


def test_theorem33_statement_holds_but_proof_exponent_does_not():
    """정리 3.3 서술 |1 - l^2|^((q+1)^T)는 수치로 성립하지만, 증명 마지막 줄의 지수 (d+1)^T는 틀린 값을 준다.
    (다항식 오차가 증명식보다 크다.)"""
    for d in (3, 5):
        q = (d - 1) // 2
        l = 0.5
        pe = optimal_composition(l, 3, d)
        ls = lower_bounds(pe, l, 3)
        for T in (1, 2, 3):
            err = 1 - ls[T]
            assert err <= abs(1 - l * l) ** ((q + 1) ** T) * (1 + 1e-12) + 1e-15
        # 증명식 지수는 T = 3, l = 0.5에서 위반
        assert 1 - ls[3] > abs(1 - l * l) ** ((d + 1) ** 3)


# ------------------------------------------------------------------ bfloat16
def test_bf16_safe_coefficients_stay_bounded_where_unsafe_ones_do_not():
    """3.4절: 안전 계수·쿠션이 있는 Implementation 1 계수는 bfloat16에서 특이값이 1.01 안에 머무르고,
    안전 계수가 없는 순수 최적 계수는 같은 행렬에서 발산한다(128x256 가우스, 6단계)."""
    M = gaussian_matrix(128, 256, seed=4)
    raw8 = optimal_composition(1e-3, 8, 5)
    xs = polar_iterate(M.to(torch.bfloat16), PAPER, 6, normalize="fro", scale_eps=0.01).to(F64)
    xr = polar_iterate(M.to(torch.bfloat16), raw8, 6, normalize="fro", scale_eps=0.0).to(F64)
    assert float(torch.linalg.svdvals(xs).max()) < 1.03
    assert float(torch.linalg.svdvals(xr).max()) > 5.0
    # float64에서는 두 계수 모두 정상이므로 차이는 정밀도에서 온다
    X64 = polar_iterate(M, raw8, 6, normalize="fro", scale_eps=0.0)
    assert spectral_error(X64, exact_polar(M)) < 2e-3


def test_bf16_error_floor_swamps_f64_difference_between_methods():
    """bfloat16(가수 8비트)에서 Polar Express의 6단계 오차는 float64 값(0.002)이 아니라 약 0.08로 올라간다.
    float32는 float64와 같다."""
    M = gaussian_matrix(256, 128, seed=3)
    P = exact_polar(M)
    e64 = spectral_error(polar_iterate(M, PAPER, 6, scale_eps=0.01), P)
    e32 = spectral_error(polar_iterate(M.float(), PAPER, 6, scale_eps=0.01), P)
    ebf = spectral_error(polar_iterate(M.to(torch.bfloat16), PAPER, 6, scale_eps=0.01), P)
    assert e32 == pytest.approx(e64, abs=1e-4)
    assert 0.02 < ebf < 0.2 and ebf > 10 * e64


# ------------------------------------------------------------------ 비용
def test_matmul_count_and_flops_formula():
    """한 단계 matmul 3번, 4m²n + 2m³ FLOPs(m <= n). 전치 트릭은 m > n에서 FLOPs를 줄인다."""
    for (m, n) in [(32, 64), (64, 32), (48, 48)]:
        cnt = MatmulCounter()
        polar_iterate(gaussian_matrix(m, n, 0), PAPER, 5, mm=cnt, scale_eps=0.01)
        assert cnt.calls == 15
        assert cnt.flops == 5 * flops_per_iter(m, n)
    assert flops_per_iter(64, 32) == flops_per_iter(32, 64) == 4 * 32**2 * 64 + 2 * 32**3
    assert flops_per_iter(64, 32, transpose_trick=False) == 4 * 64**2 * 32 + 2 * 64**3
    assert flops_per_iter(4096, 1024, False) / flops_per_iter(4096, 1024) > 10


def test_all_degree5_methods_cost_the_same_per_iteration():
    """3.1절 끝: Polar Express, Jordan, You, Newton-Schulz(5차)는 반복당 같은 FLOPs를 쓴다."""
    M = gaussian_matrix(40, 80, 0)
    counts = []
    for co in (PAPER, JORDAN, YOU, NS5):
        c = MatmulCounter()
        polar_iterate(M, co, 6, mm=c)
        counts.append((c.calls, c.flops))
    assert len(set(counts)) == 1


def test_safety_factor_helper_only_skips_last_polynomial():
    raw = [(2.0, -1.0, 0.5), (1.5, -0.5, 0.1)]
    s = apply_safety(raw, 1.01)
    assert s[1] == raw[1]
    assert s[0] == pytest.approx((2.0 / 1.01, -1.0 / 1.01**3, 0.5 / 1.01**5))


# ------------------------------------------------------------------ 부록 J Algorithm 3
def test_algorithm3_equals_baseline_and_flop_formula():
    """부록 J: 세로로 긴 행렬에서 n x n 곱만으로 T단계를 돌아도 기본 반복과 같은 값(float64 1e-9 안).
    GEMM FLOPs = 4 m n² + 8 T n³ (곱 4 m n²: Y와 XQ)이고, 기본 반복(T(4 m n² + 2 n³))보다 싸지는 경계는 alpha > 1.5 T/(T-1)."""
    for (m, n) in [(96, 16), (16, 96)]:
        M = gaussian_matrix(m, n, seed=11)
        base = polar_iterate(M, PAPER, 6, scale_eps=0.01)
        c = MatmulCounter()
        fast = fast_rect_iterate(M, PAPER, 6, scale_eps=0.01, mm=c)
        assert torch.allclose(base, fast, atol=1e-9, rtol=1e-9)
        assert c.flops == flops_fast_rect(m, n, 6)
    T = 6
    for alpha in (1.5, 1.7, 2.0, 8.0):
        m, n = int(alpha * 100), 100
        cheaper = flops_fast_rect(m, n, T) < T * flops_per_iter(m, n)
        assert cheaper == (alpha > 1.5 * T / (T - 1)), alpha


def test_bf16_blowup_is_prevented_by_the_safety_factor_not_by_the_cushion():
    """같은 256x128 가우스 행렬(bfloat16, 6단계): 안전 계수만 있으면 특이값 최대 1.01, 쿠션만 있으면 60배로 발산.
    1.01 정규화만 넣은(계수는 순수 최적) 경우도 발산한다."""
    M = gaussian_matrix(256, 128, seed=3).to(torch.bfloat16)
    smax = lambda co, eps: float(torch.linalg.svdvals(polar_iterate(M, co, 6, scale_eps=eps).to(F64)).max())
    safety_only = optimal_composition(1e-3, 8, 5, 1e-2, 0.0)
    cushion_only = optimal_composition(1e-3, 8, 5, 0.0, PAPER_CUSHION)
    raw = optimal_composition(1e-3, 8, 5)
    assert smax(safety_only, 0.01) < 1.03
    assert smax(cushion_only, 0.0) > 5
    assert smax(raw, 0.01) > 5
