"""결정적 성질 시험. 난수는 고정 시드의 고정 행렬을 만드는 데만 쓰고 표집 평균은 쓰지 않는다."""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import minimal_impl as mi  # noqa: E402

INF = math.inf


def mat(seed, shape=(6, 4), scale=1.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


# ------------------------------------------------ 노름 쌍대성과 LMO
@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 3.0, 8.0, INF])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lmo_value_is_minus_dual_norm(r, seed):
    g = mat(seed)
    d = mi.lmo(g, r)
    assert mi.schatten_norm(d, r) == pytest.approx(1.0, abs=1e-12)
    assert float((g * d).sum()) == pytest.approx(-mi.schatten_norm(g, mi.dual_exponent(r)), abs=1e-12)


@pytest.mark.parametrize("r", [1.0, 1.5, 2.0, 4.0, INF])
def test_holder_inequality_for_pair(r):
    rp = mi.dual_exponent(r)
    for seed in range(5):
        a, b = mat(seed, (5, 5)), mat(seed + 10, (5, 5))
        assert abs((a * b).sum()) <= mi.schatten_norm(a, r) * mi.schatten_norm(b, rp) + 1e-12


def test_lmo_beats_random_unit_ball_points():
    g = mat(3)
    v = float((g * mi.lmo(g, INF)).sum())
    for seed in range(20):
        d = mat(100 + seed)
        d = d / mi.schatten_norm(d, INF)
        assert float((g * d).sum()) >= v - 1e-12


def test_muon_lmo_is_polar_factor():
    g = mat(4)
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    np.testing.assert_allclose(-mi.lmo(g, INF), u @ vh, atol=1e-12)
    np.testing.assert_allclose(mi.singular_values(mi.lmo(g, INF)), 1.0, atol=1e-12)


# ------------------------------------------------ Newton-Schulz
def test_ns_singular_values_follow_scalar_map():
    g = mat(5, (5, 8))
    s0 = mi.singular_values(g) / np.linalg.norm(g)
    for coeffs in (mi.KOVARIK, mi.MUON_QUINTIC):
        for steps in (1, 2, 5):
            sv = mi.singular_values(mi.newton_schulz(g, steps, coeffs))
            ref = s0.copy()
            for _ in range(steps):
                ref = mi.ns_scalar_map(ref, coeffs)
            np.testing.assert_allclose(np.sort(sv), np.sort(np.abs(ref)), atol=1e-12)


def test_ns_keeps_singular_vectors():
    g = mat(6, (7, 4))
    u, s, vh = np.linalg.svd(g, full_matrices=False)
    x = mi.newton_schulz(g, 4, mi.MUON_QUINTIC)
    f = s / np.linalg.norm(g)
    for _ in range(4):
        f = mi.ns_scalar_map(f, mi.MUON_QUINTIC)
    np.testing.assert_allclose(x, (u * f) @ vh, atol=1e-12)


def test_kovarik_error_recursion_exact():
    # 1 - f(s) = (1-s)^2 (2+s)/2, 즉 e = 1-s에서 e' = e^2 (3-e)/2
    s = np.array([0.2, 0.5, 0.9, 1.2])
    e = 1 - s
    np.testing.assert_allclose(1 - mi.ns_scalar_map(s, mi.KOVARIK), e ** 2 * (3 - e) / 2, atol=1e-14)


def test_kovarik_quadratic_convergence_and_basin():
    g = 0.3 * mat(7, (5, 5)) + 3 * np.eye(5)  # 조건수가 작은 고정 행렬(특잇값 비 약 1.3)
    errs = []
    for steps in range(0, 8):
        sv = mi.singular_values(mi.newton_schulz(g, steps, mi.KOVARIK))
        errs.append(np.abs(1 - sv).max())
    assert errs[-1] < 1e-10
    for a, b in zip(errs[3:-2], errs[4:-1]):   # 오차가 충분히 작아진 뒤에는 제곱으로 준다
        assert b <= 1.5 * a ** 2 + 1e-15
    s = np.linspace(1e-3, 1.0, 200)            # 정규화된 s0 <= 1이면 (0,1] 전체가 1로 간다
    for _ in range(200):
        s = mi.ns_scalar_map(s, mi.KOVARIK)
    np.testing.assert_allclose(s, 1.0, atol=1e-9)


def test_quintic_singular_values_band_by_steps():
    # Muon 5차 계수는 1로 정확히 수렴하지 않고 약 [0.68, 1.13] 띠에 머문다
    g = mat(0, (6, 4))
    for steps in (5, 6, 10, 15):
        sv = mi.singular_values(mi.newton_schulz(g, steps, mi.MUON_QUINTIC))
        assert sv.min() > 0.6 and sv.max() < 1.2


def test_quintic_scalar_band_property():
    # 정규화 입력 s0 in [0.3, 1]은 5번 반복 뒤 (0.6, 1.2)에 들어간다 (격자 전수)
    s = np.linspace(0.3, 1.0, 2001)
    for _ in range(5):
        s = mi.ns_scalar_map(s, mi.MUON_QUINTIC)
    assert s.min() > 0.6 and s.max() < 1.2
    assert mi.ns_scalar_map(np.array([1.0]), mi.MUON_QUINTIC)[0] == pytest.approx(0.701, abs=1e-12)  # a+b+c: 1은 고정점이 아니다


def test_ns_direction_is_close_to_exact_lmo_value():
    m = mat(8, (6, 4))
    exact = float((m * -mi.lmo(m, INF)).sum())            # ||m||_S1
    assert exact == pytest.approx(mi.schatten_norm(m, 1.0), abs=1e-12)
    approx = float((m * mi.newton_schulz(m, 5)).sum())
    assert 0.6 * exact < approx <= 1.2 * exact


# ------------------------------------------------ NSSD-M, Muon 한 스텝
def test_step_moves_eta_in_spectral_norm_and_descends():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((5, 4))
    m0, grad = rng.standard_normal((5, 4)), rng.standard_normal((5, 4))
    beta, eta = 0.9, 0.05
    x1, m1 = mi.nssd_m_step(x, m0, grad, beta, eta)
    np.testing.assert_allclose(m1, beta * m0 + (1 - beta) * grad, atol=1e-15)
    assert mi.schatten_norm(x1 - x, INF) == pytest.approx(eta, abs=1e-12)
    assert float((m1 * (x1 - x)).sum()) == pytest.approx(-eta * mi.schatten_norm(m1, 1.0), abs=1e-12)


def test_euclidean_case_is_normalized_sgd_momentum():
    m1 = mat(10, (4, 4))
    np.testing.assert_allclose(mi.lmo(m1, 2.0), -m1 / np.linalg.norm(m1), atol=1e-12)


# ------------------------------------------------ 균등 매끄러움과 노름 동치
@pytest.mark.parametrize("p", [1.1, 1.5, 2.0])
def test_schatten_p_uniform_smoothness_constant_one(p):
    for seed in range(6):
        a, b = mat(seed, (5, 4)), mat(seed + 50, (5, 4))
        lhs = mi.schatten_norm(a + b, p) ** p + mi.schatten_norm(a - b, p) ** p
        rhs = 2 * mi.schatten_norm(a, p) ** p + 2 * mi.schatten_norm(b, p) ** p
        assert lhs <= rhs + 1e-9


@pytest.mark.parametrize("p", [1.1, 1.5, 2.0])
def test_martingale_type_p_inequality_exact_enumeration(p):
    # E||sum eps_t A_t||_Sp^p <= sum ||A_t||_Sp^p (Rademacher, 2^5 부호 전수, S_p = 1)
    As = [mat(20 + t, (4, 3)) for t in range(5)]
    tot = 0.0
    for eps in itertools.product([-1, 1], repeat=5):
        tot += mi.schatten_norm(sum(e * a for e, a in zip(eps, As)), p) ** p
    assert tot / 32 <= sum(mi.schatten_norm(a, p) ** p for a in As) + 1e-9


def test_schatten_norm_equivalence_lemma_a2():
    a = mat(30, (7, 5))
    k = 5
    for p, q in [(1.0, 1.5), (1.5, 2.0), (1.5, 8.0), (1.0, 100.0)]:
        rho = k ** (1 / p - 1 / q)
        assert mi.schatten_norm(a, q) <= mi.schatten_norm(a, p) + 1e-12
        assert mi.schatten_norm(a, p) <= rho * mi.schatten_norm(a, q) + 1e-12
        assert mi.rho_schatten(7, 5, p, q) == pytest.approx(rho, rel=1e-12)
    # q = inf: ||A||_S1 <= k ||A||_S∞ 와 ||A||_Sp <= k^{1/p} ||A||_S∞
    assert mi.schatten_norm(a, 1.0) <= k * mi.schatten_norm(a, INF) + 1e-12


@pytest.mark.parametrize("p", [1.2, 1.5, 2.0])
def test_lemma_c7_identity_attains_s1_over_sp_ratio(p):
    d = 9
    assert mi.schatten_norm(np.eye(d), 1.0) / mi.schatten_norm(np.eye(d), p) == pytest.approx(d ** ((p - 1) / p), rel=1e-12)


# ------------------------------------------------ 정리 3.5와 복잡도 식
def test_complexity_ratio_is_min_to_p_over_2p_minus_2():
    for p in (1.2, 1.5, 2.0):
        for mn in (16, 512, 10 ** 4):
            args = (1e-2, 3.0, 5.0, 2.0, p, mn, 2 * mn)
            ratio = mi.euclid_to_nuclear_complexity(*args) / mi.muon_complexity(*args)
            assert ratio == pytest.approx(mn ** (p / (2 * (p - 1))), rel=1e-12)


def test_paper_example_numbers_p15():
    mn = 10 ** 4
    args = (1e-2, 1.0, 1.0, 1.0, 1.5, mn, mn)
    assert mi.euclid_to_nuclear_complexity(*args) / mi.muon_complexity(*args) == pytest.approx(1e6, rel=1e-9)  # "6 orders"
    assert mn ** ((3 * 1.5 - 2) / (2 * 0.5)) == pytest.approx(1e10, rel=1e-9)                                  # "1e10"


def test_corollary32_correction_factor_is_below_stated_1e4():
    # 논문: r=p/(p-1), p=1.5, 현대 transformer에서 rho^{(3p-2)/(p-1)} ~ 1e4 (Schatten). 정확한 거듭제곱은 d^{5/6}.
    f = lambda d: d ** ((3 * 1.5 - 2) / 0.5 * (3 - 2) / (2 * 3))
    assert f(1e4) == pytest.approx(10 ** (4 * 5 / 6), rel=1e-9)
    assert 1e3 < f(1e4) < 1e4 and 1e3 < f(18432) < 1e4   # 약 2.2e3, 3.6e3: 1e4에는 못 미친다
    assert f(63096) == pytest.approx(1e4, rel=1e-3)      # 1e4가 되려면 d가 약 6.3e4


def test_thm35_params_and_bound_monotone_in_T():
    args = dict(delta=3.0, L=5.0, sigma=2.0, p=1.5, m=64, n=32)
    vals = [mi.thm35_bound(T, **args) for T in (1e4, 1e6, 1e8, 1e10)]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    beta, eta = mi.thm35_params(1e6, **args)
    assert 0 < beta < 1 and eta > 0
    assert eta == pytest.approx(math.sqrt(3.0 * (1 - beta) / (5.0 * 1e6)), rel=1e-12)


def test_thm35_dominant_term_gives_complexity_formula():
    # 14U <= eps  <=>  T = 14^{(3p-2)/(p-1)} min DL sigma^{p/(p-1)} eps^{-(3p-2)/(p-1)}
    for p in (1.2, 1.5, 2.0):
        mn, dl, sg, eps = 32, 15.0, 2.0, 0.1
        T = 14 ** ((3 * p - 2) / (p - 1)) * mn * dl * sg ** (p / (p - 1)) * eps ** (-(3 * p - 2) / (p - 1))
        u = 14 * (mn * dl * sg ** (p / (p - 1)) / T) ** ((p - 1) / (3 * p - 2))
        assert u == pytest.approx(eps, rel=1e-12)
        assert T == pytest.approx(14 ** ((3 * p - 2) / (p - 1)) * mi.muon_complexity(eps, 3.0, 5.0, sg, p, mn, mn), rel=1e-12)


def test_schatten_r_dimension_factor_matches_table_logic():
    p, mn = 1.5, 512
    for r in (1.0, 8 / 7, 4 / 3, 1.5, 2.0, 3.0):
        assert mi.schatten_r_factor(mn, mn, p, r) == 1.0
    fs = [mi.schatten_r_factor(mn, mn, p, r) for r in (4.0, 8.0, INF)]
    assert fs[0] < fs[1] < fs[2]
    assert fs[2] == pytest.approx(mn, rel=1e-12)                      # r=inf: 정리 3.5의 인자 min{m,n}
    assert fs[0] == pytest.approx(512 ** ((1 - 0.25 - 2 / 3) * 3), rel=1e-12)


def test_worst_case_noise_ratio_matches_figure1_axis():
    assert math.sqrt(512) == pytest.approx(22.627, abs=1e-3)   # 그림 1의 22.5


# ------------------------------------------------ 하한 구성 (정리 3.7)
@pytest.mark.parametrize("kappa", [3, 4, 6])
@pytest.mark.parametrize("p", [1.25, 1.5, 2.0])
def test_lower_bound_instance_properties(kappa, p):
    inst = mi.lb_instance(kappa, 2.0, 0.05, 1.0, p)
    rng = np.random.default_rng(kappa * 7)
    s = rng.choice([-1.0, 1.0], size=kappa)
    x = rng.standard_normal((kappa, kappa)) * 0.1
    y = rng.standard_normal((kappa, kappa)) * 0.1
    mean, true, mom = mi.lb_exact_moments(inst, x, s)
    np.testing.assert_allclose(mean, true, atol=1e-14)                 # 불편
    assert mom <= 1.0 ** p                                              # E||noise||_S1^p <= sigma^p
    lhs = mi.schatten_norm(mi.lb_grad_mean(inst, x, s) - mi.lb_grad_mean(inst, y, s), 1.0)
    assert lhs <= 2.0 * mi.schatten_norm(x - y, INF) + 1e-12          # L-매끄러움(S∞ -> S1)
    assert mi.schatten_norm(mi.lb_grad_mean(inst, np.zeros((kappa, kappa)), s), 1.0) == pytest.approx(2 * 0.05, abs=1e-12)


def test_lower_bound_coupon_time_exceeds_kappa_over_q_and_matches_thm37():
    for kappa in (2, 5, 9):
        for p in (1.25, 1.5, 2.0):
            inst = mi.lb_instance(kappa, 1.0, 0.01, 1.0, p)
            assert mi.lb_coupon_expected_time(inst) >= kappa / inst["q"]
            # 정리 3.7의 우변 (min/2)(sigma/4eps)^{p/(p-1)} = kappa/(2q)
            assert kappa / (2 * inst["q"]) == pytest.approx(kappa / 2 * (1.0 / (4 * 0.01)) ** (p / (p - 1)), rel=1e-12)


def test_lower_bound_sign_average_needs_discovery():
    inst = mi.lb_instance(6, 3.0, 0.05, 1.0, 1.5)
    x = np.diag(np.array([0.3, -0.2, 0.0, 0.5, 0.1, -0.4]))
    for U in ([0], [1, 2, 3], [0, 1, 2, 3, 4, 5]):
        avg = mi.lb_signavg_stationarity(inst, x, U)
        assert avg >= 2 * 0.05 / 6 * len(U) - 1e-15        # 좌표마다 부호 평균 >= 2 eps/kappa


def test_advantage_shrinks_with_measured_noise_ratio():
    p, mn = 1.5, 512
    assert mi.advantage_given_noise_ratio(mn, 1.0, p) == pytest.approx(mn ** (p / (2 * (p - 1))), rel=1e-12)   # sigma 동일 가정
    assert mi.advantage_given_noise_ratio(mn, math.sqrt(mn), p) == pytest.approx(1.0, rel=1e-12)             # 최악 비율
    # 그림 1에서 눈으로 읽은 평균 비율 약 7.5(초기), 약 13(최종): 이점은 수십 배와 약 5배로 줄어든다
    assert 20 < mi.advantage_given_noise_ratio(mn, 7.5, p) < 35
    assert 4 < mi.advantage_given_noise_ratio(mn, 13.0, p) < 7
