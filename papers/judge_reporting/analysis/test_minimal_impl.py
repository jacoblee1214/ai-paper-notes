"""minimal_impl.py의 결정적 성질 시험. 난수 시뮬레이션 없이 고정 배열, 닫힌 식, 정확 열거만 쓴다.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

import minimal_impl as m

HERE = Path(__file__).resolve().parent

# (q0, q1) 격자: 판정자가 우연보다 나은 경우(J > 0)만
QGRID = [(a, b) for a in (0.6, 0.7, 0.8, 0.9, 0.95) for b in (0.6, 0.7, 0.8, 0.9, 0.99)]
THETAS = (0.05, 0.2, 0.5, 0.75, 0.95)


def paper_ci_scalar(p, q0, q1, n, m0, m1, alpha=0.05):
    """논문 부록 F의 절차를 스칼라 파이썬으로 다시 쓴 기준 구현(함수 이름과 순서만 같고 numpy를 쓰지 않음)."""
    z = m.zcrit(alpha)
    pt = (n * p + z**2 / 2) / (n + z**2)
    q0t = (m0 * q0 + 1) / (m0 + 2)
    q1t = (m1 * q1 + 1) / (m1 + 2)
    nt, m0t, m1t = n + z**2, m0 + 2, m1 + 2
    th = (pt + q0t - 1) / (q0t + q1t - 1)
    dth = 2 * z**2 * (-(1 - th) * q0t * (1 - q0t) / m0t + th * q1t * (1 - q1t) / m1t)
    se = math.sqrt(pt * (1 - pt) / nt + (1 - th) ** 2 * q0t * (1 - q0t) / m0t + th**2 * q1t * (1 - q1t) / m1t) / (q0t + q1t - 1)
    clip = lambda x: max(0.0, min(1.0, x))
    return clip(th + dth - z * se), clip(th + dth + z * se)


# ------------------------------------------------------------ 1. 원시 통과율의 편향 (식 9)
def test_perfect_judge_reduces_to_raw_rate():
    for p in (0.0, 0.2, 0.5, 1.0):
        assert m.rg_point(p, 1.0, 1.0) == pytest.approx(p, abs=1e-15)
    for th in THETAS:
        assert m.judge_mean(th, 1.0, 1.0) == th
        assert m.naive_bias(th, 1.0, 1.0) == 0.0
    # 완전한 판정자면 식 (10)은 이항 분산 p(1-p)/n만 남는다
    v = m.var_terms(0.3, 1.0, 1.0, 100, 10, 10)
    assert v["cal0"] == 0.0 and v["cal1"] == 0.0
    assert v["test"] == pytest.approx(0.3 * 0.7 / 100)


def test_always_correct_judge_is_uninformative():
    """q1 = 1, q0 = 0이면 판정자는 모두 '정답'이라 해서 p = 1이고 theta를 알 수 없다(J = 0)."""
    for th in THETAS:
        assert m.judge_mean(th, 0.0, 1.0) == 1.0
    with pytest.raises(ZeroDivisionError):
        m.rg_point(1.0, 0.0, 1.0)


def test_rg_inverts_expectation_exactly():
    for (q0, q1), th in itertools.product(QGRID, THETAS):
        assert m.rg_point(m.judge_mean(th, q0, q1), q0, q1, clip=False) == pytest.approx(th, abs=1e-12)


def test_expectation_by_total_probability():
    """식 (9)를 네 칸 혼동표 합으로 직접 계산한 값과 비교."""
    q0, q1, th = 0.7, 0.9, 0.4
    p_direct = th * q1 + (1 - th) * (1 - q0)
    assert m.judge_mean(th, q0, q1) == pytest.approx(p_direct)


def test_figure2_threshold_and_bias_signs():
    """1-q0 = 0.3, 1-q1 = 0.1: 임계 theta = 0.75, 아래는 과대, 위는 과소(그림 2a)."""
    q0, q1 = 0.7, 0.9
    assert m.bias_flip_threshold(q0, q1) == pytest.approx(0.75)
    assert m.naive_bias(0.75, q0, q1) == pytest.approx(0.0, abs=1e-15)
    assert all(m.naive_bias(t, q0, q1) > 0 for t in (0.0, 0.3, 0.7))
    assert all(m.naive_bias(t, q0, q1) < 0 for t in (0.8, 0.95, 1.0))


def test_symmetric_naive_bias_closed_form_and_paper_sign_slip():
    """대칭 q에서 E[p]-theta = (1-q)(1-2 theta). 부록 E.2 증명의 '(2 theta - 1)(1-q)'는 부호가 반대다."""
    for q in (0.6, 0.8, 0.95):
        for th in THETAS:
            assert m.naive_bias(th, q, q) == pytest.approx((1 - q) * (1 - 2 * th))
    # 보정 추정량의 2차 편향은 반대 부호: (2 theta - 1) 방향
    for th in (0.2, 0.8):
        b2 = m.second_order_bias(th, 0.85, 0.85, 30, 30)
        assert np.sign(b2) == np.sign(2 * th - 1)
        assert np.sign(m.naive_bias(th, 0.85, 0.85)) == -np.sign(b2)


# ------------------------------------------------------------ 2. 델타법 분산 (식 10)
def _sympy_theta():
    p, q0, q1 = sp.symbols("p q0 q1")
    return p, q0, q1, (p + q0 - 1) / (q0 + q1 - 1)


def test_partial_derivatives_match_appendix_e1():
    p, q0, q1, th = _sympy_theta()
    j = q0 + q1 - 1
    assert sp.simplify(sp.diff(th, p) - 1 / j) == 0
    assert sp.simplify(sp.diff(th, q0) - (1 - th) / j) == 0
    assert sp.simplify(sp.diff(th, q1) - (-th) / j) == 0


def test_variance_formula_equals_gradient_quadratic_form():
    p, q0, q1, th = _sympy_theta()
    n, m0, m1 = sp.symbols("n m0 m1", positive=True)
    grad = [sp.diff(th, v) for v in (p, q0, q1)]
    var = grad[0] ** 2 * p * (1 - p) / n + grad[1] ** 2 * q0 * (1 - q0) / m0 + grad[2] ** 2 * q1 * (1 - q1) / m1
    paper = (p * (1 - p) / n + (1 - th) ** 2 * q0 * (1 - q0) / m0 + th**2 * q1 * (1 - q1) / m1) / (q0 + q1 - 1) ** 2
    assert sp.simplify(var - paper) == 0
    # 고정 숫자에서 numpy 구현과 일치
    val = float(paper.subs({p: 0.4, q0: 0.7, q1: 0.9, n: 1000, m0: 100, m1: 100}))
    assert m.var_delta(0.4, 0.7, 0.9, 1000, 100, 100) == pytest.approx(val)


def test_variance_matches_numeric_gradient():
    p, q0, q1, n, m0, m1 = 0.35, 0.8, 0.9, 500, 60, 80
    f = lambda a, b, c: (a + b - 1) / (b + c - 1)
    h = 1e-6
    g = [(f(p + h, q0, q1) - f(p - h, q0, q1)) / (2 * h),
         (f(p, q0 + h, q1) - f(p, q0 - h, q1)) / (2 * h),
         (f(p, q0, q1 + h) - f(p, q0, q1 - h)) / (2 * h)]
    v = g[0] ** 2 * p * (1 - p) / n + g[1] ** 2 * q0 * (1 - q0) / m0 + g[2] ** 2 * q1 * (1 - q1) / m1
    assert m.var_delta(p, q0, q1, n, m0, m1) == pytest.approx(v, rel=1e-6)


def test_variance_blows_up_as_J_goes_to_zero():
    """보정 표본이 같고 q0 + q1 - 1 -> 0이면 분산이 J^-2로 발산한다."""
    vs = []
    for j in (0.6, 0.3, 0.1, 0.03, 0.01):
        q = (1 + j) / 2
        vs.append(m.var_delta(0.5, q, q, 1000, 100, 100, theta=0.5))
    assert all(a < b for a, b in zip(vs, vs[1:]))
    # J가 1/10이 되면 분산이 약 100배가 된다(q(1-q) 변화 포함해 90배 이상)
    assert vs[3] / vs[1] > 90
    q = (1 + 1e-6) / 2
    assert m.var_delta(0.5, q, q, 1000, 100, 100, theta=0.5) > 1e9


def test_calibration_terms_do_not_vanish_with_test_size():
    """n -> inf에서도 보정 항은 남는다: 시험 항만 0으로 간다."""
    a = m.var_terms(0.4, 0.7, 0.9, 10**12, 100, 100)
    assert a["test"] < 1e-12
    assert a["cal0"] + a["cal1"] == pytest.approx(m.var_delta(0.4, 0.7, 0.9, 10**12, 100, 100), rel=1e-9)
    assert a["cal0"] + a["cal1"] > 1e-3


def test_fixed_counts_variance_by_hand():
    """tp=90, fn=10, tn=70, fp=30 -> q1 = 0.9, q0 = 0.7. p = 0.4, n = 1000."""
    q0, q1, m0, m1 = m.calib_rates(90, 10, 70, 30)
    assert (q0, q1, m0, m1) == (0.7, 0.9, 100, 100)
    th = (0.4 + 0.7 - 1) / 0.6
    expect = (0.4 * 0.6 / 1000 + (1 - th) ** 2 * 0.21 / 100 + th**2 * 0.09 / 100) / 0.36
    assert m.var_delta(0.4, q0, q1, 1000, m0, m1) == pytest.approx(expect)


# ------------------------------------------------------------ 3. 신뢰구간 (식 6-8)과 공개 코드
def test_adjusted_inputs_by_hand():
    a = m.adjusted_inputs(0.4, 0.7, 0.9, 1000, 100, 100)
    z2 = m.zcrit() ** 2
    assert a["p"] == pytest.approx((400 + z2 / 2) / (1000 + z2))
    assert a["q0"] == pytest.approx(71 / 102) and a["q1"] == pytest.approx(91 / 102)
    assert a["n"] == pytest.approx(1000 + z2) and a["m0"] == 102 and a["m1"] == 102


def test_ci_adjusted_matches_scalar_reference_on_grid():
    for (q0, q1), p in itertools.product(((0.7, 0.9), (0.9, 0.7), (0.95, 0.8)), (0.05, 0.3, 0.5, 0.8, 0.95)):
        for (n, m0, m1) in ((1000, 100, 100), (200, 40, 60), (10**9, 50, 50)):
            c = m.ci_adjusted(p, q0, q1, n, m0, m1)
            lo, hi = paper_ci_scalar(p, q0, q1, n, m0, m1)
            assert (float(c["lo"]), float(c["hi"])) == pytest.approx((lo, hi), abs=1e-12)


def test_ci_array_and_scalar_agree():
    ps = np.array([0.2, 0.4, 0.6])
    c = m.ci_adjusted(ps, 0.7, 0.9, 1000, 100, 100)
    for i, p in enumerate(ps):
        s = m.ci_adjusted(p, 0.7, 0.9, 1000, 100, 100)
        assert c["lo"][i] == pytest.approx(s["lo"]) and c["hi"][i] == pytest.approx(s["hi"])


def test_ci_is_clipped_to_unit_interval():
    c = m.ci_adjusted(0.3, 0.7, 0.9, 10**9, 100, 100)  # theta_hat ~ 0이라 아래쪽이 잘린다
    assert float(c["lo"]) == 0.0 and 0.0 < float(c["hi"]) < 0.2
    c = m.ci_adjusted(0.9, 0.7, 0.9, 10**9, 100, 100)  # theta_hat > 1
    assert float(c["hi"]) == 1.0 and float(c["center"]) > 1.0


def test_ci_shrinks_with_more_data():
    base = m.ci_adjusted(0.5, 0.7, 0.9, 1000, 100, 100)
    wide = float(base["hi"] - base["lo"])
    for args in ((1000, 400, 400), (10**6, 100, 100), (10**6, 400, 400)):
        c = m.ci_adjusted(0.5, 0.7, 0.9, *args)
        assert float(c["hi"] - c["lo"]) < wide
    # 보정 표본이 늘지 않으면 n을 늘려도 구간 길이에 바닥이 있다
    floor = m.ci_adjusted(0.5, 0.7, 0.9, 10**12, 100, 100)
    assert float(floor["hi"] - floor["lo"]) > 0.2


def test_center_shift_is_not_the_second_order_bias():
    """d_theta(식 8)는 2 z^2 J~^2 x 2차 편향이다. 증명 E.2의 편향 식과 계수 2 z^2 J~^2만큼 다르다."""
    z2 = m.zcrit() ** 2
    for (n, m0, m1) in ((1000, 100, 100), (300, 40, 60)):
        c = m.ci_adjusted(0.4, 0.7, 0.9, n, m0, m1)
        a = m.adjusted_inputs(0.4, 0.7, 0.9, n, m0, m1)
        jt = a["q0"] + a["q1"] - 1
        b2 = m.second_order_bias(float(c["center"]), a["q0"], a["q1"], a["m0"], a["m1"])
        assert float(c["shift"]) == pytest.approx(2 * z2 * jt**2 * b2, rel=1e-12)
        assert float(c["shift"]) != pytest.approx(b2, rel=0.1)


def test_center_shift_vanishes_with_calibration_size():
    s_small = abs(float(m.ci_adjusted(0.5, 0.7, 0.9, 10**9, 50, 50)["shift"]))
    s_big = abs(float(m.ci_adjusted(0.5, 0.7, 0.9, 10**9, 5 * 10**5, 5 * 10**5)["shift"]))
    assert s_big < 1e-4 < s_small


def test_wald_ci_has_no_adjustment_and_is_narrower_at_small_m():
    lo, hi = m.ci_wald(0.5, 0.7, 0.9, 1000, 20, 20)
    c = m.ci_adjusted(0.5, 0.7, 0.9, 1000, 20, 20, shift=False)
    assert float(hi - lo) > 0 and float(c["hi"] - c["lo"]) > 0
    # 조정 구간은 작은 표본에서 더 넓다(q~가 0.5 쪽으로 당겨져 q(1-q)가 커짐)
    assert float(c["hi"] - c["lo"]) != pytest.approx(float(hi - lo), rel=1e-3)


# ------------------------------------------------------------ 4. 정확 열거: 편향과 분산 (명제 5.1)
def test_binom_pmf_sums_to_one_and_edges():
    for n_, p_ in ((1, 0.3), (10, 0.5), (200, 0.01)):
        assert m.binom_pmf(n_, p_).sum() == pytest.approx(1.0)
    assert m.binom_pmf(5, 0.0).tolist() == [1, 0, 0, 0, 0, 0]
    assert m.binom_pmf(5, 1.0).tolist() == [0, 0, 0, 0, 0, 1]


def test_exact_mean_has_second_order_bias_with_opposite_sign_to_naive():
    for th in (0.2, 0.8):
        ex = m.exact_moments(th, 0.85, 0.85, 40, 30, 30)
        approx = m.second_order_bias(th, 0.85, 0.85, 30, 30)
        assert ex["excluded_mass"] < 1e-6
        assert np.sign(ex["mean"] - th) == np.sign(approx)
        assert (ex["mean"] - th) == pytest.approx(approx, rel=0.15)
        assert abs(ex["mean"] - th) < 0.1 * abs(m.naive_bias(th, 0.85, 0.85))


def test_exact_bias_is_symmetric_in_theta():
    a = m.exact_moments(0.2, 0.85, 0.85, 40, 30, 30)
    b = m.exact_moments(0.8, 0.85, 0.85, 40, 30, 30)
    assert (a["mean"] - 0.2) == pytest.approx(-(b["mean"] - 0.8), abs=1e-12)
    assert a["var"] == pytest.approx(b["var"], rel=1e-9)


def test_exact_variance_close_to_delta_variance_for_larger_calibration():
    ex = m.exact_moments(0.3, 0.9, 0.9, 200, 100, 100)
    dv = m.var_delta(m.judge_mean(0.3, 0.9, 0.9), 0.9, 0.9, 200, 100, 100, theta=0.3)
    assert ex["var"] == pytest.approx(dv, rel=0.05)
    assert ex["excluded_mass"] < 1e-12


def test_proposition_5_1_threshold():
    """대칭 q, m0 = m1 = m/2: 2차 편향 = (2 theta-1)(2q(1-q)/(m (2q-1)^2)) x ... 이고
    |theta_hat 편향| < |p 편향| 이 되는 경계가 m = 2q/(2q-1)^2."""
    for q in (0.6, 0.75, 0.9):
        mstar = 2 * q / (2 * q - 1) ** 2
        for th in (0.1, 0.35, 0.9):
            ratio = lambda mm: m.second_order_bias(th, q, q, mm / 2, mm / 2) / (-m.naive_bias(th, q, q))
            assert ratio(mstar) == pytest.approx(1.0, rel=1e-12)
            assert abs(ratio(mstar * 1.01)) < 1 < abs(ratio(mstar * 0.99))


def test_proposition_5_1_closed_form_with_sympy():
    q, th, mm = sp.symbols("q theta m", positive=True)
    j = 2 * q - 1
    b2 = (-(1 - th) * q * (1 - q) / (mm / 2) + th * q * (1 - q) / (mm / 2)) / j**2
    paper = (1 / mm) * (2 * q / j**2) * (2 * th - 1) * (1 - q)
    assert sp.simplify(b2 - paper) == 0


# ------------------------------------------------------------ 5. 정확 포함률 (그림 5b를 열거로)
def test_exact_coverage_matches_paper_claim_at_paper_design():
    th = np.linspace(0, 1, 21)
    c = m.exact_coverage(th, 0.7, 0.9, 1000, 100, 100)
    # 논문 그림 5b: "모든 theta에서 명목 95%에 가깝다". 정확 값은 0.952-0.970이고 양끝에서 조금 보수적이다.
    assert c.min() > 0.95 and c.max() < 0.975
    assert c[1:-1].max() < 0.957
    # 이 설계는 theta <-> 1-theta, q0 <-> q1 대칭이라 구간 포함률도 대칭이다
    c2 = m.exact_coverage(th, 0.9, 0.7, 1000, 100, 100)
    assert c2 == pytest.approx(c[::-1], abs=1e-9)


def test_exact_coverage_of_raw_rate_interval_is_near_zero_except_near_bias_zero():
    th = np.linspace(0, 1, 21)
    c = m.exact_coverage_naive(th, 0.7, 0.9, 1000)
    assert c[np.argmin(np.abs(th - 0.75))] > 0.9  # 편향이 0인 곳
    far = np.abs(th - 0.75) > 0.2
    assert c[far].max() < 1e-3
    # 논문: "원시 통과율 구간은 몇 개의 theta를 빼고 포함률이 0에 가깝다"
    assert (c > 0.05).sum() <= 5


def test_exact_coverage_small_design_is_a_probability_and_degenerate_theta():
    c = m.exact_coverage([0.0, 0.5, 1.0], 0.8, 0.8, 20, 10, 10)
    assert np.all((c >= 0) & (c <= 1))
    c0 = m.exact_coverage([0.0], 0.8, 0.8, 20, 10, 10)[0]
    assert c0 > 0.8  # theta = 0은 경계라 구간이 0에서 잘려 거의 덮는다


# ------------------------------------------------------------ 6. 그림 3과 보정 표본 배분 (명제 5.2, 알고리즘 1)
def _len(p, q0, q1, m0, m1, n=10**9):
    c = m.ci_adjusted(p, q0, q1, n, m0, m1)
    return float(c["hi"] - c["lo"])


def test_figure3_text_example_does_not_match_figure():
    """본문: p=0.3, q0=0.7, q1=0.9에서 '길이 0.1 미만에 m ~ 200'. 같은 식으로 그림 3의 빨간 점선(동일 배분)은
    m=100에서 0.175, m=200에서 0.130이고 0.1 아래로 내려가는 첫 m은 370이다."""
    assert _len(0.3, 0.7, 0.9, 50, 50) == pytest.approx(0.1749, abs=5e-4)
    assert _len(0.3, 0.7, 0.9, 100, 100) == pytest.approx(0.1300, abs=5e-4)
    assert _len(0.3, 0.7, 0.9, 100, 100) > 0.1
    first = next(mm for mm in range(100, 2000, 10) if _len(0.3, 0.7, 0.9, mm // 2, mm // 2) < 0.1)
    assert first == 370


def test_figure3_adaptive_curve_below_equal_split_for_p_not_extreme():
    for p in (0.3, 0.5, 0.9):
        for mm in (100, 400, 1000):
            a0, a1 = m.allocate_algorithm1(mm, p, 0.7, 0.9, 0)
            assert _len(p, 0.7, 0.9, a0, a1) < _len(p, 0.7, 0.9, mm // 2, mm // 2)
    first = next(mm for mm in range(100, 2000, 10)
                 if _len(0.3, 0.7, 0.9, *m.allocate_algorithm1(mm, 0.3, 0.7, 0.9, 0)) < 0.1)
    assert first == 240


def test_algorithm1_matches_public_code_rule_and_respects_bounds():
    # 공개 코드: kappa = (mp(1-q0)+1)/(mp(1-q1)+1), m1 = max(mp, round(min(m-mp, m/(1+(1/p-1) sqrt(kappa)))))
    assert m.allocate_algorithm1(200, 0.3, 0.7, 0.9, 10) == (153, 47)
    assert m.allocate_algorithm1(200, 0.5, 0.7, 0.9, 10) == (117, 83)
    # 파일럿의 평활 q~ = (m_pilot q + 1)/(m_pilot + 2)로 쓴 kappa와 같다
    q0t, q1t = (10 * 0.7 + 1) / 12, (10 * 0.9 + 1) / 12
    assert (1 - q0t) / (1 - q1t) == pytest.approx((10 * 0.3 + 1) / (10 * 0.1 + 1))
    for p in (1e-3, 0.5, 0.999):
        a0, a1 = m.allocate_algorithm1(100, p, 0.7, 0.9, 10)
        assert a0 + a1 == 100 and a0 >= 10 and a1 >= 10


def test_exact_allocation_minimizes_calibration_variance():
    for (q0, q1), th in itertools.product(((0.7, 0.9), (0.9, 0.7), (0.8, 0.8)), (0.1, 0.3, 0.5, 0.7)):
        r = m.alloc_ratio_exact(th, q0, q1)
        m0_star = 200 * r / (1 + r)
        best = m.best_integer_allocation(th, q0, q1, 200)
        assert abs(best[0] - m0_star) <= 0.5 + 1e-9
        v = m.cal_variance(th, q0, q1, *best)
        assert all(v <= m.cal_variance(th, q0, q1, k, 200 - k) + 1e-15 for k in range(1, 200))


def test_paper_allocation_approximation_is_good_only_near_q_one():
    """명제 5.2의 m0/m1 = (1/p - 1) sqrt(kappa)는 q -> 1에서 정확 비율에 수렴하고, q = (0.7, 0.9)에서는 어긋난다."""
    th = 0.3
    errs = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        q0, q1 = 1 - 3 * eps, 1 - eps
        p = m.judge_mean(th, q0, q1)
        errs.append(abs(m.alloc_ratio_paper(p, q0, q1) / m.alloc_ratio_exact(th, q0, q1) - 1))
    assert all(a > b for a, b in zip(errs, errs[1:])) and errs[-1] < 1e-3
    p = m.judge_mean(th, 0.7, 0.9)
    assert abs(m.alloc_ratio_paper(p, 0.7, 0.9) / m.alloc_ratio_exact(th, 0.7, 0.9) - 1) > 0.4


def test_algorithm1_is_not_always_better_than_equal_split():
    """알고리즘 1은 정확한 최적이 아니다: q0=0.95, q1=0.99, theta=0.7에서 동일 배분보다 분산이 크다."""
    q0, q1, th, mm = 0.95, 0.99, 0.7, 200
    a = m.allocate_algorithm1(mm, m.judge_mean(th, q0, q1), q0, q1, 10)
    best = m.best_integer_allocation(th, q0, q1, mm)
    v_eq, v_a, v_b = (m.cal_variance(th, q0, q1, *x) for x in ((100, 100), a, best))
    assert v_b <= v_eq < v_a
    # 반대로 q0=0.7, q1=0.9, theta=0.1처럼 한쪽 라벨이 드문 곳에서는 동일 배분보다 훨씬 낫다
    a = m.allocate_algorithm1(mm, m.judge_mean(0.1, 0.7, 0.9), 0.7, 0.9, 10)
    assert m.cal_variance(0.1, 0.7, 0.9, *a) < 0.75 * m.cal_variance(0.1, 0.7, 0.9, 100, 100)


# ------------------------------------------------------------ 7. 사람만 평가보다 분산이 작은 구간 (명제 6.1)
def test_discriminant_simplification_for_symmetric_case_with_sympy():
    q = sp.symbols("q", positive=True)
    j = 2 * q - 1
    lhs = sp.Rational(1, 4) - q * (1 - q) / j**2  # 식 (15)의 근호 안(Delta = 0)
    rhs = sp.Rational(1, 2) - 1 / (4 * j**2)  # 식 (16)의 근호 안
    assert sp.simplify(lhs - rhs) == 0
    # 근호 안이 0이 되는 q가 1/2 + 1/(2 sqrt 2)
    sol = [s for s in sp.solve(sp.Eq(rhs, 0), q) if s > sp.Rational(1, 2)]
    assert float(sol[0]) == pytest.approx(m.MIN_SYMMETRIC_Q)


def test_favorable_interval_edges_equalize_variances_and_inside_is_better():
    for (q0, q1) in ((0.9, 0.9), (0.95, 0.8), (0.8, 0.95), (0.95, 0.99)):
        lo, hi = m.favorable_interval(q0, q1)
        for edge in (lo, hi):
            assert m.calibrated_var_large_m(edge, q0, q1, 1000) == pytest.approx(m.human_only_var(edge, 1000), rel=1e-9)
        mid = (lo + hi) / 2
        assert m.calibrated_var_large_m(mid, q0, q1, 1000) < m.human_only_var(mid, 1000)
        for out in (lo / 2, (1 + hi) / 2):
            assert m.calibrated_var_large_m(out, q0, q1, 1000) > m.human_only_var(out, 1000)


def test_symmetric_interval_matches_general_and_has_minimum_q():
    for q in (0.86, 0.9, 0.99):
        assert m.favorable_interval_symmetric(q) == pytest.approx(m.favorable_interval(q, q))
    assert m.MIN_SYMMETRIC_Q == pytest.approx(0.5 + 1 / (2 * math.sqrt(2)))
    assert m.favorable_interval_symmetric(0.85) is None and m.favorable_interval_symmetric(0.86) is not None
    # 구간은 theta = 1/2를 중심으로 q가 커질수록 넓어진다
    w = [np.diff(m.favorable_interval_symmetric(q))[0] for q in (0.86, 0.9, 0.95, 0.99)]
    assert all(a < b for a, b in zip(w, w[1:]))
    assert sum(m.favorable_interval_symmetric(0.9)) == pytest.approx(1.0)


def test_figure4_judge_regime_examples():
    """논문 그림 4/9의 영역 서술: q0=0.7, q1=0.9인 판정자는 어떤 theta에서도 사람만보다 분산이 크다."""
    assert m.favorable_interval(0.7, 0.9) is None
    assert m.favorable_interval(0.9, 0.7) is None
    lo, hi = m.favorable_interval(0.9, 0.9)
    assert (lo, hi) == pytest.approx((0.1693, 0.8307), abs=1e-4)


def test_sufficient_condition_14_implies_asymptotic_condition_15():
    for (q0, q1) in ((0.9, 0.9), (0.95, 0.8)):
        lo, hi = m.favorable_interval(q0, q1)
        for th in np.linspace(0.02, 0.98, 49):
            if m.favorable_sufficient(th, q0, q1, 500, 0.05):
                assert lo <= th <= hi
        # m이 커지면 충분 조건의 구간이 (15)의 구간에 다가간다
        ok = [th for th in np.linspace(0.02, 0.98, 481) if m.favorable_sufficient(th, q0, q1, 10**7, 0.05)]
        assert ok and min(ok) == pytest.approx(lo, abs=0.01) and max(ok) == pytest.approx(hi, abs=0.01)


# ------------------------------------------------------------ 8. 둘 이상 범주 (부록 B)와 분포 이동 (§8)
def test_multicategory_reduces_to_binary_rogan_gladen():
    q0, q1, p = 0.7, 0.9, 0.4
    conf = m.binary_confusion(q0, q1)  # 범주 순서 (1, 0)
    th = m.correct_distribution(conf, np.array([p, 1 - p]))
    assert th[0] == pytest.approx(m.rg_point(p, q0, q1, clip=False))
    assert th.sum() == pytest.approx(1.0)
    # 부록 E.3: 두 번째 성분은 (q1 - p)/(q0 + q1 - 1)
    assert th[1] == pytest.approx((q1 - p) / (q0 + q1 - 1))


def test_multicategory_inversion_recovers_table3_ground_truth_exactly():
    """표 3의 정답 분포(50,150,300,250,200,50)와 가운데로 쏠리는 임의의 혼동 행렬: 기대 분포를 정확히 되돌린다."""
    truth = np.array([50, 150, 300, 250, 200, 50], float)
    k = 6
    conf = np.zeros((k, k))
    for b in range(k):  # 정답 범주 b를 40%는 가운데 쪽 이웃으로 보내는 중심 쏠림
        conf[b, b] = 0.6
        conf[b + 1 if b <= 2 else b - 1, b] = 0.4
    conf = conf / conf.sum(axis=0, keepdims=True)
    expected_judged = conf @ truth
    assert not np.allclose(expected_judged, truth)  # 원시 분포는 편향
    assert m.correct_distribution(conf, expected_judged) == pytest.approx(truth, abs=1e-9)
    # 양 끝 범주가 줄고 가운데가 늘어난다(논문 표 3의 방향)
    assert expected_judged[0] < truth[0] and expected_judged[5] < truth[5] and expected_judged[2] > truth[2]


def test_confusion_from_counts_columns_sum_to_one_and_singular_case():
    z = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    zh = np.array([0, 0, 1, 1, 1, 2, 2, 2, 0, 2])
    c = m.confusion_from_counts(z, zh, 3)
    assert c.sum(axis=0) == pytest.approx(np.ones(3))
    assert c[0, 0] == pytest.approx(2 / 3) and c[2, 2] == pytest.approx(3 / 4)
    flat = np.full((2, 2), 0.5)  # 판정자가 사람 라벨과 무관하면 역행렬이 없다
    with pytest.raises(np.linalg.LinAlgError):
        m.correct_distribution(flat, np.array([0.4, 0.6]))


def test_table2_estimators_under_distribution_shift():
    """판정자 조건부 행동은 같고 정답 분포만 다를 때(식 12): (v)만 불편이다. 그림 8의 theta_P = 0.5 설정."""
    q0, q1, thP = 0.7, 0.9, 0.5
    for thQ in (0.25, 0.4, 0.5, 0.6, 0.75):
        e = m.estimator_expectations(thP, thQ, q0, q1)
        assert e["v_ours"] == pytest.approx(thP)
        assert e["ii_cal_only"] - thP == pytest.approx(thQ - thP)
        j = q0 + q1 - 1
        assert e["iii_difference"] - thP == pytest.approx((thQ - thP) * (1 - j))
        if thQ == thP:  # 이동이 없으면 (ii)-(v)는 모두 불편
            assert e["ii_cal_only"] == pytest.approx(thP) and e["iii_difference"] == pytest.approx(thP)
            assert e["iv_conditional"] == pytest.approx(thP)
        else:
            assert abs(e["iv_conditional"] - thP) > 1e-3 and abs(e["iii_difference"] - thP) > 1e-3
    # (i)은 이동과 무관하게 항상 편향
    assert m.estimator_expectations(0.5, 0.5, q0, q1)["i_naive"] - 0.5 == pytest.approx(0.1)


# ------------------------------------------------------------ 9. 두 시스템 차이 (같은 델타법의 확장)
def test_shared_calibration_difference_matches_numeric_gradient():
    pA, pB, q0, q1, nA, nB, m0, m1 = 0.52, 0.40, 0.9, 0.85, 400, 400, 40, 40
    f = lambda a, b, c, d: (a - b) / (c + d - 1)
    h = 1e-6
    g = [(f(pA + h, pB, q0, q1) - f(pA - h, pB, q0, q1)) / (2 * h),
         (f(pA, pB + h, q0, q1) - f(pA, pB - h, q0, q1)) / (2 * h),
         (f(pA, pB, q0 + h, q1) - f(pA, pB, q0 - h, q1)) / (2 * h),
         (f(pA, pB, q0, q1 + h) - f(pA, pB, q0, q1 - h)) / (2 * h)]
    v = (g[0] ** 2 * pA * (1 - pA) / nA + g[1] ** 2 * pB * (1 - pB) / nB
         + g[2] ** 2 * q0 * (1 - q0) / m0 + g[3] ** 2 * q1 * (1 - q1) / m1)
    assert m.diff_var_shared(pA, pB, q0, q1, nA, nB, m0, m1) == pytest.approx(v, rel=1e-6)


def test_shared_calibration_term_vanishes_when_systems_tie():
    q0, q1, n_ = 0.8, 0.9, 300
    v = m.diff_var_shared(0.4, 0.4, q0, q1, n_, n_, 10, 10)
    assert v == pytest.approx(2 * 0.4 * 0.6 / n_ / (q0 + q1 - 1) ** 2)
    assert m.diff_estimate_shared(0.4, 0.4, q0, q1) == 0.0
    # 차이가 클수록 보정 항이 D^2로 늘어난다
    v1 = m.diff_var_shared(0.5, 0.3, q0, q1, n_, n_, 10, 10)
    v2 = m.diff_var_shared(0.7, 0.3, q0, q1, n_, n_, 10, 10)
    assert v2 > v1


def test_shared_difference_equals_difference_of_separate_estimators_when_q_equal():
    pA, pB, q0, q1 = 0.55, 0.35, 0.85, 0.8
    assert m.diff_estimate_separate(pA, q0, q1, pB, q0, q1) == pytest.approx(m.diff_estimate_shared(pA, pB, q0, q1))


def test_shared_variance_never_exceeds_separate_variance_for_same_counts():
    """같은 q와 m으로 계산하면 (th_A - th_B)^2 <= (1-th_A)^2 + (1-th_B)^2 이고 <= th_A^2 + th_B^2 라 공유 쪽이 작다."""
    for (q0, q1), pA, pB in itertools.product(QGRID, (0.3, 0.5, 0.7), (0.2, 0.45, 0.6)):
        if pA + q0 - 1 <= 0 or pB + q0 - 1 <= 0:
            continue
        sh = m.diff_var_shared(pA, pB, q0, q1, 200, 200, 50, 50)
        sep = m.diff_var_separate(pA, q0, q1, 200, 50, 50, pB, q0, q1, 200, 50, 50)
        assert sh <= sep + 1e-15


def test_pooling_calibration_across_systems_with_different_judge_error_gives_false_difference():
    """두 시스템의 참 정답률이 같아도(theta_A = theta_B), 시스템마다 판정자의 q0가 다르면 공통 q로 보정한 차이가 0이 아니다."""
    thA = thB = 0.5
    qA, qB, qp = (0.9, 0.9), (0.7, 0.9), (0.8, 0.9)
    assert m.pooled_diff_expectation(thA, qA, thB, qB, qp) == pytest.approx(-0.1 / 0.7)
    assert m.pooled_diff_expectation(thA, qA, thB, qA, qA) == 0.0
    # 시스템별 q로 각각 보정하면 기댓값에서 차이가 0이다
    eA, eB = m.judge_mean(thA, *qA), m.judge_mean(thB, *qB)
    assert m.diff_estimate_separate(eA, *qA, eB, *qB) == pytest.approx(0.0, abs=1e-12)
    # 부호가 바뀔 수도 있다
    assert m.pooled_diff_expectation(0.5, qB, 0.5, qA, qp) > 0


# ------------------------------------------------------------ 10. 후속 문헌과의 정합 (Chen 외 2026)
def test_rg_variance_with_random_calibration_equals_paper_variance():
    """Chen 외 2026 식 (7)은 논문 식 (10)에 m0 = (1-theta) m, m1 = theta m을 넣은 것과 같다."""
    for (q0, q1), th in itertools.product(QGRID, THETAS):
        n_, mm = 700, 120
        p = m.judge_mean(th, q0, q1)
        v = m.var_delta(p, q0, q1, n_, (1 - th) * mm, th * mm, theta=th)
        assert m.var_rg_random_cal(th, q0, q1, n_, mm) == pytest.approx(v, rel=1e-12)


def test_ppi_variance_never_exceeds_rogan_gladen_and_ties_at_perfect_judge():
    for (q0, q1), th in itertools.product(QGRID, THETAS):
        for n_ in (10, 100, 10**5):
            assert m.var_ppi_binary(th, q0, q1, n_, 100) <= m.var_rg_random_cal(th, q0, q1, n_, 100) + 1e-15
    assert m.var_ppi_binary(0.3, 1.0, 1.0, 100, 50) == pytest.approx(m.var_rg_random_cal(0.3, 1.0, 1.0, 100, 50))


def test_rg_standard_error_blows_up_relative_to_ppi_as_judge_weakens():
    r = [np.sqrt(m.var_rg_random_cal(0.5, q, q, 10**5, 100) / m.var_ppi_binary(0.5, q, q, 10**5, 100))
         for q in (0.9, 0.8, 0.7, 0.6)]
    assert all(a < b for a, b in zip(r, r[1:])) and r[-1] > 3.5


def test_ppi_is_exactly_unbiased_in_expectation():
    for (q0, q1), th in itertools.product(QGRID, THETAS):
        p = m.judge_mean(th, q0, q1)
        assert p - (p - th) == pytest.approx(th)  # E[p_hat] - E[mean(Zhat - Z)]


# ------------------------------------------------------------ 11. 저장된 재계산 결과와 일치
def test_saved_recompute_results_consistent_with_live_values():
    r = json.loads((HERE / "recompute_results.json").read_text())
    assert r["A_fig3"]["0.3"]["first_m_below_0.1_equal"] == 370
    assert r["A_fig3"]["0.3"]["first_m_below_0.1_adaptive"] == 240
    assert r["E_rg_vs_ppi"]["min(V_RG - V_PPI) on grid"] >= 0.0
    live = m.exact_coverage(np.linspace(0, 1, 21), 0.7, 0.9, 1000, 100, 100)
    key = "q0=0.7,q1=0.9,n=1000,m=200"
    assert r["B_exact_coverage"][key]["with_shift"]["by_theta"] == pytest.approx(np.round(live, 4).tolist(), abs=1e-9)


# ------------------------------------------------------------ 12. 공개 코드의 가장자리와 편향-분산 균형
def _public_code_small_p_branch(m_total, m_pilot):
    """공개 코드 allocation.py를 정적으로 읽고 옮긴 p < eps 분기: m1 = m - m_pilot, m0 = m - m1."""
    m1 = m_total - m_pilot
    return m_total - m1, m1


def test_public_code_small_p_branch_is_opposite_to_the_paper_limit():
    """p-hat -> 0이면 명제 5.2의 m1* = m/(1 + (1/p - 1) sqrt(kappa)) -> 0이라 m0가 커야 한다.
    공개 코드의 p < 1e-6 분기는 반대로 m0 = m_pilot, m1 = m - m_pilot을 돌려준다."""
    paper = m.allocate_algorithm1(200, 1e-9, 0.7, 0.9, 10)
    code = _public_code_small_p_branch(200, 10)
    assert paper == (190, 10) and code == (10, 190)
    # 분산 최소 배분도 theta가 0에 가까우면 m0 쪽이다
    assert m.best_integer_allocation(1e-3, 0.7, 0.9, 200)[0] > 150


def _mse_ratio(theta, q, mm):
    """n -> inf에서 (보정 추정량의 분산 + 2차 편향^2) / 원시 통과율의 편향^2."""
    p = m.judge_mean(theta, q, q)
    var = m.var_delta(p, q, q, 10**12, mm / 2, mm / 2, theta=theta)
    bias = m.second_order_bias(theta, q, q, mm / 2, mm / 2)
    return (var + bias**2) / m.naive_bias(theta, q, q) ** 2


def test_correction_pays_off_only_after_enough_calibration_labels_and_more_for_better_judges():
    breakeven = {}
    for q in (0.9, 0.95, 0.99):
        mm = next(k for k in range(10, 5000, 2) if _mse_ratio(0.2, q, k) < 1)
        breakeven[q] = mm
        assert _mse_ratio(0.2, q, 2 * mm) < 0.6 and _mse_ratio(0.2, q, mm // 2) > 1.5
    # 판정자가 좋을수록 원시 통과율의 편향이 작아 보정이 이기려면 더 많은 라벨이 필요하다
    assert breakeven[0.9] < breakeven[0.95] < breakeven[0.99]
    assert 50 <= breakeven[0.9] <= 56 and 85 <= breakeven[0.95] <= 95 and 380 <= breakeven[0.99] <= 400
