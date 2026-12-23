"""minimal_impl.py의 결정적 성질 시험. 난수 없음, 몬테카를로 없음.
실행: python -m pytest analysis/test_minimal_impl.py -q   (논문 폴더에서)
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as m  # noqa: E402

TOL = 1e-6


# ---------------------------------------------------------------- 시험용 고정 예
def calibrated_examples():
    """공통 사전분포에서 만든 세 세계(구성상 상호 보정)."""
    out = []
    out.append(m.common_prior_setup([0.5, 0.5], [[0.8, 0.2], [0.3, 0.7]], [[0.9, 0.1], [0.4, 0.6]]))
    out.append(m.common_prior_setup([0.3, 0.7], [[0.6, 0.4], [0.2, 0.8]], [[0.7, 0.3], [0.1, 0.9]]))
    out.append(m.common_prior_setup([0.2, 0.5, 0.3], [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]],
                                    [[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]]))
    out.append((m.Setup([[0.5, 0.5]], [[0.6, 0.4], [0.4, 0.6]], [[0.5, 0.5]]), None))   # 기준 상수 0.5, 평균 일치
    return out


def uncalibrated_examples():
    S1 = m.example_1_1()
    S2 = m.Setup([[0.5, 0.5]], [[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]], [[0.4, 0.3, 0.3]])        # 주 모델 평균 0.43 != 0.5
    # 기준 두 보고, 주 모델 두 보고: 사후 평균이 서로 맞지 않는 결합
    S3 = m.Setup([[0.7, 0.3], [0.2, 0.8]], [[0.9, 0.1], [0.1, 0.9]], [[0.4, 0.1], [0.1, 0.4]])
    # 결과가 셋(K=3)인 경우: 정리 E.2가 이진 상태에만 쓰이지 않음을 같은 LP로 확인
    S4 = m.Setup([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]], [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]], [[0.4, 0.1], [0.1, 0.4]])
    return [S1, S2, S3, S4]


# ---------------------------------------------------------------- 예제 1.1 (논문 숫자)
@pytest.mark.parametrize("eps", [0.01, 0.05, 0.09])
def test_example_1_1_arbitrage_payoffs(eps):
    t0, t1, pay = m.example_1_1_trades(eps)
    # 결과와 무관한 수익 0.4-eps (집단 A, 보고 0.1), -0.2-eps (집단 B, 보고 0.7)
    assert pay[0.1][0] == pytest.approx(0.4 - eps) and pay[0.1][1] == pytest.approx(0.4 - eps)
    assert pay[0.7][0] == pytest.approx(-0.2 - eps) and pay[0.7][1] == pytest.approx(-0.2 - eps)
    assert 0.5 * pay[0.1][0] + 0.5 * pay[0.7][0] == pytest.approx(0.1 - eps)
    # 각 예측자의 주관적 기대 이익은 양수
    assert 0.5 * t0[1] + 0.5 * t0[0] == pytest.approx(eps / 2)
    assert 0.7 * t1[0.7][1] + 0.3 * t1[0.7][0] == pytest.approx(0.3 * eps)
    assert 0.1 * t1[0.1][1] + 0.9 * t1[0.1][0] == pytest.approx(0.9 * eps)


def test_example_1_1_not_mutually_calibrated_three_ways():
    S = m.example_1_1()
    r = m.mutual_calibration(S)
    assert r["id_in_Hcomp"] is False
    assert r["min_ece"] == pytest.approx(0.1, abs=1e-9)          # 식 43, 손계산 0.1
    assert r["arb"] > 0.1 - 1e-9                                  # 논문 계약(eps -> 0)이 주는 0.1 이상


def test_example_1_1_arb_matches_grid_search():
    """LP가 아닌 손으로 쓴 3변수 식 위의 격자 탐색으로 Arb = 1/9을 확인 (|t|<=1, 기대값 0 제약)."""
    s = np.linspace(-1, 1, 401)[:, None, None]
    mm = np.linspace(0, 1 / 0.7, 301)[None, :, None]      # 보고 0.7의 거래 크기
    nn = np.linspace(0, 1 / 0.9, 301)[None, None, :]      # 보고 0.1의 거래 크기
    # 기준(0.5): t0(1)=s, t0(0)=-s. 0.7: t(1)=-0.3 m, t(0)=0.7 m. 0.1: t(1)=-0.9 n, t(0)=0.1 n.
    val_B = np.minimum(0.3 * mm - s, s - 0.7 * mm)       # 차익자 수익의 최악 결과, 집단 B
    val_A = np.minimum(0.9 * nn - s, s - 0.1 * nn)       # 집단 A
    best = (0.5 * val_A + 0.5 * val_B).max()
    arb = m.arbitrage_value(m.example_1_1())
    assert best <= arb + 1e-12                      # 격자는 실행 가능한 거래만 보므로 LP 값의 하계
    assert arb - best < 5e-4                        # 격자 간격만큼만 모자람
    assert arb == pytest.approx(1 / 9, abs=1e-9)


def test_example_1_1_Hcomp_closed_form():
    """기준이 상수 0.5이면 H_comp = {(a,b): (a+b)/2 = 0.5, a,b in [0,1]}."""
    S = m.example_1_1()
    for i1 in (0, 1):
        c = S.H[i1 * 2 + 1]                                          # h(q1_i1)(Y=1)
        lo = S.lp(c).fun
        hi = -S.lp(-c).fun
        assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(1.0, abs=1e-9)
    c = S.H[1] + S.H[3]                                              # h_A(1) + h_B(1)
    assert S.lp(c).fun == pytest.approx(1.0, abs=1e-9) and -S.lp(-c).fun == pytest.approx(1.0, abs=1e-9)


def test_example_1_1_projection_is_figure_1():
    S = m.example_1_1()
    pr = m.project(S, "brier")
    assert pr["success"]
    assert pr["h"][:, 1] == pytest.approx([0.2, 0.8], abs=TOL)       # 그림 1의 초록 점
    assert pr["delta"] == pytest.approx(0.02, abs=1e-7)              # 클래스 합 Brier: 2*(0.1^2)
    assert pr["fw_gap"] < 1e-8                                       # 최적성 인증


def test_example_1_1_worst_case_extension_is_h_star():
    S = m.example_1_1()
    pr = m.project(S, "brier")
    val, z = m.worst_case_gain(S, "brier", pr["h"])
    assert val == pytest.approx(0.02, abs=1e-7)
    # h*를 만드는 확장 z*에서도 이득이 정확히 δ (정리 3.3의 등호를 달성하는 확장)
    assert m.gain_under(S, "brier", pr["h"], pr["z"]) == pytest.approx(0.02, abs=1e-7)
    # 기준이 상수라 H_comp가 아핀이어서 이득이 모든 확장에서 같다: 최댓값도 0.02 (LP의 argmin은 유일하지 않음)
    assert -S.lp(-m.gain_coeffs(S, "brier", pr["h"])).fun == pytest.approx(0.02, abs=1e-7)
    # 이진 사건 Brier(한 좌표 (q-y)^2)로 환산하면 절반: 0.01
    assert val / 2 == pytest.approx(0.01, abs=1e-7)


# ---------------------------------------------------------------- Observation 3.2, Theorem E.2
@pytest.mark.parametrize("S_z", calibrated_examples())
def test_calibrated_all_three_criteria_agree(S_z):
    S, _ = S_z
    r = m.mutual_calibration(S)
    assert r["id_in_Hcomp"] is True
    assert r["min_ece"] == pytest.approx(0.0, abs=1e-9)
    assert abs(r["arb"]) < 1e-9


@pytest.mark.parametrize("S", uncalibrated_examples())
def test_uncalibrated_all_three_criteria_agree(S):
    r = m.mutual_calibration(S)
    assert r["id_in_Hcomp"] is False
    assert r["min_ece"] > 1e-6
    assert r["arb"] > 1e-6


@pytest.mark.parametrize("S", uncalibrated_examples())
def test_prop_E5_arb_between_minece_and_twice(S):
    r = m.mutual_calibration(S)
    assert r["min_ece"] - 1e-9 <= r["arb"] <= 2 * r["min_ece"] + 1e-9


def test_z0_is_feasible_and_calibrates_reference():
    for S in uncalibrated_examples():
        z = S.z0()
        assert S.A_eq @ z == pytest.approx(S.b_eq, abs=1e-12)
        assert (z >= 0).all()


def test_common_prior_world_is_a_feasible_extension_with_both_calibrated():
    for S, z in calibrated_examples()[:3]:
        assert S.A_eq @ z == pytest.approx(S.b_eq, abs=1e-12)
        assert S.h_of(z) == pytest.approx(S.Q1, abs=1e-12)           # E[Y|Q1] = Q1


@pytest.mark.parametrize("q,p", [([0.5, 0.5], [0.2, 0.8]), ([0.1, 0.2, 0.7], [0.5, 0.3, 0.2]),
                                 ([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]), ([0.6, 0.4], [1.0, 0.0])])
def test_lemma_E4_bounds(q, p):
    q, p = np.array(q), np.array(p)
    l1 = np.abs(p - q).sum()
    phi = m.phi_dual(q, p)
    assert 0.5 * l1 - 1e-9 <= phi <= l1 + 1e-9
    u = np.sign(p - q); v = (u - u @ q) / 2                          # 증명의 v*
    assert np.abs(v).max() <= 1 + 1e-12 and abs(v @ q) < 1e-12
    assert v @ p == pytest.approx(0.5 * l1)


# ---------------------------------------------------------------- 사영: 정리 3.3
@pytest.mark.parametrize("S_z", calibrated_examples())
@pytest.mark.parametrize("name", ["brier", "log"])
def test_projection_is_identity_when_mutually_calibrated(S_z, name):
    S, _ = S_z
    pr = m.project(S, name)
    assert pr["h"] == pytest.approx(S.Q1, abs=1e-5)
    assert pr["delta"] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize("S", uncalibrated_examples())
@pytest.mark.parametrize("name", ["brier", "log"])
def test_worst_case_gain_equals_delta_and_positive(S, name):
    pr = m.project(S, name)
    assert pr["fw_gap"] < 1e-7 and pr["delta"] > 1e-6
    val, _ = m.worst_case_gain(S, name, pr["h"])
    assert val == pytest.approx(pr["delta"], abs=2e-6)               # 식 5의 등호: δ는 정확한 최악 이득
    assert val > 0                                                   # 엄격한 개선


def test_projection_closed_form_constant_reference_brier():
    """기준이 상수 q0이면 Brier 사영은 h = q1 + (q0 - E q1) (모든 q1에 같은 이동, 가중치와 무관)."""
    q0 = np.array([0.4, 0.6])
    for p1 in ([0.5, 0.5], [0.3, 0.7], [0.2, 0.3, 0.5]):
        Q1 = np.array([[0.8, 0.2], [0.7, 0.3], [0.9, 0.1]])[:len(p1)]
        S = m.Setup([q0], Q1, [p1])
        shift = q0 - np.array(p1) @ Q1
        expected = Q1 + shift
        if expected.min() < 0 or expected.max() > 1:
            continue
        assert m.project(S, "brier")["h"] == pytest.approx(expected, abs=1e-6)


def test_pythagorean_inequality_on_hcomp_points():
    """보조정리 B.4: 모든 v in H_comp에서 D(v, id) >= D(v, h*) + D(h*, id). 꼭짓점들의 LP로 확인."""
    S = uncalibrated_examples()[2]
    pr = m.project(S, "brier")
    hs = pr["h"]
    D = lambda a, b: sum(S.p1[i] * m.bregman("brier", a[i], b[i]) for i in range(S.n1))
    rng_dirs = [np.eye(S.nz)[i] for i in range(S.nz)]
    for c in rng_dirs + [-d for d in rng_dirs]:
        r = S.lp(c)
        h = S.h_of(r.x)
        assert D(h, S.Q1) + 1e-9 >= D(h, hs) + D(hs, S.Q1)


def test_projection_maximizes_worst_case_gain_on_grid():
    """정리 3.3: h*는 최악 이득을 최대로 하는 변환. 예제 1.1에서 (h_A, h_B) 격자(0.05 간격) 위에서 확인."""
    S = m.example_1_1()
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    best, arg = -1e9, None
    for a, b in itertools.product(grid, grid):
        h = np.array([[1 - a, a], [1 - b, b]])
        v, _ = m.worst_case_gain(S, "brier", h)
        if v > best + 1e-12:
            best, arg = v, (a, b)
    assert arg == (0.2, 0.8)
    assert best == pytest.approx(0.02, abs=1e-9)


def test_no_strictly_improving_map_when_calibrated():
    """정의 2.2와 정리 3.3의 필요성: 상호 보정이면 어떤 h도 최악 이득이 양수일 수 없다 (격자 위)."""
    S, z_true = calibrated_examples()[3]
    grid = np.round(np.arange(0, 1.0001, 0.1), 2)
    for a, b in itertools.product(grid, grid):
        h = np.array([[1 - a, a], [1 - b, b]])
        v, _ = m.worst_case_gain(S, "brier", h)
        assert v <= 1e-9
    v, _ = m.worst_case_gain(S, "brier", S.Q1)
    assert v == pytest.approx(0.0, abs=1e-12)


def test_true_world_gain_at_least_delta_after_miscalibrating_primary():
    """베이즈 세계의 주 모델 보고를 과신 쪽으로 왜곡한 뒤 사영하면, 실제 세계(z_true)의 이득이 δ 이상."""
    S0, z_true = calibrated_examples()[0]
    Q1_bad = np.array([[0.97, 0.03], [0.02, 0.98]])                  # 과신: 원래 사후는 훨씬 덜 극단적
    S = m.Setup(S0.Q0, Q1_bad, S0.P)
    # 같은 세계: 보고만 바뀜 -> 실제 확장 z_true는 여전히 기준 보정
    assert S.A_eq @ z_true == pytest.approx(S.b_eq, abs=1e-12)
    pr = m.project(S, "brier")
    actual = m.gain_under(S, "brier", pr["h"], z_true)
    assert actual >= pr["delta"] - 1e-7 and pr["delta"] > 1e-4


# ---------------------------------------------------------------- 정리 C.1 (기준이 불완전하게 보정될 때)
def test_theorem_C1_bound_holds_on_grid_and_is_vacuous_for_large_eps():
    S = m.example_1_1()
    pr = m.project(S, "brier")
    A = pr["delta"]
    B = np.sqrt(sum(S.p1[i] * np.sum((m.grad_G("brier", pr["h"][i]) - m.grad_G("brier", S.Q1[i])) ** 2)
                    for i in range(2)))
    assert B == pytest.approx(2 * np.sqrt(A), abs=1e-6)              # Brier: B^2 = 4A
    positive = 0
    grid = np.round(np.arange(0, 1.0001, 0.02), 2)
    for a, b in itertools.product(grid, grid):                       # 실제 집단별 결과 비율
        z = np.zeros(S.nz)
        for i1, r in enumerate((a, b)):
            z[S.ix(1, 0, i1)] = 0.5 * r
            z[S.ix(0, 0, i1)] = 0.5 * (1 - r)
        eps_ref = 2 * abs((a + b) / 2 - 0.5)                         # E||eta0(Q0) - Q0||_1
        actual = m.gain_under(S, "brier", pr["h"], z)
        bound = A - B * np.sqrt(eps_ref)
        assert actual >= bound - 1e-9
        positive += bound > 0
    assert positive > 0
    # 보증이 양이 되는 조건 A > B sqrt(eps) <=> eps < A/4 (따름정리 C.2, mu = L = 2)
    assert A / 4 == pytest.approx(0.005, abs=1e-8)
    eps_edge = 0.005
    assert A - B * np.sqrt(eps_edge) == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------- (답, 확신) 보고: 식 1, 23, D.5
def test_confidence_loss_eq1_identity_and_bayes_risk():
    for a, c, y in itertools.product(range(3), np.linspace(0, 1, 11), range(3)):
        i = float(y == a)
        assert m.conf_loss_vec((a, c), 3)[y] == pytest.approx(-i + (c - i) ** 2)       # 식 1 = c^2 - 2c·1[y=a]
    cs = np.linspace(0, 1, 10001)
    for q in ([0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.34, 0.33, 0.33]):
        q = np.array(q)
        risk = np.array([[q @ m.conf_loss_vec((a, c), 3) for c in cs] for a in range(3)])
        assert risk.min() == pytest.approx(-q.max() ** 2, abs=1e-7)                    # L1(q) = -max q^2
        a, j = np.unravel_index(risk.argmin(), risk.shape)
        assert a == int(np.argmax(q)) and cs[j] == pytest.approx(q.max(), abs=1e-4)    # Γ1(q) = (argmax, max)


def test_confidence_projection_flips_answer_and_gain_equals_delta():
    S = m.Setup([(1, 0.9)], [(0, 0.55)], [[1.0]], K=2, prop=True)     # 기준: 답 1에 0.9. 주 모델: 답 0에 0.55
    pr = m.project_conf(S)
    assert pr["success"] and pr["reports"][0][0] == 1 and pr["reports"][0][1] == pytest.approx(0.9, abs=1e-6)
    assert pr["delta"] == pytest.approx(0.55 ** 2 - 2 * 0.55 * 0.1 + 0.81, abs=1e-6)   # = 1.0025
    val, _ = m.conf_worst_case_gain(S, pr["reports"])
    assert val == pytest.approx(pr["delta"], abs=1e-6)
    assert m.conf_mutually_calibrated(S) is False


def test_confidence_projection_theorem_D3_equality():
    S = m.Setup([(0, 0.6), (1, 0.9)], [(0, 0.95), (1, 0.8)], [[0.4, 0.1], [0.1, 0.4]], K=3, prop=True)
    pr = m.project_conf(S)
    assert pr["success"]
    assert pr["reports"][0][0] == 0 and pr["reports"][1][0] == 1
    assert pr["h"][0] == pytest.approx([0.7, 0.3, 0.0], abs=1e-5)
    assert pr["h"][1] == pytest.approx([0.0, 0.8, 0.2], abs=1e-5)
    assert pr["delta"] == pytest.approx(0.03125, abs=1e-6)
    val, _ = m.conf_worst_case_gain(S, pr["reports"])                 # 식 25-26: 최악 이득 = δΓ (최빈값이 유일)
    assert val == pytest.approx(pr["delta"], abs=1e-6)


def test_confidence_projection_identity_when_both_property_calibrated():
    S = m.Setup([(0, 0.6)], [(0, 0.6)], [[1.0]], K=2, prop=True)
    assert m.conf_mutually_calibrated(S) is True
    pr = m.project_conf(S)
    assert pr["delta"] == pytest.approx(0.0, abs=1e-8)
    assert pr["reports"][0][0] == 0 and pr["reports"][0][1] == pytest.approx(0.6, abs=1e-6)


def test_confidence_level_set_nonempty_iff_c_at_least_one_over_K():
    """D.5: 보고 (a,c)의 수준집합 {q: q(a)=c, q(y)<=c}는 c in [1/K, 1]일 때만 비어 있지 않다."""
    K = 4
    for c in (0.2, 0.24, 0.25, 0.26, 0.5, 1.0):
        # 가능성 LP: q >= 0, sum q = 1, q(0) = c, q(y) <= c
        from scipy.optimize import linprog
        r = linprog(np.zeros(K), A_eq=[np.ones(K), [1, 0, 0, 0]], b_eq=[1, c],
                    bounds=[(0, c)] * K, method="highs")
        assert (r.status == 0) == (c >= 1 / K - 1e-12)


# ---------------------------------------------------------------- 손실과 Bregman 발산의 기본 성질
def test_proper_loss_and_bregman_divergences():
    qs = [np.array(v) for v in ([0.5, 0.5], [0.2, 0.8], [0.1, 0.3, 0.6], [0.7, 0.2, 0.1])]
    for name in ("brier", "log"):
        for p in qs:
            for q in qs:
                if len(p) != len(q):
                    continue
                d = m.bregman(name, p, q)
                assert d >= -1e-12 and (d < 1e-12) == np.allclose(p, q)     # 진짜 적정
    for p, q in [(qs[0], qs[1]), (qs[2], qs[3])]:
        assert m.bregman("brier", p, q) == pytest.approx(((p - q) ** 2).sum())
        assert m.bregman("log", p, q) == pytest.approx((p * np.log(p / q)).sum())   # KL(p||q)


# ---------------------------------------------------------------- 이산화: 칸이 잘게 쪼개질 때의 극한
def test_singleton_cells_collapse_hcomp_to_the_reference_itself():
    """결합 분포가 대각(기준 보고마다 주 모델 보고가 하나뿐)이면 식 3이 z를 완전히 고정해 H_comp는 점 {h = Q0}.
    사영은 주 모델 보고를 버리고 기준 보고를 그대로 베낀다. 이산화 격자를 잘게 하면 이 극한으로 간다."""
    Q0 = np.array([[0.5, 0.5], [0.8, 0.2], [0.3, 0.7]])
    Q1 = np.array([[0.9, 0.1], [0.4, 0.6], [0.1, 0.9]])
    S = m.Setup(Q0, Q1, np.diag([0.2, 0.5, 0.3]))
    pr = m.project(S, "brier")
    assert pr["h"] == pytest.approx(Q0, abs=1e-6)
    expected = sum(S.p1[i] * m.bregman("brier", Q0[i], Q1[i]) for i in range(3))
    assert pr["delta"] == pytest.approx(expected, abs=1e-7)
    for lo, hi in ((S.lp(S.H[i]).fun, -S.lp(-S.H[i]).fun) for i in range(S.n1 * S.K)):
        assert hi - lo < 1e-9                                         # H_comp가 한 점


def test_example_1_1_gain_closed_form_and_break_even():
    """sympy 유도(derivation_checks.py): 실제 사건 비율 (a, b)에서 h*의 이득 = (a + b)/5 - 9/50.
    기준이 보정(a+b=1)이면 1/50 = δ, 참 평균 비율 mu = (a+b)/2가 9/20 아래로 내려가면 이득이 음수."""
    S = m.example_1_1()
    h = m.project(S, "brier")["h"]
    for a, b in itertools.product(np.linspace(0, 1, 11), np.linspace(0, 1, 11)):
        z = np.zeros(S.nz)
        for i1, r in enumerate((a, b)):
            z[S.ix(1, 0, i1)] = 0.5 * r
            z[S.ix(0, 0, i1)] = 0.5 * (1 - r)
        assert m.gain_under(S, "brier", h, z) == pytest.approx((a + b) / 5 - 9 / 50, abs=1e-6)
    assert (0.45 + 0.45) / 5 - 9 / 50 == pytest.approx(0.0, abs=1e-12)     # mu = 9/20 -> eps_ref = 2|mu - 1/2| = 1/10
