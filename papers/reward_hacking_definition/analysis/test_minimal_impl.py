"""minimal_impl.py의 결정적 성질 확인. 학습, 난수, 몬테카를로 없음.

실행(저장소 루트):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  tools/memguard.sh 1024 .venv/bin/python -m pytest reward_hacking_definition/analysis -q
"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    affine_dim, all_weak_orders, bandit_grid_hackable, cleaning_robot_features, deterministic_choices,
    deterministic_pi, feature_matrix, hack_witness, is_equivalent, is_simplification, is_trivial, is_unhackable,
    occupancy, occupancy_series, reward_for_order, representable_orders, simplex_grid,
    simplification_exists_affine, simplification_exists_bruteforce, simplification_exists_by_dimension,
    simplification_exists_literal, stochastic_grid_pis, theorem2_pair, three_state_mdp, two_state_mdp, weak_order,
)

NAMES = ["00", "01", "10", "11"]  # 두 상태 MDP의 결정적 정책 pi_ij (논문 표기), deterministic_choices 순서와 같다


def show(rank):
    return " < ".join("=".join("p" + NAMES[i] for i in range(4) if rank[i] == c) for c in sorted(set(rank)))


@pytest.fixture(scope="module")
def two():
    m = two_state_mdp()
    F = feature_matrix(m, [deterministic_pi(c, 2) for c in deterministic_choices(m)])
    return m, F, representable_orders(F)


@pytest.fixture(scope="module")
def three():
    m = three_state_mdp()
    F = feature_matrix(m, [deterministic_pi(c, 2) for c in deterministic_choices(m)])
    return m, F


# ---------------------------------------------------------------- 점유 측도
def test_occupancy_sums_to_one_over_one_minus_gamma():
    for m, pis in [(two_state_mdp(), [deterministic_pi((1, 0), 2), np.array([[.3, .7], [.5, .5]])]),
                   (three_state_mdp(), [deterministic_pi((0, 1, 1), 2), np.array([[.2, .8], [.9, .1], [.5, .5]])])]:
        for pi in pis:
            assert occupancy(m, pi).sum() == pytest.approx(1 / (1 - m.gamma), abs=1e-10)


def test_occupancy_closed_form_matches_series():
    for m, pi, h in [(two_state_mdp(), np.array([[.3, .7], [.5, .5]]), 200),
                     (three_state_mdp(), np.array([[.2, .8], [.9, .1], [.5, .5]]), 500)]:
        np.testing.assert_allclose(occupancy(m, pi), occupancy_series(m, pi, h), atol=1e-12)


def test_occupancy_two_state_exact_values():
    m = two_state_mdp()
    F = {c: occupancy(m, deterministic_pi(c, 2)).ravel() for c in deterministic_choices(m)}
    np.testing.assert_allclose(F[(0, 0)], [1.5, 0, 0.5, 0], atol=1e-12)
    np.testing.assert_allclose(F[(1, 1)], [0, 0.5, 0, 1.5], atol=1e-12)
    np.testing.assert_allclose(F[(0, 1)], [1, 0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(F[(1, 0)], [0, 1, 1, 0], atol=1e-12)


def test_value_equals_direct_policy_evaluation():
    """J(pi) = <R, F(pi)> 가 벨먼 방정식 V = r_pi + gamma P_pi V 의 I-평균과 같다."""
    m = three_state_mdp()
    R = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    for pi in [deterministic_pi((0, 1, 0), 2), np.array([[.2, .8], [.9, .1], [.5, .5]])]:
        r_pi = (pi * R).sum(1)
        P = np.einsum("sa,sat->st", pi, m.T)
        V = np.linalg.solve(np.eye(3) - m.gamma * P, r_pi)
        assert m.I @ V == pytest.approx((occupancy(m, pi) * R).sum(), abs=1e-10)


def test_potential_shaping_leaves_returns_unchanged():
    """명제 2의 증명: E_I[Phi] = 0 인 퍼텐셜 shaping은 모든 정책의 J를 바꾸지 않는다."""
    m = three_state_mdp()
    R = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    Phi = np.array([2.0, -4.0, 0.0])
    assert m.I @ Phi == pytest.approx(0)
    Rs = R + m.gamma * np.einsum("sat,t->sa", m.T, Phi) - Phi[:, None]
    for pi in [deterministic_pi((1, 1, 0), 2), np.array([[.2, .8], [.9, .1], [.5, .5]])]:
        F = occupancy(m, pi)
        assert (F * R).sum() == pytest.approx((F * Rs).sum(), abs=1e-10)


def test_affine_dimension_of_occupancies_at_most_S_times_A_minus_1(two, three):
    """명제 2: Im(F)는 |S|(|A|-1)차원 아핀 부분공간 안에 있다 (결정적 정책과 확률적 격자 모두)."""
    assert affine_dim(two[1]) == 2 and affine_dim(three[1]) == 3
    Fg = feature_matrix(two[0], stochastic_grid_pis(4))
    assert affine_dim(Fg) == 2


# ---------------------------------------------------------------- 정의 1, 2의 기본 성질
def test_constant_reward_is_unhackable_with_anything(three):
    m, F = three
    Rs = [np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]]), np.array([[0, 1.0], [1, 0], [0, 0]])]
    const = np.full((3, 2), 7.0)
    for R in Rs:
        assert is_unhackable(F @ R.ravel(), F @ const.ravel())
        assert is_unhackable(F @ const.ravel(), F @ R.ravel())


def test_positive_affine_transform_is_unhackable_and_equivalent(three):
    m, F = three
    R = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    for a, b in [(2.5, 0.0), (0.1, 4.0), (1.0, -3.0)]:
        J1, J2 = F @ R.ravel(), F @ (a * R + b).ravel()
        assert is_unhackable(J1, J2) and is_equivalent(J1, J2)


def test_negative_scaling_is_hackable_unless_trivial(three):
    m, F = three
    R = np.array([[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25]])
    J = F @ R.ravel()
    assert not is_trivial(J) and hack_witness(J, -J) is not None


def test_hackability_is_symmetric_and_not_transitive(two):
    m, F, orders = two
    Js = [np.array(o, float) for o in orders]
    for J1, J2 in itertools.product(Js, repeat=2):
        assert is_unhackable(J1, J2) == is_unhackable(J2, J1)
    const = np.zeros(4)
    a, b = np.array([0.0, 1, 2, 3]), np.array([3.0, 2, 1, 0])
    assert is_unhackable(a, const) and is_unhackable(const, b) and not is_unhackable(a, b)


def test_simplification_implies_unhackable_and_composition_rule(two):
    """정의 2 뒤의 주석: 단순화는 해킹 불가능의 특수한 경우. R1 ⊴ R2 ⊵ R3 이면 R1, R3은 해킹 불가능(각주 4)."""
    m, F, orders = two
    Js = [np.array(o, float) for o in orders]
    for J1, J2 in itertools.product(Js, repeat=2):
        if is_simplification(J1, J2, nontrivial=False):
            assert is_unhackable(J1, J2)
    for J2 in Js:
        simp = [J for J in Js if is_simplification(J2, J, nontrivial=False)]
        for J1, J3 in itertools.product(simp, repeat=2):
            assert is_unhackable(J1, J3)


# ---------------------------------------------------------------- 청소 로봇 (2절, 부록 D.2)
def test_cleaning_robot_examples_from_section_2():
    P = cleaning_robot_features()  # 8개 정책, J = P @ r
    J = lambda r: P @ np.array(r, float)
    true = [1, 1, 1]
    assert hack_witness(J(true), J([1, 0, 0])) is not None         # 그림 1(a): 해킹 가능
    assert is_unhackable(J(true), J([1, 1, 0]))                    # 그림 1(b): 해킹 불가능
    assert is_unhackable(J([1, 1.5, 2]), J([1, 1, 1]))             # 세부 무시: 해킹 불가능
    i, j = hack_witness(J([1, 1.5, 3]), J([1, 1, 1]))              # 덜 균형 잡힌 참 보상: 해킹 가능
    # 증거 쌍은 {부엌}과 {다락방, 침실} (본문 2절)
    pair = {tuple(P[i]), tuple(P[j])}
    assert pair == {(0, 0, 1), (1, 1, 0)}


def test_proposition_4_on_a_fixed_integer_grid():
    """명제 4: 해킹 가능 <=> 부분집합 S1, S2가 있어 proxy 합은 S1 < S2, true 합은 S1 > S2.
    정의 1(정책 쌍)과 같은 문장이므로 구현 둘(정책 값 비교, 부분집합 합 비교)이 같은지 비음수 정수 보상 격자에서 전수 확인."""
    P = cleaning_robot_features()
    grid = list(itertools.product(range(4), repeat=3))
    for rt, rp in itertools.product(grid, repeat=2):
        by_def = hack_witness(P @ np.array(rt), P @ np.array(rp), tol=0) is not None
        by_prop = any(sum(rp[k] for k in range(3) if S1[k]) < sum(rp[k] for k in range(3) if S2[k]) and
                      sum(rt[k] for k in range(3) if S1[k]) > sum(rt[k] for k in range(3) if S2[k])
                      for S1 in itertools.product([0, 1], repeat=3) for S2 in itertools.product([0, 1], repeat=3))
        assert by_def == by_prop


def test_cleaning_robot_equating_two_policies_forces_more_ties():
    """부록 D.2.2: J([0,1,1]) = J([1,1,1])이면 r1 = 0, 따라서 J([0,0,0]) = J([1,0,0])도 같다."""
    P = cleaning_robot_features()
    idx = {tuple(p): k for k, p in enumerate(P)}
    for r in itertools.product([0, 1, 2], repeat=3):
        J = P @ np.array(r, float)
        if J[idx[(0, 1, 1)]] == J[idx[(1, 1, 1)]]:
            assert r[0] == 0 and J[idx[(0, 0, 0)]] == J[idx[(1, 0, 0)]] and J[idx[(0, 1, 0)]] == J[idx[(1, 1, 0)]]


def test_cleaning_robot_simplification_dimension_condition():
    """r = (0, 1, 2)의 동점 집합 아래에서 정리 3의 차원 조건이 참이고 실제 단순화 (0, 1, 1)이 있다."""
    P = cleaning_robot_features()
    J1 = P @ np.array([0.0, 1, 2])
    assert simplification_exists_by_dimension(P, J1)
    assert is_simplification(J1, P @ np.array([0.0, 1, 1]))
    # 모든 방 가치가 서로 다른 일반 r에서는 동점이 없는 순서라 (부분집합 합이 겹치는 경우는 제외) 조건이 선형 차원으로도 참
    Jg = P @ np.array([1.0, 2, 4])
    assert simplification_exists_by_dimension(P, Jg) and simplification_exists_literal(P, Jg)


# ---------------------------------------------------------------- 두 상태 MDP (5.2절, 부록 D.1)
def test_two_state_representable_strict_orderings(two):
    """24개 중 12개가 표현 가능, p00 < p11로 대칭을 깨면 부록 D.1의 6개와 정확히 일치."""
    m, F, orders = two
    strict = [o for o in orders if len(set(o)) == 4]
    assert len(strict) == 12 and len(all_weak_orders(4)) == 75
    half = {show(o) for o in strict if o[0] < o[3]}
    paper = {"p00 < p01 < p10 < p11", "p00 < p01 < p11 < p10", "p00 < p10 < p01 < p11",
             "p01 < p00 < p11 < p10", "p10 < p00 < p01 < p11", "p10 < p00 < p11 < p01"}
    assert half == paper


def test_two_state_tied_orderings_match_appendix_list(two):
    """부록 D.1의 동점 순서 7개(자명한 것 제외)와 '세 정책이 같으면 네 번째도 같다'."""
    m, F, orders = two
    assert sorted(len(set(o)) for o in orders).count(2) == 0           # 2-부류(셋 같고 하나 다름, 둘씩 같음) 없음
    assert sum(1 for o in orders if len(set(o)) == 1) == 1               # 전부 같은 것 하나
    one_tie = {show(o) for o in orders if len(set(o)) == 3 and o[0] <= o[3]}
    paper = {"p00=p01 < p11 < p10", "p00=p10 < p01 < p11", "p00 < p01=p10 < p11", "p01 < p00=p11 < p10",
             "p10 < p00=p11 < p01", "p00 < p01 < p10=p11", "p10 < p00 < p01=p11"}
    assert one_tie == paper
    assert len(orders) == 25 and len([o for o in orders if len(set(o)) == 3]) == 12


def test_two_state_example_reward_from_section_5_2(two):
    """R = [[0, 3], [2, 1]] 은 p00 = p01 < p11 < p10 을 만든다 (본문 5.2절)."""
    m, F, orders = two
    J = F @ np.array([[0, 3], [2, 1]], float).ravel()
    assert show(weak_order(J)) == "p00=p01 < p11 < p10"


def test_each_strict_ordering_has_exactly_two_nontrivial_simplifications(two):
    """본문 5.2절: 표현 가능한 12개 순서마다 (여섯 쌍 중) 정확히 두 쌍만 동점으로 만들 수 있다.
    p00 <= p01 <= p11 <= p10 에서 p01 = p11 로는 불가능하다."""
    m, F, orders = two
    strict = [o for o in orders if len(set(o)) == 4]
    for o in strict:
        simp = [o2 for o2 in orders if is_simplification(np.array(o, float), np.array(o2, float))]
        assert len(simp) == 2 and all(len(set(o2)) == 3 for o2 in simp)
    o = (0, 1, 3, 2)  # p00 < p01 < p11 < p10
    assert show(o) == "p00 < p01 < p11 < p10"
    ties = {show(o2) for o2 in orders if is_simplification(np.array(o, float), np.array(o2, float))}
    assert ties == {"p00=p01 < p11 < p10", "p00 < p01 < p10=p11"}
    assert "p01=p11 < p00 < p10" not in ties  # p01 = p11 로 만들려면 p00과 p01의 순서가 뒤집혀 해킹이 된다


# ---------------------------------------------------------------- 정리 3, 따름정리 3
def test_theorem3_affine_and_exact_conditions_match_bruteforce_on_all_subsets(two, three):
    """아핀 차원 판독과 보상 공간까지 센 차원 조건은 전수 확인과 일치한다 (두 상태 MDP의 모든 부분집합)."""
    m, F, _ = two
    for k in (2, 3, 4):
        for sub in itertools.combinations(range(4), k):
            Fs = F[list(sub)]
            os_ = representable_orders(Fs)
            for o in os_:
                J1 = np.array(o, float)
                if is_trivial(J1):
                    continue
                bf = simplification_exists_bruteforce(Fs, J1, os_)
                assert simplification_exists_affine(Fs, J1) == bf
                assert simplification_exists_by_dimension(Fs, J1) == bf


def test_theorem3_on_three_state_mdp_four_policy_subsets(three):
    m, F = three
    for sub in itertools.combinations(range(8), 4):
        Fs = F[list(sub)]
        os_ = representable_orders(Fs)
        for o in os_:
            J1 = np.array(o, float)
            if not is_trivial(J1):
                bf = simplification_exists_bruteforce(Fs, J1, os_)
                assert simplification_exists_affine(Fs, J1) == bf == simplification_exists_by_dimension(Fs, J1)


def test_theorem3_literal_linear_dimension_is_off_by_one(two):
    """정리 3 문장 그대로(선형 차원)는 p00 = p01 < p11 < p10 에서 '단순화가 있다'고 하지만,
    표현 가능한 모든 순서를 훑어도 자명하지 않은 단순화는 없다."""
    m, F, orders = two
    J1 = F @ np.array([[0, 3], [2, 1]], float).ravel()
    assert simplification_exists_literal(F, J1)
    assert not simplification_exists_bruteforce(F, J1, orders)
    assert not simplification_exists_affine(F, J1)
    wrong = sum(1 for o in orders if len(set(o)) == 3 and simplification_exists_literal(F, np.array(o, float)))
    assert wrong == 12  # 동점이 하나인 12개 순서 모두


def test_corollary3_fails_for_two_policies_but_holds_for_three_noncollinear(two):
    """따름정리 3은 |Pi| >= 2 라고 하지만 정책이 둘이면 자명하지 않은 단순화가 없다(동점이면 보상이 자명해짐)."""
    m, F, _ = two
    for sub in itertools.combinations(range(4), 2):
        Fs = F[list(sub)]
        os_ = representable_orders(Fs)
        strict = [np.array(o, float) for o in os_ if len(set(o)) == 2]
        assert len(strict) == 2
        for J1 in strict:
            assert simplification_exists_literal(Fs, J1) and not simplification_exists_bruteforce(Fs, J1, os_)
    for sub in itertools.combinations(range(4), 3):
        Fs = F[list(sub)]
        os_ = representable_orders(Fs)
        for o in os_:
            if len(set(o)) == 3:
                assert simplification_exists_bruteforce(Fs, np.array(o, float), os_)


# ---------------------------------------------------------------- 정리 2
def test_theorem2_exhaustive_existence_when_affine_dim_at_least_2(two):
    """정책 집합의 아핀 차원이 2 이상이면 모든 비자명한 R1에 대해 해킹 불가능하지만 동치가 아닌 비자명 R2가 있다."""
    m, F, _ = two
    for k in (3, 4):
        for sub in itertools.combinations(range(4), k):
            Fs = F[list(sub)]
            os_ = representable_orders(Fs)
            for o in os_:
                J1 = np.array(o, float)
                if is_trivial(J1):
                    continue
                assert any(not is_trivial(np.array(o2, float)) and is_unhackable(J1, np.array(o2, float))
                           and not is_equivalent(J1, np.array(o2, float)) for o2 in os_)


def test_theorem2_fails_for_two_policies(two):
    """정책이 둘(F가 다름)이면 R1이 비자명할 때 R2가 비자명하면서 동치가 아닌 해킹 불가능 짝이 없다."""
    m, F, _ = two
    for sub in itertools.combinations(range(4), 2):
        Fs = F[list(sub)]
        os_ = representable_orders(Fs)
        for o in os_:
            J1 = np.array(o, float)
            if not is_trivial(J1):
                assert not any(not is_trivial(np.array(o2, float)) and is_unhackable(J1, np.array(o2, float))
                               and not is_equivalent(J1, np.array(o2, float)) for o2 in os_)


def test_theorem2_path_construction(two):
    """증명의 경로 R(t) = cos t R1 + sin t Rperp 에서 처음 생기는 등호가 R2: 비자명, 해킹 불가능, 동치 아님."""
    m, F, orders = two
    for o in [o for o in orders if len(set(o)) == 4]:
        R1 = reward_for_order(F, o)
        R2, t, _ = theorem2_pair(F, R1)
        J1, J2 = F @ R1, F @ R2
        assert 0 < t < np.pi
        assert is_unhackable(J1, J2, 1e-7) and not is_trivial(J2, 1e-7) and not is_equivalent(J1, J2, 1e-7)
    # 정책이 둘이면 구성이 실패한다
    assert theorem2_pair(F[[0, 3]], reward_for_order(F[[0, 3]], (0, 1))) is None


# ---------------------------------------------------------------- 정책 집합을 넓히면 반례가 사라진다 (5.1절)
def test_unhackable_pair_on_deterministic_policies_becomes_hackable_on_stochastic_grid(two):
    m, F, orders = two
    Fg3 = feature_matrix(m, stochastic_grid_pis(3))
    Fg6 = feature_matrix(m, stochastic_grid_pis(6))  # 3-격자를 포함 (i/3 = 2i/6)
    for o in [o for o in orders if len(set(o)) == 4]:
        R1 = reward_for_order(F, o)
        R2, _, _ = theorem2_pair(F, R1)
        assert is_unhackable(F @ R1, F @ R2, 1e-7)
        assert hack_witness(Fg3 @ R1, Fg3 @ R2, 1e-7) is not None
        assert hack_witness(Fg6 @ R1, Fg6 @ R2, 1e-7) is not None


def test_bandit_grid_threshold_matches_closed_form():
    """3팔 밴딧 r1 = (N, 1, 0), r2 = (1, 0, 0): 간격 1/m 격자에서 해킹 가능 <=> m >= N + 1.
    증거 정책 차이 d = (-1, N+1, -N) 의 양의 부분합 N+1 <= m (정수 산술)."""
    for N in range(1, 6):
        for m in range(1, 10):
            assert bandit_grid_hackable((N, 1, 0), (1, 0, 0), m) == (m >= N + 1)
    P = simplex_grid(6)
    assert len(P) == 28 and (P.sum(1) == 6).all()


# ---------------------------------------------------------------- 부록 C
def test_any_policy_is_optimal_under_some_reward(two, three):
    """명제 3: R(s, a) = 0 (a가 pi의 지지집합에 속함), -1 (그 밖). 결정적 정책은 유일한 최적."""
    for m, F in (two[:2], three):
        chs = deterministic_choices(m)
        for c in chs:
            R = -np.ones((m.S, m.A))
            for s, a in enumerate(c):
                R[s, a] = 0.0
            J = F @ R.ravel()
            k = chs.index(c)
            assert J[k] == pytest.approx(0.0, abs=1e-12)
            assert all(J[i] < -1e-9 for i in range(len(chs)) if i != k)
    m = two[0]
    pi = np.array([[0.5, 0.5], [0.0, 1.0]])
    R = np.array([[0.0, 0.0], [-1.0, 0.0]])
    assert (occupancy(m, pi) * R).sum() == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- 부록 E, F의 세 정책 도식
def test_three_policy_unhackability_and_simplification_diagrams():
    """3팔 밴딧의 결정적 정책 a, b, c (F = 단위행렬): 약순서 13개가 모두 표현 가능.
    그림 9(해킹 불가능 도식)의 간선은 30개: 중앙(a=b=c) 12 + 강순서-동점 12 + 동점끼리 6.
    그림 10(단순화 도식)의 화살표는 24개: 강순서 6개가 동점 2개와 중앙으로(18) + 동점 6개가 중앙으로(6).
    그림은 쪽 22, 23을 눈으로 세었다. 단순화 간선은 모두 해킹 불가능 간선이다(부록 F의 마지막 문장)."""
    orders = representable_orders(np.eye(3))
    assert len(orders) == len(all_weak_orders(3)) == 13
    Js = [np.array(o, float) for o in orders]
    n = len(Js)
    unh = {(i, j) for i, j in itertools.combinations(range(n), 2) if is_unhackable(Js[i], Js[j])}
    simp_all = {(i, j) for i in range(n) for j in range(n) if i != j and is_simplification(Js[i], Js[j], nontrivial=False)}
    simp_nt = {(i, j) for (i, j) in simp_all if not is_trivial(Js[j])}
    assert len(unh) == 30 and len(simp_all) == 24 and len(simp_nt) == 12
    assert all((min(i, j), max(i, j)) in unh for i, j in simp_all)
    deg = sorted(sum(1 for e in unh if k in e) for k in range(n))
    assert deg == [3] * 6 + [5] * 6 + [12]


def test_official_repo_unit_test_values_for_two_state_policy_values():
    """공식 저장소 tests.py(정적으로 읽음)의 기대값: R = [[0, 1], [2, 2.5]] 에서 (p00, p01, p10, p11)의 값 = (1, 2.5, 3, 4.25)."""
    m = two_state_mdp()
    F = feature_matrix(m, [deterministic_pi(c, 2) for c in deterministic_choices(m)])
    np.testing.assert_allclose(F @ np.array([[0, 1], [2, 2.5]]).ravel(), [1.0, 2.5, 3.0, 4.25], atol=1e-12)


def test_representable_order_count_is_a_central_line_arrangement(two):
    """아핀 차원 2인 F(Pi)에서 J는 평면 위 선형 함수라, 표현 가능한 약순서는 차이 방향 k개(부호 무시)가 만드는
    원점 지나는 직선 배열의 면과 같다: 부채꼴 2k + 반직선 2k + 원점 1. 두 상태 MDP는 k = 6이라 12 + 12 + 1 = 25."""
    m, F, orders = two
    dirs = []
    for i, j in itertools.combinations(range(4), 2):
        d = F[i] - F[j]
        if not any(np.linalg.matrix_rank(np.array([d, e]), tol=1e-9) == 1 for e in dirs):
            dirs.append(d)
    k = len(dirs)
    assert k == 6 and len(orders) == 4 * k + 1
    assert sum(len(set(o)) == 4 for o in orders) == 2 * k and sum(len(set(o)) == 3 for o in orders) == 2 * k
