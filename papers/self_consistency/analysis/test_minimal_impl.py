"""minimal_impl.py 성질 시험. 실행: python3 -m pytest analysis -q  (CPU, 수 초)

정확식 대 열거, 동점 규칙, m -> 무한대 극한(정답이 단독 최빈일 때만 1, 오답이 최빈이면 악화), 체르노프형 상계,
문항 혼합의 포화·비단조 곡선, 가중 투표 산술을 확인한다.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as mi  # noqa: E402

DISTS = [
    [0.5, 0.3, 0.2],
    [0.4, 0.4, 0.2],        # 정답과 오답 하나가 같은 표
    [0.3, 0.5, 0.2],        # 오답이 최빈
    [0.25, 0.25, 0.25, 0.25],
    [0.4, 0.3, 0.2, 0.1],
]


# ---- 정확식 대 열거 ------------------------------------------------------------------------
@pytest.mark.parametrize("p", DISTS)
@pytest.mark.parametrize("tie", mi.TIE_RULES)
@pytest.mark.parametrize("m", [1, 2, 3, 4, 7])
def test_exact_matches_enumeration(p, tie, m):
    assert mi.majority_correct_prob(p, m, tie) == pytest.approx(mi.majority_correct_prob_enum(p, m, tie), abs=1e-12)


@pytest.mark.parametrize("p", [[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.3, 0.3, 0.2, 0.2]])
@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_first_occurrence_tiebreak_equals_random_rule(p, m):
    """표본 순서 전체를 열거해 '먼저 나온 답' 규칙을 실제로 돌린 값 = 무작위 동점 규칙의 정확식."""
    assert mi.first_occurrence_correct_prob(p, m) == pytest.approx(mi.majority_correct_prob(p, m, "random"), abs=1e-12)


def test_binary_odd_m_is_binomial_tail():
    """답이 둘이고 m이 홀수면 동점이 없고 정답 확률은 이항 꼬리 P(Bin(m, p0) >= (m+1)/2)다."""
    p0 = 0.6
    for m in (1, 3, 9, 21, 41):
        tail = sum(math.comb(m, k) * p0 ** k * (1 - p0) ** (m - k) for k in range((m + 1) // 2, m + 1))
        for tie in mi.TIE_RULES:
            assert mi.majority_correct_prob([p0, 1 - p0], m, tie) == pytest.approx(tail, abs=1e-12)


def test_m1_equals_p0_and_certainty():
    for p in DISTS:
        assert mi.majority_correct_prob(p, 1) == pytest.approx(p[0], abs=1e-12)
    assert mi.majority_correct_prob([1.0, 0.0, 0.0], 17) == 1.0
    assert mi.majority_correct_prob([0.0, 0.7, 0.3], 17) == 0.0


@pytest.mark.parametrize("p", DISTS)
def test_two_samples_with_random_ties_equal_one_sample(p):
    """무작위 동점 규칙에서 m=2의 정확도는 m=1과 정확히 같다: p0^2 + p0(1-p0) = p0. 표본 하나를 더 뽑아도 이득이 없다."""
    assert mi.majority_correct_prob(p, 2, "random") == pytest.approx(p[0], abs=1e-12)


def test_valid_for_larger_m_matches_enumeration_boundary():
    """m이 커져도 합이 확률 범위를 벗어나지 않고 세 규칙의 순서가 유지된다."""
    for p in DISTS:
        for m in (10, 40, 150):
            pe, ra, op = (mi.majority_correct_prob(p, m, t) for t in ("pessimistic", "random", "optimistic"))
            assert 0 <= pe <= ra + 1e-12 <= op + 2e-12 <= 1 + 3e-12


# ---- 동점 처리 -----------------------------------------------------------------------------
def test_tie_rules_order_and_equality_without_ties():
    p = [0.4, 0.4, 0.2]
    pe, ra, op = (mi.majority_correct_prob(p, 6, t) for t in ("pessimistic", "random", "optimistic"))
    assert pe < ra < op
    # 동점이 불가능한 설정(답 둘, 홀수 m)에서는 세 규칙이 같다
    assert len({round(mi.majority_correct_prob([0.55, 0.45], 7, t), 12) for t in mi.TIE_RULES}) == 1
    # 답이 둘이고 짝수 m, p0 = 1/2이면 정답 확률은 무작위 규칙에서 정확히 1/2
    assert mi.majority_correct_prob([0.5, 0.5], 10, "random") == pytest.approx(0.5, abs=1e-12)


def test_majority_vote_picks_first_among_ties():
    assert mi.majority_vote(["b", "a", "a", "b"]) == "b"
    assert mi.majority_vote(["a", "b", "b", "a"]) == "a"
    assert mi.majority_vote([3, 1, 1, 2, 2, 2]) == 2


# ---- m -> 무한대: 최빈일 때만 1 ------------------------------------------------------------
def test_limit_values():
    assert mi.majority_limit([0.5, 0.3, 0.2]) == 1.0
    assert mi.majority_limit([0.3, 0.5, 0.2]) == 0.0
    assert mi.majority_limit([0.4, 0.4, 0.2]) == pytest.approx(0.5)            # 최빈과 같은 표 오답 1개
    assert mi.majority_limit([0.3, 0.3, 0.3, 0.1]) == pytest.approx(1 / 3)
    assert mi.majority_limit([0.4, 0.4, 0.2]) == pytest.approx(0.5)            # 동점 규칙과 무관


def test_correct_mode_goes_to_one_and_wrong_mode_goes_to_zero():
    good, bad = [0.4, 0.35, 0.25], [0.3, 0.45, 0.25]
    pg = [mi.majority_correct_prob(good, m, "pessimistic") for m in (1, 10, 40, 150)]
    pb = [mi.majority_correct_prob(bad, m, "random") for m in (1, 10, 40, 150)]
    assert pg[-1] > 0.7 and pg[1] < pg[2] < pg[3]          # 엄격한 최빈: 올라간다(차이가 작아 느리게 1로)
    assert pb[-1] < 0.05 and pb[0] > pb[1] > pb[2] > pb[3]  # 오답이 최빈: m이 커질수록 단조로 나빠져 0으로
    assert pb[0] == pytest.approx(0.3) and pb[-1] < pb[0] / 5


def test_wrong_mode_can_first_improve_then_degrade():
    """정답이 최빈이 아니어도 작은 m에서는 정답 확률이 오를 수 있다(m=1은 p0, 다수결은 둘째 답과 경쟁). 큰 m에서는 0으로 간다."""
    p = [0.4, 0.45, 0.15]
    c = [mi.majority_correct_prob(p, m) for m in range(1, 101)]
    peak = int(np.argmax(c)) + 1
    assert 2 <= peak < 30 and c[peak - 1] > c[0] + 0.01 and c[-1] < c[0] - 0.05


def test_equal_top_without_strict_mode_does_not_reach_one():
    """정답과 오답이 같은 표로 최빈이면 m을 아무리 키워도 1/2 근처에 머문다(1이 아니다)."""
    p = [0.4, 0.4, 0.2]
    assert mi.majority_correct_prob(p, 150, "random") == pytest.approx(0.5, abs=0.02)
    # 정확히 같은 표가 되는 사건은 m^(-1/2)로 드물어져, 동점 규칙을 바꿔도 m=150에서 차이가 작다(극한은 1/2로 같다)
    assert mi.majority_correct_prob(p, 150, "pessimistic") == pytest.approx(0.5, abs=0.05)


# ---- 체르노프형 상계 -----------------------------------------------------------------------
@pytest.mark.parametrize("p", [[0.5, 0.3, 0.2], [0.4, 0.3, 0.2, 0.1], [0.6, 0.4]])
def test_error_bound_holds_and_decays_exponentially(p):
    for m in (1, 3, 8, 20, 60):
        err = 1 - mi.majority_correct_prob(p, m, "pessimistic")  # 엄격한 최빈이 아닌 모든 사건
        assert err <= mi.error_bound(p, m) + 1e-12
    assert mi.decay_rate(p) > 0
    e60, e120 = (1 - mi.majority_correct_prob(p, m, "pessimistic") for m in (60, 120))
    assert e120 < 0.75 * e60  # 오류 확률이 m에 따라 줄어든다(느린 설정도 60에서 120으로 25% 이상 감소)
    assert mi.decay_rate([0.3, 0.5, 0.2]) == 0.0  # 오답이 최빈이면 감쇠가 없다


def test_error_bound_vacuous_when_wrong_mode():
    p = [0.3, 0.5, 0.2]
    assert mi.error_bound(p, 100) >= 1.0  # 오답이 최빈이면 상계가 의미 없다(1 이상)


# ---- 문항 혼합: 포화와 비단조 ---------------------------------------------------------------
def test_mixture_m1_is_mean_p0_and_saturates():
    ms = [1, 5, 10, 20, 40]
    c = mi.mixture_curve(2.0, 2.0, ms)
    assert c[0] == pytest.approx(0.5, abs=5e-3)               # m = 1은 표본 정확도 a/(a+b)
    assert np.all(np.diff(c) > 0)                              # 이 설정에서는 오른다
    gains = np.diff(c)
    assert gains[0] > gains[1] > gains[2] > gains[3] > 0       # 증가폭이 줄어든다(포화)
    assert (c[2] - c[0]) / (c[4] - c[0]) > 0.7                 # m=10에서 m=40 이득의 70% 이상
    assert c[-1] < mi.mixture_limit(2.0, 2.0) + 1e-9           # 극한에 못 미친 채 극한 이하


def test_mixture_limit_equals_fraction_of_modal_questions():
    a, b = 2.0, 2.0
    lim = mi.mixture_limit(a, b)
    x, w = mi.beta_grid(a, b, 400)
    frac = float(sum(wi for xi, wi in zip(x, w) if xi > mi.answer_dist(xi)[1:].max()))
    assert lim == pytest.approx(frac, abs=1e-9)


def test_easy_and_hard_mixture_is_non_monotone():
    """쉬운 문항(정답 최빈)은 빨리 1로 가고 어려운 문항(오답 최빈)은 서서히 0으로 간다. 합치면 올랐다가 내려간다."""
    easy = [mi.majority_correct_prob([0.9, 0.06, 0.04], m) for m in range(1, 61)]
    hard = [mi.majority_correct_prob([0.4, 0.6], m) for m in range(1, 61)]
    agg = np.array([0.7 * e + 0.3 * h for e, h in zip(easy, hard)])
    peak = int(np.argmax(agg)) + 1
    assert 2 <= peak <= 10 and agg[peak - 1] > agg[0] + 0.03 and agg[-1] < agg[peak - 1] - 0.03
    assert agg[-1] == pytest.approx(0.7, abs=0.05)  # 극한은 쉬운 문항의 비율


# ---- 가중 투표 산술 ------------------------------------------------------------------------
def test_normalized_weight_formula_eq1():
    w = mi.path_weights([-10.0, -20.0], [10, 40], normalized=True)
    assert w[1] == pytest.approx(1.0)  # 최댓값으로 나눈 상수배: exp(-20/40)이 최대
    assert w[0] == pytest.approx(math.exp(-1.0 + 0.5))  # exp(-10/10) / exp(-20/40)
    wu = mi.path_weights([-10.0, -20.0], [10, 40], normalized=False)
    assert wu[1] / wu[0] == pytest.approx(math.exp(-10.0))


def test_equal_weights_reduce_to_majority_and_avg_ties():
    ans = ["a", "b", "b", "c", "b", "a"]
    lp, K = [-5.0] * 6, [10] * 6
    for s in ("sum_norm", "sum_unnorm"):
        assert mi.aggregate(ans, lp, K, s)[0] == mi.majority_vote(ans) == "b"
    out, score = mi.aggregate(ans, lp, K, "avg_norm")
    assert len({round(v, 12) for v in score.values()}) == 1  # 가중 평균은 가중치가 같으면 모든 답이 동점
    assert out == "a"  # 먼저 나온 답


def test_weighted_sum_vs_majority_hand_computed():
    """답 x는 두 번(약한 가중치), 답 y는 한 번(강한 가중치)."""
    ans, K = ["x", "y", "x"], [10, 10, 10]
    lp = [-10.0, -8.0, -10.0]  # 정규화 가중치 e^-1, e^-0.8, e^-1
    out, s = mi.aggregate(ans, lp, K, "sum_norm")
    ex, ey = math.exp(-1.0), math.exp(-0.8)
    assert out == "x" and s["x"] / s["y"] == pytest.approx(2 * ex / ey)
    assert mi.aggregate(ans, [-10.0, -3.0, -10.0], K, "sum_unnorm")[0] == "y"   # 비정규화는 e^7배라 한 경로가 이긴다
    assert mi.aggregate(ans, [-10.0, -3.0, -10.0], K, "avg_unnorm")[0] == "y"
    assert mi.aggregate(ans, lp, K, "avg_norm")[0] == "y"  # 평균은 한 번 나온 강한 답이 이긴다(다수결과 반대)


def test_unnormalized_weights_collapse_to_sample_and_rank():
    rng = np.random.default_rng(1)
    K = rng.integers(30, 90, size=40).astype(float)
    mu = rng.normal(-0.25, 0.03, size=40)
    lp = K * mu
    ans = rng.integers(0, 3, size=40).tolist()
    w_u, w_n = mi.path_weights(lp, K, False), mi.path_weights(lp, K, True)
    assert mi.effective_sample_size(w_u) < 0.2 * mi.effective_sample_size(w_n)
    assert mi.effective_sample_size(w_n) > 0.9 * 40
    assert mi.effective_sample_size(np.ones(40)) == pytest.approx(40)
    assert mi.effective_sample_size([1.0, 1e-9, 1e-9]) == pytest.approx(1.0, abs=1e-6)
    assert mi.sample_and_rank(ans, lp, K, False) == ans[int(np.argmax(lp))]


def test_simulated_scheme_ordering_matches_table1_pattern():
    """표 1의 순서(다수결 ~ 정규화 합 > 비정규화 합 > 정규화 평균)가 토이에서도 나온다. 시드 고정."""
    p = mi.answer_dist(0.55)
    r = mi.simulate_schemes(p, m=20, n_trials=600, seed=3)
    assert abs(r["sum_norm"] - r["majority"]) < 0.05
    assert r["sum_unnorm"] < r["sum_norm"] - 0.03
    assert r["avg_norm"] < r["sum_unnorm"] + 0.02
    assert r["ess_unnorm"] < r["ess_norm"] / 3
