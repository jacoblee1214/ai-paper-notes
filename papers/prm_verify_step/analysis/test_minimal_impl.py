"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초)"""
import math
from itertools import product

import numpy as np
import pytest
from scipy.stats import norm

import minimal_impl as mi


# ---- 1. 집계 --------------------------------------------------------------------------------


def test_step_prob_neutral_handling():
    assert mi.step_prob(0.5, 0.3, True) == pytest.approx(0.8)
    assert mi.step_prob(0.5, 0.3, False) == pytest.approx(0.5)


def test_product_and_min_basic():
    q = [0.9, 0.8, 0.5]
    assert mi.prm_score(q, "product") == pytest.approx(0.36)
    assert mi.prm_score(q, "min") == 0.5
    with pytest.raises(ValueError):
        mi.prm_score([1.2])
    with pytest.raises(ValueError):
        mi.prm_score([])


@pytest.mark.parametrize("seed", range(5))
def test_product_le_min_le_each_step(seed):
    q = np.random.default_rng(seed).uniform(0, 1, size=int(5 + seed))
    prod, mn = mi.prm_score(q), mi.prm_score(q, "min")
    assert prod <= mn + 1e-15 <= q.min() + 2e-15
    assert prod == pytest.approx(np.exp(np.log(q).sum()))


def test_product_equals_min_iff_at_most_one_step_below_one():
    assert mi.prm_score([1, 1, 0.7, 1]) == mi.prm_score([1, 1, 0.7, 1], "min")
    assert mi.prm_score([0.7, 0.7]) < mi.prm_score([0.7, 0.7], "min")


def test_product_has_length_bias_that_min_does_not():
    """부록 F.2: 곱은 단계가 많은 풀이에 불리하다. 단계마다 더 믿을 만한 긴 풀이가 짧은 풀이에 진다."""
    short, long_ = [0.90] * 3, [0.97] * 12
    assert mi.prm_score(short) > mi.prm_score(long_)
    assert mi.prm_score(short, "min") < mi.prm_score(long_, "min")


def test_product_is_prob_all_correct_under_chain_rule():
    """q_i = P(단계 i 맞음 | 앞이 모두 맞음)인 마르코프 사슬을 모든 2^k 라벨 열로 열거하면 '전부 맞음'의 확률이 곱이다."""
    q = [0.9, 0.7, 0.8, 0.95]
    total_all_ok, total = 0.0, 0.0
    for labels in product([1, 0], repeat=len(q)):
        pr, alive = 1.0, True
        for qi, lab in zip(q, labels):
            if alive:
                pr *= qi if lab == 1 else 1 - qi
                alive = lab == 1
            else:
                pr *= 1.0 if lab == 0 else 0.0  # 한 번 틀린 뒤는 틀림으로 고정
        total += pr
        if all(labels):
            total_all_ok += pr
    assert total == pytest.approx(1.0)
    assert total_all_ok == pytest.approx(mi.prm_score(q))


def test_first_error_distribution_sums_to_one():
    q = [0.9, 0.7, 0.8, 0.95]
    first, ok = mi.first_error_distribution(q)
    assert first.sum() + ok == pytest.approx(1.0)
    assert ok == pytest.approx(mi.prm_score(q))
    assert first[1] == pytest.approx(0.9 * 0.3)


def test_pick_and_vote_rules():
    assert mi.best_of_n_pick([0.1, 0.9, 0.9, 0.3]) == 1  # 동점은 앞
    assert mi.best_of_n_pick([0.1, 0.2, 0.9], n=2) == 1  # 앞 n개만
    assert mi.majority_vote(["a", "b", "b", "a", "c"]) == "a"  # 동점은 먼저 나온 답
    assert mi.majority_vote(["x", "y", "y"]) == "y"


# ---- 3. best-of-N 기대 정답률: 열거 대조 ------------------------------------------------------


@pytest.mark.parametrize("M,n", [(5, 1), (5, 2), (6, 3), (7, 4), (8, 8), (8, 5)])
def test_pool_formula_matches_enumeration_distinct_scores(M, n):
    rng = np.random.default_rng(M * 10 + n)
    scores = rng.permutation(M).astype(float)
    correct = rng.integers(0, 2, size=M)
    assert mi.expected_best_of_n_pool(scores, correct, n) == pytest.approx(
        mi.enumerate_best_of_n_pool(list(scores), list(correct), n), abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
def test_pool_formula_matches_enumeration_with_ties(n):
    scores = [3, 3, 2, 2, 2, 1, 5, 5]  # 동점 묶음 여럿
    correct = [1, 0, 0, 1, 1, 0, 0, 1]
    assert mi.expected_best_of_n_pool(scores, correct, n) == pytest.approx(
        mi.enumerate_best_of_n_pool(scores, correct, n), abs=1e-12)


def test_pool_n1_is_pass_rate_and_nM_is_top_item():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=30)
    correct = rng.integers(0, 2, size=30)
    assert mi.expected_best_of_n_pool(scores, correct, 1) == pytest.approx(correct.mean())
    assert mi.expected_best_of_n_pool(scores, correct, 30) == correct[np.argmax(scores)]


def test_pool_perfect_verifier_reaches_one_when_any_correct():
    """완벽한 검증기(정답이 모두 오답보다 높음)면 표본에 정답이 하나라도 있을 확률 1 - C(M-c, n)/C(M, n)."""
    M, c, n = 12, 3, 4
    scores = np.arange(M, 0, -1)
    correct = np.array([1] * c + [0] * (M - c))
    expect = 1 - math.comb(M - c, n) / math.comb(M, n)
    assert mi.expected_best_of_n_pool(scores, correct, n) == pytest.approx(expect, abs=1e-12)


def test_pool_useless_verifier_is_pass_rate():
    """점수가 모두 같으면(정보 없음) 어떤 n에서도 통과율."""
    correct = np.array([1, 0, 0, 1, 0, 0, 0])
    for n in range(1, 8):
        assert mi.expected_best_of_n_pool(np.zeros(7), correct, n) == pytest.approx(correct.mean())


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_binary_verifier_matches_iid_enumeration(n):
    """4가지 유형(정답 수락, 정답 거절, 오답 수락, 오답 거절)을 n번 독립으로 뽑는 모든 열을 센다."""
    p, tpr, fpr = 0.2, 0.7, 0.1
    probs = [p * tpr, p * (1 - tpr), (1 - p) * fpr, (1 - p) * (1 - fpr)]
    support = [1, 0, 1, 0]  # 수락=1, 거절=0
    correct = [1, 1, 0, 0]
    ref = mi.enumerate_best_of_n_iid(support, probs, correct, n)
    assert mi.best_of_n_binary(p, tpr, fpr, n) == pytest.approx(ref, abs=1e-8)


def test_binary_limit_is_precision():
    p, tpr, fpr = 0.05, 0.9, 0.05
    prec = p * tpr / (p * tpr + (1 - p) * fpr)
    assert mi.best_of_n_binary(p, tpr, fpr, 10 ** 6) == pytest.approx(prec, abs=1e-9)
    assert mi.best_of_n_binary(p, tpr, fpr, 1) == pytest.approx(p)  # n=1은 통과율


def test_binary_perfect_verifier_has_no_false_positives():
    assert mi.best_of_n_binary(0.1, 1.0, 0.0, 10 ** 4) == pytest.approx(1.0, abs=1e-12)


# ---- 정규 점수 모형: 구적법의 식 점검 ---------------------------------------------------------


def test_binormal_n1_is_p():
    assert mi.best_of_n_binormal(0.3, 1.0, 1.0, 0.0, 1.0, 1) == pytest.approx(0.3, abs=1e-8)


@pytest.mark.parametrize("p,mu,sw", [(0.1, 2.0, 1.0), (0.4, 1.0, 1.5), (0.7, 3.0, 0.7)])
def test_binormal_n2_equals_p2_plus_2p1mp_auc(p, mu, sw):
    """n=2이면 정확히 p² + 2p(1-p)·AUC (정답 둘이면 정답, 하나씩이면 정답 점수가 더 높을 때)."""
    auc = mi.binormal_auc(mu, 1.0, 0.0, sw)
    expect = p * p + 2 * p * (1 - p) * auc
    assert mi.best_of_n_binormal(p, mu, 1.0, 0.0, sw, 2) == pytest.approx(expect, abs=1e-7)


def test_binormal_matches_pool_formula_on_quantile_pool():
    """독립 구현 대조: 두 분포의 분위수 점으로 만든 큰 풀에 순서통계량 식을 적용한 값과 구적법 값이 가깝다."""
    p, mu = 0.25, 1.5
    Mc, Mw = 1000, 3000
    sc = norm.ppf((np.arange(Mc) + 0.5) / Mc, mu, 1.0)
    sw = norm.ppf((np.arange(Mw) + 0.5) / Mw, 0.0, 1.0)
    scores = np.concatenate([sc, sw])
    correct = np.concatenate([np.ones(Mc), np.zeros(Mw)])
    for n in (2, 5, 20, 100):
        pool = mi.expected_best_of_n_pool(scores, correct, n)
        quad = mi.best_of_n_binormal(p, mu, 1.0, 0.0, 1.0, n)
        assert pool == pytest.approx(quad, abs=0.01)


def test_equal_variance_verifier_improves_with_n_and_wrong_pick_prob_vanishes():
    a = dict(p=0.1, mu_c=2.0, sd_c=1.0, mu_w=0.0, sd_w=1.0)
    accs = [mi.best_of_n_binormal(n=n, **a) for n in (1, 2, 4, 16, 256, 4096)]
    assert all(x < y for x, y in zip(accs, accs[1:]))
    assert 1 - accs[-1] < 0.01


def test_heavier_wrong_tail_peaks_then_declines_despite_higher_auc():
    """같은 문제에서 AUC가 더 높은 검증기(오답 sd 1.5, AUC .952)가 AUC가 낮은 검증기(같은 분산, .921)보다
    큰 N에서 오히려 나빠진다. 오답 꼬리가 정답 꼬리보다 두꺼우면 N→∞에서 정답률이 0으로 간다."""
    heavy = dict(p=0.1, mu_c=3.0, sd_c=1.0, mu_w=0.0, sd_w=1.5)
    light = dict(p=0.1, mu_c=2.0, sd_c=1.0, mu_w=0.0, sd_w=1.0)
    assert mi.binormal_auc(3, 1, 0, 1.5) > mi.binormal_auc(2, 1, 0, 1)
    ns = [64, 512, 1024, 16384]
    h = [mi.best_of_n_binormal(n=n, **heavy) for n in ns]
    assert h[1] > h[0] and h[3] < h[2] < h[1] + 1e-3  # 정점 뒤 감소
    assert mi.best_of_n_binormal(n=16384, **heavy) < mi.best_of_n_binormal(n=16384, **light)
    assert mi.best_of_n_binormal(n=2, **heavy) > mi.best_of_n_binormal(n=2, **light)  # 작은 N에서는 AUC 순서대로


def test_binormal_monotone_in_p_and_bounded():
    prev = 0
    for p in (0.01, 0.05, 0.2, 0.6, 0.95):
        v = mi.best_of_n_binormal(p, 2.0, 1.0, 0.0, 1.0, 32)
        assert 0 <= v <= 1 and v > prev
        prev = v


# ---- 다수결 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("probs,n", [
    ([0.5, 0.5], 1), ([0.5, 0.5], 4), ([0.6, 0.4], 3), ([0.6, 0.4], 5),
    ([0.4, 0.3, 0.3], 4), ([0.3, 0.3, 0.2, 0.2], 5), ([0.25, 0.25, 0.25, 0.25], 6),
    ([0.2, 0.5, 0.2, 0.1], 6), ([0.7, 0.1, 0.1, 0.1], 5),
])
def test_majority_matches_enumeration(probs, n):
    assert mi.majority_vote_accuracy(probs, n) == pytest.approx(mi.enumerate_majority(probs, n), abs=1e-12)


def test_majority_two_answers_is_binomial_tail_odd_n():
    p, n = 0.6, 7
    expect = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(4, n + 1))
    assert mi.majority_vote_accuracy([p, 1 - p], n) == pytest.approx(expect, abs=1e-12)


def test_majority_n1_is_p_and_degenerate_cases():
    assert mi.majority_vote_accuracy([0.37, 0.33, 0.3], 1) == pytest.approx(0.37)
    assert mi.majority_vote_accuracy([1.0], 5) == 1.0
    assert mi.majority_vote_accuracy([0.0, 1.0], 5) == 0.0


def test_majority_limit_is_a_step_function_of_plurality():
    """n→∞에서 정답이 유일한 최빈이면 1, 아니면 0(공동 최빈이면 대칭으로 1/(k+1))."""
    win, lose, tie = [0.30, 0.25, 0.25, 0.20], [0.20, 0.40, 0.20, 0.20], [0.45, 0.45, 0.10]
    assert mi.majority_vote_limit(win) == 1.0 and mi.majority_vote_limit(lose) == 0.0 and mi.majority_vote_limit(tie) == 0.5
    assert mi.majority_vote_accuracy(win, 400) > 0.8  # 격차가 0.05라 느리게 1로 간다
    assert mi.majority_vote_accuracy(lose, 400) < 0.01
    assert mi.majority_vote_accuracy(tie, 400) == pytest.approx(0.5, abs=1e-3)
    # 다수결은 한쪽으로 단조: win은 증가, lose는 감소
    w = [mi.majority_vote_accuracy(win, n) for n in (1, 5, 25, 125)]
    l = [mi.majority_vote_accuracy(lose, n) for n in (1, 5, 25, 125)]
    assert w == sorted(w) and l == sorted(l, reverse=True)


def test_majority_accuracy_in_unit_interval_and_symmetric_labels():
    probs = [0.35, 0.25, 0.2, 0.2]
    a = mi.majority_vote_accuracy(probs, 9)
    b = mi.majority_vote_accuracy([0.35, 0.2, 0.25, 0.2], 9)  # 오답 순서를 바꿔도 같다
    assert 0 <= a <= 1 and a == pytest.approx(b, abs=1e-12)
