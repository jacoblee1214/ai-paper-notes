"""minimal_impl.py 성질 시험. 실행: python3 -m pytest analysis -q  (CPU, 수십 초)

A. 정리 3.3, 3.8, 3.9, 3.10의 수치 확인  B. 선택의 닫힌 식 대 시뮬레이션, 극한(완벽한 테스트, 쓸모없는 테스트)
C. 합의 선택의 정확식과 오류 상관  D. Thompson 장난감의 천장(충돌 확률)과 정답 테스트 극한
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as mi  # noqa: E402


# ---- A. 유사도, SNR, 편향 --------------------------------------------------------------------
GRID = [(k, q, m) for k in (2, 4, 6) for q in (0.3, 0.7, 0.95) for m in (1, 2, 5, 10)]


@pytest.mark.parametrize("k,q,m", GRID)
def test_snr_dominance_bound_holds(k, q, m):
    """Thm 3.10: 정확한 SNR 비가 논문의 하한 m(1/mu)^(m-1)(1-mu^m)/(1-mu) 이상이고 그것이 m^2 이상이다."""
    pmf = mi.cell_pmf(k, q)
    mu = mi.z_stats(pmf)[0]
    ratio = mi.snr_soft(pmf, m) / mi.snr_hard(pmf, m)
    bound = mi.snr_ratio_bound(mu, m)
    assert ratio >= bound * (1 - 1e-9)
    assert bound >= m * m * (1 - 1e-9)


def test_snr_m1_ratio_at_least_one_and_equal_for_bernoulli_z():
    """m=1 이고 Z가 0/1(k=1)이면 soft와 hard가 같은 추정량이라 비가 정확히 1 (하한이 맞닿는 경우)."""
    pmf = mi.cell_pmf(1, 0.6)
    assert mi.snr_soft(pmf, 1) / mi.snr_hard(pmf, 1) == pytest.approx(1.0)


@pytest.mark.parametrize("k,q,m", [(6, 0.9, 3), (4, 0.95, 5), (3, 0.5, 4)])
def test_snr_formula_matches_simulation(k, q, m):
    rng = np.random.default_rng(0)
    pmf = mi.cell_pmf(k, q)
    sm, hm = mi.snr_mc(pmf, m, rng, 400_000)
    assert sm == pytest.approx(mi.snr_soft(pmf, m), rel=0.05)
    assert hm == pytest.approx(mi.snr_hard(pmf, m), rel=0.15)  # hard는 드문 사건이라 오차가 크다


def test_snr_bound_is_loose_when_cells_are_many():
    """Var(Z) <= mu(1-mu)는 Z가 0/1일 때만 맞닿는다. 칸이 많으면 실제 비가 하한보다 훨씬 크다(논문 하한은 보수적)."""
    pmf = mi.cell_pmf(10, 0.9)
    mu = mi.z_stats(pmf)[0]
    assert mi.snr_soft(pmf, 5) / mi.snr_hard(pmf, 5) > 100 * mi.snr_ratio_bound(mu, 5)


def test_snr_bound_tight_when_z_is_zero_one():
    """k=1이면 Z는 베르누이라 soft의 SNR이 하한 m mu/(1-mu)와 같다."""
    pmf = mi.cell_pmf(1, 0.7)
    assert mi.snr_soft(pmf, 5) == pytest.approx(5 * 0.7 / 0.3)


@pytest.mark.parametrize("m", [1, 3, 10])
def test_bias_unbiased_for_s1(m):
    pmf = mi.cell_pmf(6, 0.8)
    assert mi.mean_zbar_pow(pmf, m, 1) == pytest.approx(0.8, abs=1e-12)


@pytest.mark.parametrize("s", [2, 3, 4, 8])
@pytest.mark.parametrize("m", [2, 5, 10])
def test_bias_upward_for_s_gt_1_and_shrinks_with_m(s, m):
    """Thm 3.9: s>1이면 E[(Zbar)^s] > mu^s (젠센). m이 커질수록 편향이 줄어든다."""
    pmf = mi.cell_pmf(6, 0.8)
    true = 0.8**s
    assert mi.mean_zbar_pow(pmf, m, s) > true
    assert mi.mean_zbar_pow(pmf, m + 5, s) - true < mi.mean_zbar_pow(pmf, m, s) - true


def test_bias_vanishes_without_variance():
    """Z가 상수면 편향이 없다 (증명의 'Z가 상수가 아니면' 조건)."""
    pmf = np.array([0.0, 1.0])  # Z = 1 항상
    assert mi.mean_zbar_pow(pmf, 4, 5) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("s", [1, 2, 4])
def test_similarity_is_psd_kernel(seed, s):
    """Prop 3.3: 경험적 p(t)에서의 s-유사도 행렬은 PSD, 대각 1, 값은 [0,1]."""
    out, _ = mi.population_outputs(np.random.default_rng(seed), n_codes=40)
    g = mi.gram(out, s)
    assert np.allclose(np.diag(g), 1.0)
    assert g.min() >= 0 and g.max() <= 1 + 1e-12
    assert np.allclose(g, g.T)
    assert np.linalg.eigvalsh(g).min() > -1e-9


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("s", [1, 4, 16])
def test_measure_smoothing_bound_holds(seed, s):
    """Thm 3.8: |p(N_c) - p(N_c')| <= sqrt(2 (1 - sim)) 이 모든 쌍에서 성립한다. 또 꽤 느슨하다(비 < 1)."""
    out, _ = mi.population_outputs(np.random.default_rng(seed), n_codes=40)
    holds, ratio = mi.smoothing_bound_check(mi.gram(out, s))
    assert holds
    assert ratio < 1.0


def test_large_s_approaches_equivalence_classes():
    """s -> 무한대에서 s-유사도는 일치 행렬(같은 행동이면 1, 아니면 0)에 가까워진다(Prop 3.3의 극한)."""
    out, _ = mi.population_outputs(np.random.default_rng(7), n_codes=30, flip=0.0)
    g = mi.gram(out, 200)
    exact = np.array([[float((a == b).all()) for b in out] for a in out])
    assert np.abs(g - exact).max() < 1e-3


# ---- B. 선택의 닫힌 식 ---------------------------------------------------------------------
SEL_CASES = [
    (5, 0.3, 5, 4, 0.95, 0.5, 0.0),
    (5, 0.3, 5, 4, 0.9, 0.3, 0.2),
    (4, 0.5, 3, 3, 0.8, 0.4, 0.3),
    (3, 0.2, 2, 2, 0.9, 0.6, 0.1),
]


@pytest.mark.parametrize("case", SEL_CASES)
@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_selection_closed_form_matches_simulation(case, mode):
    exact = mi.select_prob(*case, mode=mode)
    mc = mi.select_mc(*case, mode=mode, trials=60_000, seed=11)
    se = math.sqrt(max(exact * (1 - exact), 1e-6) / 60_000)
    assert abs(exact - mc) < 4.5 * se + 1e-3


@pytest.mark.parametrize("mode", ["soft", "hard"])
@pytest.mark.parametrize("n,p", [(1, 0.3), (3, 0.3), (5, 0.3), (8, 0.15)])
def test_perfect_tests_give_pass_at_n(n, p, mode):
    """완벽한 테스트(alpha=1, beta=0): 선택 성공 = 후보 n개 중 하나라도 정답일 확률 = pass@n."""
    assert mi.select_prob(n, p, 3, 3, 1.0, 0.0, 0.0, mode) == pytest.approx(1 - (1 - p) ** n, abs=1e-12)


@pytest.mark.parametrize("mode", ["soft", "hard"])
@pytest.mark.parametrize("a", [0.3, 0.7, 0.95])
@pytest.mark.parametrize("p", [0.1, 0.3, 0.6])
def test_useless_tests_give_random_selection(mode, a, p):
    """쓸모없는 테스트(alpha=beta): 성공 = p (무작위 선택과 같음)."""
    assert mi.select_prob(5, p, 4, 3, a, a, 0.0, mode) == pytest.approx(p, abs=1e-12)


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_single_candidate_is_p(mode):
    assert mi.select_prob(1, 0.37, 5, 4, 0.9, 0.2, 0.3, mode) == pytest.approx(0.37)


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_false_pass_monotone_hurts(mode):
    """거짓 통과 beta가 커질수록(테스트가 약해질수록) 선택 성공이 줄어든다."""
    vals = [mi.select_prob(5, 0.3, 3, 3, 0.9, b, 0.0, mode) for b in np.linspace(0, 0.9, 10)]
    assert all(x >= y - 1e-12 for x, y in zip(vals, vals[1:]))


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_misalignment_monotone_hurts_and_can_fall_below_random(mode):
    """묶음 오정렬 확률 lam이 커질수록 성공이 줄고, 충분히 크면 무작위 선택(p)보다 나쁘다."""
    vals = [mi.select_prob(5, 0.3, 5, 4, 0.9, 0.3, lam, mode) for lam in np.linspace(0, 1, 11)]
    assert all(x >= y - 1e-12 for x, y in zip(vals, vals[1:]))
    assert vals[0] > 0.3 > vals[-1]


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_lam_break_even_is_where_gain_vanishes(mode):
    lam = mi.lam_break_even(5, 0.3, 5, 4, 0.9, 0.3, mode)
    assert 0.4 < lam < 0.7
    assert mi.select_prob(5, 0.3, 5, 4, 0.9, 0.3, lam, mode) == pytest.approx(0.3, abs=1e-4)


@pytest.mark.parametrize("case", [(5, 0.3, 5, 4, 0.9, 0.3, 0.0), (5, 0.3, 5, 4, 0.9, 0.3, 0.3),
                                  (5, 0.3, 3, 3, 0.8, 0.5, 0.1), (5, 0.4, 2, 5, 0.85, 0.4, 0.2)])
def test_soft_at_least_hard(case):
    """이 모형에서는 칸 단위 점수(soft)가 묶음 전체 통과 수(hard)보다 같거나 낫다(논문 표 2의 방향과 같음)."""
    assert mi.select_prob(*case, mode="soft") >= mi.select_prob(*case, mode="hard") - 1e-12


def test_soft_equals_hard_when_sensitivity_is_one_and_k1():
    """k=1이면 두 점수가 같은 통과 수라 soft = hard."""
    assert mi.select_prob(5, 0.3, 4, 1, 0.8, 0.3, 0.1, "soft") == pytest.approx(
        mi.select_prob(5, 0.3, 4, 1, 0.8, 0.3, 0.1, "hard"))


def test_hard_collapses_toward_random_when_correct_code_rarely_passes_everything():
    """정답 코드도 한 묶음의 모든 칸을 통과하기 어려우면(alpha^k 작음) hard가 먼저 무너진다."""
    soft = mi.select_prob(5, 0.3, 3, 8, 0.7, 0.3, 0.0, "soft")
    hard = mi.select_prob(5, 0.3, 3, 8, 0.7, 0.3, 0.0, "hard")
    assert soft - 0.3 > 3 * (hard - 0.3)


# ---- C. 합의 선택과 오류 상관 --------------------------------------------------------------
@pytest.mark.parametrize("p", [0.3, 0.4])
@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("n", [3, 5, 7])
def test_plurality_exact_matches_simulation(p, rho, n):
    pr = mi.class_probs(p, 6, rho)
    exact = mi.plurality_prob(pr, n)
    mc = mi.plurality_mc(pr, n, 80_000, seed=3)
    assert abs(exact - mc) < 4.5 * math.sqrt(exact * (1 - exact) / 80_000) + 1e-3


@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_plurality_n1_is_p(rho):
    assert mi.plurality_prob(mi.class_probs(0.35, 6, rho), 1) == pytest.approx(0.35)


def test_independent_errors_let_consensus_help_even_below_half():
    """오류가 흩어져 있으면(rho=0) p=0.3이어도 후보가 늘수록 합의가 낫다(비단조 아님)."""
    pr = mi.class_probs(0.3, 6, 0.0)
    vals = [mi.plurality_prob(pr, n) for n in (1, 3, 5, 7)]
    assert all(x < y for x, y in zip(vals, vals[1:]))


def test_fully_correlated_errors_make_consensus_worse_than_single_sample():
    """모든 오답이 같은 오답 클래스(rho=1)이고 p < 1/2 이면 후보가 늘수록 합의가 나빠진다."""
    pr = mi.class_probs(0.4, 6, 1.0)
    vals = [mi.plurality_prob(pr, n) for n in (1, 3, 5, 7)]
    assert all(x > y for x, y in zip(vals, vals[1:]))
    assert vals[-1] < 0.4


def test_correlation_monotone_for_fixed_n():
    ps = [mi.plurality_prob(mi.class_probs(0.4, 6, r), 7) for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(x > y for x, y in zip(ps, ps[1:]))


def test_correct_majority_wins_regardless_of_correlation_in_limit():
    """p가 모든 오답 클래스보다 크면(0.6 > 0.4) 상관이 있어도 n이 크면 1에 간다."""
    pr = mi.class_probs(0.6, 6, 1.0)
    assert mi.plurality_prob(pr, 11) > mi.plurality_prob(pr, 3) > 0.6


# ---- D. Thompson 장난감 --------------------------------------------------------------------
PIS = [[0.8, 0.2], [0.6, 0.4], [0.5, 0.3, 0.2]]


def test_world_prior_normalised():
    _, pr = mi.ts_world([0.5, 0.5], 4, 0.5)
    assert pr.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("pi", PIS)
def test_ts_round1_matches_closed_form(pi):
    s, _ = mi.ts_run(pi, rounds=1, feedback="obs", trials=60_000, seed=1)
    exact = mi.ts_round1_exact(pi, 4, 0.5)
    assert s[0] == pytest.approx(exact, abs=4.5 * math.sqrt(exact * (1 - exact) / 60_000))


@pytest.mark.parametrize("pi", PIS)
def test_ts_with_observable_reward_only_plateaus_at_collision_probability(pi):
    """r_obs만 관측하면 성공 확률이 sum(pi^2) = 1 - Delta 에서 멈춘다 (논문 Cor 4.2, 4.3절)."""
    s, o = mi.ts_run(pi, rounds=30, feedback="obs", trials=20_000, seed=2)
    c = mi.collision(pi)
    assert s[-5:].mean() == pytest.approx(c, abs=0.012)
    assert o[-5:].mean() > 0.99      # 관측 보상은 거의 1: 자기 테스트는 계속 통과한다
    assert c < o[-1] - 0.1           # 그런데 정답은 그보다 훨씬 낮다 (거짓 통과 = Delta)


@pytest.mark.parametrize("pi", PIS)
def test_ts_with_oracle_feedback_converges_to_one(pi):
    """정답 테스트(r까지 관측, r_hid 알려짐)이면 1에 간다 (Cor 4.2의 Delta=0 경우)."""
    s, _ = mi.ts_run(pi, rounds=30, feedback="full", trials=20_000, seed=3)
    assert s[-3:].mean() > 0.985


@pytest.mark.parametrize("pi", PIS)
def test_ts_success_nondecreasing_in_expectation(pi):
    s, _ = mi.ts_run(pi, rounds=20, feedback="obs", trials=20_000, seed=4)
    assert s[-1] > s[0] + 0.05
    assert all(b > a - 0.012 for a, b in zip(s, s[1:]))   # MC 오차 안에서 비감소


@pytest.mark.parametrize("pi", PIS)
def test_collision_below_max_pi_unless_degenerate(pi):
    assert mi.collision(pi) < max(pi)
    assert mi.collision([1.0, 0.0]) == pytest.approx(1.0)


@pytest.mark.parametrize("pi", PIS)
def test_consensus_selection_ceiling_exceeds_thompson_ceiling(pi):
    """모호한 명세에서 다수결형 선택의 천장 max(pi)가 Thompson 천장 sum(pi^2)보다 높다 (우리 유도, 논문 주장 아님)."""
    sel = mi.ambiguous_selection_mc(pi, 40, 40, 30_000, seed=5)
    assert sel == pytest.approx(max(pi), abs=0.03)
    assert sel > mi.collision(pi) + 0.02


def test_selection_ceiling_grows_with_budget():
    pi = [0.6, 0.4]
    a = mi.ambiguous_selection_mc(pi, 2, 2, 40_000, 7)
    b = mi.ambiguous_selection_mc(pi, 10, 10, 40_000, 7)
    c = mi.ambiguous_selection_mc(pi, 40, 40, 40_000, 7)
    assert a < b < c + 0.01


def test_no_ambiguity_means_no_gap():
    s, _ = mi.ts_run([1.0, 0.0], rounds=30, feedback="obs", trials=10_000, seed=6)
    assert s[-3:].mean() > 0.99
    assert mi.collision([1.0, 0.0]) == 1.0


def test_main_writes_results(tmp_path):
    out = tmp_path / "r.json"
    res = mi.main(str(out))
    assert out.exists()
    assert set(res) >= {"snr", "bias", "kernel", "selection", "plurality", "thompson", "lam_break_even"}
