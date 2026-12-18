"""minimal_impl.py의 결정적 성질 시험. 모수 적합이나 반복 표집은 없다.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import minimal_impl as m

B5 = [-1.5, -0.5, 0.5, 1.5]  # K = 5
B3 = [-0.8, 0.8]  # K = 3
THETAS = np.array([-2.0, -0.7, 0.0, 0.4, 1.3, 2.2])
TABLES = json.loads((Path(__file__).parent / "tables.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1. GRM 기본 (식 1, 13)
def test_category_probs_sum_to_one_and_nonnegative():
    for a, b in [(0.6, B3), (1.7, B5), (4.0, B5)]:
        p = m.category_probs(THETAS, a, b)
        assert p.shape == (len(THETAS), len(b) + 1)
        assert np.allclose(p.sum(axis=-1), 1.0)
        assert np.all(p > 0)


def test_cumulative_boundaries_and_midpoint():
    c = m.cumulative_probs(0.3, 2.0, B3)
    assert c[0] == 1.0 and c[-1] == 0.0
    # theta = beta_k이면 P(Y >= k) = 1/2 (식 1)
    c2 = m.cumulative_probs(B3[1], 2.0, B3)
    assert c2[2] == pytest.approx(0.5)


def test_unordered_thresholds_give_negative_probability():
    # 식 (13)이 음이 아닌 것은 임계값이 오름차순이기 때문이다
    assert m.check_ordered(B5) and not m.check_ordered([0.5, -0.5])
    p = m.category_probs(0.0, 1.0, [0.5, -0.5])
    assert p.min() < 0


def test_two_categories_reduce_to_2pl():
    th, a, b = THETAS, 1.3, 0.2
    p = m.category_probs(th, a, [b])
    assert np.allclose(p[:, 1], 1 / (1 + np.exp(-a * (th - b))))


def test_hand_value_of_category_probability():
    # K = 3, alpha = 1, thresholds (0, 1), theta = 0: P(Y>=2) = 1/2, P(Y>=3) = sigmoid(-1)
    p = m.category_probs(0.0, 1.0, [0.0, 1.0])
    s = 1 / (1 + math.e)
    assert p == pytest.approx([0.5, 0.5 - s, s])


# ---------------------------------------------------------------- 2. 점수와 정보
def test_score_has_zero_mean():
    for a, b in [(0.8, B3), (2.2, B5)]:
        p = m.category_probs(THETAS, a, b)
        assert np.allclose(np.sum(p * m.score_theta(THETAS, a, b), axis=-1), 0.0, atol=1e-12)


def test_score_matches_finite_difference_of_log_probability():
    h = 1e-6
    for a, b in [(0.8, B3), (2.2, B5)]:
        num = (np.log(m.category_probs(THETAS + h, a, b)) - np.log(m.category_probs(THETAS - h, a, b))) / (2 * h)
        assert np.allclose(m.score_theta(THETAS, a, b), num, atol=1e-7)


@pytest.mark.parametrize("alpha,betas", [(0.5, B3), (1.0, B5), (2.0, B5), (3.0, B3)])
def test_information_closed_form_equals_numeric_second_derivative(alpha, betas):
    assert np.allclose(m.information(THETAS, alpha, betas), m.information_numeric(THETAS, alpha, betas), rtol=1e-5)


def test_information_equals_variance_of_score():
    # E[score] = 0이므로 I = E[score^2] = Var(score)
    a, b = 1.4, B5
    p, s = m.category_probs(THETAS, a, b), m.score_theta(THETAS, a, b)
    var = np.sum(p * s**2, axis=-1) - np.sum(p * s, axis=-1) ** 2
    assert np.allclose(m.information(THETAS, a, b), var)


def test_binary_information_is_alpha2_pq_and_peaks_at_threshold():
    a, b = 1.8, 0.3
    th = THETAS
    pstar = 1 / (1 + np.exp(-a * (th - b)))
    assert np.allclose(m.information(th, a, [b]), a**2 * pstar * (1 - pstar))
    assert m.information(b, a, [b]) == pytest.approx(a**2 / 4)


def test_information_scales_with_alpha_squared_when_thresholds_far_apart():
    # 임계값이 멀리 떨어진 이진 문항은 정보가 alpha^2에 비례(최대값 기준)
    assert m.information(0.0, 2.0, [0.0]) / m.information(0.0, 1.0, [0.0]) == pytest.approx(4.0)


def test_information_is_additive_over_variants():
    al, bl = [1.0, 2.0, 0.7], [B5, B5, B3]
    total = m.information_variants(THETAS, al, bl)
    assert np.allclose(total, sum(m.information(THETAS, a, b) for a, b in zip(al, bl)))


# ---------------------------------------------------------------- 3. 가능도
def test_loglik_hand_value():
    # K = 3, alpha = 1, thresholds (0, 1): theta = (0, 0), y = (1, 3)
    s = 1 / (1 + math.e)
    expected = math.log(0.5) + math.log(s)
    assert m.loglik([1, 3], np.array([0.0, 0.0]), 1.0, [0.0, 1.0]) == pytest.approx(expected)


def test_loglik_gradient_equals_sum_of_scores():
    y = np.array([1, 3, 5, 2])
    th = np.array([-1.0, 0.2, 1.4, -0.3])
    a, b = 1.5, B5
    h = 1e-6
    for j in range(len(y)):
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        num = (m.loglik(y, tp, a, b) - m.loglik(y, tm, a, b)) / (2 * h)
        ana = m.score_theta(th[j], a, b)[y[j] - 1]
        assert num == pytest.approx(ana, abs=1e-6)


def test_shared_theta_loglik_is_sum_over_variants():
    th = np.array([-0.5, 0.5])
    Y = [np.array([1, 3]), np.array([2, 3])]
    al, bl = [1.0, 2.0], [B3, B3]
    assert m.loglik_variants(Y, th, al, bl) == pytest.approx(
        m.loglik(Y[0], th, 1.0, B3) + m.loglik(Y[1], th, 2.0, B3))


# ---------------------------------------------------------------- 4. 척도·위치 불변성 (부록 A.1)
@pytest.mark.parametrize("a,c", [(2.0, 0.0), (0.5, 1.3), (3.0, -2.0)])
def test_affine_reparametrization_leaves_probabilities_and_likelihood_unchanged(a, c):
    al, bl = 1.6, np.array(B5)
    th2, al2, bl2 = m.reparam(THETAS, al, bl, a, c)
    assert np.allclose(m.category_probs(THETAS, al, bl), m.category_probs(th2, al2, bl2))
    y = np.array([1, 2, 3, 4, 5, 3])
    assert m.loglik(y, THETAS, al, bl) == pytest.approx(m.loglik(y, th2, al2, bl2))


@pytest.mark.parametrize("a,c", [(2.0, 0.7), (0.5, -1.0)])
def test_information_transforms_with_jacobian(a, c):
    al, bl = 1.2, np.array(B5)
    th2, al2, bl2 = m.reparam(THETAS, al, bl, a, c)
    assert np.allclose(m.information(th2, al2, bl2), m.information(THETAS, al, bl) / a**2)


def test_reparam_composes_and_rejects_nonpositive_scale():
    t1, a1, b1 = m.reparam(THETAS, 1.0, B5, 2.0, 0.5)
    t2, a2, b2 = m.reparam(t1, a1, b1, 3.0, -1.0)
    # 3(2x + 0.5) - 1 = 6x + 0.5
    t3, a3, b3 = m.reparam(THETAS, 1.0, B5, 6.0, 0.5)
    assert np.allclose(t2, t3) and a2 == pytest.approx(a3) and np.allclose(b2, b3)
    with pytest.raises(ValueError):
        m.reparam(THETAS, 1.0, B5, -1.0, 0.0)


def test_marginal_distribution_is_invariant_when_prior_moves_with_the_scale():
    # theta ~ N(mu, s^2)에서 (alpha, beta)는, theta ~ N(0,1)에서 (alpha s, (beta - mu)/s)와 같은 Y 분포를 낸다.
    # 즉 평균(관대함)과 퍼짐은 N(0,1) 사전으로 고정하면 임계값과 변별도에 흡수된다.
    mu, s, al = 0.8, 1.7, 0.9
    p1 = m.marginal_category_probs(al, B5, prior_mean=mu, prior_sd=s)
    p2 = m.marginal_category_probs(al * s, (np.array(B5) - mu) / s)
    assert np.allclose(p1, p2, atol=1e-9)


# ---------------------------------------------------------------- 5. 주변 신뢰도 (식 4)
@pytest.mark.parametrize("alphas,betas", [([1.0], [B5]), ([1.5, 0.8], [B3, B5]), ([1.0] * 3, [B3] * 3)])
def test_law_of_total_variance_splits_prior_variance(alphas, betas):
    rho, var_e, e_var, prior_var = m.marginal_reliability(alphas, betas)
    assert prior_var == pytest.approx(1.0, abs=1e-9)
    assert var_e + e_var == pytest.approx(prior_var, abs=1e-9)
    assert rho == pytest.approx(var_e / prior_var, abs=1e-9)  # N(0,1) 사전이면 rho = Var(E[theta|Y])
    assert 0 < rho < 1


def test_pattern_marginals_sum_to_one_and_posterior_means_average_to_zero():
    _, mg, mu, _ = m.pattern_posteriors([1.2, 0.9], [B3, B3])
    assert mg.sum() == pytest.approx(1.0)
    assert np.sum(mg * mu) == pytest.approx(0.0, abs=1e-12)


def test_reliability_increases_with_discrimination_and_with_more_variants():
    r = [m.marginal_reliability([a], [B5])[0] for a in (0.5, 1.0, 2.0, 4.0)]
    assert r == sorted(r)
    one = m.marginal_reliability([1.0], [B3])[0]
    three = m.marginal_reliability([1.0] * 3, [B3] * 3)[0]
    assert three > one


def test_reliability_goes_to_zero_without_discrimination_and_to_one_with_strong_discrimination():
    assert m.marginal_reliability([0.01], [B5])[0] < 1e-3
    assert m.marginal_reliability([30.0], [np.linspace(-1.5, 1.5, 4)])[0] > 0.3  # 범주 5개로는 1에 가지 못한다(구간 양자화 한계)


def test_reliability_of_rating_scale_grows_with_number_of_categories_at_fixed_alpha():
    # 같은 alpha와 같은 폭의 임계값에서 범주가 늘면 rho가 늘지만 포화한다
    r = [m.marginal_reliability([1.5], [np.linspace(-1.5, 1.5, K - 1)])[0] for K in (2, 3, 5, 7, 11)]
    assert r == sorted(r)
    assert r[-1] - r[-2] < r[1] - r[0]


def test_van_trees_bound_holds_and_caps_reliability():
    for al, bl in [([1.0], [B5]), ([2.0, 0.6], [B3, B5]), ([0.7] * 3, [B3] * 3)]:
        rho, _, e_var, _ = m.marginal_reliability(al, bl)
        bound, ibar = m.van_trees_bound(al, bl)
        assert e_var >= bound - 1e-12
        assert rho <= ibar / (1 + ibar) + 1e-12


# ---------------------------------------------------------------- 6. 변형이 하나일 때의 식별 능선
def _ridge(alpha_list):
    tgt = m.marginal_category_probs(1.0, [-1.0, 0.0, 1.0])
    return tgt, [(a, m.match_betas(a, tgt)) for a in alpha_list]


def test_single_variant_alpha_beta_ridge_has_identical_data_distribution():
    tgt, fam = _ridge([0.5, 2.0, 4.0])
    for a, b in fam:
        assert np.allclose(m.marginal_category_probs(a, b), tgt, atol=2e-6)


def test_reliability_varies_along_the_ridge_while_the_data_distribution_is_fixed():
    _, fam = _ridge([0.5, 1.0, 2.0, 4.0])
    rhos = [m.marginal_reliability([a], [b])[0] for a, b in fam]
    assert rhos == sorted(rhos)
    assert rhos[0] < 0.1 and rhos[-1] > 0.65  # 같은 자료분포에서 0.07 .. 0.69


def test_theta_range_of_posterior_means_also_moves_along_the_ridge():
    _, fam = _ridge([0.5, 1.0, 2.0, 4.0])
    rng = [m.posterior_mean_by_rating(a, b)[-1] - m.posterior_mean_by_rating(a, b)[0] for a, b in fam]
    assert rng == sorted(rng) and rng[-1] / rng[0] > 3


def test_two_variants_break_the_ridge():
    # 같은 두 변형이 theta를 공유하면 쌍 분포가 alpha에 의존한다: 두 변형의 상관(점수 곱의 기대)이 다르다
    def pair_cov(a, b):
        _, mg, mu, _ = m.pattern_posteriors([a, a], [b, b])
        pats = np.array(m.pattern_posteriors([a, a], [b, b])[0])
        mean = np.sum(mg * pats[:, 0])
        return np.sum(mg * pats[:, 0] * pats[:, 1]) - mean**2

    _, fam = _ridge([0.5, 2.0])
    assert abs(pair_cov(*fam[0]) - pair_cov(*fam[1])) > 0.05


def test_single_variant_reliability_is_capped_by_the_quantizer_ceiling():
    # 이진: 2/pi, 3점(+-0.612): 약 0.810, 5점(+-0.382, +-1.224): 약 0.920
    assert m.quantizer_ceiling([0.0]) == pytest.approx(2 / math.pi)
    assert m.quantizer_ceiling([-0.6120, 0.6120]) == pytest.approx(0.8098, abs=1e-3)
    assert m.quantizer_ceiling([-1.2244, -0.3823, 0.3823, 1.2244]) == pytest.approx(0.9200, abs=1e-3)
    for a in (1.0, 3.0, 10.0, 60.0):
        assert m.marginal_reliability([a], [[0.0]])[0] < 2 / math.pi
    assert m.marginal_reliability([60.0], [[0.0]])[0] == pytest.approx(2 / math.pi, abs=1e-3)  # alpha가 크면 상한에 붙는다
    for a in (1.0, 3.0):  # 어떤 임계값에서도 상한 아래
        for b in ([-0.9, 0.2], [-0.612, 0.612], [0.1, 1.4]):
            assert m.marginal_reliability([a], [b])[0] < m.quantizer_ceiling(b)


def test_table1_groundedness_rho_exceeds_the_binary_single_variant_ceiling_in_all_seven_cells():
    # TopicalChat Groundedness는 이진(0-1)이다. 변형이 하나인 GRM에서는 rho <= 2/pi = 0.637인데 표 1은 0.70-0.73
    rho = [c[1] for c in TABLES["T1_CV_rho"]["TopicalChat|Groundedness"].values()]
    assert min(rho) > 2 / math.pi and len(rho) == 7


# ---------------------------------------------------------------- 7. CV (식 2, 3)
TH8 = np.arange(8.0)
Y_A = np.array([1, 1, 1, 1, 2, 2, 2, 2])
Y_B = np.array([1, 1, 2, 2, 3, 3, 3, 3])


def test_v_bar_hand_values():
    assert m.v_bar(TH8, Y_A) == pytest.approx(5 / 3)
    assert m.v_bar(TH8, Y_B) == pytest.approx((0.5 + 0.5 + 5 / 3) / 3)


def test_cv_hand_value():
    a, b = 5 / 3, (1 + 5 / 3) / 3
    expected = (abs(a - b) / math.sqrt(2)) / ((a + b) / 2)
    assert m.cv_across_variants(TH8, [Y_A, Y_B]) == pytest.approx(expected)


@pytest.mark.parametrize("scale,shift", [(3.0, 0.0), (0.2, 5.0), (7.0, -4.0)])
def test_cv_invariant_to_affine_change_of_theta_while_vbar_scales_by_square(scale, shift):
    th2 = scale * TH8 + shift
    assert m.cv_across_variants(th2, [Y_A, Y_B]) == pytest.approx(m.cv_across_variants(TH8, [Y_A, Y_B]))
    assert m.v_bar(th2, Y_B) == pytest.approx(scale**2 * m.v_bar(TH8, Y_B))


def test_cv_is_zero_when_all_variants_partition_alike():
    assert m.cv_across_variants(TH8, [Y_A, Y_A, Y_A]) == pytest.approx(0.0)


def test_singleton_rating_groups_are_skipped():
    y = np.array([1, 2, 2, 2, 2, 2, 2, 2])
    assert m.v_bar(TH8, y) == pytest.approx(np.var(TH8[1:], ddof=1))


def test_printed_equation_2_denominator_differs_from_mean_only_when_group_counts_differ():
    # 식 (2)에 인쇄된 1/(|K_p|-1)은 평균이 아니라 합 / (|K_p|-1)이다. 변형마다 점수값 수가 같으면 CV는 같다.
    Y_C = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    Y_D = np.array([1, 1, 1, 2, 2, 2, 3, 3])
    same = [m.cv_across_variants(TH8, [Y_A, Y_C], denom=d) for d in ("count", "count-1")]
    assert same[0] == pytest.approx(same[1])
    diff = [m.cv_across_variants(TH8, [Y_A, Y_D], denom=d) for d in ("count", "count-1")]
    assert abs(diff[0] - diff[1]) > 0.1


def test_sample_cv_of_four_prompts_is_bounded_by_two():
    assert m.max_sample_cv(4) == 2.0
    # 값 하나가 전부를 차지하면 ddof=1 표본 CV = sqrt(n)
    v = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.std(v, ddof=1) / np.mean(v) == pytest.approx(2.0)
    # 논문 표 1의 CV 최댓값 1.32는 이 상한의 66%
    assert max(c[0] for row in TABLES["T1_CV_rho"].values() for c in row.values()) / 2.0 == pytest.approx(0.66)


def test_chebyshev_reading_of_cv_below_0_1():
    # 논문 각주 1: CV < 0.1이면 평균 +-20% 안에 최소 75%. k = 0.2 / 0.1 = 2 -> 1 - 1/4. 모집단 문장이며 4개 표본에는 해당 없음
    assert m.chebyshev_within(0.1) == pytest.approx(0.75)
    assert m.chebyshev_within(0.3) == 0.0  # k < 1이면 보장 없음


# ---------------------------------------------------------------- 8. theta_range, theta_ratio (식 5, 6)
def test_theta_range_hand_value_and_ratio_one_for_identical_judges():
    th = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
    y = np.array([1, 1, 2, 2, 3, 3])
    assert m.theta_range(th, y) == pytest.approx(2.0 - (-1.5))
    assert m.theta_ratio(th, y, th, y) == pytest.approx(1.0)


def test_theta_ratio_invariant_under_common_affine_but_not_under_separate_scales():
    th = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0])
    y = np.array([1, 1, 2, 2, 3, 3])
    base = m.theta_ratio(th, y, th, y)
    assert m.theta_ratio(3 * th + 1, y, 3 * th + 1, y) == pytest.approx(base)
    assert m.theta_ratio(2 * th, y, th, y) == pytest.approx(2.0)  # 각자 따로 정규화되면 배율이 그대로 비로 샌다


def test_population_theta_range_depends_on_alpha_and_cutpoints_not_only_on_theta():
    # 같은 theta 모집단 N(0,1)에서도 도구(alpha, 임계값)가 다르면 식 (6)의 값이 다르다
    r_h = m.population_theta_range(1.5, B5)
    r_l = m.population_theta_range(3.0, B5)
    r_shift = m.population_theta_range(1.5, [-1.0, 0.0, 1.0, 2.0])
    assert r_l / r_h == pytest.approx(1.53, abs=0.01)
    assert r_shift != pytest.approx(r_h, abs=0.01)


def test_single_variant_theta_range_ratio_of_posterior_means_changes_with_alpha_alone():
    e_h = m.posterior_mean_by_rating(1.5, B5)
    e_l = m.posterior_mean_by_rating(3.0, B5)
    assert (e_l[-1] - e_l[0]) / (e_h[-1] - e_h[0]) == pytest.approx(1.55, abs=0.01)


# ---------------------------------------------------------------- 9. Wasserstein (식 7)
def test_wasserstein_hand_values():
    assert m.wasserstein_1d([0, 1], [0, 1]) == 0.0
    assert m.wasserstein_1d([0, 0], [3, 3]) == pytest.approx(3.0)
    assert m.wasserstein_1d([0, 1, 2], [1, 2, 3]) == pytest.approx(1.0)
    assert m.wasserstein_1d([0.0], [1.0, 3.0]) == pytest.approx(2.0)  # 표본 수가 다른 경우


def test_wasserstein_equals_mean_sorted_gap_for_equal_sizes():
    rng = np.arange(1, 12) ** 1.3
    x = np.sin(rng) * 2
    y = np.cos(rng) + 0.4
    assert m.wasserstein_1d(x, y) == pytest.approx(np.mean(np.abs(np.sort(x) - np.sort(y))))


def test_wasserstein_matches_scipy_when_available():
    sp = pytest.importorskip("scipy.stats")
    x, y = np.sin(np.arange(1, 30.0)), np.cos(np.arange(1, 22.0)) * 1.5
    assert m.wasserstein_1d(x, y) == pytest.approx(sp.wasserstein_distance(x, y))


def test_wasserstein_scales_with_a_and_ignores_common_shift_but_not_one_sided_shift():
    x, y = np.array([0.0, 1.0, 4.0]), np.array([0.5, 2.0, 2.5])
    w = m.wasserstein_1d(x, y)
    assert m.wasserstein_1d(3 * x, 3 * y) == pytest.approx(3 * w)
    assert m.wasserstein_1d(x + 5, y + 5) == pytest.approx(w)
    assert m.wasserstein_1d(x + 2, x) == pytest.approx(2.0)  # 한쪽만 평행이동: 거리 = |이동량|
    assert m.wasserstein_1d(x, y) == pytest.approx(m.wasserstein_1d(y, x))


# ---------------------------------------------------------------- 10. 부록 A.1 생성 이야기와 모수 수
def test_logistic_noise_variance_is_pi2_over_3alpha2():
    for a in (0.5, 1.0, 2.5):
        assert m.logistic_noise_variance(a) == pytest.approx(math.pi**2 / (3 * a**2), rel=1e-6)


def test_latent_continuous_story_reproduces_the_grm_cumulative_probability():
    # P(Z >= beta) = P(eps >= beta - theta) = 식 (11) = 식 (1)
    a, th, beta = 1.7, 0.4, 1.1
    assert m.logistic_survival(beta - th, a) == pytest.approx(float(m.cumulative_probs(th, a, [beta])[1]))
    # 밀도를 beta - theta부터 수치 적분해도 같다
    t = np.linspace(beta - th, 40.0, 400001)
    f = a * np.exp(-a * t) / (1 + np.exp(-a * t)) ** 2
    num = np.sum((f[1:] + f[:-1]) * np.diff(t)) / 2
    assert num == pytest.approx(m.logistic_survival(beta - th, a), rel=1e-6)


def test_parameter_counts_match_appendix_and_code_formula():
    K, D = 5, 1000
    for P in (1, 2, 4):
        n_params, n_obs = m.param_counts(D, P, K)
        assert n_params == D + P * K  # 공식 코드의 n_id + n_prompt * K
        assert n_obs == P * D
    assert m.param_counts(D, 1, K)[1] < m.param_counts(D, 1, K)[0]  # 변형 1개: 관측이 모수보다 적다
    assert m.param_counts(D, 2, K)[1] > m.param_counts(D, 2, K)[0]  # 변형 2개부터 모수 수만으로는 과결정


# ---------------------------------------------------------------- 11. 논문 표 점검 (tables.json)
def test_table1_highlight_count_and_no_judge_passes_every_criterion():
    t1 = TABLES["T1_CV_rho"]
    judges = list(next(iter(t1.values())))
    ok = {j: [(t1[c][j][0] <= 0.10 and t1[c][j][1] >= 0.70) for c in t1] for j in judges}
    assert sum(sum(v) for v in ok.values()) == 15  # 140칸 중 15칸
    assert all(not all(v) for v in ok.values())  # 논문 5.3절 "no free lunch"


def test_summeval_marginal_reliability_range_excludes_consistency_criterion():
    t1 = TABLES["T1_CV_rho"]
    allr = [c[1] for k, row in t1.items() if k.startswith("SummEval") for c in row.values()]
    nocons = [c[1] for k, row in t1.items() if k.startswith("SummEval") and "Consistency" not in k for c in row.values()]
    assert min(nocons) == 0.81 and max(nocons) == 0.94  # 5.2절 "0.81-0.94"
    assert min(allr) == 0.55  # Consistency 기준을 넣으면 0.55까지


def test_marginal_reliability_is_not_related_to_human_correlation_in_vision_rows():
    t1, t8 = TABLES["T1_CV_rho"], TABLES["T8_pearson"]
    vis = [k for k in t1 if k.startswith("VIEScore")]
    rho = [t1[k][j][1] for k in vis for j in t1[k]]
    r = [t8[k][j] for k in vis for j in t8[k]]
    assert min(rho) >= 0.80 and max(abs(x) for x in r) <= 0.25  # rho 0.80-0.96인데 사람과의 Pearson은 +-0.25 안


def _t10_pair(k, j):
    c = TABLES["T10_bootstrap"][k][j]
    return c["CV"], c["rho"]


def test_table1_and_table10_disagree_in_three_places_and_otherwise_match_to_rounding():
    t1 = TABLES["T1_CV_rho"]
    swap_gpt = {"GPT-4o": "GPT-4o-mini", "GPT-4o-mini": "GPT-4o"}
    swap_llama = {"Llama-4-m": "Llama-4-s", "Llama-4-s": "Llama-4-m"}
    swap_row = {"VIEScore|CIG-SC": "VIEScore|CIG-PQ", "VIEScore|CIG-PQ": "VIEScore|CIG-SC"}
    raw_bad, fixed_bad = [], []
    for k in t1:
        for j in t1[k]:
            a = t1[k][j]
            raw = _t10_pair(k, j)
            if max(abs(a[0] - raw[0]), abs(a[1] - raw[1])) > 0.011:
                raw_bad.append((k, j))
            # 가설: (a) TopicalChat은 GPT-4o와 mini, Llama-4-m과 Llama-4-s 열이 뒤바뀜, (b) CIG-SC와 CIG-PQ 행이 뒤바뀜,
            #       (c) MIE 두 행은 GPT-4o와 mini 열이 뒤바뀜. 이렇게 맞추면 남는 차이는 반올림(0.011 이하)뿐이다
            kk, jj = k, j
            if k.startswith("TopicalChat"):
                jj = swap_gpt.get(jj, swap_llama.get(jj, jj))
            if k in swap_row:
                kk = swap_row[k]
            if k in ("VIEScore|MIE-SC", "VIEScore|MIE-PQ"):
                jj = swap_gpt.get(jj, jj)
            fx = _t10_pair(kk, jj)
            if max(abs(a[0] - fx[0]), abs(a[1] - fx[1])) > 0.011:
                fixed_bad.append((k, j))
    assert len(raw_bad) == 38  # 140칸 중 38칸(TopicalChat 20 + CIG 14 + MIE 4)이 두 표에서 다르다
    assert fixed_bad == []


def test_table1_cig_rows_are_swapped_relative_to_table10():
    t1, t10 = TABLES["T1_CV_rho"], TABLES["T10_bootstrap"]
    for j in t1["VIEScore|CIG-SC"]:
        assert tuple(t1["VIEScore|CIG-SC"][j]) == (t10["VIEScore|CIG-PQ"][j]["CV"], t10["VIEScore|CIG-PQ"][j]["rho"])
        assert tuple(t1["VIEScore|CIG-PQ"][j]) == (t10["VIEScore|CIG-SC"][j]["CV"], t10["VIEScore|CIG-SC"][j]["rho"])


def test_kruskal_wallis_statistic_is_near_its_maximum_for_fully_separated_bootstrap_replicates():
    # 7개 모델 x 부트스트랩 1000개 = N 7000. 완전 분리일 때 H의 값을 직접 계산해 표 11과 비교한다
    n, g = 1000, 7
    N = n * g
    ranks = [np.arange(i * n + 1, (i + 1) * n + 1).sum() for i in range(g)]
    h_max = 12 / (N * (N + 1)) * sum(r**2 / n for r in ranks) - 3 * (N + 1)
    hs = [v for row in TABLES["T11_KW_H"].values() for v in row.values()]
    assert max(hs) < h_max and min(hs) / h_max > 0.5 and np.median(hs) / h_max > 0.65


def test_bootstrap_standard_errors_of_rho_are_below_one_thousandth_for_nearly_all_cells():
    se = [c["rho_se"] for row in TABLES["T10_bootstrap"].values() for c in row.values()]
    assert max(se) <= 0.0013 and np.median(se) <= 0.0003  # 문항 수백-수천 개에서 비율 통계의 표집 SE로는 지나치게 작다


def test_topicalchat_three_criteria_text_range_is_contradicted_by_table1():
    # 5.2절: "Naturalness, Coherence, Engagingness achieve moderate-to-high reliability (0.70-0.87)"
    t1 = TABLES["T1_CV_rho"]
    rho = [c[1] for k, row in t1.items() if k.split("|")[0] == "TopicalChat" and k.split("|")[1] in ("Naturalness", "Coherence", "Engagingness") for c in row.values()]
    assert min(rho) == 0.57 and max(rho) == 0.87
    assert sum(r < 0.70 for r in rho) == 1


def test_one_qualifying_cell_is_not_bold_in_printed_table1():
    # 기준(CV <= 0.10, rho >= 0.70)을 만족하는 칸은 15개다. 인쇄본은 14개만 굵게 표시했고 Llama-4-s Consistency(0.07, 0.78)는 굵지 않다(그림 확인)
    t1 = TABLES["T1_CV_rho"]
    assert t1["SummEval|Consistency"]["Llama-4-s"] == [0.07, 0.78]


def test_table3_cot_does_not_lower_cv_beyond_the_detailed_prompt_and_likert5_raises_rho_everywhere():
    t3, t1 = TABLES["T3_ablation"], TABLES["T1_CV_rho"]
    judges = list(next(iter(t3.values())))
    det = [t3[f"detail|{c}"][j][0] for c in ("Understandability", "Naturalness", "Coherence", "Engagingness", "Groundedness") for j in judges]
    cot = [t3[f"detail_cot|{c}"][j][0] for c in ("Understandability", "Naturalness", "Coherence", "Engagingness", "Groundedness") for j in judges]
    assert np.mean(cot) > np.mean(det)  # 5.3절: "CoT yields further improvement" 이 평균으로는 반대
    assert sum(a < b for a, b in zip(cot, det)) == 12  # 35칸 중 12칸만 더 낮음
    l5 = [t3[f"likert5|{c}"][j][1] for c in ("Naturalness", "Coherence", "Engagingness") for j in judges]
    base = [t1[f"TopicalChat|{c}"][j][1] for c in ("Naturalness", "Coherence", "Engagingness") for j in judges]
    assert all(a > b for a, b in zip(l5, base))  # 21칸 모두 상승(범주 수 증가의 기계적 효과와 구별되지 않음)
