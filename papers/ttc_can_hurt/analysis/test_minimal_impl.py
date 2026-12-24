"""minimal_impl.py의 결정적 성질 확인. 학습, 난수, 몬테카를로 없음.

실행(저장소 루트):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  tools/memguard.sh 1024 .venv/bin/python -m pytest ttc_can_hurt/analysis -q
"""
import math
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import (  # noqa: E402
    best_of_n_accuracy, beam_cutoff, bias_exact, bias_gumbel_top1, bias_quantile, bias_sqrt2log, cantelli_bound,
    drop_probability, emax, k_retain_exact, k_retain_paper, k_top1_paper, n_top1_exact, n_top1_paper,
    order_stat_mean, order_stat_moment, order_stat_var, rho_k, top1_win_probability,
)

SQRT_PI = math.sqrt(math.pi)


# ---------------------------------------------------------------- 순서통계량 닫힌 식 (N=1, 2, 3, 4)
def test_single_normal_has_zero_mean_unit_var():
    assert order_stat_mean(1, 1) == 0.0
    assert order_stat_moment(1, 1, 2) == 1.0


def test_emax_n2_closed_form():
    assert emax(2) == pytest.approx(1 / SQRT_PI, abs=1e-12)


def test_emin_n2_closed_form():
    assert order_stat_mean(1, 2) == pytest.approx(-1 / SQRT_PI, abs=1e-12)


def test_emax_n3_closed_form():
    assert emax(3) == pytest.approx(3 / (2 * SQRT_PI), abs=1e-12)


def test_median_of_three_is_zero():
    assert order_stat_mean(2, 3) == pytest.approx(0.0, abs=1e-12)


def test_emax_n4_closed_form():
    assert emax(4) == pytest.approx(6 / math.pi ** 1.5 * math.atan(math.sqrt(2)), abs=1e-11)


def test_var_of_max_of_two_closed_form():
    assert order_stat_var(2, 2) == pytest.approx(1 - 1 / math.pi, abs=1e-11)


def test_published_leaderboard_values():
    # leaderboard_illusion/analysis/best_of_n_results.json 의 z(N)과 같은 값
    for m, z in {10: 1.5387527308351734, 50: 2.2490736293898506, 20: 1.8674750597983218}.items():
        assert emax(m) == pytest.approx(z, abs=1e-10)


# ---------------------------------------------------------------- 순서통계량 항등식
@pytest.mark.parametrize("m", range(2, 13))
def test_symmetry_of_order_statistics(m):
    for r in range(1, m + 1):
        assert order_stat_mean(r, m) == pytest.approx(-order_stat_mean(m - r + 1, m), abs=1e-10)


@pytest.mark.parametrize("m", range(2, 13))
def test_sum_of_means_zero_and_second_moments_sum_to_m(m):
    assert sum(order_stat_mean(r, m) for r in range(1, m + 1)) == pytest.approx(0.0, abs=1e-9)
    assert sum(order_stat_moment(r, m, 2) for r in range(1, m + 1)) == pytest.approx(m, abs=1e-8)


@pytest.mark.parametrize("m", range(2, 11))
def test_recurrence_relation(m):
    # (m - r) E[X_{r:m}] + r E[X_{r+1:m}] = m E[X_{r:m-1}]  (r = 1..m-1)
    for r in range(1, m):
        lhs = (m - r) * order_stat_mean(r, m) + r * order_stat_mean(r + 1, m)
        assert lhs == pytest.approx(m * order_stat_mean(r, m - 1), abs=1e-9)


def test_order_statistic_domain_errors():
    with pytest.raises(ValueError):
        order_stat_mean(0, 5)
    with pytest.raises(ValueError):
        bias_exact(6, 5)


def test_emax_increasing_and_concave():
    z = [emax(m) for m in range(1, 61)]
    d = np.diff(z)
    assert (d > 0).all()
    assert (np.diff(d) < 0).all()


@pytest.mark.parametrize("m", [3, 7, 15, 40])
def test_bias_decreases_in_b(m):
    vals = [bias_exact(b, m) for b in range(1, m + 1)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


@pytest.mark.parametrize("m", [1, 3, 5, 9, 15])
def test_median_bias_zero_for_odd_m(m):
    assert bias_exact((m + 1) // 2, m) == pytest.approx(0.0, abs=1e-10)


def test_bias_scales_linearly_with_sigma():
    assert bias_exact(3, 15, sigma=2.5) == pytest.approx(2.5 * bias_exact(3, 15), rel=1e-12)


def test_order_stat_variance_at_most_one():
    for m in range(1, 13):
        for r in range(1, m + 1):
            assert order_stat_var(r, m) <= 1 + 1e-10


# ---------------------------------------------------------------- 논문 예제 수치 (4.5절, 표 4)
def test_paper_B1_at_n16():
    assert round(bias_exact(1, 15), 2) == 1.74


def test_paper_B4_at_n16():
    assert round(bias_exact(4, 15), 2) == 0.71


def test_paper_quantile_approx_at_k4():
    assert round(bias_quantile(4, 15), 2) == 0.67
    assert round(float(stats.norm.ppf(0.75)), 2) == 0.67


def test_paper_59_percent_reduction():
    assert round(100 * (1 - bias_exact(4, 15) / bias_exact(1, 15))) == 59


@pytest.mark.parametrize("k,paper", [(3, 1.60), (4, 2.07), (5, 2.46)])
def test_paper_table4_gaussian_rho_within_one_and_a_half_percent(k, paper):
    assert rho_k(k, 16) == pytest.approx(paper, rel=0.015)
    assert rho_k(k, 16) > paper  # 논문 값은 모두 정확한 값보다 약간 작다(0.7-1.0%)


def test_rho_of_uniform_is_k_minus_one():
    uni = stats.uniform.ppf
    for k in (2, 3, 4, 5):
        assert rho_k(k, 16, uni) == pytest.approx(k - 1, abs=1e-9)


def test_rho_two_is_one_and_increasing():
    assert rho_k(2, 16) == pytest.approx(1.0, abs=1e-12)
    r = [rho_k(k, 16) for k in range(2, 9)]
    assert all(a < b for a, b in zip(r, r[1:]))


def test_rho_depends_on_distribution_family():
    # 순위 간격비는 분포족에 따라 크게 달라 정규성의 검정력은 제한적: 로지스틱 -8%, 라플라스 -12%
    g, lg, lp = rho_k(4, 16), rho_k(4, 16, stats.logistic.ppf), rho_k(4, 16, stats.laplace.ppf)
    assert lg < g and lp < lg
    assert lg / g - 1 == pytest.approx(-0.078, abs=0.01)


def test_rho_is_location_and_scale_free():
    a = rho_k(4, 16)
    b = rho_k(4, 16, lambda u: 5.0 + 3.0 * stats.norm.ppf(u))
    assert a == pytest.approx(b, rel=1e-10)


# ---------------------------------------------------------------- 극값 근사의 정확도 (식 5, 8, 부록 B)
def test_sqrt2log_overestimates_everywhere():
    for m in (2, 3, 5, 10, 15, 50, 100, 1000, 10 ** 4):
        assert bias_sqrt2log(m) > emax(m)


def test_sqrt2log_relative_error_decreases_with_m_but_slowly():
    ms = [2, 3, 5, 10, 15, 50, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6]
    err = [bias_sqrt2log(m) / emax(m) - 1 for m in ms]
    assert all(a > b for a, b in zip(err, err[1:]))
    assert err[0] > 1.0      # m=2에서 109% 과대
    assert err[ms.index(15)] == pytest.approx(0.34, abs=0.01)
    assert err[-1] > 0.08    # m=10^6에서도 8% 넘게 과대


def test_gumbel_error_small_and_decreasing_from_m5():
    ms = [5, 10, 15, 50, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6]
    err = [abs(bias_gumbel_top1(m) / emax(m) - 1) for m in ms]
    assert all(a > b for a, b in zip(err[1:], err[2:]))  # m=10 이후 단조 감소
    assert max(err) < 0.026
    assert err[-1] < 0.0011


def test_quantile_approximation_underestimates_and_converges():
    ms = [2, 3, 5, 10, 15, 100, 1000, 10 ** 5]
    err = [bias_quantile(1, m) / emax(m) - 1 for m in ms]
    assert all(e < 0 for e in err)
    assert all(abs(a) > abs(b) for a, b in zip(err, err[1:]))


def test_quantile_approximation_for_beam_cutoff():
    ratios = [bias_quantile(k, k * k - 1) / beam_cutoff(k) for k in (3, 4, 5, 6, 8, 10, 16, 32)]
    assert all(r < 1 for r in ratios)
    assert all(a < b for a, b in zip(ratios, ratios[1:]))
    assert ratios[1] == pytest.approx(0.9435, abs=2e-4)  # k=4: 0.67 / 0.71


def test_beam_cutoff_zero_at_k2_by_symmetry():
    assert beam_cutoff(2) == pytest.approx(0.0, abs=1e-12)


def test_beam_cutoff_increasing_in_k():
    v = [beam_cutoff(k) for k in range(2, 31)]
    assert all(a < b for a, b in zip(v, v[1:]))


def test_beam_cutoff_grows_slower_than_top1_bias_at_same_pool():
    for k in (2, 3, 4, 8, 16):
        assert beam_cutoff(k) < bias_exact(1, k * k - 1)


# ---------------------------------------------------------------- 임계값 (식 8, 9, 11)
@pytest.mark.parametrize("d", [0.3, 0.8, 1.0, 1.74, 2.5, 3.0])
def test_n_top1_exact_matches_definition(d):
    n = n_top1_exact(d)
    assert bias_exact(1, n - 1) < d <= bias_exact(1, n)


def test_eq8_underestimates_exact_threshold_from_delta_1_and_gap_grows():
    ds = [1.0, 1.5, 2.0, 2.327, 3.0]
    ratio = [n_top1_exact(d) / n_top1_paper(d) for d in ds]
    assert all(r > 1 for r in ratio)
    assert all(a < b for a, b in zip(ratio, ratio[1:]))
    assert ratio[-1] == pytest.approx(4.9, abs=0.1)


def test_paper_v2_snr_233_is_stricter_than_exact_for_n16():
    d = math.sqrt(2 * math.log(15))
    assert d == pytest.approx(2.327, abs=1e-3)
    assert bias_exact(1, 15) < d - 0.5  # 정확한 문턱은 1.74


def test_k_top1_is_sqrt_of_n_top1_approx():
    for d in (1.0, 2.0, 3.0):
        assert k_top1_paper(d) ** 2 == pytest.approx(math.exp(d * d / 2), rel=1e-12)
        assert n_top1_paper(d) == pytest.approx(1 + k_top1_paper(d) ** 2, rel=1e-12)


@pytest.mark.parametrize("d,k", [(0.5, 3), (1.0, 6), (1.5, 14), (1.74, 24), (2.0, 43)])
def test_k_retain_exact_values(d, k):
    assert k_retain_exact(d) == k


def test_k_retain_eq11_close_to_exact_and_not_below():
    for d in (0.5, 1.0, 1.5, 2.0):
        e, a = k_retain_exact(d), k_retain_paper(d)
        assert a >= e and a / e < 1.1


def test_k_retain_is_at_least_two_for_any_positive_gap():
    assert k_retain_exact(0.01) == 2   # B_2 = 0 < Δ: 정의상 k̂_retain >= 2
    assert k_retain_exact(0.0) == 1


def test_retention_threshold_far_above_top1_threshold():
    for d in (1.0, 1.5, 2.0):
        assert k_retain_exact(d) > n_top1_exact(d)  # 유지(k)는 pool n=k^2이 아니라 선택의 n보다도 큼


# ---------------------------------------------------------------- 탈락 확률 (식 7과 정확값)
@pytest.mark.parametrize("b,m", [(1, 3), (2, 3), (4, 15), (3, 8), (1, 63), (8, 63)])
def test_drop_at_zero_gap_is_exact_rational(b, m):
    # Δ = 0 이면 m+1개가 iid라서 정답의 순위는 균등: 탈락 = (m+1-b)/(m+1)
    assert drop_probability(b, m, 0.0) == pytest.approx((m + 1 - b) / (m + 1), abs=1e-10)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0, 2.0, 3.0])
def test_drop_n2_closed_form(d):
    assert drop_probability(1, 1, d) == pytest.approx(stats.norm.cdf(-d / math.sqrt(2)), abs=1e-11)


def test_win_probability_complements_drop():
    for n in (2, 5, 16):
        for d in (0.5, 1.5):
            assert top1_win_probability(n, d) + drop_probability(1, n - 1, d) == pytest.approx(1.0, abs=1e-11)


def test_drop_monotone_in_gap_pool_and_retention():
    ds = [0.0, 0.5, 1.0, 2.0, 3.0]
    assert all(drop_probability(4, 15, a) > drop_probability(4, 15, b) for a, b in zip(ds, ds[1:]))
    assert all(drop_probability(1, m, 1.5) < drop_probability(1, m + 5, 1.5) for m in (1, 5, 15))
    assert all(drop_probability(b, 15, 1.5) > drop_probability(b + 1, 15, 1.5) for b in (1, 3, 6))


@pytest.mark.parametrize("b,m", [(1, 3), (1, 15), (1, 63), (2, 3), (3, 8), (4, 15), (6, 35), (8, 63)])
def test_drop_probability_at_mean_gap_is_about_half(b, m):
    # Δ_eff = 0 (Δ = B_b)는 "기댓값으로 유지"인데 실제 탈락 확률은 약 50%
    assert drop_probability(b, m, bias_exact(b, m)) == pytest.approx(0.5, abs=0.005)


@pytest.mark.parametrize("b,m", [(1, 3), (1, 15), (1, 63), (2, 3), (3, 8), (4, 15), (8, 63)])
def test_cantelli_bound_is_valid_but_loose(b, m):
    B = bias_exact(b, m)
    for d in (B + 0.2, B + 0.7, B + 1.5, B + 2.5):
        bound, exact = cantelli_bound(d - B), drop_probability(b, m, d)
        assert exact <= bound + 1e-12
        assert bound >= 2 * exact or bound > 0.9  # 느슨함: 적어도 정확값의 2배이거나 거의 무의미


def test_cantelli_is_vacuous_at_zero_effective_gap():
    assert cantelli_bound(0.0) == 1.0
    assert cantelli_bound(-0.3) == 1.0


def test_cantelli_closed_value():
    assert cantelli_bound(2.0, 1.0) == pytest.approx(1 / 3)
    assert cantelli_bound(math.sqrt(2) * 3, 3.0) == pytest.approx(0.5)


# ---------------------------------------------------------------- 끝-과제 수준 (우리 추가): best-of-N 정확도
def test_best_of_one_equals_p():
    assert best_of_n_accuracy(1, 0.3, 2.0, 1.0, 0.0, 1.5) == pytest.approx(0.3, abs=1e-10)


@pytest.mark.parametrize("p,gap", [(0.3, 0.5), (0.3, 2.0), (0.05, 1.0), (0.7, 1.0)])
def test_best_of_two_closed_form(p, gap):
    sd_c, sd_w = 1.0, 1.7
    pairwise = stats.norm.cdf(gap / math.hypot(sd_c, sd_w))
    expected = p * p + 2 * p * (1 - p) * pairwise
    assert best_of_n_accuracy(2, p, gap, sd_c, 0.0, sd_w) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("p,gap", [(0.3, 0.5), (0.3, 2.0), (0.05, 1.0), (0.7, 0.3), (0.02, 3.0)])
def test_equal_sd_accuracy_nondecreasing_in_N(p, gap):
    # 두 부류의 표준편차가 같으면 우도비가 단조라서 N을 늘려도 정확도가 줄지 않는다
    v = [best_of_n_accuracy(N, p, gap, 1.0, 0.0, 1.0) for N in (1, 2, 3, 4, 8, 16, 32, 64, 256, 1024)]
    assert all(b >= a - 1e-12 for a, b in zip(v, v[1:]))


def test_equal_sd_accuracy_approaches_one_with_positive_gap():
    assert best_of_n_accuracy(4096, 0.3, 2.0, 1.0, 0.0, 1.0) > 0.999


def test_wider_wrong_class_gives_interior_peak():
    # 오답 점수가 더 퍼져 있으면(오답 sd 2) N=8 근처에서 정점 후 하락
    v = {N: best_of_n_accuracy(N, 0.3, 2.0, 1.0, 0.0, 2.0) for N in (1, 4, 8, 16, 64, 1024)}
    assert v[8] > v[1] and v[8] > v[1024]
    assert v[1024] < v[1]
    assert v[8] == pytest.approx(0.5333, abs=1e-3)


def test_target_conditioned_win_probability_strictly_decreasing_in_pool():
    # 논문의 정답-이미-풀에-있다 조건: 정답 하나의 1등 확률은 풀이 커질수록 항상 감소
    for d in (1.0, 2.0, 3.0):
        v = [top1_win_probability(n, d) for n in (1, 2, 4, 16, 64, 256)]
        assert v[0] == pytest.approx(1.0)
        assert all(a > b for a, b in zip(v, v[1:]))


# ---------------------------------------------------------------- 논문 표 산술 (Anthology 판)
T1 = {"Qwen": [71.3, 71.1, 71.2, 71.4], "Llama": [59.7, 58.4, 58.5, 54.3], "Mistral": [42.4, 42.0, 41.0, 38.5]}
T2 = {"Qwen": [71.7, 73.8, 73.9, 75.1], "Llama": [59.2, 63.4, 64.7, 65.4], "Mistral": [42.3, 50.8, 47.9, 51.2]}
G_PPL = np.array([0.3, 3.1, -5.2, -1.3, -3.0, -2.5, 1.7, 0.7, 6.2, 2.7])
G_PRM = np.array([8.1, 7.8, 9.7, 7.5, 10.8, 3.6, 8.2, 15.6, 9.7, 7.7])


def test_table1_and_2_gain_columns():
    assert [round(T1[m][3] - T1[m][0], 1) for m in T1] == [0.1, -5.4, -3.9]
    assert [round(T2[m][3] - T2[m][0], 1) for m in T2] == [3.4, 6.2, 8.9]


def test_mistral_prm_dips_at_k3():
    assert T2["Mistral"][2] < T2["Mistral"][1]


def test_k1_entries_of_the_two_tables_differ_by_at_most_half_a_point():
    # k=1은 선택이 없어 같은 절차의 재실행이다: 표본 사이 잡음의 규모를 준다
    assert max(abs(T1[m][0] - T2[m][0]) for m in T1) <= 0.5


def test_table3_per_domain_range_text():
    assert G_PRM.min() == 3.6 and G_PRM.max() == 15.6 and (G_PRM > 0).all()
    assert G_PPL.min() == -5.2 and G_PPL.max() == 6.2
    assert int((G_PPL > 0).sum()) == 6  # 본문 "flat or negative in most"와 다름


def test_table3_means_disagree_with_tables_1_2_under_equal_weights():
    gain_prm = np.mean([T2[m][3] - T2[m][0] for m in T2])
    gain_ppl = np.mean([T1[m][3] - T1[m][0] for m in T1])
    assert gain_prm == pytest.approx(6.17, abs=0.01) and G_PRM.mean() == pytest.approx(8.87, abs=1e-9)
    assert gain_ppl == pytest.approx(-3.07, abs=0.01) and G_PPL.mean() == pytest.approx(0.27, abs=1e-9)
    assert G_PRM.mean() - gain_prm > 2.5 and G_PPL.mean() - gain_ppl > 3.0


def test_table3_weights_needed_to_reconcile_are_concentrated():
    from scipy import optimize
    A = np.vstack([G_PRM, G_PPL, np.ones(10)])
    c = np.r_[np.zeros(10), 1.0]
    r = optimize.linprog(c, A_ub=np.hstack([np.eye(10), -np.ones((10, 1))]), b_ub=np.zeros(10),
                         A_eq=np.hstack([A, np.zeros((3, 1))]), b_eq=[6.1667, -3.0667, 1.0],
                         bounds=[(0, 1)] * 11, method="highs")
    assert r.success and r.x[10] > 0.4  # 한 과목에 40% 넘는 가중이 있어야 두 표가 같아진다(균등은 10%)


def test_table5_cells_are_integer_counts_of_150_or_50():
    plx = [38.0, 36.0, 50.7, 47.3, 38.7, 39.3, 30.7, 28.0, 27.3, 34.0, 45.3, 48.7, 53.3, 50.0, 48.0]
    for x in plx:
        assert abs(x * 150 / 100 - round(x * 150 / 100)) < 0.06
    prm = [40.0, 34.0, 36.0, 44.0, 46.0, 56.0, 26.0, 30.0, 32.0]
    assert all(abs(x * 50 / 100 - round(x * 50 / 100)) < 1e-9 for x in prm)


def test_table5_cell_standard_error_about_seven_points_for_50_items():
    assert 100 * math.sqrt(0.4 * 0.6 / 50) == pytest.approx(6.9, abs=0.05)


def test_table5_llama_ppl_decline_arithmetic():
    assert round(50.7 - 39.3, 1) == 11.4


def test_table6_inversions_all_higher_reward():
    t6 = {"cf68a215": (-6.71, -2.84), "c1eacc33": (-4.65, -2.19), "5c9182fd": (-3.70, -2.53), "681201fd": (-4.49, -2.82)}
    assert all(b > a for a, b in t6.values())


def test_best_k_counts_binomial_null():
    # 네 폭이 대등하면 k=1이 최고일 확률 25%: ppl 10/30은 영가설과 양립, PRM 0/30은 아님
    assert stats.binom.sf(9, 30, 0.25) > 0.15
    assert stats.binom.cdf(0, 30, 0.25) < 1e-3
