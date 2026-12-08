"""minimal_impl.py의 결정적 성질 시험. 난수 시뮬레이션 없이 고정 배열과 정확 열거만 쓴다.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

import minimal_impl as m

HERE = Path(__file__).resolve().parent

# 손으로 만든 고정 배열 (시드 하나로 만든 값을 소수 둘째 자리로 고정)
Z6 = np.array([0.00, 0.30, -0.27, -0.89, -0.45, -0.99])  # 사람 점수 차이
G6 = np.array([0.55, 1.75, -0.06, -0.53, 0.62, 0.19])  # 지표 점수 차이(편향 +0.5 포함)

# 표본 크기가 조금 더 큰 고정 배열: 라벨 8개, 비라벨 12개
Z_L = np.array([1.2, 0.3, 0.9, -0.4, 0.8, 1.5, 0.1, 0.6])
G_L = np.array([1.0, 0.2, 1.1, -0.1, 0.7, 1.2, 0.4, 0.3])
G_U = np.array([0.5, -0.3, 0.9, 0.1, 0.8, 0.2, 1.1, -0.2, 0.6, 0.4, 0.0, 0.7])


# ---------------------------------------------------------------- 1. 상수 예측
def test_constant_prediction_equals_classical():
    g_l, g_u = np.full(Z_L.size, 0.7), np.full(G_U.size, 0.7)
    assert m.lam_hat(Z_L, g_l, g_u) == 0.0
    ci = m.ppi_ci(Z_L, g_l, g_u)
    base = m.classical_ci(Z_L)
    assert ci["estimate"] == pytest.approx(base["estimate"])
    assert ci["var"] == pytest.approx(base["var"])
    assert (ci["lo"], ci["hi"]) == pytest.approx((base["lo"], base["hi"]))
    # 상수 예측이면 어떤 고정 lam을 써도 점추정은 같다 (g_u 평균 = g_l 평균)
    for lam in (-2.0, 0.0, 0.5, 3.0):
        assert m.ppi_mean(Z_L, g_l, g_u, lam) == pytest.approx(Z_L.mean())


# ---------------------------------------------------------------- 2. lam 극한
def test_lambda_zero_is_human_only_and_one_is_rectified_auto():
    assert m.ppi_mean(Z_L, G_L, G_U, 0.0) == pytest.approx(Z_L.mean())
    one = m.ppi_mean(Z_L, G_L, G_U, 1.0)
    assert one == pytest.approx(G_U.mean() + np.mean(Z_L - G_L))
    # lam=1에서 비라벨 평균 + 보정항 (논문 식 4 아래 설명)
    ci0 = m.ppi_ci(Z_L, G_L, G_U, lam=0.0)
    assert ci0["var"] == pytest.approx(np.var(Z_L, ddof=1) / Z_L.size)  # lam=0의 분산 = 고전 분산


def test_variance_is_quadratic_in_lambda_with_min_at_lam_star():
    L, U, vz, vg, c = m._moments(Z_L, G_L, G_U)
    ls = m.lam_star(c, vg, L, U)
    v_star = m.ppi_var_formula(vz, vg, c, L, U, ls)
    for eps in (-0.3, -0.05, 0.05, 0.3):
        assert m.ppi_var_formula(vz, vg, c, L, U, ls + eps) > v_star
    assert v_star == pytest.approx(m.ppi_var_at_opt(vz, vg, c, L, U))
    assert v_star <= vz / L + 1e-15  # 사람만보다 나쁘지 않다(Prop. 2)
    # 이차식이라 lam* 양쪽 대칭
    assert m.ppi_var_formula(vz, vg, c, L, U, ls + 0.2) == pytest.approx(m.ppi_var_formula(vz, vg, c, L, U, ls - 0.2))


def test_alg3_variance_is_prop2_closed_form_at_lam_hat():
    ci = m.ppi_ci(Z_L, G_L, G_U)  # lam-hat, variance="alg3"
    L, U, vz, vg, c = m._moments(Z_L, G_L, G_U)
    assert ci["var"] == pytest.approx(m.ppi_var_at_opt(vz, vg, c, L, U))
    # 공식 코드의 CI 도우미(variance="split")는 라벨·비라벨의 Var[G]를 따로 추정해 값이 조금 다르다
    split = m.ppi_ci(Z_L, G_L, G_U, variance="split")
    assert split["var"] != pytest.approx(ci["var"], rel=1e-6)
    assert split["var"] == pytest.approx(ci["var"], rel=0.5)


# ---------------------------------------------------------------- 3. 완전한 예측
def test_perfect_prediction_gives_large_sample_limit():
    # 사람 점수가 비라벨에서도 알려져 있다고 가정하고 g = z로 둔다 (rho = 1)
    z_all = np.concatenate([Z_L, np.array([0.5, -0.3, 0.9, 0.1, 0.8, 0.2, 1.1, -0.2, 0.6, 0.4, 0.0, 0.7])])
    L, U = Z_L.size, z_all.size - Z_L.size
    g_l, g_u = z_all[:L], z_all[L:]
    # 모집단 모멘트에서 rho=1이면 lam* = U/(L+U), 분산 = sigma^2/(L+U) (라벨 L+U개짜리 고전 추정량)
    sig2 = 0.7
    assert m.lam_star(sig2, sig2, L, U) == pytest.approx(U / (L + U))
    assert m.ppi_var_at_opt(sig2, sig2, sig2, L, U) == pytest.approx(sig2 / (L + U))
    # 같은 lam이면 표본 값에서도 점추정은 정확히 L+U개의 풀링 평균 (모멘트와 무관한 항등식)
    assert m.ppi_mean(Z_L, g_l, g_u, U / (L + U)) == pytest.approx(z_all.mean())
    # rho=1이고 U가 매우 크면 분산은 0으로 간다 (고전 추정량의 라벨 L+U개 극한)
    assert m.ppi_var_at_opt(sig2, sig2, sig2, L, 10**9) == pytest.approx(0.0, abs=1e-8)


def test_negative_correlation_saves_as_much_as_positive():
    vz, vg = 1.3, 0.9
    cov = 0.6 * math.sqrt(vz * vg)
    a = m.ppi_var_at_opt(vz, vg, cov, 20, 80)
    b = m.ppi_var_at_opt(vz, vg, -cov, 20, 80)
    assert a == pytest.approx(b)  # PPSR가 부호를 버리는 이유 (§5.2)
    assert m.lam_star(-cov, vg, 20, 80) == pytest.approx(-m.lam_star(cov, vg, 20, 80))


def test_estimate_invariant_to_metric_shift():
    base = m.ppi_ci(Z_L, G_L, G_U)
    shifted = m.ppi_ci(Z_L, G_L + 5.0, G_U + 5.0)
    assert shifted["estimate"] == pytest.approx(base["estimate"])
    assert shifted["var"] == pytest.approx(base["var"])


# ---------------------------------------------------------------- 4. 분산 식 = 직접 계산 (정확 열거)
def _enumerate_iid(z, g, L, U, lam):
    """경험 분포에서 복원추출한 라벨 L개(쌍)와 비라벨 U개(g만)의 모든 조합에 대한 추정량 값."""
    n = z.size
    out = []
    for il in itertools.product(range(n), repeat=L):
        zl, gl = z[list(il)], g[list(il)]
        for iu in itertools.product(range(n), repeat=U):
            out.append(m.ppi_mean(zl, gl, g[list(iu)], lam))
    return np.array(out)


@pytest.mark.parametrize("lam", [0.0, 0.4, 1.0, -0.5])
def test_prop1_unbiased_and_variance_match_exact_enumeration(lam):
    L, U = 3, 2
    est = _enumerate_iid(Z6, G6, L, U, lam)  # 6^3 * 6^2 = 7776개
    vz, vg, c = np.var(Z6), np.var(G6), np.cov(Z6, G6, ddof=0)[0, 1]
    assert est.mean() == pytest.approx(Z6.mean(), abs=1e-12)  # 불편성: 편향 +0.5인 지표여도 같다
    assert est.var() == pytest.approx(m.ppi_var_formula(vz, vg, c, L, U, lam), rel=1e-10)


def test_prop2_optimum_matches_exact_enumeration():
    L, U = 3, 2
    vz, vg, c = np.var(Z6), np.var(G6), np.cov(Z6, G6, ddof=0)[0, 1]
    ls = m.lam_star(c, vg, L, U)
    est = _enumerate_iid(Z6, G6, L, U, ls)
    assert est.var() == pytest.approx(m.ppi_var_at_opt(vz, vg, c, L, U), rel=1e-10)
    assert est.var() < _enumerate_iid(Z6, G6, L, U, 0.0).var()


def test_finite_population_all_used_saving_is_rho_squared_not_scaled():
    """논문의 §6 재표집은 유한 모집단에서 비복원 추출한다. N = L+U를 모두 쓰면 정확 분산은
    (1 - L/N) S^2(z - lam' g)/L, lam' = lam N/U 이고, 최적에서 사람만 대비 분산비가 정확히 1 - rho^2 이다
    (iid 식의 1 - rho^2 U/(L+U)와 다르다)."""
    N, L = 8, 3
    U = N - L
    z, g = Z_L, G_L  # 8개
    lam = 0.45
    ests = np.array([m.ppi_mean(z[list(s)], g[list(s)], g[[i for i in range(N) if i not in s]], lam)
                     for s in itertools.combinations(range(N), L)])
    assert ests.mean() == pytest.approx(z.mean(), abs=1e-12)  # 비복원 정확 불편성
    lam_p = lam * N / U
    expect = (1 - L / N) * np.var(z - lam_p * g, ddof=1) / L
    assert ests.var() == pytest.approx(expect, rel=1e-10)
    # 최적 lam' = Cov/Var(g)에서 사람만(lam=0) 대비 비율 = 1 - rho^2
    lam_opt = np.cov(z, g, ddof=1)[0, 1] / np.var(g, ddof=1)
    human = (1 - L / N) * np.var(z, ddof=1) / L
    opt = (1 - L / N) * np.var(z - lam_opt * g, ddof=1) / L
    rho2 = np.corrcoef(z, g)[0, 1] ** 2
    assert opt / human == pytest.approx(1 - rho2)


# ---------------------------------------------------------------- 5. 짝지은/짝짓지 않은 비교
def test_paired_diff_is_ppi_of_differences():
    y1, y2 = Z_L + 0.5, Z_L - 0.3
    f1l, f2l = G_L + 0.2, G_L - 0.1
    f1u, f2u = G_U + 0.4, G_U - 0.2
    a = m.ppi_diff_paired(y1, y2, f1l, f2l, f1u, f2u)
    b = m.ppi_ci(y1 - y2, f1l - f2l, f1u - f2u)
    assert a == b


def test_unpaired_is_sum_of_two_systems_and_constant_prediction_reduces_to_welch_variance():
    rng_fixed = np.array([0.4, 1.1, -0.2, 0.9, 0.3, 0.7, 1.4, 0.0])
    y1, y2 = Z_L + 1.0, rng_fixed
    c1, c2 = np.full(8, 2.0), np.full(8, 3.0)
    u1, u2 = np.full(12, 2.0), np.full(10, 3.0)
    r = m.ppi_diff_unpaired(y1, c1, u1, y2, c2, u2)
    assert r["estimate"] == pytest.approx(y1.mean() - y2.mean())
    assert r["var"] == pytest.approx(np.var(y1, ddof=1) / 8 + np.var(y2, ddof=1) / 8)
    assert r["lam"] == (0.0, 0.0)


def test_prop4_gap_human_and_ppi_formulas():
    """Prop. 4: 사람만 사이의 차이 = 2Cov[Y1,Y2]/L, PPI 사이의 차이는 논문 식과 같다 (모집단 모멘트로 직접 계산)."""
    y1 = np.array([1.0, 2.0, 0.5, 1.7, 2.2, 0.9, 1.4, 1.1])
    y2 = np.array([0.8, 1.5, 0.9, 1.1, 1.9, 0.2, 1.6, 0.7])
    f1 = np.array([0.9, 1.7, 0.4, 1.2, 2.0, 0.7, 1.0, 1.3])
    f2 = np.array([0.5, 1.0, 0.8, 0.6, 1.4, 0.3, 1.1, 0.9])
    L, U = 5, 40
    v = lambda a: float(np.var(a))
    cv = lambda a, b: float(np.cov(a, b, ddof=0)[0, 1])
    # 사람만
    paired = m.var_human_paired(v(y1), v(y2), cv(y1, y2), L)
    unpaired = m.var_human_unpaired(v(y1), v(y2), L)
    assert unpaired - paired == pytest.approx(m.gap_unpaired_minus_paired_human(cv(y1, y2), L))
    # PPI
    pp = m.ppi_var_at_opt(v(y1 - y2), v(f1 - f2), cv(y1 - y2, f1 - f2), L, U)
    up = m.ppi_var_at_opt(v(y1), v(f1), cv(y1, f1), L, U) + m.ppi_var_at_opt(v(y2), v(f2), cv(y2, f2), L, U)
    corr = lambda a, b: np.corrcoef(a, b)[0, 1]
    paper = (1 / L) * (
        2 * cv(y1, y2)
        + U / (L + U) * (corr(y1 - y2, f1 - f2) ** 2 * v(y1 - y2) - corr(y1, f1) ** 2 * v(y1) - corr(y2, f2) ** 2 * v(y2))
    )
    assert up - pp == pytest.approx(paper)


# ---------------------------------------------------------------- 6. 절감 식 (Prop. 5)
@pytest.mark.parametrize("rho", [0.0, 0.3, -0.5, 0.9, 1.0])
@pytest.mark.parametrize("L,U", [(20, 800), (200, 800), (50, 50)])
def test_prop5_variance_reduction_and_equivalent_labels(rho, L, U):
    sig2 = 2.0
    vg = 1.7
    cov = rho * math.sqrt(sig2 * vg)
    v_h = sig2 / L
    v_p = m.ppi_var_at_opt(sig2, vg, cov, L, U)
    assert (v_h - v_p) / v_h == pytest.approx(m.saving_ratio(rho, L, U))
    leq = m.equivalent_human_n(L, rho, U)
    assert sig2 / leq == pytest.approx(v_p)  # L_eq개 사람 라벨의 분산 = PPI 분산
    assert (leq - L) / leq == pytest.approx(m.saving_ratio(rho, L, U))  # 절감 비율의 두 정의가 같다


def test_labels_needed_is_inverse_and_limits():
    n = 400
    for rho in (0.0, 0.4, 0.8, 0.95):
        for U in (100, 800, 5000):
            L = m.labels_needed(n, rho, U)
            assert m.equivalent_human_n(L, rho, U) == pytest.approx(n)
        assert m.labels_needed(n, rho, np.inf) == pytest.approx(n * (1 - rho**2))
    assert m.labels_needed(n, 0.0, 300) == pytest.approx(n)  # ρ=0이면 절감 없음
    assert m.labels_needed(n, 1.0, 300) == pytest.approx(n - 300)  # ρ=1이면 비라벨이 라벨을 U개 대신한다
    assert m.labels_needed(n, 1.0, 900) == pytest.approx(0.0, abs=1e-9)  # U가 충분히 크면 라벨 0개


def test_saving_is_bounded_by_rho_squared_and_grows_with_u():
    assert m.saving_ratio(0.6, 100, np.inf) == pytest.approx(0.36)
    assert m.saving_ratio(0.6, 100, 100) == pytest.approx(0.18)
    s = [m.saving_ratio(0.6, 100, u) for u in (10, 100, 1000, 100000)]
    assert s == sorted(s) and s[-1] < 0.36


# ---------------------------------------------------------------- 7. PPSR
def test_ppsr_basic_properties():
    Y = np.array([[1.0, 2.0, 0.5, 1.7, 2.2], [0.8, 1.5, 0.9, 1.1, 1.9], [0.1, 0.9, 0.7, 0.2, 1.0]])
    assert m.ppsr(Y, Y) == pytest.approx(1.0)
    assert m.ppsr(Y, -3.0 * Y + 5.0) == pytest.approx(1.0)  # 부호 무시(§5.2), 척도 무관
    rng = np.array([[0.3, 0.1, 0.9, 0.5, 0.2], [0.7, 0.2, 0.4, 0.8, 0.1], [0.5, 0.5, 0.3, 0.2, 0.9]])
    p = m.ppsr(Y, Y + rng)
    assert 0.0 <= p <= 1.0
    # 손 계산: 쌍마다 r^2의 평균
    expect = np.mean([m.pearson(Y[a] - Y[b], (Y + rng)[a] - (Y + rng)[b]) ** 2 for a, b in [(0, 1), (0, 2), (1, 2)]])
    assert p == pytest.approx(expect)


def test_ppsr_is_pairwise_squared_correlation_not_system_level_agreement():
    # 시스템 수준 순위는 완벽히 맞지만 세그먼트 수준 차이가 잡음인 지표: PPSR는 낮다
    Y = np.array([[1.0, 1.2, 0.8, 1.0, 1.0, 1.0], [0.5, 0.4, 0.6, 0.5, 0.5, 0.5], [0.0, 0.1, -0.1, 0.0, 0.0, 0.0]])
    F = Y.mean(axis=1, keepdims=True) + np.array([[0.3, -0.3, 0.1, -0.1, 0.2, -0.2]] * 3) * np.array([[1], [-1], [1]])
    sys_means_match = np.array_equal(np.argsort(Y.mean(axis=1)), np.argsort(F.mean(axis=1)))
    assert sys_means_match
    assert m.ppsr(Y, F) < 0.5


def test_label_weighted_ppsr_matches_hand_weighted_mean():
    Y = np.array([[1.0, 2.0, 0.5, 1.7, 2.2, 1.1], [0.8, 1.5, 0.9, 1.1, 1.9, 0.2], [0.1, 0.9, 0.7, 0.2, 1.0, 0.6]])
    F = Y + np.array([[0.3, 0.1, 0.9, 0.5, 0.2, 0.4], [0.7, 0.2, 0.4, 0.8, 0.1, 0.3], [0.5, 0.5, 0.3, 0.2, 0.9, 0.0]])
    w = m.ppsr_label_weighted(Y, F)
    rs = {(a, b): m.pearson(Y[a] - Y[b], F[a] - F[b]) ** 2 for a, b in [(0, 1), (0, 2), (1, 2)]}
    ns = {(a, b): m.n_human_for_power(np.var(Y[a] - Y[b], ddof=1), abs((Y[a] - Y[b]).mean())) for (a, b) in rs}
    assert w == pytest.approx(sum(ns[k] * rs[k] for k in rs) / sum(ns.values()))
    # 시스템이 둘뿐이면 쌍이 하나라 가중과 무관하게 ppsr와 같다
    assert m.ppsr_label_weighted(Y[:2], F[:2]) == pytest.approx(m.ppsr(Y[:2], F[:2]))
    # 차이가 상수인 쌍만 있으면 r이 정의되지 않아 nan
    Y2 = np.array([[2.0, 1.0, 3.0, 2.0], [1.0, 0.0, 2.0, 1.0]])
    assert math.isnan(m.ppsr_label_weighted(Y2, Y2))


# ---------------------------------------------------------------- 8. 논문 표와 절감 식
def _tables():
    return json.loads((HERE / "table_ppsr.json").read_text(encoding="utf-8"))


def test_paper_table1_metric_counts_and_sorted_by_ppsr():
    expect = {"WMT22 en-de": 31, "WMT22 en-ru": 30, "WMT22 zh-en": 31, "WMT23 en-zh": 34, "WMT23 ja-en": 35, "WMT24 cs-uk": 25}
    for name, t in _tables().items():
        rows = t["rows"]
        assert len(rows) == expect[name]  # 논문 표 1의 지표 수
        p = [r["ppsr"] for r in rows]
        assert p == sorted(p, reverse=True)  # 부록 표 8, 10, ...은 PPSR 순
        assert all(0.0 <= x <= 1.0 for x in p)
        # 순위 열은 동점이면 같은 순위(표 8의 첫 두 행 0.155가 1, 2로 적힌 것은 반올림 표기)
        assert [r["ppsr_rank"] for r in rows] == sorted(r["ppsr_rank"] for r in rows)


def test_paper_example_ppsr_04_means_forty_percent_fewer_labels():
    # §5.2: PPSR 0.4 -> 같은 결론에 사람 라벨 약 40% 감소
    assert m.labels_needed(1000, math.sqrt(0.4), np.inf) == pytest.approx(600.0)
    assert m.saving_ratio(math.sqrt(0.4), 100, np.inf) == pytest.approx(0.4)


def test_best_metric_ppsr_in_tables_bound_the_savings():
    best = {k: max(r["ppsr"] for r in v["rows"]) for k, v in _tables().items()}
    assert best == {"WMT22 en-de": 0.155, "WMT22 en-ru": 0.135, "WMT22 zh-en": 0.093,
                    "WMT23 en-zh": 0.186, "WMT23 ja-en": 0.101, "WMT24 cs-uk": 0.124}
    # 논문 설정 U=800에서 L=20..200의 분산 절감은 PPSR의 80-98%
    for ds, b in best.items():
        for L in (20, 100, 200):
            s = m.saving_ratio(math.sqrt(b), L, 800)
            assert b * 800 / 1000 - 1e-12 <= s <= b + 1e-12
    # 가장 좋은 지표도 U=무한에서 사람 라벨 19% 이하를 아낀다
    assert max(best.values()) < 0.19


# ---------------------------------------------------------------- 9. 비모수 검정 (정확 열거)
def test_perm_constant_metric_reduces_to_human_only_exact_p():
    d = np.array([0.9, 0.4, 1.3, 0.2, 0.7])  # 모두 양수, 값이 서로 다름
    f = np.full(9, 0.8)  # 상수 지표(라벨 5 + 비라벨 4)
    p = m.ppi_perm_pvalue_exact(d, f)
    assert p == pytest.approx(1 / 2**5)  # 사람만 부호 검정: 전부 +인 뒤집기만 통계량 이상


def test_perm_centering_makes_p_invariant_to_metric_mean_shift():
    d = np.array([1.2, 0.3, 0.9, -0.4, 0.8])
    f = np.array([1.0, 0.2, 1.1, -0.1, 0.7, 0.5, -0.3, 0.9])
    p0 = m.ppi_perm_pvalue_exact(d, f)
    for shift in (2.0, 5.0, -3.0):
        assert m.ppi_perm_pvalue_exact(d, f + shift) == pytest.approx(p0)  # 중심화판은 불변
    uncentered = [m.ppi_perm_pvalue_exact(d, f + s, center_metric=False) for s in (0.0, 2.0, 5.0)]
    assert len(set(round(u, 12) for u in uncentered)) == 3  # 중심화하지 않으면 평균 이동에 따라 달라진다 (부록 F.2, 그림 8)
    assert 0.0 < p0 <= 1.0


def test_perm_p_for_negated_data_and_ordering():
    d = np.array([1.2, 0.3, 0.9, -0.4, 0.8])
    f = np.array([1.0, 0.2, 1.1, -0.1, 0.7, 0.5, -0.3, 0.9])
    p_pos = m.ppi_perm_pvalue_exact(d, f)
    p_neg = m.ppi_perm_pvalue_exact(-d, -f)
    assert p_pos < p_neg  # 양의 효과 쪽이 한쪽 검정에서 더 작은 p
    # 정확 열거 p값은 k/2^M 형태
    k = p_pos * 2**8
    assert k == pytest.approx(round(k))
