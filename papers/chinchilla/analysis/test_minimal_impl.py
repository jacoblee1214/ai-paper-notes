"""minimal_impl.py의 핵심 성질 확인. 저장소 루트에서:
OMP_NUM_THREADS=1 python -m pytest chinchilla/analysis -q
데이터 파일(data/svg_extracted_data.csv)이 없으면 그것이 필요한 테스트만 건너뛴다.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as m  # noqa: E402

TIGHT = dict(ftol=1e-15, gtol=1e-12, maxiter=20000)
HAS_DATA = os.path.exists(m.DATA)
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data/svg_extracted_data.csv 없음")


# ---------------------------------------------------------------- Huber
def test_huber_piecewise():
    d = 1e-3
    assert m.huber(0.0, d) == 0.0
    assert m.huber(5e-4, d) == pytest.approx(0.5 * 5e-4 ** 2)
    assert m.huber(0.1, d) == pytest.approx(d * (0.1 - 0.5 * d))
    assert m.huber(-0.1, d) == m.huber(0.1, d)
    # 경계에서 연속
    assert m.huber(d, d) == pytest.approx(m.huber(d * (1 + 1e-12), d), rel=1e-9)


def test_objective_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    N = 10 ** rng.uniform(8, 10, 40)
    D = 10 ** rng.uniform(9, 12, 40)
    L = m.model_loss(N, D, m.PAPER_UNROUNDED) * np.exp(rng.normal(0, 0.01, 40))
    p = np.array([6.0, 6.0, 0.5, 0.33, 0.29])
    for reduce in ("sum", "mean"):
        for log_target in (True, False):
            f, g = m.objective(p, N, D, L, 1e-3, reduce, log_target)
            num = []
            for i in range(5):
                e = np.zeros(5)
                e[i] = 1e-6
                num.append((m.objective(p + e, N, D, L, 1e-3, reduce, log_target)[0]
                            - m.objective(p - e, N, D, L, 1e-3, reduce, log_target)[0]) / 2e-6)
            assert np.allclose(g, num, rtol=1e-4, atol=1e-9)


# ---------------------------------------------------------------- 합성 점에서 E, A, B, alpha, beta 복원
def _synthetic(c, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    N = np.repeat(10 ** np.linspace(7.8, 10.2, 12), 12)
    D = np.tile(10 ** np.linspace(9.0, 12.0, 12), 12)
    L = m.model_loss(N, D, c) * np.exp(rng.normal(0, noise, len(N)))
    return N, D, L


def test_recover_parameters_noise_free():
    c = dict(E=1.8, A=480.0, B=2100.0, alpha=0.35, beta=0.37)
    N, D, L = _synthetic(c)
    best, n_ok, _ = m.fit_grid(N, D, L, grid=m.init_grid(coarse=True), **TIGHT)
    got = m.to_coeffs(best.x)
    assert got["alpha"] == pytest.approx(c["alpha"], abs=2e-3)
    assert got["beta"] == pytest.approx(c["beta"], abs=2e-3)
    assert got["E"] == pytest.approx(c["E"], rel=1e-2)
    assert got["A"] == pytest.approx(c["A"], rel=2e-2)
    assert got["B"] == pytest.approx(c["B"], rel=2e-2)
    assert best.fun < 1e-10


def test_recover_parameters_with_noise_within_bootstrap_scale():
    c = m.PAPER_UNROUNDED
    N, D, L = _synthetic(c, noise=0.005, seed=3)
    best, _, _ = m.fit_grid(N, D, L, grid=m.init_grid(coarse=True), **TIGHT)
    got = m.to_coeffs(best.x)
    assert got["alpha"] == pytest.approx(c["alpha"], abs=0.03)
    assert got["beta"] == pytest.approx(c["beta"], abs=0.03)
    assert m.exponent_a(got["alpha"], got["beta"]) == pytest.approx(m.exponent_a(c["alpha"], c["beta"]), abs=0.03)


# ---------------------------------------------------------------- a = beta/(alpha+beta)와 식 4
@pytest.mark.parametrize("c", [m.PAPER_ROUNDED, m.PAPER_UNROUNDED, m.BESIROGLU])
def test_closed_form_matches_brute_force(c):
    for C in (1e20, 1e23):
        n_closed = float(m.n_opt(C, c))
        n_brute = m.brute_force_n_opt(C, c)
        assert n_brute == pytest.approx(n_closed, rel=2e-3)
        # 제약 6 N D = C
        assert 6 * n_closed * float(m.d_opt(C, c)) == pytest.approx(C, rel=1e-12)


@pytest.mark.parametrize("c", [m.PAPER_ROUNDED, m.PAPER_UNROUNDED, m.BESIROGLU])
def test_exponent_is_beta_over_alpha_plus_beta(c):
    a = m.exponent_a(c["alpha"], c["beta"])
    assert a == pytest.approx(c["beta"] / (c["alpha"] + c["beta"]))
    n1, n2 = m.brute_force_n_opt(1e21, c), m.brute_force_n_opt(1e23, c)
    assert math.log(n2 / n1) / math.log(100) == pytest.approx(a, abs=2e-3)
    # 토큰 쪽 지수는 b = 1 - a
    d1, d2 = float(m.d_opt(1e21, c)), float(m.d_opt(1e23, c))
    assert math.log(d2 / d1) / math.log(100) == pytest.approx(1 - a, abs=1e-9)


def test_table2_046_needs_unrounded_coefficients():
    """표 2의 a = 0.46은 반올림 전 계수에서만 나온다. 본문 식 10의 0.34, 0.28로는 0.4516이라 0.45다."""
    assert round(m.exponent_a(0.33917084, 0.2849083), 2) == 0.46
    assert round(m.exponent_a(0.34, 0.28), 2) == 0.45
    assert m.exponent_a(0.34, 0.28) == pytest.approx(0.28 / 0.62)


def test_tokens_per_param_formula():
    c = m.PAPER_UNROUNDED
    a = m.exponent_a(c["alpha"], c["beta"])
    for C in (1e20, 5.76e23, 1e26):
        direct = float(m.tokens_per_param(C, c))
        formula = m.G_const(c) ** -2 * (C / 6) ** ((c["alpha"] - c["beta"]) / (c["alpha"] + c["beta"]))
        assert direct == pytest.approx(formula, rel=1e-12)
    # alpha > beta이면 계산량이 커질수록 토큰/파라미터 비가 커진다(접근 3), alpha < beta이면 줄어든다(Besiroglu 재적합 쪽)
    assert m.tokens_per_param(1e26, m.PAPER_UNROUNDED) > m.tokens_per_param(1e20, m.PAPER_UNROUNDED)
    assert m.BESIROGLU["beta"] > m.BESIROGLU["alpha"]
    assert m.tokens_per_param(1e26, m.BESIROGLU) < m.tokens_per_param(1e20, m.BESIROGLU)
    assert a < 0.5 < m.exponent_a(m.BESIROGLU["alpha"], m.BESIROGLU["beta"])


# ---------------------------------------------------------------- IsoFLOP 최솟점
def test_parabola_min_exact():
    N = np.exp(np.linspace(math.log(1e8), math.log(1e10), 9))
    x = np.log(N)
    x0 = math.log(1.7e9)
    L = 0.3 * (x - x0) ** 2 + 2.1
    assert m.parabola_min(N, L) == pytest.approx(1.7e9, rel=1e-9)
    assert m.parabola_min(N, -L) is None  # 아래로 볼록하지 않으면 최솟점 없음


def test_isoflop_reconstruction_recovers_exponent_from_synthetic_slices():
    c = m.PAPER_UNROUNDED
    a_true = m.exponent_a(c["alpha"], c["beta"])
    Ns, Cs, Ls = [], [], []
    for C in m.ISOFLOP_BUDGETS:
        n_star = float(m.n_opt(C, c))
        N = n_star * np.exp(np.linspace(-1.0, 1.0, 9))
        Ns += list(N)
        Cs += [C] * 9
        Ls += list(m.model_loss(N, C / (6 * N), c))
    r = m.isoflop_reconstruction(np.array(Ns), np.array(Cs), np.array(Ls))
    assert len(r["budgets"]) == 9
    assert r["a"] == pytest.approx(a_true, abs=0.02)  # 포물선은 비대칭 곡선의 근사라 약간 어긋난다
    for b, n_hat in zip(r["budgets"], r["N_opt"]):
        assert n_hat == pytest.approx(float(m.n_opt(b, c)), rel=0.15)


# ---------------------------------------------------------------- 표와 FLOPs
def test_tables_flops_equal_6ND_except_known_rows():
    for F, T in ((m.TABLE3_FLOPS, m.TABLE3_TOKENS), (m.TABLEA3_2_FLOPS, m.TABLEA3_2_TOKENS), (m.TABLEA3_3_FLOPS, m.TABLEA3_3_TOKENS)):
        r = F / (6 * m.TABLE_N * T)
        bad = np.where(np.abs(r - 1) > 0.05)[0].tolist()
        assert bad in ([], [3], [4])
    # 표 A3 접근 3의 175B 행: FLOPs 1.26e24는 6ND = 1.26e25의 10분의 1(오탈자로 보임)
    r = m.TABLEA3_3_FLOPS[4] / (6 * m.TABLE_N[4] * m.TABLEA3_3_TOKENS[4])
    assert r == pytest.approx(0.1, rel=0.02)
    # 표 3의 67B 행은 5.76e23이고 6ND(67e9, 1.5e12) = 6.03e23의 0.955배
    assert m.TABLE3_FLOPS[3] / (6 * 67e9 * 1.5e12) == pytest.approx(0.955, abs=0.002)


def test_table_exponents_match_table2():
    for F, T, key in ((m.TABLE3_FLOPS, None, 1), (m.TABLEA3_2_FLOPS, None, 2), (m.TABLEA3_3_FLOPS, None, 3)):
        a, _ = m.power_law_exponent(F, m.TABLE_N)
        if key == 3:  # 175B 행의 FLOPs 오탈자를 6ND로 바로잡은 뒤
            F = F.copy()
            F[4] = 6 * m.TABLE_N[4] * m.TABLEA3_3_TOKENS[4]
            a, _ = m.power_law_exponent(F, m.TABLE_N)
        assert a == pytest.approx(m.TABLE2[key][0], abs=0.01)


def test_tokens_per_param_about_20_in_approach1():
    tpp = m.TABLE3_TOKENS / m.TABLE_N
    assert tpp[:3].min() >= 20.0 and tpp[:3].max() <= 20.6
    assert 20.0 <= np.median(tpp) <= 21.5


def test_appendix_f_flops_close_to_6ND_when_attention_small():
    # 어텐션과 임베딩 항이 작은 큰 모델 + 짧은 시퀀스에서는 6 N D에 가깝다
    cfg = dict(n_layer=80, d_model=8192, ffw=32768, n_heads=64, kv=128)
    N = m.nonembed_params(**cfg)
    F = m.train_flops_appendix_f(**cfg, seq=128, vocab=32000, tokens=1.0)
    assert F / (6 * N) == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------- 비임베딩 대 총 파라미터 장난감
def test_embedding_toy_inflates_exponent_at_small_scale():
    c = m.PAPER_UNROUNDED
    r = m.toy_embedding_exponent(c)
    assert r["N_T~C_T"] == pytest.approx(m.exponent_a(c["alpha"], c["beta"]), abs=1e-9)  # 총 정의에서는 참값 그대로
    assert r["N_E~C_E"] > r["N_T~C_T"] + 0.05
    loc = r["local_N_E_vs_C_E"]
    assert loc["1e+05"] > loc["1e+08"] > loc["1e+11"]  # 규모가 커질수록 참값으로 수렴
    assert loc["1e+11"] == pytest.approx(r["a_true"], abs=0.01)


# ---------------------------------------------------------------- MMLU
def test_mmlu_consistency_and_sign_test():
    names = list(m.MMLU)
    assert len(names) == 57 and sum(m.MMLU_N[k] for k in names) == 14042
    n = np.array([m.MMLU_N[k] for k in names])
    p1 = np.array([m.MMLU[k][0] for k in names]) / 100
    p2 = np.array([m.MMLU[k][1] for k in names]) / 100
    m1, m2, dm, se, z = m.mmlu_diff(p1, p2, n)
    assert m1 * 100 == pytest.approx(67.6, abs=0.06) and m2 * 100 == pytest.approx(60.0, abs=0.06)  # 표 6
    assert dm * 100 == pytest.approx(7.55, abs=0.01)
    assert z > 10
    diff = p1 - p2
    assert int((diff > 1e-9).sum()) == 51 and int((diff < -1e-9).sum()) == 4 and int((np.abs(diff) <= 1e-9).sum()) == 2


# ---------------------------------------------------------------- 읽은 점 245개 (데이터 파일이 있을 때)
@needs_data
def test_outliers_are_the_five_lowest_token_to_param_points():
    N, D, C, L = m.load_points()
    assert len(N) == 245
    mk = m.outlier_mask(L)
    assert mk.sum() == 240
    lowest = np.argsort(D / N)[:5]
    assert set(lowest) == set(np.where(~mk)[0])


@needs_data
def test_refit_reproduces_besiroglu_estimates():
    N, D, C, L = m.load_points()
    mk = m.outlier_mask(L)
    best, _, _ = m.fit_grid(N[mk], D[mk], L[mk], grid=m.init_grid(coarse=True))
    c = m.to_coeffs(best.x)
    b = m.BESIROGLU
    assert c["E"] == pytest.approx(b["E"], abs=0.01)
    assert c["alpha"] == pytest.approx(b["alpha"], abs=0.005)
    assert c["beta"] == pytest.approx(b["beta"], abs=0.01)
    assert m.exponent_a(c["alpha"], c["beta"]) == pytest.approx(0.5126, abs=0.01)
    # 그 적합이 논문 계수(반올림, 반올림 전)보다 목적함수가 낮다
    f_fit = m.objective(best.x, N[mk], D[mk], L[mk])[0]
    assert f_fit < m.objective(m.to_params(m.PAPER_UNROUNDED), N[mk], D[mk], L[mk])[0] < m.objective(m.to_params(m.PAPER_ROUNDED), N[mk], D[mk], L[mk])[0]


@needs_data
def test_default_tolerance_stops_near_start():
    """평균 목적함수 + 기본 허용오차는 시작점 근처에서 멈추고, 조인 허용오차는 최적(a ~ 0.514)까지 간다."""
    N, D, C, L = m.load_points()
    mk = m.outlier_mask(L)
    n, d, l = N[mk], D[mk], L[mk]
    start = m.to_params(m.PAPER_UNROUNDED)
    a0 = m.exponent_a(start[3], start[4])
    stopped = m.fit_from(start, n, d, l, reduce="mean")
    assert stopped.nit <= 5
    assert abs(stopped.x[4] / (stopped.x[3] + stopped.x[4]) - a0) < 2e-3
    full = m.fit_from(start, n, d, l, reduce="mean", **TIGHT)
    assert full.x[4] / (full.x[3] + full.x[4]) > 0.50
    assert full.fun < stopped.fun


@needs_data
def test_isoflop_reconstruction_on_read_points_is_near_half():
    N, D, C, L = m.load_points()
    r = m.isoflop_reconstruction(N, C, L)
    assert len(r["budgets"]) >= 8
    assert 0.44 <= r["a"] <= 0.56
