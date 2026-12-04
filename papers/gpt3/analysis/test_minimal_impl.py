import math

import numpy as np
import pytest

import minimal_impl as m


def test_gpt2_small_exact_count():
    # GPT-2 small(n_ctx 1024, 어휘 50257, 입출력 임베딩 공유)은 124,439,808개로 알려져 있다.
    assert m.n_params_exact(12, 768, n_ctx=1024) == 124_439_808


def test_torch_meta_matches_formula():
    for L, d in [(2, 64), (12, 768), (96, 12288)]:
        assert m.count_params_torch(L, d) == m.n_params_exact(L, d)


def test_table_2_1_params_within_rounding():
    # d_model 5140은 표 오기로 보이므로 13B는 5120으로 따로 확인한다.
    for name, c in m.TABLE_2_1.items():
        d = 5120 if name == "13B" else c["d_model"]
        n = m.n_params_exact(c["n_layer"], d)
        assert abs(n / c["n_params"] - 1) < 0.06, name


def test_approx_dominates_at_scale():
    n = m.n_params_exact(96, 12288)
    assert abs(m.n_params_approx(96, 12288) / n - 1) < 0.01


def test_6nd_and_pf_days_match_table_d1_175b():
    flops = m.train_flops(174_600e6, 300e9)
    assert flops == pytest.approx(3.14e23, rel=2e-3)
    assert m.to_pf_days(flops) == pytest.approx(3.64e3, rel=2e-3)
    assert m.PF_DAY == pytest.approx(8.64e19)


def test_attention_ratio_small_is_not_below_ten_percent():
    small = m.attention_flops_ratio(12, 768, 2048, m.n_nonembed_exact(12, 768))
    big = m.attention_flops_ratio(96, 12288, 2048, m.n_nonembed_exact(96, 12288))
    assert small > 0.10 and big < 0.02


def test_power_law_recovers_synthetic_exponent():
    rng = np.random.default_rng(1)
    C = np.logspace(-6, 3, 200)
    L = 2.57 * C ** -0.048 * np.exp(rng.normal(0, 0.003, C.size))
    a, b = m.fit_power_law(C, L)
    assert b == pytest.approx(0.048, abs=2e-3) and a == pytest.approx(2.57, rel=0.02)
    a2, b2 = m.fit_power_law(C, L, delta=0.005)
    assert b2 == pytest.approx(0.048, abs=2e-3)


def test_huber_resists_outliers():
    C = np.logspace(-6, 3, 100)
    L = 2.57 * C ** -0.048
    L = L.copy()
    L[::10] *= 1.5
    _, b_ls = m.fit_power_law(C, L)
    _, b_h = m.fit_power_law(C, L, delta=0.01)
    assert abs(b_h - 0.048) < abs(b_ls - 0.048)


def test_block_bootstrap_covers_truth():
    rng = np.random.default_rng(2)
    C = np.logspace(-6, 3, 120)
    L = 2.57 * C ** -0.048 * np.exp(rng.normal(0, 0.01, C.size))
    ci = m.block_bootstrap_power_law(C, L, n_boot=200, seed=3)
    assert ci["b"][0] < 0.048 < ci["b"][1]


def test_curvature_detects_bend():
    C = np.logspace(-6, 3, 100)
    pure = 2.57 * C ** -0.048
    bent = pure * (1 + 0.02 * (np.log10(C) + 6) ** 2 / 81)
    assert abs(m.loglog_curvature(C, pure)) < 1e-9
    assert m.loglog_curvature(C, bent) > 1e-4


def test_ols_slope_exact_line():
    s, se = m.ols_slope([1, 2, 3, 4], [2, 4, 6, 8])
    assert s == pytest.approx(2) and se == pytest.approx(0, abs=1e-12)


def test_binomial_se_and_wilson():
    assert m.binom_se(0.5, 100) == pytest.approx(0.05)
    lo, hi = m.wilson(0.0, 100)
    assert lo == 0 or lo < 1e-12
    assert hi == pytest.approx(0.0370, abs=5e-4)  # 0개 관찰의 95% 상한 약 3.7/n


def test_two_prop_z_and_coverage():
    d, z = m.two_prop_z(0.60, 1000, 0.50, 1000)
    assert d == pytest.approx(0.10, abs=1e-9) and z == pytest.approx(4.5175, abs=0.001)
    rng = np.random.default_rng(4)
    p, n, hit = 0.7, 500, 0
    for _ in range(2000):
        k = rng.binomial(n, p)
        lo, hi = m.wilson(k / n, n)
        hit += lo <= p <= hi
    assert 0.93 < hit / 2000 < 0.97


def test_clean_minus_all_se_matches_simulation():
    rng = np.random.default_rng(5)
    N, nc, p = 1000, 300, 0.6
    diffs = []
    for _ in range(4000):
        y = rng.random(N) < p
        diffs.append(y[:nc].mean() - y.mean())
    assert np.std(diffs) == pytest.approx(m.clean_minus_all_se(p, nc, N), rel=0.06)
    assert m.clean_minus_all_se(0.6, N, N) == 0.0
