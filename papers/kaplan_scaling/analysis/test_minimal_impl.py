"""minimal_impl.py의 핵심 성질 테스트. 실행: python3 -m pytest analysis -q (저장소 루트나 이 폴더에서)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi  # noqa: E402
from minimal_impl import PF_DAY  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- 파라미터 수와 FLOPs
def test_param_count_formula():
    assert mi.n_params(48, 1600) == 12 * 48 * 1600 ** 2          # 식 2.1, 약 1.47e9
    assert mi.n_params(2, 128) == 12 * 2 * 128 ** 2
    # d_attn, d_ff를 따로 줄 때 N = 2 d n (2 d_attn + d_ff)
    assert mi.n_params(6, 4288, d_attn=4288, d_ff=4 * 4288) == 12 * 6 * 4288 ** 2
    assert mi.n_params(10, 64, d_attn=32, d_ff=128) == 2 * 64 * 10 * (2 * 32 + 128)


def test_forward_flops_and_6n_rule():
    n, d, T = 12, 768, 1024
    assert mi.flops_forward_per_token(n, d, T) == 2 * mi.n_params(n, d) + 2 * n * T * d   # 식 2.2
    # d_model > n_ctx / 12 이면 문맥 항이 작다(논문 2.1절): 여기서는 T/(12 d) = 11%
    assert 2 * n * T * d / (2 * mi.n_params(n, d)) == pytest.approx(T / (12 * d))
    assert mi.train_compute(1e9, 2 ** 19, 2.5e5) == pytest.approx(6 * 1e9 * 2 ** 19 * 2.5e5)
    assert mi.to_pf_days(8.64e19) == pytest.approx(1.0)


def test_param_and_flops_against_torch_module():
    pytest.importorskip("torch")
    from derivation_check import torch_param_flops_check
    for r in torch_param_flops_check(configs=((2, 32, 64), (3, 48, 64))):
        assert r["params_counted"] == r["exact_formula"] == r["n_layer"] * (12 * r["d_model"] ** 2 + 13 * r["d_model"])
        assert 1.0 < r["param_ratio"] < 1.04                      # 12 n d^2는 편향과 LayerNorm만큼 작다
        # 마스크 없는 어텐션의 순전파 FLOPs는 정확히 2N + 4 n T d, 표 1의 2 n T d는 인과 마스크 평균
        n, d, T = r["n_layer"], r["d_model"], r["n_ctx"]
        assert r["flops_per_token_counted"] == pytest.approx(2 * 12 * n * d * d + 4 * n * T * d)
        assert r["attn_part_counted"] == pytest.approx(2 * r["attn_part_table1"])


# ---- 법칙 모양과 적합
def test_power_law_recovery_noiseless():
    N = np.geomspace(1e4, 1e9, 20)
    L = mi.l_power(N, 8.8e13, 0.076)
    a, xc, rmse = mi.fit_power(N, L)
    assert a == pytest.approx(0.076, rel=1e-8) and xc == pytest.approx(8.8e13, rel=1e-6) and rmse < 1e-9
    a2, xc2, _ = mi.fit_power(N, L, huber_delta=0.01)
    assert a2 == pytest.approx(0.076, rel=1e-5) and xc2 == pytest.approx(8.8e13, rel=1e-3)


def test_power_law_recovery_with_noise_inside_bootstrap_interval():
    rng = np.random.default_rng(1)
    N = np.geomspace(1e4, 1e9, 23)
    L = mi.l_power(N, 8.8e13, 0.076) * np.exp(rng.normal(0, 0.007, N.size))
    a, xc, _ = mi.fit_power(N, L)
    ci = mi.bootstrap(lambda i: dict(alpha=mi.fit_power(N[i], L[i])[0]), N.size, n_boot=200, seed=0)["alpha"]
    assert ci[0] < 0.076 < ci[2] and abs(a - 0.076) < 0.004


def test_l_nd_limits_and_recovery():
    p = mi.TABLE2
    N = np.array([1e5, 1e7, 1e9]); D = np.array([1e8, 1e10, 1e12])
    NN, DD = np.meshgrid(N, D)
    # D -> inf 이면 L(N), N -> inf 이면 L(D)
    assert mi.l_nd(NN, 1e30, **p) == pytest.approx(mi.l_power(NN, p["N_c"], p["alpha_N"]), rel=1e-6)
    assert mi.l_nd(1e40, DD, **p) == pytest.approx(mi.l_power(DD, p["D_c"], p["alpha_D"]), rel=1e-6)
    Ng = np.geomspace(4e5, 7e8, 6); Dg = 2.2e10 / 2.0 ** np.arange(0, 10, 1.0)
    NN, DD = np.meshgrid(Ng, Dg)
    f = mi.fit_l_nd(NN.ravel(), DD.ravel(), mi.l_nd(NN.ravel(), DD.ravel(), **p))
    for k in ("alpha_N", "alpha_D", "N_c", "D_c"):
        assert f[k] == pytest.approx(p[k], rel=2e-3)


def test_l_ns_recovery():
    p = mi.TABLE3
    Ng = np.geomspace(1e6, 7e8, 8); Sg = np.geomspace(3e3, 2.5e5, 30)
    NN, SS = np.meshgrid(Ng, Sg)
    f = mi.fit_l_ns(NN.ravel(), SS.ravel(), mi.l_ns(NN.ravel(), SS.ravel(), **p))
    for k in ("alpha_N", "alpha_S", "N_c", "S_c"):
        assert f[k] == pytest.approx(p[k], rel=1e-3)


def test_overfitting_threshold_eq_4_4():
    t = mi.TABLE2
    kw = {k: t[k] for k in ("alpha_N", "alpha_D", "N_c", "D_c")}
    coef = float(mi.data_needed(1.0, 0.02, **kw))
    assert 4.5e3 < coef < 6e3                                    # 논문: 5e3
    assert t["alpha_N"] / t["alpha_D"] == pytest.approx(0.74, abs=0.005)
    N = np.array([1e6, 1e8, 1e10])
    assert mi.overfit_ratio(N, mi.data_needed(N, 0.02, **kw), **kw) == pytest.approx(0.02)   # 식 4.3과 서로 역
    assert 8 ** (t["alpha_N"] / t["alpha_D"]) == pytest.approx(4.64, abs=0.02)             # "8배 모델에 약 5배 데이터"


# ---- 임계 배치
def test_critical_batch_relations():
    Bc = 3e5
    assert float(mi.s_min(1.0, Bc, Bc)) == 0.5 and float(mi.c_min(1.0, Bc, Bc)) == 0.5      # B = Bcrit이면 S = 2 Smin, C = 2 Cmin
    for B in (1e4, 3e5, 2.0 ** 19, 1e7):
        S = 1e4
        Smin = float(mi.s_min(S, B, Bc)); Emin = Smin * Bc          # 식 5.2: Emin = Smin Bcrit
        assert (S / Smin - 1) * (B * S / Emin - 1) == pytest.approx(1.0)                  # 식 5.1
    assert float(mi.b_crit(3.52)) == pytest.approx(2 ** 19, rel=0.02)                    # 논문의 B = 2^19는 L ~ 3.5에서 임계
    assert (mi.b_crit(0.87 * 4.0) / mi.b_crit(4.0)) == pytest.approx(2.0, rel=0.05)      # 손실 13% 감소마다 2배


# ---- 계산 최적 배분 대수
def test_exponent_algebra():
    e = mi.optimal_exponents(0.076, 0.76, 0.21)
    assert e["alpha_Cmin"] == pytest.approx(0.05199, abs=2e-5)    # 식 B.7의 0.052. 표 5의 0.050, 식 6.4의 0.054와 다름
    assert e["p_N"] + e["p_B"] + e["p_S"] == pytest.approx(1.0)   # 식 1.7, 1.8
    assert (e["p_N"], e["p_B"], e["p_S"]) == pytest.approx((0.684, 0.2476, 0.0684), abs=1e-3)
    # 0.054는 alpha_B ~ 0.247을 넣어야 나온다
    assert mi.alpha_c_min(0.076, 0.76, 0.2472) == pytest.approx(0.054, abs=1e-4)


@pytest.mark.parametrize("C_pf", [1e-6, 1e-2, 1e2])
def test_numeric_optimum_matches_closed_form(C_pf):
    aN, aS, Nc, Sc, Bs, aB = 0.076, 0.76, 8.8e13, 2.1e3, 2.1e8, 0.21
    fc = mi.frontier_constants(aN, aS, Nc, Sc, Bs, aB)
    C = C_pf * PF_DAY
    n_num, l_num = mi.numeric_optimal_n(C, aN, aS, Nc, Sc, Bs, aB)
    assert n_num == pytest.approx(fc["N_of_C"](C), rel=1e-5)                       # 식 B.9
    assert l_num == pytest.approx((fc["C_c"] / C) ** fc["alpha_C"], rel=1e-8)       # 식 B.6
    assert l_num == pytest.approx((1 + aN / aS) * (Nc / n_num) ** aN, rel=1e-8)     # 식 B.5: 수렴 손실보다 aN/aS = 10% 높다
    S_num = C / (6 * n_num * float(mi.b_crit(l_num, Bs, aB)))
    assert S_num == pytest.approx(fc["S_of_C"](C), rel=1e-5)                       # 식 B.10


def test_numeric_loglog_slopes_equal_derived_exponents():
    aN, aS, Nc, Sc, Bs, aB = 0.076, 0.76, 8.8e13, 2.1e3, 2.1e8, 0.21
    c1, c2 = 1e-4 * PF_DAY, 1e4 * PF_DAY
    n1, _ = mi.numeric_optimal_n(c1, aN, aS, Nc, Sc, Bs, aB); n2, _ = mi.numeric_optimal_n(c2, aN, aS, Nc, Sc, Bs, aB)
    slope = math.log(n2 / n1) / math.log(c2 / c1)
    assert slope == pytest.approx(mi.optimal_exponents(aN, aS, aB)["p_N"], abs=1e-5)


def test_suboptimal_model_size_eq_b16_b17():
    aN, aS = 0.076, 0.76
    assert float(mi.excess_compute(1.0, aN, aS)) == pytest.approx(1.0) and float(mi.excess_steps(1.0, aN, aS)) == pytest.approx(1.0)
    assert float(mi.excess_compute(2.2, aN, aS)) == pytest.approx(1.20, abs=0.01)      # "2.2배 모델은 계산량 20% 더"
    assert float(mi.excess_compute(0.6, aN, aS)) < 1.20                                # "0.6배도 20% 안"
    assert float(mi.excess_steps(2.2, aN, aS)) == pytest.approx(0.55, abs=0.01)        # "단계 45% 감소"
    xs = np.geomspace(0.3, 5, 4000)
    assert xs[np.argmin(mi.excess_compute(xs, aN, aS))] == pytest.approx(1.0, abs=0.01)


def test_embedding_definition_toy_changes_the_exponent():
    pytest.importorskip("sympy")
    from derivation_check import local_exponent_toy
    t = local_exponent_toy(p_kaplan=0.73, aspect=40.0)
    assert t["exponent_Nne_vs_Ck"] == pytest.approx(0.73, abs=1e-9)
    assert 0.40 < t["exponent_Ntot_vs_Cfull"] < 0.60            # 같은 점을 총 파라미터와 전체 FLOPs로 적으면 0.5 근처
    assert t["local_Ntot_vs_Cfull_at_lo_mid_hi"][0] < t["local_Ntot_vs_Cfull_at_lo_mid_hi"][-1]


# ---- 논문 그림에서 읽은 점으로 논문 계수 재현
@pytest.mark.skipif(not os.path.exists(os.path.join(HERE, "kaplan_points.csv")), reason="kaplan_points.csv 없음")
def test_refit_from_figure_points_matches_paper():
    rows = mi.load_points(os.path.join(HERE, "kaplan_points.csv"))
    sel, _ = mi.series(rows, "fig9_left", "L(N,D)")
    N = np.array([float(r["x"]) for r in sel]); L = np.array([float(r["y"]) for r in sel]); D = np.array([float(r["note"][2:]) for r in sel])
    m = D > 3e7                                                  # 논문: D를 1024로 줄인 점은 적합에서 제외
    f = mi.fit_l_nd(N[m], D[m], L[m])
    assert f["alpha_N"] == pytest.approx(0.076, abs=0.002)       # 표 2
    assert f["alpha_D"] == pytest.approx(0.103, abs=0.004)
    assert f["D_c"] == pytest.approx(1.8e13, rel=0.15)
    _, xy = mi.series(rows, "fig14_left", "N(Cmin)")
    a, p = mi.fit_prefactor_power(xy[:, 0], xy[:, 1])
    assert p == pytest.approx(0.73, abs=0.02) and a == pytest.approx(1.3e9, rel=0.15)     # 식 6.1, 표 6
    _, xy = mi.series(rows, "fig14_right", "Smin adjusted")
    assert mi.fit_prefactor_power(xy[:, 0], xy[:, 1])[1] == pytest.approx(0.03, abs=0.02)   # 식 6.2
