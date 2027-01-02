"""후속 계산(R2, R3)의 빠른 점검. 실행: pytest -q consistency_models/analysis"""
import json
from pathlib import Path

import pytest
import torch

from minimal_impl import (
    EPS, GMM1D, T_MAX, CDFixedPoint, TabFixedPoint, T, cm_time_grid, exact_consistency, quantile_grid,
)
import r2_ect_curriculum as r2
import r3_mode_gap_sweep as r3

HERE = Path(__file__).parent
G = GMM1D([1.0], [0.3], [0.4])


def test_ect_grid_endpoints_and_uniform_ratio():
    assert torch.allclose(r2.ect_grid(0), torch.tensor([EPS, T_MAX], dtype=torch.float64))
    ts = r2.ect_grid(3)
    assert float(ts[0]) == EPS and float(ts[-1]) == T_MAX
    ratios = ts[:-1] / ts[1:]
    assert len(ts) == 81
    assert torch.allclose(ratios[1:], torch.full_like(ratios[1:], 1 - 2.0 ** -3))   # 마지막 한 걸음(eps로 끊김)만 다름


def test_ct_fixed_point_at_stage0_is_denoiser_up_to_eps():
    ts = r2.ect_grid(0)
    y = G.noisy_quantile(quantile_grid(33), T_MAX)
    a = EPS / T_MAX
    expect = a * y + (1 - a) * G.denoise(y, T_MAX)
    got = TabFixedPoint(G, ts, "ct", M=2001)(y, T_MAX)
    assert float((got - expect).abs().max()) < 1e-6


def test_gaussian_ct_equals_cd_euler_on_ect_grid():
    ts = r2.ect_grid(3)
    y = G.noisy_quantile(quantile_grid(33), T_MAX)
    ct = TabFixedPoint(G, ts, "ct", M=2001)(y, T_MAX)
    cd = CDFixedPoint(G, ts, 1)(y, T_MAX)
    assert float((ct - cd).abs().max()) < 1e-7


def test_tab_cd_matches_rollout_on_ect_grid():
    g = r2.TOYS["A"]
    ts = r2.ect_grid(2)
    y = g.noisy_quantile(quantile_grid(33), T_MAX)
    assert float((TabFixedPoint(g, ts, "cd1", M=4001)(y, T_MAX) - CDFixedPoint(g, ts, 1)(y, T_MAX)).abs().max()) < 1e-5


def test_ict_prop1_toy_limit_and_xi_independence():
    lim = (1 - 0.002) * (0.3 - 0.1)
    for xi in (0.0, 0.7):
        d = r2.ict_prop1_pair_diff(xi, 0.3, 0.1, 0.002, 1.0, 1e-6)
        assert abs(d - lim) < 1e-5
    assert abs(r2.ict_prop1_pair_diff(0.7, 0.3, 0.3, 0.002, 1.0, 1e-6)) < 1e-5


def test_lstar_matches_closed_form_at_gap_center():
    g = r3.toy(6.0)
    zero = T(0.0)
    for t in (0.3, 1.0):
        num = r3.lipschitz_star(g, t, n=4001)
        closed = float(r3.noisy_pdf(g, zero, t) / r3.noisy_pdf(g, zero, EPS))
        assert abs(num / closed - 1) < 1e-3


def test_gap0_is_single_gaussian_ct_equals_cd_euler():
    g = r3.toy(0.0)
    ts = cm_time_grid(16)
    xT = g.noisy_quantile(quantile_grid(65), ts[-1])
    ct = TabFixedPoint(g, ts, "ct", M=2001)(xT, ts[-1])
    cd = CDFixedPoint(g, ts, 1)(xT, ts[-1])
    assert float((ct - cd).abs().max()) < 1e-7
    assert r3.lipschitz_star(g, 0.3, n=2001) == pytest.approx(0.3163, abs=1e-3)


def test_saved_r2_r3_results_trends():
    r2d = json.load(open(HERE / "r2_ect_curriculum_A_B_G_results.json"))
    ct = [r2d["A"]["ect"][str(a)]["ct_rms"] for a in range(8)]
    assert all(x > y for x, y in zip(ct, ct[1:]))
    r3d = json.load(open(HERE / "r3_mode_gap_sweep_results.json"))["gaps"]
    ratio = [r3d[k]["fixed_point_error"]["256"]["ct"] / r3d[k]["fixed_point_error"]["256"]["cd_euler"] for k in ("0.0", "2.0", "4.0", "6.0", "8.0", "10.0", "12.0")]
    assert all(x < y for x, y in zip(ratio, ratio[1:]))
