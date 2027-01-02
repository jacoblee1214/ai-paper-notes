"""후속 계산(R2–R6) 스크립트의 빠른 점검. 실행: pytest -q rectified_flow/analysis"""
import math

import torch

from minimal_impl import DT, GaussCoupling, T, bures_w2sq
import r2_nw_reflow as r2
import r3_r4_gaussian as r34


def _coupling():
    m0, m1, S0, S1 = r34.CASES["2D_noncommuting"]
    return GaussCoupling.independent(m0, m1, S0, S1)


def test_sym_sylvester_solves_equation():
    gc = _coupling()
    Sg, C = gc.Sigma_t(0.4), gc.C_t(0.4)
    S = r34.sym_sylvester(Sg, C + C.T)
    assert torch.allclose(S, S.T)
    assert float((S @ Sg + Sg @ S - (C + C.T)).abs().max()) < 1e-12


def test_c_rectify_preserves_marginals_and_eq28():
    gc = _coupling()
    r = r34.c_rectify(gc, 100)
    cost_k, cost_n = 0.5 * gc.mean_cost2(), 0.5 * r["coupling"].mean_cost2()
    assert r["marginal_cov_err"] < 1e-8
    assert abs((cost_k - cost_n) - (r["ell"] + r["S_c"])) < 1e-8
    assert cost_n < cost_k


def test_c_rectify_fixed_point_is_brenier_map():
    m0, m1, S0, S1 = r34.CASES["2D_noncommuting"]
    cur = _coupling()
    for _ in range(12):
        r = r34.c_rectify(cur, 100)
        cur = r["coupling"]
    assert float((r["T"] - r["T"].T).norm()) < 1e-6
    assert float((r["T"] - r34.brenier(S0, S1)).norm()) < 1e-5
    assert abs(0.5 * cur.mean_cost2() - 0.5 * bures_w2sq(m0, m1, S0, S1)) < 1e-6


def test_weighted_loss_full_rank_keeps_marginals_rank_one_breaks():
    gc = _coupling()
    _, _, errs_full = r34.project_flow_errors(gc, torch.eye(2, dtype=DT), 100)
    W = T([[math.cos(0.4), math.sin(0.4)]])
    P = torch.linalg.pinv(W) @ W
    _, _, errs_rank1 = r34.project_flow_errors(gc, P, 100)
    assert max(abs(e) for _, e in errs_full) < 1e-8
    assert errs_rank1[-1][1] > 1e-2


def test_nw_reflow_reduces_cost_and_keeps_mode_fractions():
    P0, P1 = r2.initial_pairs(256)
    cost0 = float(((P1 - P0) ** 2).sum(1).mean())
    Z1, S, Vs, Vl = r2.reflow_step(P0, P1, 0.15, 8)
    cost1 = float(((Z1 - P0) ** 2).sum(1).mean())
    assert cost1 < cost0
    assert all(abs(f - 1 / 3) < 0.05 for f in r2.mode_fractions(Z1))
    assert S >= 0 and Vs >= 0 and Vl >= 0
