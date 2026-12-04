"""dc_law.py의 핵심 성질 확인. 실행(저장소 루트): python -m pytest data_constrained/analysis -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dc_law as dc  # noqa: E402


def test_no_repeat_is_unchanged():
    assert np.isclose(dc.effective(10.0, 0.0, 15.4), 10.0)


def test_plateau_and_first_order():
    Rs = 15.4
    assert np.isclose(dc.effective(1.0, 1e6, Rs), 1 + Rs)            # R -> inf: U (1 + R*)
    assert np.isclose(dc.effective(1.0, 1e-3, Rs), 1 + 1e-3, rtol=1e-6)   # R << R*: U (1 + R)


def test_infinite_rstar_is_chinchilla():
    L = dc.loss(1e9, 20e9, 5e9, rd_star=np.inf, rn_star=np.inf)
    A, B, E, al, be, G = dc.chinchilla_consts()
    assert np.isclose(L, E + A / 1e9 ** al + B / 20e9 ** be)


def test_single_epoch_near_optimal_matches_chinchilla():
    N, D = dc.chinchilla_opt(1e21)
    A, B, E, al, be, G = dc.chinchilla_consts()
    assert np.isclose(dc.loss(N, D, D), E + A / N ** al + B / D ** be, rtol=1e-9)


def test_unique_params_ratio_and_gopher():
    A, B, E, al, be, G = dc.chinchilla_consts()
    assert np.isclose(G * G, 0.051, atol=1e-3)                       # 식 17의 UN = 0.051 UD
    N, D = dc.chinchilla_opt(5.76e23)
    assert np.isclose(N / 1e9, 70.0, atol=0.1) and np.isclose(D / 1e12, 1.37, atol=0.01)


def test_readme_values():
    assert np.isclose(dc.loss(6.34e9, 242e9, 25e9), 2.2256440889984477)
    assert np.isclose(dc.loss(8.67e9, 178e9, 25e9), 2.2269634075087867)


def test_geometric_close_to_eq13_for_small_delta():
    delta = 0.06
    Rg = np.linspace(0, 100, 201)
    ratio = dc.effective(1.0, Rg, (1 - delta) / delta) / dc.geometric_exact(1.0, Rg, delta)
    assert np.abs(ratio - 1).max() < 0.03   # D 쪽 최대 2.2%, 손실항(beta제곱)에서는 0.8%


def test_frontier_uses_smaller_model_than_chinchilla():
    N, D, L = dc.constrained_opt(9.3e21, 25e9)
    Nc, Dc = dc.chinchilla_opt(9.3e21)
    assert N < Nc and D > Dc
