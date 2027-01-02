"""후속 계산(R1, R2)의 빠른 점검. 실행: pytest -q dit/analysis"""
import json
from pathlib import Path

import pytest

import r1_init_scaling as r1
import r2_cross_recipe as r2

HERE = Path(__file__).parent


def test_adaln_zero_forward_and_backward_are_exactly_depth_invariant():
    m = r1.build("adaln_zero", 64, 8, 0)
    res = r1.measure(m, 0)
    assert res["fwd_rms"][-1] == pytest.approx(res["fwd_rms"][0], rel=1e-6)
    assert res["bwd_rms"][0] == pytest.approx(res["bwd_rms"][-1], rel=1e-5)


def test_adaln_without_gate_grows_with_depth_even_when_modulation_is_zero():
    small = r1.measure(r1.build("adaln_zero_mod", 64, 4, 0), 0)
    big = r1.measure(r1.build("adaln_zero_mod", 64, 16, 0), 0)
    assert small["fwd_rms"][-1] / small["fwd_rms"][0] > 1.5
    assert big["fwd_rms"][-1] / big["fwd_rms"][0] > small["fwd_rms"][-1] / small["fwd_rms"][0]


def test_saved_r1_results_consistent_with_e6_of_run_checks():
    d = json.load(open(HERE / "r1_init_scaling_results.json"))
    e6 = json.load(open(HERE / "run_checks_results.json"))["E6_activation_rms_d256_N12_T64"]["adaln"]["final_over_input"]
    assert abs(d["adaln"]["d256_N12"]["fwd_growth_last_over_first"]["mean"] - e6) / e6 < 0.1
    assert d["adaln_zero"]["d256_N24"]["fwd_growth_last_over_first"]["max"] == pytest.approx(1.0, abs=1e-6)


def test_cross_recipe_matches_table4_correlation_and_recipe_offsets():
    R = json.load(open(HERE / "r2_cross_recipe_results.json"))
    assert R["DiT_table4_all12"]["pearson_log10G_FID"] == pytest.approx(-0.930, abs=1e-3)
    assert all(v < 1 for v in R["same_arch_fid_ratio_vs_DiT"]["SiT/DiT"].values())
    assert R["same_arch_fid_ratio_vs_DiT"]["SiT+REPA/DiT"]["XL"] < 0.5
    assert r2.corr([1, 10, 100], [50, 20, 5])["pearson_log10G_FID"] < -0.95
