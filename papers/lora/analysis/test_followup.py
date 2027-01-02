"""후속 계산(R1–R4)의 점검. 실행: pytest -q lora/analysis (R1, R2, R4는 결과 JSON, R3는 함수를 불러와 닫힌 식을 다시 확인)."""
import json
import math
from pathlib import Path

import pytest
import torch

import minimal_impl as m
import r3_gauge_phi as r3

HERE = Path(__file__).parent
R1 = json.loads((HERE / "r1_merge_cycles_results.json").read_text(encoding="utf-8"))
R2 = json.loads((HERE / "r2_wikisql_threshold_results.json").read_text(encoding="utf-8"))
R3 = json.loads((HERE / "r3_gauge_phi_results.json").read_text(encoding="utf-8"))
R4 = json.loads((HERE / "r4_multistep_scaling_results.json").read_text(encoding="utf-8"))
RC = json.loads((HERE / "run_checks_results.json").read_text(encoding="utf-8"))


# ---- R1 ----
def test_r1_same_adapter_cycles_reach_a_fixed_point_immediately():
    for rel in ("delta_rel=0.01", "delta_rel=0.1"):
        for dt in ("float32", "float16", "bfloat16"):
            for mode in ("exact_delta|same", "stored_delta|same"):
                v = R1[rel][dt][mode]
                assert v["1"]["rel_fro_err"] == v["1000"]["rel_fro_err"] > 0
    assert R1["delta_rel=0.01"]["float64"]["exact_delta|same"]["1000"]["rel_fro_err"] < 1e-15


def test_r1_task_rotation_accumulates_and_orders_by_precision():
    r = R1["delta_rel=0.01"]
    e = {dt: r[dt]["exact_delta|rotate8"]["1000"]["rel_fro_err"] for dt in ("float32", "float16", "bfloat16")}
    assert e["float32"] < e["float16"] <= e["bfloat16"]
    for dt in ("float32", "float16", "bfloat16"):
        v = r[dt]["exact_delta|rotate8"]
        assert v["1000"]["rel_fro_err"] > 3 * v["1"]["rel_fro_err"]
        assert v["10"]["rel_fro_err"] > v["1"]["rel_fro_err"]


def test_r1_single_cycle_matches_03_bf16_order_of_magnitude():
    assert 1e-4 < R1["delta_rel=0.01"]["bfloat16"]["exact_delta|same"]["1"]["rel_fro_err"] < 5e-4


# ---- R2 ----
def test_r2_threshold_numbers():
    assert R2["n_validation"] == 8421
    assert R2["independent_diff_threshold_pt"] == pytest.approx(1.33, abs=0.01)
    assert R2["wilson95_FT"]["half_width"] == pytest.approx(0.0094, abs=2e-4)
    pr = R2["paired_threshold"]["LoRA_4.7M_minus_FT"]
    assert pr["max_discordant_items_for_paired_z_gt_1.96"] == pytest.approx((pr["items"] / 1.96) ** 2)
    assert pr["max_discordant_fraction"] < 0.04


# ---- R3 ----
def test_r3_closed_form_equals_signed_permutation_group_average():
    VA, VB = r3.orth(8, 3, 1), r3.orth(8, 4, 2)
    full = float(m.phi(VA, VB, 3, 4))
    for i, j in ((1, 1), (2, 3), (3, 4)):
        assert r3.group_average(VA, VB, i, j) == pytest.approx(r3.closed_form(i, j, full, 3, 4), abs=1e-11)


def test_r3_gauge_keeps_delta_w_and_row_space_but_moves_phi_from_zero_to_one():
    e = R3["explicit_gauge_endpoints_r8_vs_r64"]
    assert e["delta_W_unchanged_max_abs_diff"] < 1e-12
    assert e["aligned"]["A_row_space_unchanged"] < 1e-12 and e["orthogonal"]["phi_1_1"] < 1e-12
    assert e["aligned"]["phi_8_8"] == pytest.approx(e["orthogonal"]["phi_8_8"], abs=1e-12)      # i = r이면 게이지와 무관
    assert e["both_gauges_aligned"]["phi_1_1"] == pytest.approx(e["both_gauges_aligned"]["sigma_max_M_sq"], abs=1e-10)
    assert e["aligned"]["cond_G"] < 2 and e["orthogonal"]["cond_G"] < 2


def test_r3_haar_average_for_nested_ranks_is_max_ij_over_max_rank():
    h = R3["r8_vs_r64_nested"]["haar_gauge_average_closed_form"]
    assert h["i=1,j=1"] == pytest.approx(1 / 64) and h["i=8,j=8"] == pytest.approx(8 / 64) and h["i=8,j=64"] == pytest.approx(1.0)


# ---- R4 ----
def test_r4_first_step_matches_03_first_step_table():
    for mode in ("alpha_over_r", "alpha_over_sqrt_r", "const"):
        for kind, key in (("adam", "adam_eta=0.01"), ("sgd", "sgd_eta=0.01")):
            ref = RC["first_step_output_change"][f"{mode}/{kind}"]["norm_dh"]
            got = [R4[key][mode]["by_rank"][str(r)]["dh"][0] for r in (8, 32, 64, 128, 256)]
            for a, b in zip(ref, got):
                assert b == pytest.approx(a, rel=2e-3)


def test_r4_adam_alpha_over_r_is_rank_invariant_through_ten_steps_and_other_scalings_are_not():
    inv = R4["adam_eta=0.01"]["alpha_over_r"]["dh_ratio_r256_over_r32"]
    assert all(0.95 < v < 1.05 for v in inv.values())
    other = R4["adam_eta=0.01"]["alpha_over_sqrt_r"]["dh_ratio_r256_over_r32"]
    assert other["1"] > 2 and other["10"] < 1


def test_r4_sgd_alpha_over_r_shrinks_with_rank_and_divergence_flags():
    inv = R4["sgd_eta=0.0001"]["alpha_over_r"]["dh_ratio_r256_over_r32"]
    assert all(v < 0.2 for v in inv.values())
    assert not any(d["diverged"] for d in R4["sgd_eta=0.0001"]["alpha_over_r"]["by_rank"].values())
    assert any(d["diverged"] for d in R4["sgd_eta=0.01"]["const"]["by_rank"].values())
