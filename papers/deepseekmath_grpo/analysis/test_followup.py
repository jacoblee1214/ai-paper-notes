"""후속 계산(R1, R3, R4, R5)의 점검. 실행: pytest -q deepseekmath_grpo/analysis (R1, R5는 결과 JSON, R3, R4는 함수를 불러와 항등식을 다시 확인)."""
import json
import math
from pathlib import Path

import pytest
import torch

import minimal_impl as m
import r3_shared_params_passk as r3
import r4_length6_enumeration as r4

HERE = Path(__file__).parent
R1 = json.loads((HERE / "r1_digitize_fig5_fig6_results.json").read_text(encoding="utf-8"))
R3 = json.loads((HERE / "r3_shared_params_passk_results.json").read_text(encoding="utf-8"))
R4 = json.loads((HERE / "r4_length6_enumeration_results.json").read_text(encoding="utf-8"))
R5 = json.loads((HERE / "r5_impl_axes_results.json").read_text(encoding="utf-8"))


# ---- R1: 그림 5, 6 ----
def test_fig5_all_methods_share_step_grid_and_start_value():
    for panel in ("GSM8K", "MATH"):
        s = R1["fig5"][panel]["series"]
        grids = {tuple(v["step"]) for v in s.values()}
        assert len(grids) == 1 and next(iter(grids))[0] == 0 and next(iter(grids))[-1] == 8800
        assert len({v["acc"][0] for v in s.values()}) == 1          # 네 곡선이 같은 출발점(Instruct 1.3B)에서 시작


def test_axis_calibration_is_tight():
    for fig in ("fig5", "fig6"):
        for panel in ("GSM8K", "MATH"):
            cal = R1[fig][panel]["_calibration"]
            assert cal["y_fit_max_resid"] < 1e-3 and cal["x_fit_max_resid"] < 0.3


def test_fig6_iteration0_start_equals_table5_instruct_and_branches_continue_previous_curve():
    c = R1["fig6_vs_table5"]
    assert c["GSM8K"]["iteration0_start_vs_table5_instruct"] == [82.9, 82.9] and c["MATH"]["iteration0_start_vs_table5_instruct"] == [46.8, 46.8]
    for panel in ("GSM8K", "MATH"):
        link = R1["fig6_iteration_start_vs_previous_curve"][panel]
        st1 = link["Iteration-1_start"]
        assert st1["acc"] == st1["Iteration-0_acc_at_same_step"][1]         # 반복 1은 반복 0 곡선의 같은 스텝 값에서 시작
        st2 = link["Iteration-2_start"]
        assert abs(st2["acc"] - st2["Iteration-1_acc_at_same_step"][1]) < 0.15


def test_fig5_gap_significance_verdicts():
    g = R1["fig5_derived"]["GSM8K"]["gaps_last_mean"]
    assert g["GRPO+PS - RFT"]["paired_worst_case_p"] < 0.05            # 최악 구성의 짝 검정에서도 유의
    for k in ("GRPO+PS - GRPO+OS", "GRPO+OS - Online RFT", "Online RFT - RFT", "GRPO+PS - Online RFT"):
        assert g[k]["unpaired_p"] > 0.05 and g[k]["paired_worst_case_p"] > 0.05
    for k, v in R1["fig5_derived"]["MATH"]["gaps_last_mean"].items():
        assert v["paired_worst_case_p"] > 0.05


# ---- R3: 공유 파라미터 ----
def test_r3_control_same_correct_class_never_decreases_pass_at_k():
    for G, rows in R3["control_same_correct_class"].items():
        for rho in ("0.0", "0.5", "1.0"):
            assert rows[rho]["min_dp_over_prompts"] > 0
            assert all(rows[rho][f"dPass@{K}"] >= -1e-12 for K in r3.KS)


def test_r3_sharing_flips_sign_of_pass_at_64_and_threshold_is_first_order_root():
    z0, a = r3.make_population(0.25)
    G = 64
    A, B = r3.first_order(z0, a, G, 64)
    assert A > 0 and B < 0
    rho_star = A / (A - B)
    assert (1 - rho_star) * A + rho_star * B == pytest.approx(0.0, abs=1e-15)
    by = R3["main"]["G=64|f=0.25"]["by_rho"]
    assert by["0.0"]["dPass@64"] > 0 > by["1.0"]["dPass@64"]
    assert by["0.5"]["dPass@64"] > 0 > by["0.75"]["dPass@64"]           # rho* = 0.54 (둘 사이)
    assert 0.5 < rho_star < 0.75


def test_r3_zero_sharing_matches_independent_tables():
    z0, a = r3.make_population(0.25)
    lr = R3["main"]["G=64|f=0.25"]["lr"]
    zs = r3.run(z0, a, 64, lr, 0.0)
    manual = z0.clone()
    for _ in range(r3.STEPS):
        manual = manual + lr * r3.grad_z(manual, a, 64)
    assert torch.allclose(zs, manual)


# ---- R4: 길이 6 ----
def test_r4_pair_sum_equals_closed_form_and_dr_grpo_is_true_gradient_direction():
    for T in ("T=3", "T=6"):
        s = R4["length_norm_and_aggregation"][T]["summary"]
        assert s["G2_pairsum_vs_closed_form_max_abs"] < 1e-14
        assert s["G8"]["dr_grpo_mean_const"]["cos_true_mean"] == pytest.approx(1.0, abs=1e-9)
        assert s["G8"]["grpo_nolennorm_std"]["cos_true_mean"] == pytest.approx(1.0, abs=1e-9)
        assert s["G8"]["grpo_lennorm_std"]["cos_true_mean"] < 0.99
    assert R4["length_norm_and_aggregation"]["T=6"]["summary"]["n_leaves"] == 1093


def test_r4_direction_is_independent_of_group_size_for_sequence_level_aggregation():
    s = R4["length_norm_and_aggregation"]["T=6"]["summary"]
    assert s["G8"] == s["G64"] or s["G8"]["grpo_lennorm_std"] == s["G64"]["grpo_lennorm_std"]


def test_r4_gspo_equals_grpo_on_policy_and_k3_gradient_is_prefix_fixed_reverse_kl():
    assert R4["gspo_vs_grpo_G2_T6_seed100"]["on_policy_max_abs_diff_grpo_vs_gspo"] < 1e-15
    for T, rows in R4["k3_gradient_T3_to_T6"].items():
        assert all(r["k3_vs_prefix_fixed_reverse_max_abs"] < 1e-12 for r in rows)
    # 직접 재계산(T = 4, 한 규모)
    seqs, L, th_ref = r4.build(4)
    th0 = th_ref + 0.5 * torch.randn(th_ref.shape, generator=torch.Generator().manual_seed(3))
    th = th0.clone().requires_grad_(True)
    (gk3,) = torch.autograd.grad(m.expected_seq_estimator(th, th_ref, seqs, L, m.k3), th)
    th = th0.clone().requires_grad_(True)
    (grev,) = torch.autograd.grad(m.prefix_fixed_token_kl(th0, th, th_ref, seqs, L, forward=False), th)
    assert (gk3 - grev).abs().max().item() < 1e-12


def test_r4_coef_a_matches_enumeration_for_g3():
    p = 0.35
    a1, a0 = r4.coef_a(p, 3, True)
    # G = 3 전수: 정답 표본 하나가 들어 있을 때 다른 두 표본의 정답 수 K' ~ Bin(2, p)
    exp1 = sum(w * (math.sqrt((3 - (k + 1)) / (k + 1)) if k + 1 < 3 else 0.0) for k, w in enumerate(r4.binom_pmf(2, p)))
    exp0 = sum(w * (-math.sqrt(k / (3 - k)) if k > 0 else 0.0) for k, w in enumerate(r4.binom_pmf(2, p)))
    assert a1 == pytest.approx(exp1) and a0 == pytest.approx(exp0)
    # 이진 보상 E[기울기] = a1 grad p + a0 grad(1 - p) = (a1 - a0) grad p 이므로 c(p, G) = a1 - a0
    c = m.grpo_scale_factor(torch.tensor([p]), 3).item()
    assert c == pytest.approx(a1 - a0, rel=1e-9)


# ---- R5: 구현 선택 ----
def test_r5_ddof1_ratio_and_eps_effect():
    for G in (4, 8, 16, 64):
        row = R5["advantage_values"][f"G={G}"]
        assert row["ddof1_over_pop_ratio_all_K"]["min"] == pytest.approx(math.sqrt((G - 1) / G), rel=1e-12)
        assert row["eps_max_relative_change_of_A+_vs_ddof1_no_eps"]["verl"] < 1e-5
        assert row["eps_max_relative_change_of_A+_vs_ddof1_no_eps"]["trl"] < 1e-3
    assert R5["constant_group"] == {"verl": 0.0, "trl": 0.0}
