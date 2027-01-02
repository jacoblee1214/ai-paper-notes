"""후속 계산(R1–R3)의 점검. 실행: pytest -q dpo/analysis (R1은 결과 JSON만 읽는다. R2, R3는 함수를 불러와 고정점과 방향 항등식을 다시 확인한다)."""
import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import minimal_impl as m
import r2_length_toy as r2
import r3_variant_fixed_points as r3

HERE = Path(__file__).parent
R1 = json.loads((HERE / "r1_digitize_fig2_fig3_results.json").read_text(encoding="utf-8"))
R2 = json.loads((HERE / "r2_length_toy_results.json").read_text(encoding="utf-8"))
R3 = json.loads((HERE / "r3_variant_fixed_points_results.json").read_text(encoding="utf-8"))


# ---- R1: 그림 2·3 벡터 판독 ----
def test_fig2_right_wins_are_multiples_of_one_over_256_and_bars_are_one_se():
    assert R1["derived"]["grid_search_n_max_count_error"][0][1] == 256
    assert R1["derived"]["grid_search_n_max_count_error"][0][0] < 0.02
    lo, hi = R1["derived"]["bar_over_sqrt_p1mp_over_256"]
    assert 0.99 < lo <= hi < 1.01


def test_axis_calibration_is_tight():
    for k in ("fig2_left", "fig2_right", "fig3_left"):
        assert R1[k]["_calibration"]["y_fit_max_resid"] < 1e-3
    assert R1["fig3_right"]["_calibration"]["x_fit_max_resid"] < 0.2      # 단계 축(300 간격)에서 0.2 단계 이하


def test_dpo_frontier_above_ppo_family_and_difference_counts():
    gap = R1["fig2_left_dpo_minus_other_frontier"]
    for name in ("PPO-GT (TRL)", "PPO-GT (our impl.)", "PPO (our impl.)", "Preferred-FT"):
        assert all(v > 0 for v in gap[name] if v is not None)
    d = R1["derived"]["best_case_comparison_n256"]
    assert d["difference_count"] == 12 and d["DPO_temp0"][0] == 158 and d["PPO_temp0"][0] == 146
    assert abs(d["max_discordant_prompts_for_paired_z_gt_1.96"] - (12 / 1.96) ** 2) < 0.1


def test_temperature_robustness_is_large_at_high_temperature():
    z = {t["temp"]: t["z_unpaired"] for t in R1["derived"]["dpo_vs_ppo_by_temperature"]}
    assert z[1.0] > 5 and z[0.01] < 1.5


# ---- R2: 길이가 다른 시퀀스 ----
def test_r2_reference_is_distribution_and_start_has_no_eos():
    ref = r2.seq_logprobs_markov(r2.make_ref(0))
    assert ref.exp().sum().item() == pytest.approx(1.0, abs=1e-12)
    assert r2.N == 30 and int((r2.LENS == 4).sum()) == 16


def test_r2_simpo_fixed_point_is_normalized_global_minimum_with_zero_gradient():
    ref = r2.seq_logprobs_markov(r2.make_ref(0))
    mu = r2.ref_pair_weights(ref)
    g = torch.Generator().manual_seed(11)
    R = torch.randn(r2.N, generator=g)
    lp, c = r2.simpo_fixed_point(R, 1.0)
    assert lp.exp().sum().item() == pytest.approx(1.0, abs=1e-10)
    # 보상 r~ = beta log pi / |y| = R + c
    assert torch.allclose(lp / r2.LENS, R + c, atol=1e-10)
    z = lp.clone().requires_grad_(True)
    L = r2.simpo_loss_population(F.log_softmax(z, -1), R, 1.0, 0.0, mu)
    (gz,) = torch.autograd.grad(L, z)
    assert gz.abs().max().item() < 1e-10
    assert L.item() == pytest.approx(m.population_entropy_floor(R[None], mu).item(), abs=1e-10)


def test_r2_simpo_fixed_point_does_not_depend_on_reference():
    g = torch.Generator().manual_seed(11)
    R = torch.randn(r2.N, generator=g)
    a, _ = r2.simpo_fixed_point(R, 1.0)
    b, _ = r2.simpo_fixed_point(R, 1.0)
    assert torch.equal(a, b)        # 함수 인자에 참조가 없다. 고정점은 (R, beta, 길이)만의 함수


def test_r2_markov_grad_norm_grows_with_length_up_to_three_and_logits_table_is_flat():
    a = R2["A_grad_norm_sq_log_pi_by_length_markov"]
    assert a["1"] < a["2"] < a["3"]
    b = R2["A_grad_norm_sq_log_pi_by_length_logits_table"]
    assert max(b.values()) / min(b.values()) < 1.15


def test_r2_neutral_reward_has_zero_length_correlation_and_dpo_keeps_length():
    assert abs(R2["B_one_step_markov"]["R_length_correlation"]) < 1e-12
    c = R2["C_fixed_points"]["neutral_R0|beta=1.0"]["mean_length"]
    assert abs(c["dpo_fixed_point"] - c["ref"]) < 0.05 and c["simpo_fixed_point"] < c["ref"] - 1.0


# ---- R3: IPO, cDPO, DPOP ----
def test_r3_ipo_fixed_point_zero_gradient_and_bounded_log_ratio():
    for beta in (0.1, 0.5, 1.0):
        lp = r3.ipo_fixed_point(beta)
        assert lp.exp().sum().item() == pytest.approx(1.0, abs=1e-12)
        assert r3.grad_z(lp, beta, "ipo").abs().max().item() < 1e-12
        u = lp - r3.ref
        assert (u.max() - u.min()).item() <= 1.0 / beta + 1e-12


def test_r3_directions_at_reference_are_identical_for_dpo_cdpo_ipo():
    beta = 0.5
    gd = -r3.grad_z(r3.ref, beta, "dpo")
    for kind, kw, ratio in (("cdpo", dict(eps=0.1), 0.8), ("cdpo", dict(eps=0.3), 0.4), ("ipo", {}, 2 / beta**2)):
        gv = -r3.grad_z(r3.ref, beta, kind, **kw)
        assert F.cosine_similarity(gv, gd, dim=0).item() == pytest.approx(1.0, abs=1e-12)
        assert (gv.norm() / gd.norm()).item() == pytest.approx(ratio, rel=1e-9)


def test_r3_dpo_fixed_point_is_zero_gradient_and_cdpo_shrinks_reward_scale():
    beta = 0.5
    opt = m.optimal_logp(r3.ref, r3.R, beta)
    assert r3.grad_z(opt, beta, "dpo").abs().max().item() < 1e-12
    assert r3.grad_z(opt, beta, "cdpo", eps=0.1).abs().max().item() > 1e-4     # cDPO의 고정점은 pi*가 아니다
    s = R3["2_fixed_points"]["beta=0.5"]
    assert s["dpo"]["slope_u_on_R_times_beta"] == pytest.approx(1.0, abs=1e-9)
    assert s["cdpo_eps0.1"]["slope_u_on_R_times_beta"] < 0.8
    assert s["cdpo_eps0.3"]["slope_u_on_R_times_beta"] < s["cdpo_eps0.1"]["slope_u_on_R_times_beta"]
    assert max(s["cdpo_eps0.1"]["newton_grad_trace"][-3:]) < 1e-12


def test_r3_dpop_reference_is_minimizer_above_threshold():
    t = R3["3_dpop_reference_optimality"]
    assert 0 < t["lambda_threshold_for_pi_ref_to_be_minimizer"] < 50
    assert t["min_dirderiv_at_1.5x_threshold"] > -1e-10 and t["min_dirderiv_at_0.5x_threshold"] < -1e-3
