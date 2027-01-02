"""후속 계산(R4, R5)의 결과 파일 일관성 점검. 실행: pytest -q instructgpt/analysis (PDF와 CSV 없이 결과 JSON만 읽는다)"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
R4 = json.loads((HERE / "r4_digitize_fig1_fig3_results.json").read_text(encoding="utf-8"))
R5 = json.loads((HERE / "r5_length_stats_results.json").read_text(encoding="utf-8"))


def logit(p):
    return math.log(p / (1 - p))


def test_fig1_reference_sft_175b_is_half():
    assert abs(R4["fig1"]["win_rate"]["SFT"][2] - 0.5) < 1e-3
    assert R4["fig3_max_175B_sft_diff_from_half"] < 1e-3


def test_fig1_is_the_bottom_right_panel_of_fig3():
    assert R4["fig1_equals_fig3_bottom_right_max_abs_diff"] < 1e-3


def test_vector_values_close_to_eye_reading_and_calibration_tight():
    assert R4["fig1_max_abs_diff_vs_eye"] < 0.005
    assert R4["fig1"]["_calibration"]["fit_max_resid_win_rate"] < 1e-3
    assert max(R4["fig3"]["_calibration"]["fit_max_resid_win_rate"].values()) < 1e-3


def test_bt_direct_matches_logit_difference():
    w = R4["fig1"]["win_rate"]
    expect = 1 / (1 + math.exp(-(logit(w["PPO-ptx"][0]) - logit(w["GPT"][2]))))
    got = R4["bt_direct"]["1.3B PPO-ptx vs 175B GPT (not in paper)"]
    assert abs(got - expect) < 1e-4
    lo, hi = R4["bt_1p3B_ptx_vs_175B_GPT_delta_ci95"]
    assert lo < got < hi


def test_no_panel_reaches_intro_73_4():
    assert R4["fig3_all_175B_ppo_ptx_max"] < 0.734


def test_paired_diff_equals_difference_of_means():
    for key, t in R5["stats"].items():
        for sz in ("xl", "6b", "175b"):
            d = t[f"ppo-ptx-{sz}"]["words_mean"] - t[f"sft-{sz}"]["words_mean"]
            assert abs(R5["paired"][key][f"ppo-ptx-minus-sft|{sz}"]["mean_diff_words"] - d) < 0.02


def test_every_cell_has_n_100_and_no_text_fields():
    for key, t in R5["stats"].items():
        for m, v in t.items():
            if m.startswith("_"):
                continue
            assert v["n"] == 100
            assert all(isinstance(x, (int, float)) for x in v.values())
