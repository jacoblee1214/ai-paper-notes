"""후속 3편(Wu 외 2507.10532, Chen 외 2512.16912, Yan 외 2601.11061)의 수치를 이 논문 분석과 맞댄다(digitize_followups_results.json이 입력). 난수 없음, 모델 추론 없음.

  W1  Wu 표 2: 접두 40%에서 나머지 문제를 그대로 복원하는 문항 수(EM% x N)와 Qwen2.5-Math-7B 대 Llama3.1-8B의 Fisher 정확 검정(양측).
  W2  Wu 표 4: 같은 모델의 MATH-500 정확도가 디코딩 설정(템플릿 유무, greedy/avg@16)에 따라 얼마나 다른가. 이 논문의 기반 49.4·52.6, 무작위 보상 끝 70.8(= 49.4 + 21.4), 정답 보상 끝 78.5와 문항 수로 대조.
      표 4 안의 산술 이상치(Qwen2.5-Math-7B-Instruct Greedy w/ Template 80% = 3.8, 같은 칸 Avg@16 = 43.66).
  C1  Chen 그림 1: 무작위 보상, 클리핑 끔·켬 각 6회 독립 실행의 MATH500 검증 곡선의 (끝 10점 평균 - 처음 5점 평균)과 Welch t 검정(표본 6개씩이라 참고용).
  Y1  Yan 표 1: 표 안 산술(85.16 = 109/128 등)과 "wrong→right" 선택의 한계.
결과는 followups_analysis_results.json. 실행: python -I analysis/followups_analysis.py (numpy, scipy)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, ttest_ind

HERE = Path(__file__).parent
D = json.load(open(HERE / "digitize_followups_results.json"))
out = {}

# ---- W1
w1 = []
for ds in ("MATH-500", "AMC", "AIME2024", "AIME2025"):
    q, l = D["wu_table2"][f"Qwen2.5-Math-7B|{ds}"], D["wu_table2"][f"Llama3.1-8B|{ds}"]
    N = q["N"]
    for ratio in ("rouge_em_80", "rouge_em_60", "rouge_em_40"):
        cq, cl = q[ratio][1] / 100 * N, l[ratio][1] / 100 * N
        resid = max(abs(cq - round(cq)), abs(cl - round(cl)))
        p = fisher_exact([[round(cq), N - round(cq)], [round(cl), N - round(cl)]])[1]
        w1.append({"dataset": ds, "N": N, "prefix": ratio[-2:] + "%", "qwen_math_7b_em_problems": round(cq), "llama31_8b_em_problems": round(cl), "integer_residual_max": round(resid, 3), "fisher_p_two_sided": float(f"{p:.3g}")})
out["W1_wu_table2"] = w1

# ---- W2
T4 = D["wu_table4_math500_by_config"]
base_cfg = {k.split("|")[1]: v[0] for k, v in T4.items() if k.startswith("Qwen2.5-Math-7B|")}
shao = {"base_fig1_2": 49.4, "base_fig8": 52.6, "random_end": 70.8, "ground_truth_end": 78.5}  # 이 논문(03 §2–§4): 기반 49.4·52.6, 무작위 +21.4, 정답 +29.1
w2 = {"wu_qwen25_math_7b_math500_by_config": base_cfg, "shao": shao, "N": 500}
g = base_cfg["Greedy (w/o Template)"]
w2["random_end_minus_wu_greedy_no_template_points"] = round(shao["random_end"] - g, 1)
w2["random_end_minus_wu_greedy_no_template_problems"] = round((shao["random_end"] - g) * 5)
w2["ground_truth_end_minus_wu_greedy_no_template_problems"] = round((shao["ground_truth_end"] - g) * 5)
w2["wu_greedy_no_template_minus_shao_base_points"] = [round(g - shao["base_fig1_2"], 1), round(g - shao["base_fig8"], 1)]
w2["wu_template_effect_points_greedy"] = round(base_cfg["Greedy (w/ Template)"] - g, 1)
anom = []
for k, v in T4.items():
    if k.endswith("Greedy (w/ Template)"):
        a = T4.get(k.replace("Greedy", "Avg@16"))
        if a and abs(v[1] - a[1]) > 20:
            anom.append({"row": k, "greedy_w_template": v, "avg16_w_template": a})
w2["table4_outlier_cells"] = anom
out["W2_wu_table4"] = w2

# ---- C1
c1 = {}
for name, v in D["chen_fig1"].items():
    gains = np.array([r["gain_points"] for r in v["runs"]])
    starts = np.array([r["start_first5"] for r in v["runs"]]) * 100
    ends = np.array([r["end_last10"] for r in v["runs"]]) * 100
    c1[name] = {"n_runs": len(gains), "gains_points": gains.round(2).tolist(), "mean_gain": round(float(gains.mean()), 2), "sd_gain": round(float(gains.std(ddof=1)), 2), "mean_start": round(float(starts.mean()), 1), "mean_end": round(float(ends.mean()), 1),
                "min_over_run_points": [round(r["min"] * 100, 1) for r in v["runs"]], "n_runs_with_drop_below_start_minus_5": int(sum(1 for r in v["runs"] if r["min"] * 100 < (r["start_first5"] * 100 - 5)))}
ga = np.array([r["gain_points"] for r in D["chen_fig1"]["unclipped"]["runs"]])
gb = np.array([r["gain_points"] for r in D["chen_fig1"]["clipped"]["runs"]])
t = ttest_ind(ga, gb, equal_var=False)
c1["welch_unclipped_vs_clipped"] = {"diff_of_means_points": round(float(ga.mean() - gb.mean()), 2), "t": round(float(t.statistic), 2), "p": round(float(t.pvalue), 3)}
c1["note"] = "검증 곡선은 MATH500 500문항의 pass@1 한 번 측정(1문항 = 0.2점). 실행 6개씩."
out["C1_chen_fig1"] = c1

# ---- Y1
y1 = []
for r in D["yan_table1"]:
    n = r["n"]
    y1.append({**r, "conditional_problems": round(r["conditional_acc_pct"] / 100 * n, 2), "rlvr_problems": round(r["rlvr_acc_pct"] / 100 * n, 2), "gate_fire_fraction": round(r["gate_fired"] / n, 3)})
out["Y1_yan_table1"] = y1
out["Y1_note"] = {"lost_problems_on_wrong_to_right_group": round((100 - 85.16) / 100 * 128, 2), "not_gated_problems": 128 - 79}

json.dump(out, open(HERE / "followups_analysis_results.json", "w"), ensure_ascii=False, indent=1)
for r in w1:
    if r["prefix"] == "40%" or r["dataset"] == "MATH-500":
        print(r)
print(json.dumps(w2, ensure_ascii=False))
print(json.dumps(c1, ensure_ascii=False))
print(json.dumps(y1, ensure_ascii=False))
print(out["Y1_note"])
