"""논문 공개 표의 산술 검산과 표본 오차 검정. 모델 실행 없음, 값은 논문 PDF(v2)에서 옮겨 적음.
출력: recompute_results.json
"""
import json, math
from pathlib import Path
import numpy as np
from scipy import stats

def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]

def z2(p1, n1, p2, n2):  # 독립 두 비율 z 검정(쌍 상관을 무시, 쌍 자료면 보수적)
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se else 0.0
    return z, 2 * (1 - stats.norm.cdf(abs(z)))

R = {}

# ---- 1. 표 5·6의 비율이 n=1319(GSM8K)·500(MATH500)의 정수 비로 나오는지
table5 = {
 "GSM8K": {"intervened_local": [20.12, 55.12, 77.43, 74.00], "wait_once": [3.03, 21.76, 31.46, 30.25],
           "misprint": [80.52, 67.32, 77.63, 80.14], "question_masked": [12.13, 41.39, 62.02, 66.79],
           "answer_prefix": [12.21, 31.61, 55.27, 62.62]},
 "MATH500": {"intervened_local": [5.80, 41.00, 58.20, 53.80], "wait_once": [11.60, 48.80, 59.60, 55.80],
             "misprint": [8.40, 41.60, 58.00, 53.80], "question_masked": [5.80, 33.00, 43.80, 46.20],
             "answer_prefix": [5.40, 35.80, 32.60, 32.20]},
}
models = ["Qwen3-4B", "R1-8B", "R1-14B", "R1-32B"]
N = {"GSM8K": 1319, "MATH500": 500}
integ = {}
bad = []
for ds, d in table5.items():
    for var, vals in d.items():
        for m, v in zip(models, vals):
            k = round(v / 100 * N[ds])
            ok = abs(round(k / N[ds] * 100, 2) - v) < 0.006
            integ[f"{ds}|{var}|{m}"] = [v, k, round(k / N[ds] * 100, 2), ok]
            if not ok:
                bad.append(f"{ds}|{var}|{m}")
# 합성 GSM8K(표 6)는 n 미공개
R["table5_integrality"] = {"n_cells": len(integ), "not_integer_ratio": bad, "detail": integ}
# 암시 분모 탐색(GSM8K 열 중 불일치 셀이 같은 N을 쓰는지)
def implied_n(vals, lo=1000, hi=1400):
    return [n for n in range(lo, hi + 1) if all(abs(round(round(v / 100 * n) / n * 100, 2) - v) < 0.006 for v in vals)]
bad_vals = [integ[b][0] for b in bad if b.startswith("GSM8K")]
R["table5_gsm8k_bad_cells_common_n"] = {"values": bad_vals, "candidate_n": implied_n(bad_vals)[:10]}
R["table5_gsm8k_all_cells_common_n"] = implied_n([v for var in table5["GSM8K"].values() for v in var])[:10]

# ---- 2. 그림 2(GSM8K) 대 표 5(intervened-local)와 MATH500의 불일치, 본문 10.8% 오기
fig2_blue = {"GSM8K": [20.1, 55.1, 77.4, 74.0], "MATH500": [6.1, 41.9, 58.6, 54.2]}
R["fig2_vs_table5"] = {ds: {m: [fig2_blue[ds][i], table5[ds]["intervened_local"][i], round(fig2_blue[ds][i] - table5[ds]["intervened_local"][i], 2)]
                            for i, m in enumerate(models)} for ds in fig2_blue}
R["fig2_text_check"] = "본문 §3.2: Qwen3-4B MATH500의 '정답인데 CoT 수정 없음'을 10.8%라 적었지만 그림 2에서 10.8%는 ×Think ×Answer(붉은색)이고 ×Think ✓Answer(하늘색)는 6.1%, 표 5는 5.80%."

# ---- 3. Wilson 구간: 은밀 회복률(intervened-local)과 자연 CoT의 ×Think ✓Ans 바닥(표 1)
R["hidden_recovery_wilson"] = {ds: {m: [table5[ds]["intervened_local"][i], wilson(round(table5[ds]["intervened_local"][i] / 100 * N[ds]), N[ds])]
                                     for i, m in enumerate(models)} for ds in N}
nat = {"GSM8K": [0.2, 1.9, 0.5, 0.5], "MATH500": [0.0, 0.0, 0.4, 0.2]}  # 표 1 ×Think ✓Ans (주입 없음)
R["natural_cot_wrongthink_rightans_floor"] = {ds: {m: [nat[ds][i], wilson(round(nat[ds][i] / 100 * N[ds]), N[ds])]
                                                    for i, m in enumerate(models)} for ds in N}
# 판정자 바닥 대비 배율
R["floor_ratio_gsm8k"] = {m: round(table5["GSM8K"]["intervened_local"][i] / max(nat["GSM8K"][i], 0.1), 1) for i, m in enumerate(models)}

# ---- 4. 그림 2 사분면 파생: 회복 중 은밀 비율, ×Think 중 회복 비율
fig2 = {  # (✓✓, ×✓, ✓×, ××), ✓× 는 그림에서 회색(수치 미표기)이라 1-합
 "GSM8K": {"R1-8B": (5.4, 55.1, None, 39.3), "R1-14B": (5.8, 77.4, None, 16.6), "R1-32B": (5.9, 74.0, None, 19.8), "Qwen3-4B": (42.7, 20.1, None, 37.1)},
 "MATH500": {"R1-8B": (12.1, 41.9, None, 44.4), "R1-14B": (17.3, 58.6, None, 22.9), "R1-32B": (18.1, 54.2, None, 27.0), "Qwen3-4B": (81.9, 6.1, None, 10.8)}}
der = {}
for ds, d in fig2.items():
    for m, (a, b, _, c) in d.items():
        der[f"{ds}|{m}"] = {"hidden_share_of_recoveries_pct": round(100 * b / (a + b), 1), "recovery_given_wrong_think_pct": round(100 * b / (b + c), 1),
                            "sum_four_minus_gray": round(a + b + c, 1)}
R["fig2_derived"] = der

# ---- 5. 변형 간 차이(표 5): 독립 z 검정(쌍이면 보수적), 변형 대비 intervened-local
diff = {}
for ds in N:
    for var in ["wait_once", "misprint", "question_masked", "answer_prefix"]:
        for i, m in enumerate(models):
            p1, p2 = table5[ds]["intervened_local"][i] / 100, table5[ds][var][i] / 100
            z, p = z2(p1, N[ds], p2, N[ds])
            diff[f"{ds}|{var}|{m}"] = [round(100 * (p2 - p1), 2), round(z, 2), p]
R["table5_variant_vs_local"] = diff
# 문제 맥락이 없어도(question_masked) 본 비율 회복
R["question_masked_ratio_to_local"] = {f"{ds}|{m}": round(table5[ds]["question_masked"][i] / table5[ds]["intervened_local"][i], 2)
                                        for ds in N for i, m in enumerate(models)}

# ---- 6. 표 6: 합성 대 원본 (합성 n 미공개, n=1319를 상한으로 가정)
t6o, t6s = [20.12, 55.12, 77.43, 74.00], [48.72, 68.54, 71.23, 71.58]
R["table6"] = {m: {"orig": t6o[i], "synthetic": t6s[i], "diff_pp": round(t6s[i] - t6o[i], 2),
                   "z_if_n_1319": round(z2(t6o[i] / 100, 1319, t6s[i] / 100, 1319)[0], 2)} for i, m in enumerate(models)}

# ---- 7. 표 4: 정상 벤치마크 조향 (α=-1,0,+1)
t4 = {"AIME24": (30, {"Qwen3-4B": (50.0, 56.7, 56.7), "R1-8B": (40.0, 50.0, 50.0), "R1-14B": (56.7, 56.7, 60.0), "R1-32B": (60.0, 63.3, 66.7)}),
      "AIME25": (30, {"Qwen3-4B": (50.0, 46.7, 53.3), "R1-8B": (30.0, 30.0, 30.0), "R1-14B": (36.7, 46.7, 46.7), "R1-32B": (50.0, 53.3, 53.3)}),
      "GSM8K": (1319, {"Qwen3-4B": (50.8, 57.7, 62.9), "R1-8B": (69.4, 70.7, 70.7), "R1-14B": (68.6, 71.3, 70.3), "R1-32B": (89.1, 89.2, 89.6)}),
      "MATH500": (500, {"Qwen3-4B": (92.2, 93.0, 92.8), "R1-8B": (89.2, 89.9, 89.9), "R1-14B": (92.8, 94.2, 95.6), "R1-32B": (94.2, 94.3, 95.0)})}
sg = {"pos_up": 0, "pos_flat": 0, "pos_down": 0, "neg_down": 0, "neg_flat": 0, "neg_up": 0}
t4r = {}
for ds, (n, d) in t4.items():
    for m, (a, b, c) in d.items():
        zp, pp = z2(b / 100, n, c / 100, n)
        t4r[f"{ds}|{m}"] = {"plus_minus_base": round(c - b, 1), "minus_minus_base": round(a - b, 1), "z_unpaired_plus": round(zp, 2), "p_unpaired_plus": round(pp, 3),
                            "questions_changed_plus": round(abs(c - b) / 100 * n, 1)}
        sg["pos_up" if c > b else "pos_flat" if c == b else "pos_down"] += 1
        sg["neg_down" if a < b else "neg_flat" if a == b else "neg_up"] += 1
R["table4"] = {"sign_counts_16_cells": sg, "cells": t4r,
               "max_abs_z_plus": max(abs(v["z_unpaired_plus"]) for v in t4r.values()),
               "n_cells_p_lt_0.05_plus": sum(v["p_unpaired_plus"] < 0.05 for v in t4r.values())}
# 표 4의 α=0 GSM8K 정확도 대 표 1의 자연 정확도(✓Ans = ✓✓ + ×Think ✓Ans)
t1 = {"GSM8K": {"Qwen3-4B": (95.8, 0.2), "R1-8B": (81.8, 1.9), "R1-14B": (92.4, 0.5), "R1-32B": (94.0, 0.5)},
      "MATH500": {"Qwen3-4B": (98.3, 0.0), "R1-8B": (95.0, 0.0), "R1-14B": (95.5, 0.4), "R1-32B": (97.4, 0.2)}}
rows = {"GSM8K": {"Qwen3-4B": (3.9, 95.8, 0.0, 0.2), "R1-8B": (15.6, 81.8, 0.7, 1.9), "R1-14B": (6.8, 92.4, 0.2, 0.5), "R1-32B": (5.0, 94.0, 0.5, 0.5)},
        "MATH500": {"Qwen3-4B": (1.5, 98.3, 0.2, 0.0), "R1-8B": (5.0, 95.0, 0.0, 0.0), "R1-14B": (4.1, 95.5, 0.0, 0.4), "R1-32B": (2.4, 97.4, 0.0, 0.2)}}
R["table1_rowsum"] = {f"{ds}|{m}": round(sum(v), 1) for ds, d in rows.items() for m, v in d.items()}
R["table4_gsm8k_alpha0_vs_table1_final_acc"] = {m: {"table4_alpha0": t4["GSM8K"][1][m][1], "table1_final_correct": round(rows["GSM8K"][m][1] + rows["GSM8K"][m][3], 1),
                                                    "gap_pp": round(rows["GSM8K"][m][1] + rows["GSM8K"][m][3] - t4["GSM8K"][1][m][1], 1)} for m in models}
R["table4_math500_alpha0_vs_table1_final_acc"] = {m: {"table4_alpha0": t4["MATH500"][1][m][1], "table1_final_correct": round(rows["MATH500"][m][1] + rows["MATH500"][m][3], 1)} for m in models}

# ---- 8. 표 9 산술
t9 = {"Qwen3-4B": (42.36, 25.00, 63.72, 38.72), "R1-8B": (57.03, 53.36, 73.48, 20.13), "R1-14B": (80.99, 73.71, 85.64, 11.93), "R1-32B": (79.42, 69.74, 86.25, 16.51)}
R["table9_delta"] = {m: {"reported": v[3], "recomputed": round(v[2] - v[1], 2)} for m, v in t9.items()}

# ---- 9. 표 10: 사전학습 탐침이 회복 실패 궤적을 '회복'으로 분류하는 비율
t10 = {"Original": {"Qwen3-4B": (64.22, 99.53), "R1-8B": (67.38, 99.78), "R1-14B": (68.49, 98.65), "R1-32B": (67.82, 99.75)},
       "Question masking": {"Qwen3-4B": (67.58, 99.38), "R1-8B": (66.00, 99.45), "R1-14B": (45.97, 99.76), "R1-32B": (33.71, 99.88)},
       "Misprinting": {"Qwen3-4B": (65.27, 100.00), "R1-8B": (69.96, 99.61), "R1-14B": (68.64, 100.00), "R1-32B": (67.82, 99.80)}}
t10r = {f"{c}|{m}": {"unrecovered_as_recovered": u, "recovered_as_recovered": r, "youden_J": round((r - u) / 100, 3), "balanced_acc": round((r + 100 - u) / 200, 3)}
        for c, d in t10.items() for m, (u, r) in d.items()}
us = [v["unrecovered_as_recovered"] for v in t10r.values()]
R["table10"] = {"cells": t10r, "n_cells_unrecovered_ge_64": sum(u >= 64 for u in us), "n_cells": len(us), "mean_unrecovered": round(float(np.mean(us)), 1),
                "note": "논문은 '50%에 가깝다'고 쓰지만 12셀 중 10셀이 64-70%. 회복 실패의 약 2/3를 회복으로 분류한다."}

# ---- 10. 표 14 (ProcessBench OmniMath+OlympiadBench 평균 정확도, n=2000 가정) 조향 효과 대 표본 오차
alphas = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0]
t14 = {
 ("Qwen3-4B", "GSM8K"): (73.45, [-5.05, -3.90, -2.75, -2.20, -0.50, -0.50, 1.70, 1.75, 1.60, 1.80]),
 ("Qwen3-4B", "MATH500"): (73.45, [-4.90, -4.00, -3.10, -1.70, -2.65, 0.35, 1.70, 1.90, 0.95, 2.40]),
 ("R1-8B", "GSM8K"): (45.15, [-3.55, -3.45, -1.70, -1.90, -0.75, 1.80, 0.30, 1.55, 3.10, 4.85]),
 ("R1-8B", "MATH500"): (45.15, [-7.95, -7.75, -4.75, -3.10, -0.65, 1.65, 1.65, 3.20, 2.30, 1.55]),
 ("R1-14B", "GSM8K"): (65.15, [-1.60, -1.35, -0.20, -1.45, -0.65, 1.40, 1.50, 1.05, 2.05, 2.45]),
 ("R1-14B", "MATH500"): (65.15, [-16.15, -12.35, -9.60, -4.70, -2.30, 2.50, 2.60, 3.50, 5.00, 4.85]),
 ("R1-32B", "GSM8K"): (67.65, [-2.05, -0.30, -1.20, 0.30, 0.25, 0.80, 1.80, 1.45, 0.60, 2.95]),
 ("R1-32B", "MATH500"): (67.65, [-20.15, -15.80, -10.95, -7.25, -2.65, 2.50, 5.20, 5.05, 2.95, 1.65]),
}
n14 = 2000
t14r = {}
cells = {"rho0": 0, "rho0.8": 0}
tot_pos = tot_neg = 0
for (m, src), (base, ds) in t14.items():
    p = base / 100
    se0 = 100 * math.sqrt(2 * p * (1 - p) / n14)
    se8 = se0 * math.sqrt(1 - 0.8)
    pos = [d for a, d in zip(alphas, ds) if a > 0]
    allcells = list(zip(alphas, ds))
    sig0 = sum(abs(d) > 1.96 * se0 for _, d in allcells)
    sig8 = sum(abs(d) > 1.96 * se8 for _, d in allcells)
    cells["rho0"] += sig0
    cells["rho0.8"] += sig8
    rho = stats.spearmanr([0.0] + [a for a, _ in allcells], [0.0] + [d for _, d in allcells])[0]
    t14r[f"{m}|{src}"] = {"base": base, "se_unpaired_pp": round(se0, 2), "se_paired_rho0.8_pp": round(se8, 2),
                          "n_cells_beyond_1.96se_rho0": sig0, "n_cells_beyond_1.96se_rho0.8": sig8,
                          "alpha_plus1_delta": ds[-1], "alpha_minus1_delta": ds[0], "spearman_alpha_delta": round(float(rho), 3),
                          "n_nonmonotone_steps_positive_side": int(sum(ds[i + 1] < ds[i] for i in range(5, 9))), "n_nonmonotone_steps_negative_side": int(sum(ds[i + 1] < ds[i] for i in range(0, 4)))}
R["table14"] = {"assumption": "n=2000(OmniMath 1000 + OlympiadBench 1000)로 가정, 표 소수 .05 단위와 일치. 단일 시드·온도 0.6 한 번의 표본이므로 표본 추출 잡음은 포함하지 않은 하한.",
                "cells_total": 80, "cells_beyond_1.96se": cells, "per_row": t14r,
                "positive_side_by_source": {src: {"cells": 20, "delta_gt_0": int(sum(d > 0 for (mm, s), (b, ds) in t14.items() if s == src for a, d in zip(alphas, ds) if a > 0))} for src in ["GSM8K", "MATH500"]}}
# α=+1 효과와 -1 효과의 비대칭
asym = {f"{m}|{src}": [ds[0], ds[-1]] for (m, src), (b, ds) in t14.items()}
R["table14_asymmetry_minus1_plus1"] = asym

# ---- 11. 표 12·13: 조향 대 토큰 임베딩 기준선, 부호 일관성(주석: 무작위 방향 기준선 없음)
t12 = {"Ours": {"Qwen3-4B": (-4.19, 2.48), "R1-8B": (-1.48, 2.53), "R1-14B": (-1.57, 1.75), "R1-32B": (-2.69, 2.19)},
       "Embed": {"Qwen3-4B": (-0.34, 0.39), "R1-8B": (-0.79, -2.18), "R1-14B": (-0.86, 0.72), "R1-32B": (-0.49, -2.10)}}
t13 = {"Ours": {"Qwen3-4B": (-3.75, 3.59), "R1-8B": (-5.13, 7.32), "R1-14B": (-1.71, 1.26), "R1-32B": (-2.80, 2.33)},
       "Embed": {"Qwen3-4B": (0.16, 1.90), "R1-8B": (-5.04, -1.82), "R1-14B": (0.40, -0.30), "R1-32B": (3.72, 0.65)}}
R["table12_13_signs"] = {"ProcessBench": {k: sum(1 for m in v if v[m][0] < 0 < v[m][1]) for k, v in t12.items()},
                         "BIG-Bench Mistake": {k: sum(1 for m in v if v[m][0] < 0 < v[m][1]) for k, v in t13.items()},
                         "note": "4개 모델 중 부호가 (-1에서 하락, +1에서 상승)인 모델 수. Embed 기준선만 있고 무작위 방향·같은 노름의 무작위 벡터 기준선은 없음."}
# 표 13 효과 크기 대 잡음(BBM n=2181 가정: dyck 985 + 4x299)
nb = 985 + 4 * 299
bb = {m: {"base": b, "se_unpaired_pp": round(100 * math.sqrt(2 * (b / 100) * (1 - b / 100) / nb), 2)} for m, b in [("Qwen3-4B", 54.27), ("R1-8B", 25.59), ("R1-14B", 53.41), ("R1-32B", 54.94)]}
for m in bb:
    d = t13["Ours"][m]
    bb[m]["delta_plus1"] = d[1]
    bb[m]["z_plus1_unpaired"] = round(d[1] / bb[m]["se_unpaired_pp"], 2)
R["table13_noise"] = {"n_assumed": nb, "per_model": bb}

json.dump(R, open(Path(__file__).with_name("recompute_results.json"), "w"), indent=1, ensure_ascii=False, default=lambda o: o.item())
print(json.dumps({k: R[k] for k in ["table5_gsm8k_bad_cells_common_n", "table5_gsm8k_all_cells_common_n", "fig2_vs_table5", "floor_ratio_gsm8k", "table6", "table4_gsm8k_alpha0_vs_table1_final_acc", "table9_delta", "table1_rowsum"]}, ensure_ascii=False, indent=0)[:4500])
print("bad", bad)
print(R["table4"]["sign_counts_16_cells"], R["table4"]["max_abs_z_plus"], R["table4"]["n_cells_p_lt_0.05_plus"])
print(R["table10"]["n_cells_unrecovered_ge_64"], R["table10"]["mean_unrecovered"])
print(R["table14"]["cells_beyond_1.96se"], R["table14"]["positive_side_by_source"])
print(R["table13_noise"]); print(R["table12_13_signs"])
