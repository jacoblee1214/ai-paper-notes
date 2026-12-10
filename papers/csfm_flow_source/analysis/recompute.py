"""CSFM 인쇄된 표 재계산과 표본 오차 점검(표에 인쇄된 숫자만 사용, 시뮬레이션 없음).

  T1  표 1·2·4·7: 절대·상대 차이, 파라미터 맞춘 기준선 대비, 비교 쌍별 z (가정한 FID 변동 SD 3종)
  T2  표 3·9·10: GenEval 총점 재계산, 범주별 Wilson 구간·z (GenEval 범주별 프롬프트 수는 외부 지식), DPG-Bench 민감도
  T3  표 8: 다양성 ± 해석 두 가지
  T4  v1 대 v2 표 2 차이, 그림 4 수치의 상대 변화, 수렴 속도 3.01×의 기준 의존성
실행: python3 -I analysis/recompute.py -> recompute_results.json
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "recompute_results.json"
res = {}

# ---------------------------------------------------------------- 인쇄된 값
T1 = {  # 표 1: FID, CLIP, IS, sFID, Prec, Recall, FDD, VQAScore
    "FM_Lightning": (3.721, .3283, 169.2, 6.175, .7977, .5718, 87.65, .2130),
    "FM_MMDiT": (3.412, .3399, 186.1, 6.507, .7906, .5747, 78.39, .4710),
    "FM_UNDiT": (3.036, .3398, 187.0, 5.859, .7917, .5881, 69.08, .4819),
    "FM_UNDiT_dagger": (2.925, .3396, 189.1, 5.730, .7898, .5974, 65.29, .4797),
    "src_KL": (2.904, .3405, 190.1, 5.671, .7869, .5913, 65.92, .4854),
    "src_VarReg": (2.765, .3404, 195.6, 5.630, .7921, .5958, 60.64, .4747),
    "src_MSE_VarReg": (2.942, .3410, 195.5, 6.247, .7896, .5902, 69.89, .5006),
    "CSFM_UNDiT_CLIP": (2.453, .3420, 203.7, 5.491, .7947, .6029, 54.00, .5105),
    "CSFM_Lightning": (3.041, .3363, 191.9, 5.972, .7961, .5791, 68.64, .3283),
    "CSFM_MMDiT": (3.051, .3415, 199.0, 6.339, .7978, .5745, 69.64, .4994),
    "CSFM_Qwen3": (2.519, .3409, 200.5, 5.465, .7953, .6009, 54.84, .5215),
}
fid = {k: v[0] for k, v in T1.items()}
rel = lambda a, b: (a - b) / b
t1 = {"backbone_gain": {}}
for bb, fm, cs in (("LightningDiT", "FM_Lightning", "CSFM_Lightning"), ("MMDiT", "FM_MMDiT", "CSFM_MMDiT"), ("UnifiedNextDiT", "FM_UNDiT", "CSFM_UNDiT_CLIP")):
    t1["backbone_gain"][bb] = {"FM_FID": fid[fm], "CSFM_FID": fid[cs], "abs": fid[cs] - fid[fm], "rel": rel(fid[cs], fid[fm]),
                              "CLIP_abs": T1[cs][1] - T1[fm][1], "FDD_rel": rel(T1[cs][6], T1[fm][6])}
t1["vs_param_matched_dagger"] = {"abs": fid["CSFM_UNDiT_CLIP"] - fid["FM_UNDiT_dagger"], "rel": rel(fid["CSFM_UNDiT_CLIP"], fid["FM_UNDiT_dagger"]),
                                 "dagger_vs_FM_abs": fid["FM_UNDiT_dagger"] - fid["FM_UNDiT"]}
t1["ablation_steps"] = {
    "KL_vs_FM": fid["src_KL"] - fid["FM_UNDiT"],
    "VarReg_vs_FM": fid["src_VarReg"] - fid["FM_UNDiT"],
    "VarReg_vs_KL": fid["src_VarReg"] - fid["src_KL"],
    "MSE_vs_VarRegOnly": fid["src_MSE_VarReg"] - fid["src_VarReg"],
    "CosSim_vs_VarRegOnly": fid["CSFM_UNDiT_CLIP"] - fid["src_VarReg"],
    "Qwen3_vs_CLIP": fid["CSFM_Qwen3"] - fid["CSFM_UNDiT_CLIP"],
    "MMDiT_vs_Lightning_in_CSFM": fid["CSFM_MMDiT"] - fid["CSFM_Lightning"],
}
t1["share_of_total_gain_from_alignment"] = (fid["src_VarReg"] - fid["CSFM_UNDiT_CLIP"]) / (fid["FM_UNDiT"] - fid["CSFM_UNDiT_CLIP"])
t1["share_of_total_gain_from_source_alone_VarReg"] = (fid["FM_UNDiT"] - fid["src_VarReg"]) / (fid["FM_UNDiT"] - fid["CSFM_UNDiT_CLIP"])
t1["share_of_total_gain_from_dagger_baseline"] = (fid["FM_UNDiT"] - fid["FM_UNDiT_dagger"]) / (fid["FM_UNDiT"] - fid["CSFM_UNDiT_CLIP"])

# 표 2 (UnifiedNextDiT, CLIP, 100K): FID, CLIP, IS, FDD, VQAScore
T2 = {"Standard FM": (3.036, .3398, 187.0, 69.08, .4819), "CrossFlow": (2.957, .3301, 182.8, 66.21, .2613),
      "C2OT": (3.365, .3406, 184.3, 78.72, .4890), "CPD": (3.219, .3327, 190.2, 80.48, .4113),
      "CAR-Flow": (2.929, .3408, 192.8, 66.38, .4872), "CSFM": (2.453, .3420, 203.7, 54.00, .5105)}
base = T2["Standard FM"]
t2 = {k: {"FID_abs": v[0] - base[0], "FID_rel": rel(v[0], base[0])} for k, v in T2.items()}
t2["CSFM_best_on_all_five"] = all(
    (T2["CSFM"][i] <= min(v[i] for k, v in T2.items())) if i in (0, 3) else (T2["CSFM"][i] >= max(v[i] for v in T2.values()))
    for i in range(5))
t2["CSFM_vs_best_baseline_FID"] = T2["CSFM"][0] - min(v[0] for k, v in T2.items() if k != "CSFM")
t2["n_baselines_better_than_FM_on_FID"] = sum(1 for k, v in T2.items() if k not in ("CSFM", "Standard FM") and v[0] < base[0])
res["T1_table1_2"] = t1
res["T1_table2"] = t2

# 표 7: 안내, 표 4: 조건 주입
T7 = {"FM": 3.036, "FM+CFG": 2.801, "FM+AG": 2.673, "CSFM": 2.453, "CSFM+AG": 2.016}
res["T1_table7_guidance"] = {"CFG_gain_on_FM": T7["FM+CFG"] - T7["FM"], "AG_gain_on_FM": T7["FM+AG"] - T7["FM"],
                             "AG_gain_on_CSFM": T7["CSFM+AG"] - T7["CSFM"],
                             "CSFM_unguided_vs_FM+AG": T7["CSFM"] - T7["FM+AG"],
                             "CSFM+AG_vs_FM+AG": T7["CSFM+AG"] - T7["FM+AG"],
                             "FM+CFG_CLIP_exceeds_val_caption_CLIP_0.3452": 0.3463 > 0.3452}
T4 = {"flow_uncond_src": (3.167, .3335), "flow_cond_noalign": (3.188, .3354), "flow_cond_align": (3.041, .3363)}
res["T1_table4"] = {"cond_on_v_effect_FID": T4["flow_cond_noalign"][0] - T4["flow_uncond_src"][0],
                    "align_effect_FID": T4["flow_cond_align"][0] - T4["flow_cond_noalign"][0],
                    "unconditional_flow_with_source_vs_Gaussian_conditional_LightningDiT": T4["flow_uncond_src"][0] - fid["FM_Lightning"],
                    "note": "'조건을 flow에 넣으면 FID가 나빠진다'는 근거가 0.021(FID 3.17 수준의 0.7%)이다."}

# 변동 SD 가정에 따른 z (학습 시드 SD는 어느 표에도 없다. 외부 가정이며 값 자체가 결과가 아니다)
pairs = {
    "CSFM vs FM (표 1)": 2.453 - 3.036, "CSFM vs FM† (표 1)": 2.453 - 2.925, "VarReg vs KL": 2.765 - 2.904,
    "CosSim vs MSE": 2.453 - 2.942, "CosSim vs VarReg만": 2.453 - 2.765, "Qwen3 vs CLIP (CSFM)": 2.519 - 2.453,
    "MMDiT vs LightningDiT (CSFM)": 3.051 - 3.041, "CAR-Flow vs FM": 2.929 - 3.036, "CrossFlow vs FM": 2.957 - 3.036,
    "CSFM vs CAR-Flow": 2.453 - 2.929, "FM+CFG vs FM": 2.801 - 3.036, "표4: 조건 주입 효과": 3.188 - 3.167,
}
sens = {}
for sd in (0.03, 0.06, 0.10):
    sens[f"SD={sd}"] = {k: abs(v) / (sd * math.sqrt(2)) for k, v in pairs.items()}
res["T1_noise_sensitivity"] = {"assumption": "FID는 학습 시드당 SD를 가정(0.03/0.06/0.10). 논문에는 시드 1개, 표준편차 없음. z=|차이|/(SD·√2)", "pairs_diff": pairs, "z": sens,
                               "smallest_diff_with_z_gt_2_at_SD": {f"{sd}": 2 * sd * math.sqrt(2) for sd in (0.03, 0.06, 0.10)}}


# ---------------------------------------------------------------- GenEval / DPG
def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


GE = {"Single Obj.": (.99, .98), "Two Obj.": (.87, .88), "Counting": (.63, .65), "Colors": (.85, .90), "Position": (.76, .79), "Color Attri.": (.53, .59)}
n_prompts = {"Single Obj.": 80, "Two Obj.": 99, "Counting": 80, "Colors": 94, "Position": 100, "Color Attri.": 100}  # GenEval 원 논문 구성(외부 지식)
fm = [v[0] for v in GE.values()]
cs = [v[1] for v in GE.values()]
ge = {"overall_FM_recomputed": sum(fm) / 6, "overall_CSFM_recomputed": sum(cs) / 6, "printed": (0.77, 0.80), "cat": {}}
var_fm = var_cs = 0.0
for k, (a, b) in GE.items():
    n = n_prompts[k]
    se = math.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    ge["cat"][k] = {"FM": a, "CSFM": b, "diff": b - a, "n_prompts_external": n, "z_unpaired_prompt_level": (b - a) / se,
                    "z_if_4_images_independent": (b - a) / (se / 2), "wilson_FM": wilson(a, n), "wilson_CSFM": wilson(b, n)}
    var_fm += a * (1 - a) / n
    var_cs += b * (1 - b) / n
se_overall = math.sqrt(var_fm + var_cs) / 6
ge["overall"] = {"diff": sum(cs) / 6 - sum(fm) / 6, "se_unpaired_prompt_level": se_overall, "z_prompt_level": (sum(cs) / 6 - sum(fm) / 6) / se_overall,
                 "z_if_4_images_independent": (sum(cs) / 6 - sum(fm) / 6) / (se_overall / 2)}
res["T2_geneval"] = ge
dpg = {"overall": (78.31, 81.11), "diff": 81.11 - 78.31, "n_prompts_external": 1065, "sensitivity": {}}
for sd in (15, 25, 35):  # 프롬프트별 점수 SD(점) 가정
    se = sd * math.sqrt(2) / math.sqrt(1065)
    dpg["sensitivity"][f"per_prompt_SD={sd}"] = {"SE_diff_unpaired": se, "z": dpg["diff"] / se}
dpg["category_gain"] = {"Global": 84.80 - 81.46, "Entity": 88.80 - 87.04, "Attribute": 85.93 - 85.06, "Relation": 93.23 - 92.80, "Other": 76.00 - 75.60}
res["T2_dpg"] = dpg
res["T2_table3_context"] = {"Sana_0.6B_to_1.6B_GenEval": 0.66 - 0.64, "BLIP3o_4B_to_8B_GenEval": 0.84 - 0.81, "CSFM_gain_GenEval": 0.03,
                            "Sana_0.6B_to_1.6B_DPG": 84.80 - 83.60, "BLIP3o_4B_to_8B_DPG": 81.60 - 79.36, "CSFM_gain_DPG": 81.11 - 78.31,
                            "note": "CSFM 1.3B(0.80/81.11)는 모든 비교 모델과 다른 학습 데이터(BLIP3o 36M+60K)·해상도 224·SigLIP2 RAE를 쓴 자체 기준선 대비 차이다."}

# ---------------------------------------------------------------- 다양성
mm = {"FM": (9.6224, .3837), "FM+CFG": (8.2333, .3300), "CSFM": (9.2367, .3702)}
t3 = {"CSFM_vs_FM_abs": mm["CSFM"][0] - mm["FM"][0], "CSFM_vs_FM_rel": rel(mm["CSFM"][0], mm["FM"][0]),
      "CFG_vs_FM_rel": rel(mm["FM+CFG"][0], mm["FM"][0])}
for name, n in (("pm_is_SD_over_5_repeats", 5), ("pm_is_SD_over_500_prompts", 500)):
    se = math.sqrt(mm["CSFM"][1] ** 2 / n + mm["FM"][1] ** 2 / n)
    t3[name] = {"SE_diff": se, "z_CSFM_vs_FM": abs(t3["CSFM_vs_FM_abs"]) / se,
                "z_CFG_vs_FM": abs(mm["FM+CFG"][0] - mm["FM"][0]) / math.sqrt(mm["FM+CFG"][1] ** 2 / n + mm["FM"][1] ** 2 / n)}
t3["note"] = "표 8의 ±가 무엇의 표준편차인지 논문에 없다. 두 해석 모두 계산."
res["T3_diversity"] = t3

# ---------------------------------------------------------------- v1 vs v2, 그림 4, 수렴 속도
res["T4_v1_v2"] = {"table2_FM_row": {"v1": (2.925, .3396), "v2": (3.036, .3398), "note": "v1의 'Standard FM'은 파라미터 맞춘 † 행의 값. v2는 † 아닌 기준선"},
                   "table2_CSFM_CLIP": {"v1": .3433, "v2": .3420, "note": "v1 표 2의 CLIP 0.3433은 표 1·표 3의 CSFM(0.3420)과 달랐고 +AG 값(0.3433)과 같았다. v2에서 0.3420으로 정정."},
                   "v1_CSFM_vs_FM_FID_gain_if_dagger_baseline": 2.453 - 2.925, "v2_CSFM_vs_FM_FID_gain": 2.453 - 3.036}
res["T4_fig4"] = {"fewstep_FM_50to3_degrade": 12.47, "fewstep_CSFM_50to3_degrade": 8.75, "ratio": 8.75 / 12.47,
                  "reflow_FM_50to2": 11.75, "reflow_CSFM_50to2": 3.51, "ratio_reflow": 3.51 / 11.75,
                  "note": "50 NFE FID는 CSFM이 더 낮으므로 '악화량' 비교는 서로 다른 출발점 기준이다. 절대 FID(2 또는 3 NFE)로 비교하려면 그림 4 값이 필요하다(텍스트에 없음)."}
res["T4_speedup"] = {"reading": "그림 5(B) 점선: FM 곡선의 200K 끝점 FID(약 2.8) 수준을 CSFM이 약 66K 스텝에 도달 -> 200/66 = 3.0 (그림 판독, 정확한 값 없음).",
                     "FM_curve_slope_at_end": "FM의 FID는 120K 이후 거의 평탄(그림 5B)이라 기준 스텝을 조금만 옮겨도 배수가 크게 변한다.",
                     "at_100K_table1_point": "표 1의 100K에서 FM 3.036을 CSFM이 도달하는 스텝은 그림에서 약 50K로 보여 배수는 약 2배(판독)."}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"backbone": t1["backbone_gain"], "vs_dagger": t1["vs_param_matched_dagger"], "abl": t1["ablation_steps"],
                  "shares": [t1["share_of_total_gain_from_alignment"], t1["share_of_total_gain_from_source_alone_VarReg"], t1["share_of_total_gain_from_dagger_baseline"]],
                  "t2": {k: t2[k] for k in ("CSFM_best_on_all_five", "CSFM_vs_best_baseline_FID", "n_baselines_better_than_FM_on_FID")},
                  "ge": {"overall": ge["overall"], "FMre": ge["overall_FM_recomputed"], "CSre": ge["overall_CSFM_recomputed"], "cat_z": {k: round(v["z_unpaired_prompt_level"], 2) for k, v in ge["cat"].items()}},
                  "dpg": dpg["sensitivity"], "mm": t3, "z": {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in sens.items()}},
                 indent=1, ensure_ascii=False))
