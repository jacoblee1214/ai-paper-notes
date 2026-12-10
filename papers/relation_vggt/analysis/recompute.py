"""RelationVGGT(arXiv:2610.00970 v2) 인쇄된 표 재계산과 통계 점검. 모델 추론 없음, 난수 없음.

입력은 논문 표와 공개 README에 인쇄된 숫자뿐이다. 결과는 recompute_results.json.
  A. 표 1: 평균 열(macro)과 질의 가중 평균(micro) 재계산
  B. 표 1 대 표 2, 표 11 교차 일치
  C. mAcc 격자 검사(값이 N개 표본의 분수로 가능한가)
  D. 표 6-8 부록 감사 재계산, 군집 설계 효과
  E. 표본 오차 민감도(SD와 군집 상관 가정), 표 2·3·4·5·12
  F. 공개 README의 체크포인트·시드 수치
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}

# ---------------- 인쇄된 표 ----------------
DS = ["replica", "lerf", "scannetpp"]
NQ = {"replica": 48, "lerf": 31, "scannetpp": 40}      # 질의 수 (docs/DATA.md, 논문 4절)
NSC = {"replica": 8, "lerf": 3, "scannetpp": 8}        # 장면 수 (공개 주석 zip)
VIEWS_PER_Q = 7                                        # 질의당 대상 시점 7개 (833/119)
T1 = {  # (mIoU, mAcc) x [replica, lerf, scannetpp, avg]
    "LangSplat":      [(0.191, 0.256), (0.159, 0.254), (0.074, 0.064), (0.141, 0.191)],
    "OpenGaussian":   [(0.349, 0.470), (0.256, 0.378), (0.162, 0.254), (0.255, 0.367)],
    "RelationField":  [(0.326, 0.537), (0.276, 0.410), (0.307, 0.491), (0.303, 0.480)],
    "RelationField_dagger": [(0.219, 0.336), (0.232, 0.346), (0.240, 0.395), (0.230, 0.359)],
    "Ours":           [(0.446, 0.640), (0.254, 0.332), (0.445, 0.675), (0.382, 0.549)],
}
T2 = {  # [small(40), medium(39), large(40)] x (mIoU, mAcc)
    "VideoLISA": [(0.137, 0.171), (0.105, 0.143), (0.038, 0.064)],
    "SA2VA":     [(0.267, 0.321), (0.225, 0.289), (0.192, 0.225)],
    "UniPixel":  [(0.423, 0.496), (0.328, 0.451), (0.354, 0.475)],
    "Ours":      [(0.417, 0.550), (0.404, 0.640), (0.366, 0.575)],
}
BIN_Q = [40, 39, 40]
T3 = {  # ScanNet++ 40 질의 (mIoU, mAcc)
    "Ours": (0.445, 0.675), "pointmapPE+DINOv2": (0.370, 0.568), "pi3 only": (0.422, 0.579), "DINOv2 only": (0.370, 0.579),
    "cross-attn only": (0.399, 0.579), "alternating-attn [VGGT]": (0.394, 0.571), "single-label focal": (0.406, 0.604),
    "w/o geometric edge filter": (0.398, 0.625),
}
T4 = {"GT mask": (1.000, 0.382, 0.549), "SAM2 one click": (0.871, 0.383, 0.551), "SAM2 one box": (0.923, 0.382, 0.549),
      "Qwen3-VL+SAM2": (0.719, 0.357, 0.512), "GroundingDINO+SAM2": (0.587, 0.322, 0.454)}
T5 = {"synonyms A": (119, -0.006, -0.006), "synonyms B": (119, -0.004, -0.001), "rare": (113, -0.022, -0.042), "unseen": (119, -0.031, -0.040)}
T11 = {"visible": (257, 0.440, 0.677, 0.318, 0.510), "not_visible": (23, 0.507, 0.652, 0.159, 0.217)}  # views, ours mIoU/mAcc, RF mIoU/mAcc
T12 = {"random_incompatible": (119, -0.158, -0.207, -0.111), "target_changing": (118, -0.276, None, None)}


def r3(x):
    return math.floor(x * 1000 + 0.5) / 1000


# ---------------- A. 표 1 평균 ----------------
A = {}
for m, rows in T1.items():
    macro = [r3(sum(rows[i][k] for i in range(3)) / 3) for k in range(2)]
    micro = [r3(sum(rows[i][k] * NQ[DS[i]] for i in range(3)) / 119) for k in range(2)]
    A[m] = {"printed_avg": list(rows[3]), "macro_recomputed": macro, "micro_query_weighted": micro,
            "macro_matches_printed_within_0.001": all(abs(macro[k] - rows[3][k]) <= 0.0011 for k in range(2))}
R["A_table1_averages"] = A

# ---------------- B. 교차 일치 ----------------
B = {}
ours = T2["Ours"]
t2_micro = [sum(ours[b][k] * BIN_Q[b] for b in range(3)) / 119 for k in range(2)]
t1_micro = [sum(T1["Ours"][i][k] * NQ[DS[i]] for i in range(3)) / 119 for k in range(2)]
B["ours_table2_query_weighted"] = [round(x, 4) for x in t2_micro]
B["ours_table1_query_weighted"] = [round(x, 4) for x in t1_micro]
B["gap_mIoU"] = round(t2_micro[0] - t1_micro[0], 4)
B["gap_mAcc"] = round(t2_micro[1] - t1_micro[1], 4)
B["gap_mAcc_in_queries"] = round((t2_micro[1] - t1_micro[1]) * 119, 2)
B["gap_mAcc_in_views"] = round((t2_micro[1] - t1_micro[1]) * 833, 1)
# 표 11 -> 표 1 ScanNet++ 열
v = T11
n_all = v["visible"][0] + v["not_visible"][0]
def comb(i):
    return (v["visible"][0] * v["visible"][i] + v["not_visible"][0] * v["not_visible"][i]) / n_all
B["table11_views"] = n_all
B["table11_to_table1_ScanNet++"] = {
    "ours_mIoU": [round(comb(1), 4), T1["Ours"][2][0]], "ours_mAcc": [round(comb(2), 4), T1["Ours"][2][1]],
    "RF_mIoU": [round(comb(3), 4), T1["RelationField"][2][0]], "RF_mAcc": [round(comb(4), 4), T1["RelationField"][2][1]],
}
# 반올림 허용 구간(표 11 값은 소수 셋째 자리 반올림)
def comb_range(i):
    lo = (v["visible"][0] * (v["visible"][i] - 0.0005) + v["not_visible"][0] * (v["not_visible"][i] - 0.0005)) / n_all
    hi = (v["visible"][0] * (v["visible"][i] + 0.0005) + v["not_visible"][0] * (v["not_visible"][i] + 0.0005)) / n_all
    return [round(lo, 4), round(hi, 4)]
B["table11_RF_mIoU_rounding_window"] = comb_range(3)
B["table11_RF_mAcc_rounding_window"] = comb_range(4)
B["table11_RF_mIoU_printed_inside_window"] = comb_range(3)[0] <= T1["RelationField"][2][0] <= comb_range(3)[1]
B["table11_RF_mAcc_printed_inside_window"] = comb_range(4)[0] <= T1["RelationField"][2][1] <= comb_range(4)[1]
B["table11_ours_mIoU_inside_window"] = comb_range(1)[0] <= T1["Ours"][2][0] <= comb_range(1)[1]
B["table11_ours_mAcc_inside_window"] = comb_range(2)[0] <= T1["Ours"][2][1] <= comb_range(2)[1]
# 표 2와 표 1의 다른 방법 비교는 공통 방법이 없어 불가. 표 4 GT 행 = 표 1 평균
B["table4_GT_equals_table1_macro"] = (T4["GT mask"][1:] == tuple(T1["Ours"][3]))
# 표 2의 한 칸만 틀렸다면 표 1과 맞으려면 얼마여야 하는가
need = t1_micro[1] * 119
fix = {}
for b, name in enumerate(["small", "medium", "large"]):
    others = sum(T2["Ours"][c][1] * BIN_Q[c] for c in range(3) if c != b)
    x = (need - others) / BIN_Q[b]
    fix[name] = {"printed": T2["Ours"][b][1], "implied_if_only_this_cell_differs": round(x, 3)}
B["table2_single_cell_fix_mAcc"] = fix
B["table2_medium_mAcc_equals_table1_Replica_mAcc"] = (T2["Ours"][1][1] == T1["Ours"][0][1])
R["B_cross_checks"] = B

# ---------------- C. mAcc 격자 ----------------
def on_grid(value, n):
    return any(r3(k / n) == value for k in range(n + 1))
C = []
for m, rows in T1.items():
    for i, d in enumerate(DS):
        val = rows[i][1]
        C.append({"where": f"표1 {m} {d}", "value": val, "grid_views": on_grid(val, NQ[d] * 7), "grid_queries": on_grid(val, NQ[d])})
for m, rows in T2.items():
    for b in range(3):
        val = rows[b][1]
        C.append({"where": f"표2 {m} bin{b}", "value": val, "grid_views": on_grid(val, BIN_Q[b] * 7), "grid_queries": on_grid(val, BIN_Q[b])})
for k, (mi, ma) in T3.items():
    C.append({"where": f"표3 {k}", "value": ma, "grid_views": on_grid(ma, 280), "grid_queries": on_grid(ma, 40)})
for k, (_, _, ma) in T4.items():
    pass
for k, (iou, mi, ma) in T4.items():
    C.append({"where": f"표4 {k}", "value": ma, "grid_views": on_grid(ma, 833), "grid_queries": on_grid(ma, 119)})
C.append({"where": "표11 visible Ours", "value": 0.677, "grid_views": on_grid(0.677, 257), "grid_queries": None})
C.append({"where": "표11 visible RF", "value": 0.510, "grid_views": on_grid(0.510, 257), "grid_queries": None})
C.append({"where": "표11 not_visible Ours", "value": 0.652, "grid_views": on_grid(0.652, 23), "grid_queries": None})
C.append({"where": "표11 not_visible RF", "value": 0.217, "grid_views": on_grid(0.217, 23), "grid_queries": None})
R["C_mAcc_grid"] = {
    "n_checked": len(C),
    "fail_views_grid": [c["where"] + f" ({c['value']})" for c in C if not c["grid_views"]],
    "fail_queries_grid": [c["where"] + f" ({c['value']})" for c in C if c["grid_queries"] is False],
    "pass_views_grid": sum(1 for c in C if c["grid_views"]),
    "pass_queries_grid": sum(1 for c in C if c["grid_queries"]),
    "n_queries_grid_tested": sum(1 for c in C if c["grid_queries"] is not None),
    "detail": C,
}

# ---------------- D. 부록 감사 ----------------
D = {}
t7 = {"a1": {"kept_c": 506, "kept_i": 257, "rem_c": 1151, "rem_i": 2748}, "a2": {"kept_c": 421, "kept_i": 198, "rem_c": 1173, "rem_i": 2494}}
for a, t in t7.items():
    c = t["kept_c"] + t["rem_c"]; i = t["kept_i"] + t["rem_i"]; k = t["kept_c"] + t["kept_i"]; rm = t["rem_c"] + t["rem_i"]
    D[a] = {"correct": c, "incorrect": i, "kept": k, "removed": rm, "total": c + i,
            "precision_stage1_pct": round(100 * c / (c + i), 1), "precision_stage2_pct": round(100 * t["kept_c"] / k, 1),
            "incorrect_removed_pct": round(100 * t["rem_i"] / i, 1), "correct_retained_pct": round(100 * t["kept_c"] / c, 1)}
for key in ["precision_stage1_pct", "precision_stage2_pct", "incorrect_removed_pct", "correct_retained_pct"]:
    D["mean_" + key] = round((D["a1"][key] + D["a2"][key]) / 2, 2)
D["printed"] = {"precision_stage1_pct": 36.4, "precision_stage2_pct": 67.2, "incorrect_removed_pct": 92.0, "correct_retained_pct": 28.5}
D["table6"] = {"stage1": 4695, "stage2": 770, "pct": round(100 * 770 / 4695, 1), "removed": 4695 - 770}
D["ambiguous_a1"] = 4695 - D["a1"]["total"]; D["ambiguous_a2"] = 4695 - D["a2"]["total"]
D["train_label_error_after_stage2_pct"] = round(100 - D["mean_precision_stage2_pct"], 1)
D["survivors_per_scene"] = round(770 / 25, 1)
D["approx_relations_for_900_scenes"] = round(770 / 25 * 900)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# 군집 설계 효과: 논문의 장면 군집 부트스트랩 CI 폭 대 단순 Wilson 폭 (평균 어노테이터 표본 크기)
deff = {}
for name, p, n, ci in [("precision_stage2", 0.672, (763 + 619) / 2, (60.3, 73.5)), ("precision_stage1", 0.364, (4662 + 4286) / 2, (32.2, 39.2)),
                       ("incorrect_removed", 0.920, (3005 + 2692) / 2, (89.1, 94.0)), ("correct_retained", 0.285, (1657 + 1594) / 2, (22.8, 37.2))]:
    lo, hi = wilson(p * n, n)
    wil_half = (hi - lo) / 2 * 100
    cl_half = (ci[1] - ci[0]) / 2
    deff[name] = {"wilson_half_width_pct": round(wil_half, 2), "cluster_half_width_pct": round(cl_half, 2), "implied_design_effect": round((cl_half / wil_half) ** 2, 1)}
D["design_effect_from_scene_cluster_bootstrap"] = deff
R["D_appendix_audit"] = D

# ---------------- E. 표본 오차 민감도 ----------------
E = {}
SDS = [0.20, 0.27, 0.35]            # 질의 단위 짝 차이의 SD 가정 (0.267은 표 12의 CI 폭에서 역산)
RHOS = [0.0, 0.1, 0.3]              # 장면 내 질의 상관 가정
sd12 = (-0.111 - -0.207) / (2 * 1.96) * math.sqrt(119)
E["implied_SD_from_table12_CI"] = round(sd12, 3)
E["note"] = "SD, 상관은 가정이다. 표 12의 CI(장면 군집 여부 불명)에서 역산한 질의 단위 짝 차이 SD는 0.267이다."


def se(sd, n, m, rho):
    return sd / math.sqrt(n) * math.sqrt(1 + (m - 1) * rho)


def z_for(delta, sd, n, m, rho):
    return delta / se(sd, n, m, rho)


comp = {}
for base in ["RelationField", "OpenGaussian"]:
    for i, d in enumerate(DS):
        delta = T1["Ours"][i][0] - T1[base][i][0]
        m = NQ[d] / NSC[d]
        comp[f"{base}_{d}_mIoU"] = {"delta": round(delta, 3), "n": NQ[d], "scenes": NSC[d],
                                     "z": {f"sd{sd}_rho{rho}": round(z_for(delta, sd, NQ[d], m, rho), 2) for sd in SDS for rho in RHOS}}
    # 3개 데이터셋 macro 평균 차이
    delta = T1["Ours"][3][0] - T1[base][3][0]
    zz = {}
    for sd in SDS:
        for rho in RHOS:
            var = sum(se(sd, NQ[d], NQ[d] / NSC[d], rho) ** 2 for d in DS) / 9
            zz[f"sd{sd}_rho{rho}"] = round(delta / math.sqrt(var), 2)
    comp[f"{base}_macro_mIoU"] = {"delta": round(delta, 3), "z": zz}
E["table1_mIoU_z"] = comp
# 표 1 mAcc (질의 단위 성공률 차이, 짝 차이 SD 0.4 가정)
comp = {}
for base in ["RelationField", "OpenGaussian"]:
    for i, d in enumerate(DS):
        delta = T1["Ours"][i][1] - T1[base][i][1]
        m = NQ[d] / NSC[d]
        comp[f"{base}_{d}_mAcc"] = {"delta": round(delta, 3), "z": {f"rho{rho}": round(z_for(delta, 0.40, NQ[d], m, rho), 2) for rho in RHOS}}
E["table1_mAcc_z_sd0.40"] = comp
# 무기명 검정: 3 LERF 장면 군집
E["LERF_scene_clusters"] = {"queries": 31, "scenes": 3, "queries_per_scene": [10, 10, 11], "note": "ramen 9, teatime 11, kitchen 10(+1 오기재 scene 필드). 3개 군집에서는 군집 부트스트랩이 성립하지 않는다."}
# 표 2: UniPixel 대비
t2 = {}
for b, name in enumerate(["small", "medium", "large"]):
    dm = T2["Ours"][b][0] - T2["UniPixel"][b][0]
    da = T2["Ours"][b][1] - T2["UniPixel"][b][1]
    t2[name] = {"n": BIN_Q[b], "delta_mIoU": round(dm, 3), "z_mIoU_sd0.27_rho0": round(z_for(dm, 0.27, BIN_Q[b], 1, 0), 2),
                "delta_mAcc": round(da, 3), "z_mAcc_sd0.40_rho0": round(z_for(da, 0.40, BIN_Q[b], 1, 0), 2)}
u_m = sum(T2["UniPixel"][b][0] * BIN_Q[b] for b in range(3)) / 119
u_a = sum(T2["UniPixel"][b][1] * BIN_Q[b] for b in range(3)) / 119
t2["overall"] = {"UniPixel_mIoU": round(u_m, 4), "UniPixel_mAcc": round(u_a, 4), "Ours_mIoU": round(t2_micro[0], 4), "Ours_mAcc_table2": round(t2_micro[1], 4),
                 "delta_mIoU": round(t2_micro[0] - u_m, 4), "z_mIoU_sd0.27_rho0": round(z_for(t2_micro[0] - u_m, 0.27, 119, 1, 0), 2),
                 "z_mIoU_sd0.27_rho0.1_m6.3": round(z_for(t2_micro[0] - u_m, 0.27, 119, 6.3, 0.1), 2),
                 "delta_mAcc": round(t2_micro[1] - u_a, 4), "z_mAcc_sd0.40_rho0": round(z_for(t2_micro[1] - u_a, 0.40, 119, 1, 0), 2)}
t2["trend_small_to_large"] = {m: round(T2[m][2][0] - T2[m][0][0], 3) for m in T2}
t2["trend_mAcc_small_to_large"] = {m: round(T2[m][2][1] - T2[m][0][1], 3) for m in T2}
E["table2_vs_UniPixel"] = t2
# 표 3 절제: 40 질의, 8 장면 x 5
crit = {}
for sd in SDS:
    for rho in [0.0, 0.1, 0.3]:
        crit[f"sd{sd}_rho{rho}"] = round(1.96 * se(sd, 40, 5, rho), 3)
abl = {}
for k, (mi, ma) in T3.items():
    if k == "Ours":
        continue
    d = mi - T3["Ours"][0]
    abl[k] = {"delta_mIoU": round(d, 3), "z_sd0.27_rho0.1": round(z_for(d, 0.27, 40, 5, 0.1), 2), "z_sd0.27_rho0": round(z_for(d, 0.27, 40, 5, 0), 2),
              "delta_mAcc": round(ma - T3["Ours"][1], 3)}
E["table3_critical_abs_delta_mIoU_p05"] = crit
E["table3_ablations"] = abl
E["table3_note"] = "표 3은 ScanNet++ 40 질의(장면 8개), 단일 학습 1회, 표준편차 없음. 공식 README는 같은 설정의 두 시드가 평균 mIoU 0.391 대 0.386으로 0.005 차이라고 적음(F절)."
E["table3_duplicate_values"] = {"mIoU_0.370_rows": ["pointmapPE+DINOv2", "DINOv2 only"], "mAcc_0.579_rows": ["pi3 only", "DINOv2 only", "cross-attn only"]}
# 표 4, 5, 12: 유의에 필요한 최대 SD
crit_sd = {}
for k, (iou, mi, ma) in T4.items():
    if k == "GT mask":
        continue
    d = mi - T4["GT mask"][1]
    crit_sd["T4 " + k] = {"delta_mIoU": round(d, 3), "max_SD_for_p05": round(abs(d) * math.sqrt(119) / 1.96, 3) if d else None}
for k, (n, dm, da) in T5.items():
    crit_sd["T5 " + k] = {"n": n, "delta_mIoU": dm, "max_SD_for_p05": round(abs(dm) * math.sqrt(n) / 1.96, 3)}
E["critical_SD_for_significance"] = crit_sd
E["table12"] = {"random_incompatible": {"delta": -0.158, "CI": [-0.207, -0.111], "implied_SD": round(sd12, 3)},
                "target_changing": {"delta": -0.276, "n": 118, "CI": None}}
# 표 4: 마스크 품질 대 성능
E["table4_slope"] = {k: {"maskIoU": v_[0], "mIoU": v_[1]} for k, v_ in T4.items()}
R["E_sampling_error"] = E

# ---------------- F. 공개 README 수치 ----------------
F = {
    "source": "github.com/minsu1206/RelationVGGT README(커밋 1e0cdd0), 체크포인트 표",
    "best_epoch120": {"avg_mIoU": 0.405, "avg_mAcc": 0.602, "replica": (0.450, 0.640), "lerf": (0.298, 0.452), "scannetpp": (0.466, 0.714)},
    "reproduce_epoch195": {"avg_mIoU": 0.391, "avg_mAcc": 0.573, "replica": (0.428, 0.598), "lerf": (0.282, 0.424), "scannetpp": (0.462, 0.696)},
    "paper": {"avg_mIoU": 0.382, "avg_mAcc": 0.549},
    "seed1234": {"epoch195_avg_mIoU": 0.386, "epoch120_avg_mIoU": 0.404},
    "mAcc_at_IoU_0.5_avg": {"best": 0.430, "reproduce": 0.414, "paper_model": 0.379},
}
F["epoch_selection_gain_mIoU"] = round(0.405 - 0.391, 3)
F["seed_gap_mIoU_epoch195"] = round(0.391 - 0.386, 3)
F["release_vs_paper_mIoU"] = round(0.391 - 0.382, 3)
F["lerf_release_vs_RelationField_paper_mIoU"] = round(0.282 - 0.276, 3)
F["mAcc_0.5_over_0.25_paper"] = round(0.379 / 0.549, 3)
F["mAcc_drop_0.25_to_0.5_paper_rel_pct"] = round(100 * (1 - 0.379 / 0.549), 1)
R["F_readme_numbers"] = F

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ["A_table1_averages", "B_cross_checks"]}, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in R["C_mAcc_grid"].items() if k != "detail"}, ensure_ascii=False, indent=1))
print(json.dumps(R["D_appendix_audit"], ensure_ascii=False, indent=1))
print(json.dumps(R["E_sampling_error"], ensure_ascii=False, indent=1))
print(json.dumps(R["F_readme_numbers"], ensure_ascii=False, indent=1))
