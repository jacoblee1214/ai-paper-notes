"""MolmoMotion(arXiv:2606.18558) 인쇄된 표 1, 2, 3, 6, 7과 그림 7a 값을 다시 계산한다.
표 값은 논문 PDF에서 손으로 옮겼다(원문과 대조해 쓸 것). 모델 추론, 다운로드 없음. 결과: analysis/recompute_results.json
실행: python3 -I analysis/recompute.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPL = ["HOT3D", "WorldTrack", "DAVIS"]
# 표 1: (inputs frames, text) -> {split: (ADE, FDE, PWT)}; None = 해당 없음(메시 필요)
T1 = {
    "Static":          (1, False, [(.180, .316, .293), (.167, .317, .390), (2.281, 4.360, .085)]),
    "Extrapolate":     (3, False, [(.159, .309, .351), (.184, .432, .436), (2.683, 5.741, .104)]),
    "Wan2.2-5B":       (1, True,  [(.200, .308, .253), (.852, 1.046, .090), (3.074, 5.192, .051)]),
    "Cosmos Predict":  (5, True,  [(.225, .294, .199), (.831, .988, .072), (4.191, 6.368, .033)]),
    "ObjectForesight": (3, False, [(.129, .192, .353), None, None]),
    "EgoScaler":       (1, True,  [(.170, .179, .218), None, None]),
    "Robot4DGen":      (3, False, [(.212, .271, .112), (.548, .704, .121), (2.120, 3.382, .081)]),
    "Track2Act":       (1, False, [(.294, .413, .202), (1.230, 1.567, .053), (4.853, 8.110, .018)]),
    "MolmoMotion-FM-1": (1, True, [(.183, .311, .286), (.165, .305, .401), (1.380, 2.205, .165)]),
    "MolmoMotion-FM-3": (3, True, [(.135, .255, .382), (.158, .295, .438), (1.480, 2.520, .130)]),
    "MolmoMotion-AR-1": (1, True, [(.157, .290, .303), (.148, .269, .424), (1.146, 1.843, .199)]),
    "MolmoMotion-AR-3": (3, True, [(.109, .217, .444), (.143, .261, .445), (1.227, 2.108, .153)]),
}
MM = [k for k in T1 if k.startswith("MolmoMotion")]
BASE = [k for k in T1 if k not in MM]
MESH = ["ObjectForesight", "EgoScaler"]  # HOT3D 객체 메시를 입력으로 받음(특권 입력)
# 표 6 (AR, H=3): 변형 -> [(ADE,FDE,PWT) x 3 split]
T6 = {
    "full": [(.109, .217, .444), (.143, .261, .445), (1.227, 2.108, .153)],
    "no 2D point feature": [(.118, .231, .421), (.155, .282, .418), (1.310, 2.252, .143)],
    "absolute coords": [(.165, .330, .276), (.220, .401, .288), (1.940, 3.275, .082)],
    "no language": [(.158, .318, .291), (.215, .392, .305), (1.890, 3.182, .092)],
    "N=16": [(.106, .212, .452), (.140, .255, .451), (1.198, 2.061, .158)],
}
R = {}

# --- 표 1: 칸별 승패 ---
def cell(split, m):
    return [T1[k][2][split][m] for k in T1 if T1[k][2][split] is not None]

wins, losses = [], []
for s, sn in enumerate(SPL):
    for m, mn in enumerate(["ADE", "FDE", "PWT"]):
        better = (lambda a, b: a < b) if m < 2 else (lambda a, b: a > b)
        best_mm = min((T1[k][2][s][m] for k in MM), key=lambda x: x) if m < 2 else max(T1[k][2][s][m] for k in MM)
        bases = {k: T1[k][2][s][m] for k in BASE if T1[k][2][s] is not None}
        best_b_name = (min if m < 2 else max)(bases, key=bases.get)
        ok = better(best_mm, bases[best_b_name])
        rec = {"split": sn, "metric": mn, "best_MolmoMotion": best_mm, "best_baseline": best_b_name, "best_baseline_value": bases[best_b_name]}
        (wins if ok else losses).append(rec)
R["table1_cell_wins_best_variant"] = {"n_win": len(wins), "n_cells": 9, "losses": losses}
nm = [k for k in BASE if k not in MESH]
R["table1_cell_wins_excluding_mesh_baselines"] = sum(
    ((min if m < 2 else max)(T1[k][2][s][m] for k in MM) < (min if m < 2 else max)(T1[k][2][s][m] for k in nm)) if m < 2 else
    (max(T1[k][2][s][m] for k in MM) > max(T1[k][2][s][m] for k in nm))
    for s in range(3) for m in range(3))
# AR-3 대 Static 상대 감소(%)
R["AR3_vs_Static_pct_reduction"] = {
    SPL[s]: {mn: round(100 * (T1["Static"][2][s][m] - T1["MolmoMotion-AR-3"][2][s][m]) / T1["Static"][2][s][m], 1) if m < 2
             else round(100 * (T1["MolmoMotion-AR-3"][2][s][m] - T1["Static"][2][s][m]) / T1["Static"][2][s][m], 1)
             for m, mn in enumerate(["ADE", "FDE", "PWT(상대 증가)"])} for s in range(3)}
R["AR3_vs_best_nonmesh_baseline_ADE_pct_reduction"] = {}
for s, sn in enumerate(SPL):
    b = min(((k, T1[k][2][s][0]) for k in nm), key=lambda x: x[1])
    R["AR3_vs_best_nonmesh_baseline_ADE_pct_reduction"][sn] = {"baseline": b[0], "value": b[1], "pct": round(100 * (b[1] - T1["MolmoMotion-AR-3"][2][s][0]) / b[1], 1)}
# 1프레임 변형 대 자명한 기준선(HOT3D)
R["HOT3D_one_frame_vs_trivial"] = {
    k: {"ADE_vs_Static": round(T1[k][2][0][0] - .180, 3), "ADE_vs_Extrapolate": round(T1[k][2][0][0] - .159, 3),
        "PWT_vs_Static": round(T1[k][2][0][2] - .293, 3), "PWT_vs_Extrapolate": round(T1[k][2][0][2] - .351, 3)} for k in ("MolmoMotion-FM-1", "MolmoMotion-AR-1")}
# "3프레임이 일반적으로 낫다" 점검
R["history_3_vs_1"] = {
    f"{fam}-{SPL[s]}": {"ADE_1": T1[f"MolmoMotion-{fam}-1"][2][s][0], "ADE_3": T1[f"MolmoMotion-{fam}-3"][2][s][0],
                        "three_better": T1[f"MolmoMotion-{fam}-3"][2][s][0] < T1[f"MolmoMotion-{fam}-1"][2][s][0]}
    for fam in ("AR", "FM") for s in range(3)}
# 표 1 안의 자명한 순위: 픽셀 기반이 Static보다 나쁜 칸 수
R["pixel_space_worse_than_static_ADE_cells"] = sum(T1[k][2][s][0] > T1["Static"][2][s][0] for k in ("Wan2.2-5B", "Cosmos Predict") for s in range(3))

# --- 표 6 ---
def rel(a, b):
    return round(100 * (a - b) / b, 1)
t6 = {}
for v, rows in T6.items():
    if v == "full":
        continue
    t6[v] = {SPL[s]: {"ADE_rel_increase_pct": rel(rows[s][0], T6["full"][s][0]), "FDE_rel_increase_pct": rel(rows[s][1], T6["full"][s][1]),
                     "PWT_rel_change_pct": rel(rows[s][2], T6["full"][s][2])} for s in range(3)}
R["table6_vs_full"] = t6
# 2D 점 특징이 DAVIS에서 가장 도움이 된다는 서술 점검
f2 = t6["no 2D point feature"]
R["claim_2d_feature_most_helpful_on_DAVIS"] = {"ADE_pct_by_split": {k: f2[k]["ADE_rel_increase_pct"] for k in SPL}, "FDE_pct_by_split": {k: f2[k]["FDE_rel_increase_pct"] for k in SPL},
                                             "PWT_pct_by_split": {k: f2[k]["PWT_rel_change_pct"] for k in SPL},
                                             "DAVIS_largest_on_ADE_FDE": f2["DAVIS"]["ADE_rel_increase_pct"] == max(f2[k]["ADE_rel_increase_pct"] for k in SPL)}
# 언어 제거 대 자명한 기준선, 언어가 설명하는 이득의 몫(Static 기준, ADE)
lang = {}
for s, sn in enumerate(SPL):
    static = T1["Static"][2][s][0]
    full, nol = T6["full"][s][0], T6["no language"][s][0]
    ext = T1["Extrapolate"][2][s][0]
    lang[sn] = {"Static_ADE": static, "Extrapolate3_ADE": ext, "no_language_ADE": nol, "full_ADE": full,
                "no_language_minus_Static": round(nol - static, 3), "gain_full_over_Static": round(static - full, 3),
                "gain_nolang_over_Static": round(static - nol, 3),
                "language_share_of_gain_pct": round(100 * (1 - (static - nol) / (static - full)), 0),
                "no_language_worse_than_Static_on": [mn for m, mn in enumerate(["ADE", "FDE", "PWT"]) if ((T6["no language"][s][m] > T1["Static"][2][s][m]) if m < 2 else (T6["no language"][s][m] < T1["Static"][2][s][m]))],
                "no_language_worse_than_Extrapolate3_on": [mn for m, mn in enumerate(["ADE", "FDE", "PWT"]) if ((T6["no language"][s][m] > T1["Extrapolate"][2][s][m]) if m < 2 else (T6["no language"][s][m] < T1["Extrapolate"][2][s][m]))]}
R["language_ablation_vs_trivial"] = lang
# 표 6 N=16 대 N=8 (컨텍스트 4096 주장)
R["N16_gain_pct"] = {SPL[s]: [rel(T6["N=16"][s][0], T6["full"][s][0]), rel(T6["N=16"][s][1], T6["full"][s][1])] for s in range(3)}
# 표 1의 AR-3 행이 표 6 기준행과 같은지
R["table6_reference_equals_table1_AR3"] = all(tuple(T6["full"][s]) == T1["MolmoMotion-AR-3"][2][s] for s in range(3))

# --- 표 2 (VBench) ---
T2 = {"CogVideoX-5B": [.964, .939, .988, .861, .941], "Wan-14B": [.965, .940, .983, .908, .947], "DaS+MolmoMotion": [.968, .950, .990, .876, .948]}
M2 = ["Tem-Con", "Subj-Cons", "M-Smooth", "Dyn-Deg", "Bg-Cons"]
R["table2"] = {
    "ours_minus_CogVideoX": {M2[i]: round(T2["DaS+MolmoMotion"][i] - T2["CogVideoX-5B"][i], 3) for i in range(5)},
    "ours_minus_Wan14B": {M2[i]: round(T2["DaS+MolmoMotion"][i] - T2["Wan-14B"][i], 3) for i in range(5)},
    "n_metrics_ours_beats_Wan": sum(T2["DaS+MolmoMotion"][i] > T2["Wan-14B"][i] for i in range(5)),
    "n_metrics_ours_beats_Cog": sum(T2["DaS+MolmoMotion"][i] > T2["CogVideoX-5B"][i] for i in range(5)),
    "note": "표본 수와 분산 없음. 차이 중 5개가 0.003 이하(Tem-Con 0.004, M-Smooth 0.002, Bg-Cons 0.001)",
    "Wan_params_ratio_14_over_5": round(14 / 5, 2)}

# --- 표 7 (지연) ---
R["table7"] = {"AR_T32_over_T8": round(148.4 / 37.2, 2), "AR_over_FM_at_T32": round(148.4 / 1.1, 1), "paper_says": "roughly 150x",
               "README_quickstart_predict_trajectory_s": 40, "paper_AR_T32_s": 148.4, "paper_over_README": round(148.4 / 40, 1),
               "AR_seconds_per_predicted_coordinate_N8_T32": round(148.4 / (8 * 32), 3)}

# --- 표 3 ---
T3 = {"EgoDex": 160, "HD-EPIC": 21, "Xperience": 500, "MolmoSpaces": 185, "DROID": 27, "YT-VIS": 2, "Stereo4D": 70}
R["table3"] = {"sum_all_7_K": sum(T3.values()), "sum_5_human_K": sum(v for k, v in T3.items() if k not in ("MolmoSpaces", "DROID")),
               "sum_without_MolmoSpaces_K": sum(v for k, v in T3.items() if k != "MolmoSpaces"),
               "text_claim": "approximately 1M clips with motion; abstract: 1.16M videos (입력 영상 수)", "xperience_share_of_5_human_pct": round(100 * 500 / 753, 1)}

# --- 그림 7a (MolmoSpaces 폐루프 성공률) ---
M2I = [70.0, 51.2, 50.0, 48.7]
MMT = [85.0, 74.5, 72.0, 74.2]
AVG = (56.0, 76.3)

def consistent_n(vals, nmax=5000):
    out = []
    for n in range(1, nmax + 1):
        if all(any(round(100 * k / n, 1) == v for k in range(n + 1)) for v in vals):
            out.append(n)
            if len(out) >= 5:
                break
    return out

_all = M2I + MMT
R["fig7a_common_n"] = consistent_n(_all)
R["fig7a"] = {
    "unweighted_mean_Molmo2": round(sum(M2I) / 4, 2), "printed_avg_Molmo2": AVG[0],
    "unweighted_mean_MolmoMotion": round(sum(MMT) / 4, 2), "printed_avg_MolmoMotion": AVG[1],
    "split_sizes_reported": False,
    "smallest_common_n_per_split_consistent_with_one_decimal_Molmo2": consistent_n(M2I),
    "smallest_common_n_per_split_consistent_with_one_decimal_MolmoMotion": consistent_n(MMT),
    "drop_SS_to_UU_pts": {"Molmo2": round(M2I[0] - M2I[3], 1), "MolmoMotion": round(MMT[0] - MMT[3], 1)},
    "gain_pts": {n: round(b - a, 1) for n, a, b in zip(["SS", "SU", "US", "UU"], M2I, MMT)},
}

def two_prop(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    z = (p2 - p1) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return round(z, 2), p

sens = {}
for n in (20, 40, 80, 200, 400):
    z, p = two_prop(.56, .763, n)
    sens[f"avg_gap_n_per_arm_{n}"] = {"z": z, "p_two_sided": float(f"{p:.2g}")}
    z, p = two_prop(.487, .742, max(n // 4, 5))
    sens[f"UU_gap_n_per_arm_{max(n // 4, 5)}"] = {"z": z, "p_two_sided": float(f"{p:.2g}")}
# 평균 격차가 5%에서 유의해지는 최소 n(팔당)
n_min = next(n for n in range(5, 2000) if two_prop(.56, .763, n)[1] < .05)
R["fig7a"]["two_proportion_sensitivity"] = sens
R["fig7a"]["min_n_per_arm_for_avg_gap_p_lt_0.05"] = n_min
R["fig7a"]["training_steps_in_figure"] = "10k-50k"
R["fig7a"]["training_steps_in_appendix_F1"] = "100K"

# --- 부록의 수 점검 ---
R["benchmark_counts"] = {"table4_sum": 497 + 155 + 90, "paper_total": 742, "HOT3D_after_exclusion": 507 - 10, "hot3d_subclips_over_5": round(2534 / 5, 1)}
R["wan_vs_cogvideox_param_ratio_stated_2.8x"] = round(14 / 5, 1)
# --- 식 (3)-(5) 검산: 직선 경로의 정답 속도 v = delta - eps 로 10단계 오일러를 돌리면 delta를 정확히 복원한다 ---
import numpy as _np
_rng = _np.random.default_rng(0)
_delta = _rng.normal(size=(8, 32, 3))
_eps = _rng.normal(size=(8, 32, 3))
_x = _eps.copy()
for _k in range(10):
    _x = _x + 0.1 * (_delta - _eps)
_tau = 0.37
_interp = (1 - _tau) * _eps + _tau * _delta
R["eq3_5_euler_exact_with_oracle_velocity_max_abs_err"] = float(_np.abs(_x - _delta).max())
R["eq3_dxdtau_equals_delta_minus_eps"] = bool(_np.allclose((_delta - _eps), ((1 - (_tau + 1e-6)) * _eps + (_tau + 1e-6) * _delta - _interp) / 1e-6, atol=1e-3))

# --- 표 1 차이의 표본 오차 민감도 (클립별 결과가 공개되지 않아 가정 기반) ---
# 클립 단위 변동계수 CV(= 클립별 오차의 표준편차 / 평균)와 두 방법의 클립별 오차 상관 r를 가정하고
# 평균 차이 d의 z = d / (CV * mean * sqrt(2 (1 - r) / n)) 를 본다. DAVIS의 실제 Static 클립별 CV를 참고값으로 쓴다.
dj = HERE / "davis_baselines_results.json"
if dj.exists():
    import statistics
    pcv = list(json.loads(dj.read_text())["per_clip_static_H1_ADE"].values())
    cv_davis = statistics.pstdev(pcv) / statistics.mean(pcv)
else:
    cv_davis = None
R["davis_static_per_clip_CV"] = None if cv_davis is None else round(cv_davis, 2)

def z_gap(d, mean, n, cv, r):
    return d / (cv * mean * math.sqrt(2 * (1 - r) / n))

cases = {
    "WorldTrack AR-3 vs Static ADE (n=155)": (.167 - .143, .155, 155),
    "HOT3D AR-3 vs Extrapolate ADE (n=497)": (.159 - .109, .134, 497),
    "HOT3D AR-3 vs Extrapolate ADE (n=2475, 공개 자료 기준)": (.159 - .109, .134, 2475),
    "DAVIS AR-1 vs Robot4DGen ADE (n=90)": (2.120 - 1.146, 1.63, 90),
    "DAVIS AR-1 vs AR-3 ADE (n=90)": (1.227 - 1.146, 1.19, 90),
    "WorldTrack AR-3 vs FM-3 ADE (n=155)": (.158 - .143, .15, 155),
}
sens2 = {}
for name, (d, mean, n) in cases.items():
    sens2[name] = {f"CV{cv}_r{r}": round(z_gap(d, mean, n, cv, r), 1) for cv in (0.75, 1.0, 1.5) for r in (0.0, 0.5, 0.8, 0.9)}
R["table1_gap_z_sensitivity"] = sens2
(HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R, ensure_ascii=False, indent=1))
