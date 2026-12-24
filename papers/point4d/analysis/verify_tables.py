"""Point4D(arXiv:2609.09145) 인쇄된 표 1, 2, 3, 5, 6, 7, 8, 9와 부록 값을 다시 계산한다.
표 값은 논문 PDF에서 손으로 옮겼다(원문과 대조해 쓸 것). 모델 추론, 다운로드 없음. 결과: analysis/verify_tables_results.json
실행: python3 -I analysis/verify_tables.py
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = {}

# ---------------------------------------------------------------- 표 값
# 표 1: 200프레임(PStudio 150) 긴 영상. 방법 -> {데이터셋: (EPE, APD, Survival)}
DS = ["PointOdyssey", "DynamicReplica", "PStudio"]
T1 = {
    "TAPIP3D":        [(.952, .417, .317), (.185, .806, .748), (.230, .741, .622)],
    "SpatialTrackV2": [(.498, .611, .477), (.218, .772, .687), (.234, .719, .623)],
    "TraceAnything":  [(2.147, .121, .070), (.767, .464, .391), (.665, .408, .312)],
    "Any4D":          [(1.026, .400, .291), (.364, .711, .629), (.497, .495, .389)],
    "4RC":            [(.789, .559, .463), (.336, .733, .654), (.379, .613, .534)],
    "VDPM":           [(.736, .559, .461), (.386, .666, .587), (.280, .719, .634)],
    "Point4D":        [(.616, .585, .514), (.155, .856, .812), (.236, .731, .664)],
}
ITER = ["TAPIP3D", "SpatialTrackV2"]
FF = ["TraceAnything", "Any4D", "4RC", "VDPM", "Point4D"]
# 표 8: 동적 점만, 200프레임. PStudio 제외
T8 = {
    "TAPIP3D":        [(.779, .470, .353), (.251, .728, .614)],
    "SpatialTrackV2": [(.493, .589, .425), (.240, .755, .636)],
    "TraceAnything":  [(1.863, .120, .070), (.722, .462, .361)],
    "Any4D":          [(1.127, .276, .170), (.431, .614, .505)],
    "4RC":            [(.879, .445, .355), (.359, .698, .598)],
    "VDPM":           [(.784, .467, .373), (.386, .660, .557)],
    "Point4D":        [(.617, .566, .474), (.200, .794, .717)],
}
# 표 9: PointOdyssey 500프레임, Dynamic Replica 300프레임
T9 = {
    "TAPIP3D":        [(1.020, .421, .292), (.198, .797, .725)],
    "SpatialTrackV2": [(1.008, .461, .307), (.251, .749, .644)],
    "4RC":            [(1.597, .338, .228), (.418, .676, .582)],
    "VDPM":           [(1.458, .318, .213), (.478, .610, .513)],
    "Point4D":        [(.972, .482, .387), (.174, .836, .786)],
}
# 표 2: 단일 청크, (EPE, APD) x [LSFOdyssey, DynamicReplica, PStudio]
T2 = {
    "MonST3R+CoTracker3":    [(.61, .51), (.81, .43), (.51, .52)],
    "MASt3R+CoTracker3":     [(.83, .46), (.40, .58), (.43, .54)],
    "VGGT+CoTracker3":       [(.47, .59), (.26, .69), (.26, .69)],
    "MapAnything+CoTracker3": [(.63, .35), (.25, .71), (.63, .51)],
    "DA3+CoTracker3":        [(.50, .69), (.11, .89), (.33, .63)],
    "TAPIP3D":               [(.35, .66), (.87, .50), (.30, .65)],
    "SpatialTrackV2":        [(.34, .68), (.69, .62), (.21, .75)],
    "St4RTrack":             [(.56, .48), (.17, .81), (.41, .53)],
    "TraceAnything":         [(.76, .42), (.34, .66), (.25, .72)],
    "Any4D":                 [(.27, .72), (.07, .93), (.28, .66)],
    "4RC":                   [(.16, .87), (.07, .95), (.29, .66)],
    "VDPM":                  [(.14, .85), (.14, .84), (.17, .79)],
    "Point4D":               [(.27, .73), (.09, .91), (.23, .73)],
}
SC = ["LSFOdyssey", "DynamicReplica", "PStudio"]
# 표 3: 질의 형식 절제. (PO EPE, PO SR, DR EPE, DR SR, LSFO EPE, LSFO APD, DRshort EPE, DRshort APD)
T3 = {
    "2D":               (.891, .283, .712, .422, .279, .713, .110, .870),
    "3D (source patch)": (.869, .380, .825, .266, .442, .620, .121, .800),
    "3D (Point4D)":     (.616, .514, .155, .812, .274, .731, .091, .906),
}
# 표 6: 4RC 위 2D 재질의 전략. 데이터셋 -> (Vis, Occ, OOF, All)
T6 = {
    "First-frame": [(.845, 1.105, 1.198, .960), (.318, .598, .340, .361), (.423, .531, .644, .454)],
    "Stationary":  [(.822, 1.074, .758, .891), (.322, .597, .260, .357), (.421, .525, .597, .451)],
    "Linear":      [(.831, 1.087, .810, .907), (.325, .600, .278, .358), (.435, .541, .619, .466)],
    "Selection":   [(.672, .915, 1.097, .789), (.290, .574, .335, .336), (.354, .443, .610, .379)],
}
# 표 7: 가시성별 EPE. 데이터셋 -> (Vis, Occ, OOF, All)
T7 = {
    "TraceAnything": [(2.049, 2.258, 2.748, 2.147), (.728, .856, 1.203, .767), (.635, .744, 1.187, .665)],
    "Any4D":         [(.893, 1.190, 1.377, 1.026), (.305, .635, .509, .364), (.474, .582, .802, .497)],
    "4RC":           [(.672, .915, 1.097, .789), (.290, .574, .335, .336), (.354, .443, .610, .379)],
    "VDPM":          [(.636, .860, 1.171, .736), (.346, .607, .379, .386), (.261, .332, .493, .280)],
    "Point4D":       [(.548, .597, 1.147, .616), (.140, .202, .309, .155), (.228, .265, .409, .236)],
}
# 표 5: 깊이·자세. (KITTI AbsRel, d1, Bonn AbsRel, d1, Sintel AbsRel, d1, Bonn ATE, RPEt, RPEr, Sintel ATE, RPEt, RPEr)
T5 = {
    "DA3":     (.053, .976, .069, .967, .238, .655, .029, .011, .667, .124, .053, .479),
    "VDPM":    (.068, .945, .086, .925, .239, .651, .028, .009, .664, .133, .063, .508),
    "4RC":     (.051, .960, .076, .910, .483, .581, .030, .009, .645, .397, .190, .654),
    "Point4D": (.051, .978, .072, .934, .202, .707, .029, .010, .588, .114, .049, .470),
}
T5_COLS = ["KITTI AbsRel", "KITTI d<1.25", "Bonn AbsRel", "Bonn d<1.25", "Sintel AbsRel", "Sintel d<1.25",
           "Bonn ATE", "Bonn RPEt", "Bonn RPEr", "Sintel ATE", "Sintel RPEt", "Sintel RPEr"]
T5_HIGHER_BETTER = {1, 3, 5}
# 표 4: 학습 혼합 비율(%)
T4 = [19.8, 19.8, 19.8, 11.9, 11.9, 5.8, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0]


def rank_avg(rows, methods, metrics_better):
    """rows: method -> list of values per column. metrics_better: per column 'low' or 'high'.
    반환: 방법별 평균 순위(동률은 평균 순위)와 칸별 1위 개수."""
    ncol = len(metrics_better)
    ranks = {m: [] for m in methods}
    for c in range(ncol):
        vals = [(rows[m][c], m) for m in methods]
        vals.sort(key=lambda x: x[0], reverse=(metrics_better[c] == "high"))
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
                j += 1
            r = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[vals[k][1]].append(r)
            i = j + 1
    avg = {m: round(float(np.mean(v)), 3) for m, v in ranks.items()}
    wins = {m: int(sum(1 for r in v if r == 1.0)) for m, v in ranks.items()}
    return avg, wins, ranks


def flat(tab, ndata):
    return {m: [x for d in range(ndata) for x in tab[m][d]] for m in tab}


# ---------------------------------------------------------------- A. 표 사이 일관성
A = {}
# 표 1의 EPE 대 표 7 "All"
mism = []
for m in ["TraceAnything", "Any4D", "4RC", "VDPM", "Point4D"]:
    for d in range(3):
        if abs(T1[m][d][0] - T7[m][d][3]) > 1e-9:
            mism.append((m, DS[d], T1[m][d][0], T7[m][d][3]))
A["table1_EPE_vs_table7_All_mismatches"] = mism
mism = []
for d in range(3):
    if abs(T6["Selection"][d][3] - T7["4RC"][d][3]) > 1e-9 or T6["Selection"][d][:3] != T7["4RC"][d][:3]:
        mism.append(DS[d])
A["table6_Selection_vs_table7_4RC_mismatches"] = mism
# 표 3의 3D(Point4D) 행 대 표 1, 2
p4 = T3["3D (Point4D)"]
A["table3_vs_table1_2"] = {
    "PO_EPE": (p4[0], T1["Point4D"][0][0]), "PO_SR": (p4[1], T1["Point4D"][0][2]),
    "DR_EPE": (p4[2], T1["Point4D"][1][0]), "DR_SR": (p4[3], T1["Point4D"][1][2]),
    "LSFO_EPE": (p4[4], T2["Point4D"][0][0]), "LSFO_APD": (p4[5], T2["Point4D"][0][1]),
    "DRshort_EPE": (p4[6], T2["Point4D"][1][0]), "DRshort_APD": (p4[7], T2["Point4D"][1][1]),
    "all_within_rounding_of_table2": bool(abs(p4[4] - T2["Point4D"][0][0]) <= .005 and abs(p4[5] - T2["Point4D"][0][1]) <= .005
                                        and abs(p4[6] - T2["Point4D"][1][0]) <= .005 and abs(p4[7] - T2["Point4D"][1][1]) <= .005),
}
# Survival <= APD (수학적으로 항상 성립해야 함: 첫 실패 전 프레임은 모두 문턱 안이므로)
viol = []
for name, tab, nd in [("table1", T1, 3), ("table8", T8, 2), ("table9", T9, 2)]:
    for m, v in tab.items():
        for d in range(nd):
            e, a, s = v[d]
            if s > a + 1e-9:
                viol.append((name, m, d, a, s))
A["survival_le_APD_violations"] = viol
A["table4_sampling_sum"] = round(sum(T4), 3)
R["A_consistency"] = A

# ---------------------------------------------------------------- B. 순위와 칸별 승패
B = {}
better9 = ["low", "high", "high"] * 3
for name, tab, nd, methods in [("table1_all_methods", T1, 3, list(T1)), ("table1_feedforward_only", T1, 3, FF)]:
    avg, wins, _ = rank_avg(flat(tab, nd), methods, better9[:3 * nd])
    B[name] = {"avg_rank": avg, "n_first_cells": wins}
avg, wins, _ = rank_avg(flat(T8, 2), list(T8), better9[:6])
B["table8_dynamic_only_all_methods"] = {"avg_rank": avg, "n_first_cells": wins}
avg, wins, _ = rank_avg(flat(T9, 2), list(T9), better9[:6])
B["table9_extended"] = {"avg_rank": avg, "n_first_cells": wins}
# 표 2: 칸 = (EPE, APD) x 3
t2flat = {m: [x for d in range(3) for x in T2[m][d]] for m in T2}
better6 = ["low", "high"] * 3
for name, methods in [("table2_all_methods", list(T2)),
                      ("table2_feedforward_only", ["TraceAnything", "Any4D", "4RC", "VDPM", "Point4D"])]:
    avg, wins, ranks = rank_avg(t2flat, methods, better6)
    B[name] = {"avg_rank": avg, "n_first_cells": wins}
B["table2_Point4D_ranks_per_cell"] = rank_avg(t2flat, list(T2), better6)[2]["Point4D"]
# 표 1 칸별: Point4D 1위인 칸과 그 칸의 1위
cells = []
for d in range(3):
    for k, mn in enumerate(["EPE", "APD", "Survival"]):
        vals = {m: T1[m][d][k] for m in T1}
        best = (min if k == 0 else max)(vals, key=vals.get)
        second = sorted(vals.items(), key=lambda x: x[1], reverse=(k > 0))
        cells.append({"dataset": DS[d], "metric": mn, "best": best, "Point4D": vals["Point4D"], "best_value": vals[best],
                      "Point4D_rank": 1 + sum(1 for m in vals if (vals[m] < vals["Point4D"] if k == 0 else vals[m] > vals["Point4D"]))})
B["table1_cells"] = cells
B["table1_Point4D_first_cells"] = sum(1 for c in cells if c["Point4D_rank"] == 1)
# 표 2 본문 주장: 2D 추적기+복원 및 반복 방법보다 낫다
claim = []
for m in ["MonST3R+CoTracker3", "MASt3R+CoTracker3", "VGGT+CoTracker3", "MapAnything+CoTracker3", "DA3+CoTracker3",
          "TAPIP3D", "SpatialTrackV2", "St4RTrack"]:
    for d in range(3):
        e, a = T2[m][d]
        pe, pa = T2["Point4D"][d]
        if e < pe or a > pa:
            claim.append({"method": m, "dataset": SC[d], "baseline": (e, a), "Point4D": (pe, pa)})
B["table2_non_feedforward_cells_where_baseline_beats_Point4D"] = claim
R["B_ranks"] = B

# ---------------------------------------------------------------- C. 청크 수와 handoff 수 (코드의 분할 식과 논문 부록 E 대조)
def n_chunks(T, size=48, overlap=8):
    stride = size - overlap
    return math.ceil((T - size) / stride) + 1 if T > size else 1


C = {}
for T in (64, 150, 200, 300, 500):
    n = n_chunks(T)
    C[f"T{T}_chunk48_ov8"] = {"chunks": n, "handoffs": n - 1}
C["T200_chunk48_ov16"] = {"chunks": n_chunks(200, 48, 16), "handoffs": n_chunks(200, 48, 16) - 1}
C["paper_appendixE_says"] = {"PointOdyssey_500": 12, "DynamicReplica_300": 7}
C["matches_paper"] = bool(n_chunks(500) - 1 == 12 and n_chunks(300) - 1 == 7)
# 인코딩되는 총 프레임 수 / 영상 길이 (겹침 중복)
C["encode_redundancy_ov8"] = {T: round(n_chunks(T) * 48 / T, 3) for T in (150, 200, 300, 500)}
R["C_chunking"] = C

# ---------------------------------------------------------------- D. 가시성별 분해(표 6, 7): 가중치 추정과 혼성 기준선
D = {}
# 모든 행(표 6 네 전략 + 표 7 다섯 방법) 에서 All = sum_r w_r * EPE_r 로 놓고 w 를 비음수 최소제곱으로 추정
from itertools import product


def fit_weights(rows):
    X = np.array([r[:3] for r in rows])
    y = np.array([r[3] for r in rows])
    best, bw = 1e9, None
    grid = np.linspace(0, 1, 201)
    for wv in grid:
        for wo in grid:
            if wv + wo > 1 + 1e-9:
                continue
            w = np.array([wv, wo, 1 - wv - wo])
            err = float(np.sum((X @ w - y) ** 2))
            if err < best:
                best, bw = err, w
    pred = X @ bw
    return bw, float(np.max(np.abs(pred - y))), float(math.sqrt(best / len(rows)))


for d in range(3):
    rows = [T6[s][d] for s in T6] + [T7[m][d] for m in T7 if m != "4RC"]  # 4RC 와 Selection 은 같은 행
    w, maxerr, rmse = fit_weights(rows)
    sel = T6["Selection"][d]
    sta = T6["Stationary"][d]
    p4d = T7["Point4D"][d]
    # 혼성 2D 기준선: 가시/가림에는 Selection, 시야 밖에는 min(Selection, Stationary, First-frame, Linear) 가 가능하다고 가정
    best_oof = min(T6[s][d][2] for s in T6)
    hyb = [sel[0], sel[1], best_oof]
    hyb_all = float(np.dot(w, hyb))
    # 분해: Point4D 와 4RC(Selection) 의 All 차이를 가시성별로 나눔
    contrib = [float(w[i] * (sel[i] - p4d[i])) for i in range(3)]
    D[DS[d]] = {
        "weights_vis_occ_oof": [round(float(x), 3) for x in w],
        "fit_max_abs_residual": round(maxerr, 4), "fit_rmse": round(rmse, 4),
        "Selection_All_printed": sel[3], "Point4D_All_printed": p4d[3],
        "hybrid_2D_baseline_All_est": round(hyb_all, 3),
        "Point4D_minus_hybrid": round(p4d[3] - hyb_all, 3),
        "gain_over_Selection_by_regime": [round(c, 4) for c in contrib],
        "gain_over_Selection_total_est": round(sum(contrib), 4),
        "best_2D_OOF_strategy_EPE": best_oof, "Point4D_OOF_EPE": p4d[2],
    }
R["D_visibility"] = D

# ---------------------------------------------------------------- E. 길이에 따른 변화(표 1 대 표 9)와 표 1 대 표 8, 표 3 절제
E = {}
deg = {}
for m in T9:
    row = {}
    for k, (nm, i200, i500) in enumerate([("PointOdyssey", 0, 0), ("DynamicReplica", 1, 1)]):
        e200 = T1[m][i200][0]
        e500 = T9[m][i500][0]
        row[nm] = {"EPE_200": e200, "EPE_long": e500, "ratio": round(e500 / e200, 3),
                   "Survival_200": T1[m][i200][2], "Survival_long": T9[m][i500][2]}
    deg[m] = row
E["table9_vs_table1_EPE_ratio"] = deg
E["caveat"] = "500프레임 PointOdyssey와 300프레임 Dynamic Replica는 시퀀스 부분집합이 200프레임 평가와 다를 수 있어 직접 비교는 참고용"
dyn = {}
for m in T8:
    dyn[m] = {"PO_EPE_all_vs_dynamic": (T1[m][0][0], T8[m][0][0]), "DR_EPE_all_vs_dynamic": (T1[m][1][0], T8[m][1][0])}
E["table8_vs_table1_EPE"] = dyn
# Point4D 대 SpatialTrackV2/TAPIP3D 상대 차이(%) 표 1, 8, 9
rel = {}
for name, tab, lab in [("table1", T1, ["PointOdyssey", "DynamicReplica", "PStudio"]), ("table8", T8, ["PointOdyssey", "DynamicReplica"]),
                       ("table9", T9, ["PointOdyssey_500", "DynamicReplica_300"])]:
    for d, l in enumerate(lab):
        for other in ITER:
            e0 = tab[other][d][0]
            e1 = tab["Point4D"][d][0]
            rel[f"{name}_{l}_EPE_Point4D_vs_{other}_pct"] = round((e1 - e0) / e0 * 100, 1)
E["Point4D_vs_iterative_EPE_relative_pct"] = rel
abl = {}
for i, nm in enumerate(["PO_EPE", "PO_SR", "DR_EPE", "DR_SR", "LSFO_EPE", "LSFO_APD", "DRshort_EPE", "DRshort_APD"]):
    a, b, c = T3["2D"][i], T3["3D (source patch)"][i], T3["3D (Point4D)"][i]
    abl[nm] = {"2D": a, "3D_source": b, "3D_Point4D": c,
               "pct_change_full_vs_2D": round((c - a) / a * 100, 1), "pct_change_3Dsource_vs_2D": round((b - a) / a * 100, 1)}
E["table3_relative"] = abl
R["E_length_and_ablation"] = E

# ---------------------------------------------------------------- F. 표 5 (깊이·자세) 대 DA3
F = {}
for m in ("VDPM", "4RC", "Point4D"):
    wl = []
    for i, c in enumerate(T5_COLS):
        hb = i in T5_HIGHER_BETTER
        a, b = T5[m][i], T5["DA3"][i]
        wl.append("승" if (a > b if hb else a < b) else ("무" if a == b else "패"))
    F[f"{m}_vs_DA3"] = dict(zip(T5_COLS, wl))
    F[f"{m}_vs_DA3_counts"] = {k: wl.count(k) for k in ("승", "무", "패")}
R["F_geometry_vs_DA3"] = F


# ---------------------------------------------------------------- G. 표본 오차 민감도(가정 기반)
# 논문에 시퀀스 수와 시퀀스별 값이 없으므로, 시퀀스별 짝지은 차이의 표준편차 sigma_d = c * (경쟁 방법의 평균 EPE) 라고 가정하고
# z = d / (sigma_d / sqrt(n)) >= 2 가 되려면 필요한 시퀀스 수 n = (2 c / r)^2 (r = 상대 차이)를 센다.
G = {}
for d in range(3):
    for k, mn in ((0, "EPE"),):
        vals = {m: T1[m][d][k] for m in T1 if m != "Point4D"}
        for tag, pool in (("vs_best_other_all", list(vals)), ("vs_best_feedforward", [m for m in vals if m in FF])):
            bm = min(pool, key=lambda m: vals[m])
            r = (vals[bm] - T1["Point4D"][d][k]) / vals[bm]
            row = {"competitor": bm, "competitor_EPE": vals[bm], "Point4D_EPE": T1["Point4D"][d][k], "relative_diff": round(r, 3)}
            for c in (0.5, 1.0, 1.5):
                row[f"n_needed_c{c}"] = None if r <= 0 else int(math.ceil((2 * c / r) ** 2))
            G[f"{DS[d]}_{tag}"] = row
R["G_sample_size_sensitivity"] = G

(HERE / "verify_tables_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("A_consistency", "C_chunking")}, ensure_ascii=False, indent=1))
print(json.dumps(R["B_ranks"]["table1_all_methods"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table1_feedforward_only"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table8_dynamic_only_all_methods"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table9_extended"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table2_all_methods"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table2_feedforward_only"], ensure_ascii=False))
print("P4D first cells T1:", R["B_ranks"]["table1_Point4D_first_cells"])
print(json.dumps(R["D_visibility"], ensure_ascii=False, indent=1))
print(json.dumps(R["E_length_and_ablation"]["table9_vs_table1_EPE_ratio"], ensure_ascii=False))
print(json.dumps(R["B_ranks"]["table2_non_feedforward_cells_where_baseline_beats_Point4D"], ensure_ascii=False))
print(json.dumps(R["G_sample_size_sensitivity"], ensure_ascii=False, indent=1))
