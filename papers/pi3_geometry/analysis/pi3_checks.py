"""pi3 (arXiv:2507.13347v3) 표 재계산, 표본 수 민감도, 파라미터·계산량 산술. 표준 라이브러리만 쓴다(표본 추출 없음).

모든 입력 수치는 논문 표(괄호 안 번호)에서 옮겼다. 평가 표본 수는 공식 평가 브랜치(evaluation, 97ce97b)의 seq-id-map 파일에서 셌다.
장면별 결과는 공개되지 않아서 짝지음 차이의 분산은 가정 격자로 계산한다.

  V1  표 10 = (표 2·3의 Acc + Comp)/2 인지 (CD 정의)
  V2  표 1 대 표 9 일관성(단조성, AUC <= min(RRA, RTA)), 표 1의 VGGT 행 대 VGGT 논문 값
  V3  승패 집계: pi3 대 VGGT (표 1, 2, 3, 4, 5, 10), 승리 마진 분포
  V4  표 7(구성 요소 절제)과 표 8(처음부터 학습) 차이
  V5  표 6 표준편차의 의미: 순열 불변이면 0이어야 하는 값
  V6  표본 수와 민감도: Re10K/CO3D 쌍 수, 점 지도 장면 수 (공식 seq-id-map), 로그 비율 z 격자
  V7  파라미터 닫힌 식 대 HF 메타데이터 958,696,738, 비교 모델과의 계산량
실행: python3 analysis/pi3_checks.py -> analysis/pi3_checks_results.json
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = {}

# ----------------------------------------------------------------------------- 입력 (논문 표)
# 표 2: (7-Scenes sparse/dense, NRGBD sparse/dense) x (Acc mean, med, Comp mean, med, NC mean, med)
T2 = {
 ("7S", "sparse"): {"Fast3R": (0.095, .065, .144, .089, .673, .759), "CUT3R": (.093, .049, .102, .051, .704, .805),
                    "FLARE": (.085, .057, .145, .107, .696, .780), "VGGT": (.044, .025, .056, .033, .733, .845),
                    "pi3": (.047, .029, .075, .049, .742, .841)},
 ("NRGBD", "sparse"): {"Fast3R": (.135, .091, .163, .104, .759, .877), "CUT3R": (.104, .041, .079, .031, .822, .968),
                       "FLARE": (.053, .024, .051, .025, .877, .988), "VGGT": (.051, .029, .066, .038, .890, .981),
                       "pi3": (.026, .015, .028, .014, .916, .992)},
 ("7S", "dense"): {"Fast3R": (.040, .017, .056, .018, .644, .725), "CUT3R": (.023, .010, .027, .008, .669, .764),
                   "FLARE": (.019, .007, .026, .013, .684, .785), "VGGT": (.022, .008, .026, .012, .666, .760),
                   "pi3": (.016, .007, .022, .011, .689, .792)},
 ("NRGBD", "dense"): {"Fast3R": (.072, .030, .050, .016, .790, .934), "CUT3R": (.086, .037, .048, .017, .800, .953),
                      "FLARE": (.023, .011, .018, .008, .882, .986), "VGGT": (.017, .010, .015, .005, .893, .988),
                      "pi3": (.015, .008, .013, .005, .898, .987)},
}
# 표 3: DTU, ETH3D
T3 = {
 "DTU": {"Fast3R": (3.340, 1.919, 2.929, 1.125, .671, .755), "CUT3R": (4.742, 2.600, 3.400, 1.316, .679, .764),
         "FLARE": (2.541, 1.468, 3.174, 1.420, .684, .774), "VGGT": (1.338, .779, 1.896, .992, .676, .766),
         "pi3": (1.198, .646, 1.849, .607, .678, .768)},
 "ETH3D": {"Fast3R": (.832, .691, .978, .683, .667, .766), "CUT3R": (.617, .525, .747, .579, .754, .848),
           "FLARE": (.464, .338, .664, .395, .744, .864), "VGGT": (.280, .185, .305, .182, .853, .950),
           "pi3": (.194, .131, .210, .128, .883, .969)},
}
# 표 10: CD mean, med  (7S sparse, 7S dense, NRGBD sparse, NRGBD dense, DTU, ETH3D)
T10 = {
 "Fast3R": [(.150, .111), (.048, .018), (.150, .097), (.061, .024), (3.134, 1.476), (.875, .646)],
 "CUT3R": [(.097, .049), (.025, .009), (.091, .036), (.065, .025), (4.021, 1.886), (.684, .551)],
 "FLARE": [(.115, .083), (.023, .010), (.052, .023), (.020, .009), (2.834, 1.409), (.564, .377)],
 "VGGT": [(.050, .029), (.024, .010), (.058, .032), (.015, .007), (1.619, .888), (.287, .177)],
 "pi3": [(.061, .039), (.019, .009), (.026, .013), (.013, .006), (1.472, .626), (.199, .128)],
}
T10_cols = [("7S", "sparse"), ("7S", "dense"), ("NRGBD", "sparse"), ("NRGBD", "dense"), "DTU", "ETH3D"]

# 표 1: RE10K (RRA, RTA, AUC) | Co3Dv2 (RRA, RTA, AUC) | Sintel (ATE, RPEt, RPEr) | TUM | ScanNet
T1 = {
 "Fast3R": [99.05, 81.86, 61.68, 97.49, 91.11, 73.43, .371, .298, 13.75, .090, .101, 1.425, .155, .123, 3.491],
 "CUT3R": [99.82, 95.10, 81.47, 96.19, 92.69, 75.82, .217, .070, .636, .047, .015, .451, .094, .022, .629],
 "FLARE": [99.69, 95.23, 80.01, 96.38, 93.76, 73.99, .207, .090, 3.015, .026, .013, .475, .064, .023, .971],
 "VGGT": [99.97, 93.13, 77.62, 98.96, 97.13, 88.59, .167, .062, .491, .012, .010, .311, .035, .015, .382],
 "pi3": [99.99, 95.62, 85.90, 99.05, 97.33, 88.41, .074, .040, .282, .014, .009, .312, .031, .013, .347],
}
T1_cols = ["RE10K RRA", "RE10K RTA", "RE10K AUC", "CO3D RRA", "CO3D RTA", "CO3D AUC", "Sintel ATE", "Sintel RPEt",
           "Sintel RPEr", "TUM ATE", "TUM RPEt", "TUM RPEr", "ScanNet ATE", "ScanNet RPEt", "ScanNet RPEr"]
T1_higher_better = [True] * 6 + [False] * 9
# 표 9 (RE10K): RRA@1,3,5,10,15 | RTA@... | AUC@...
T9 = {
 "Fast3R": ([54.30, 87.24, 94.78, 97.90, 98.46], [5.47, 24.56, 39.23, 59.29, 69.11], [3.77, 13.67, 22.36, 37.33, 46.71]),
 "CUT3R": ([78.63, 96.06, 98.15, 99.31, 99.63], [16.23, 51.43, 67.44, 82.98, 88.93], [13.40, 33.39, 45.63, 61.78, 70.15]),
 "FLARE": ([70.99, 93.42, 97.11, 98.98, 99.44], [11.01, 43.33, 62.39, 82.29, 89.20], [8.43, 25.67, 38.47, 57.20, 67.02]),
 "VGGT": ([69.68, 92.70, 97.06, 99.40, 99.74], [8.58, 39.93, 60.61, 80.20, 86.34], [6.23, 22.25, 35.46, 54.76, 64.54]),
 "pi3": ([85.19, 97.56, 98.83, 99.63, 99.86], [27.57, 65.57, 78.32, 88.69, 92.02], [24.87, 47.28, 58.63, 72.11, 78.39]),
}
# 표 4 (비디오 깊이): Abs Rel, delta<1.25 for Sintel, Bonn, KITTI, params(M), FPS
T4 = {
 "DUSt3R": (.662, .434, .151, .839, .143, .814, 571, 1.25), "MASt3R": (.558, .487, .188, .765, .115, .848, 689, 1.01),
 "MonST3R": (.399, .519, .072, .957, .107, .884, 571, 1.27), "Fast3R": (.638, .422, .194, .772, .138, .834, 648, 65.8),
 "MVDUSt3R": (.805, .283, .426, .357, .456, .342, 661, .69), "CUT3R": (.417, .507, .078, .937, .122, .876, 793, 6.98),
 "Aether": (.324, .502, .273, .594, .056, .978, 5570, 6.14), "FLARE": (.729, .336, .152, .790, .356, .570, 1400, 1.75),
 "VGGT": (.299, .638, .057, .966, .062, .969, 1260, 43.2), "pi3": (.233, .664, .049, .975, .038, .986, 959, 57.4),
}
# 표 5 (단안 깊이): Sintel, Bonn, KITTI, NYU (AbsRel, delta)
T5 = {
 "DUSt3R": (.488, .532, .139, .832, .109, .873, .081, .909), "MASt3R": (.413, .569, .123, .833, .077, .948, .110, .865),
 "MonST3R": (.402, .525, .069, .954, .098, .895, .094, .887), "Fast3R": (.544, .509, .169, .796, .120, .861, .093, .898),
 "CUT3R": (.418, .520, .058, .967, .097, .914, .081, .914), "FLARE": (.606, .402, .130, .836, .312, .513, .089, .898),
 "VGGT": (.335, .599, .053, .970, .082, .947, .056, .951), "MoGe": (.273, .695, .050, .976, .049, .979, .055, .952),
 "pi3": (.277, .614, .044, .976, .060, .971, .054, .956),
}
# 표 7: ETH3D, 7-Scenes, NRGBD  x (Acc mean, med, Comp mean, med, NC mean, med)
T7 = {
 "Model1": [(.229, .150, .166, .103, .802, .930), (.020, .010, .019, .009, .715, .834), (.034, .018, .025, .011, .859, .977)],
 "Model2": [(.197, .118, .118, .065, .820, .943), (.020, .009, .020, .008, .716, .837), (.031, .018, .023, .010, .861, .978)],
 "Full": [(.131, .076, .079, .043, .841, .957), (.019, .009, .020, .009, .723, .843), (.028, .015, .022, .010, .875, .981)],
}
# 표 8 (처음부터 학습, 224x224): ETH3D, 7S, NRGBD x (Acc, Comp)
T8 = {"pi3": [(.618, .453), (.064, .068), (.071, .047)], "VGGT": [(.563, .449), (.057, .046), (.060, .042)],
      "pi3+proxy": [(.418, .266), (.059, .071), (.052, .035)]}
# 표 6 (순서별 표준편차) DTU, ETH3D x (Acc, Comp, NC) mean
T6 = {"Fast3R": ((.578, .677, .007), (.182, .381, .047)), "FLARE": ((.720, 1.346, .009), (.171, .251, .048)),
      "VGGT": ((.033, .054, .007), (.049, .062, .022)), "pi3": ((.003, .006, .001), (.000, .000, .001))}


# ----------------------------------------------------------------------------- V1
def v1():
    """CD 평균 열만 엄격하게 본다: 장면별 CD=(Acc+Comp)/2 의 장면 평균은 (평균 Acc + 평균 Comp)/2 와 같아야 한다(선형).
    중앙값 열은 중앙값의 평균과 평균의 중앙값이 달라서 참고용이다. 허용 오차 0.001 = 세 자리 반올림 두 번."""
    out = {"mean_rows": 0, "mismatch_mean_gt_0.001": [], "med_rows_info_only": []}
    out["impossible_mean_gt_max_components"] = []
    for name in ["Fast3R", "CUT3R", "FLARE", "VGGT", "pi3"]:
        for ci, col in enumerate(T10_cols):
            row = T2[col][name] if isinstance(col, tuple) else T3[col][name]
            calc = (row[0] + row[2]) / 2
            given = T10[name][ci][0]
            out["mean_rows"] += 1
            dev = given - calc
            if abs(dev) > 0.001 + 1e-12:
                out["mismatch_mean_gt_0.001"].append({"model": name, "dataset": str(col), "Acc_mean": row[0], "Comp_mean": row[2],
                                                      "calc": round(calc, 4), "table10": given, "dev": round(dev, 4),
                                                      "rel_dev": round(dev / calc, 3)})
            if given > max(row[0], row[2]) + 0.0005:
                out["impossible_mean_gt_max_components"].append(f"{name} {col}: CD-mean {given} > max(Acc {row[0]}, Comp {row[2]})")
            cd_med = (row[1] + row[3]) / 2
            out["med_rows_info_only"].append({"model": name, "dataset": str(col), "avg_of_medians": round(cd_med, 4), "table10_med": T10[name][ci][1]})
    out["n_mismatch"] = len(out["mismatch_mean_gt_0.001"])
    return out


# ----------------------------------------------------------------------------- V2
def v2():
    out = {}
    viol = []
    for m, (rra, rta, auc) in T9.items():
        thr = [1, 3, 5, 10, 15]
        for seq, nm in ((rra, "RRA"), (rta, "RTA"), (auc, "AUC")):
            if any(seq[i] > seq[i + 1] for i in range(4)):
                viol.append(f"{m} {nm} 단조 위반")
        for i in range(5):
            if auc[i] > min(rra[i], rta[i]) + 1e-9:
                viol.append(f"{m} AUC@{thr[i]} > min(RRA,RTA)")
        r1 = T1[m]
        if rra[-1] > r1[0] + 1e-9 or rta[-1] > r1[1] + 1e-9 or auc[-1] > r1[2] + 1e-9:
            viol.append(f"{m} 표 9 @15 가 표 1 @30 보다 큼")
        if r1[2] > min(r1[0], r1[1]) + 1e-9:
            viol.append(f"{m} 표 1 AUC@30 > min(RRA,RTA)@30")
        co = T1[m]
        if co[5] > min(co[3], co[4]) + 1e-9:
            viol.append(f"{m} 표 1 CO3D AUC@30 > min(RRA,RTA)@30")
    out["violations"] = viol
    # VGGT 행: pi3 논문이 다시 잰 값과 VGGT 논문(arXiv:2503.11651 표 1) 자기 보고 값
    out["vggt_row_vs_vggt_paper"] = {
        "RE10K_AUC@30": {"pi3_paper_rerun_of_VGGT": 77.62, "VGGT_paper_own": 85.3, "pi3_paper_pi3": 85.90,
                         "gap_pi3_minus_VGGT_in_pi3_paper": round(85.90 - 77.62, 2),
                         "gap_pi3_minus_VGGT_own_reported": round(85.90 - 85.3, 2)},
        "CO3Dv2_AUC@30": {"pi3_paper_rerun_of_VGGT": 88.59, "VGGT_paper_own": 88.2, "pi3_paper_pi3": 88.41,
                          "gap_pi3_minus_VGGT_in_pi3_paper": round(88.41 - 88.59, 2),
                          "gap_pi3_minus_VGGT_own_reported": round(88.41 - 88.2, 2)},
        "FLARE_RE10K_AUC@30": {"pi3_paper": 80.01, "VGGT_paper_table1": 78.8},
        "FLARE_CO3D_AUC@30": {"pi3_paper": 73.99, "VGGT_paper_table1": 83.3},
        "note": "VGGT 자기 보고 값(85.3 / 88.2)과 FLARE 값(78.8 / 83.3)은 VGGT 논문(arXiv:2503.11651) 표 1에서 가져왔다. "
                "프로토콜(시퀀스 수 1719/2506, 쌍 구성, 범주 평균 여부)이 같은지 확인되지 않았다."}
    return out


# ----------------------------------------------------------------------------- V3
def wl(a, b, higher):
    if abs(a - b) < 1e-12:
        return "tie"
    return "win" if ((a > b) == higher) else "loss"


def v3():
    out = {}
    # 표 1
    c = {"win": 0, "loss": 0, "tie": 0}
    detail = []
    for i, col in enumerate(T1_cols):
        r = wl(T1["pi3"][i], T1["VGGT"][i], T1_higher_better[i])
        c[r] += 1
        detail.append((col, T1["pi3"][i], T1["VGGT"][i], r))
    out["T1_pi3_vs_VGGT"] = {"counts": c, "loss_or_tie_columns": [d for d in detail if d[3] != "win"]}
    # 표 2, 3 (Acc/Comp mean, med: 낮을수록, NC: 높을수록)
    c = {"win": 0, "loss": 0, "tie": 0}
    loss = []
    hb = [False, False, False, False, True, True]
    names = ["Acc mean", "Acc med", "Comp mean", "Comp med", "NC mean", "NC med"]
    for key, tab in list(T2.items()) + list(T3.items()):
        for k in range(6):
            r = wl(tab["pi3"][k], tab["VGGT"][k], hb[k])
            c[r] += 1
            if r != "win":
                loss.append((str(key), names[k], tab["pi3"][k], tab["VGGT"][k], r))
    out["T2_T3_pi3_vs_VGGT"] = {"counts": c, "loss_or_tie": loss}
    # 가장 작은 가시적 마진 (3자리 반올림 한계)
    # 표 4, 5
    c = {"win": 0, "loss": 0, "tie": 0}
    for m in ("VGGT",):
        for k, hbk in zip(range(6), [False, True] * 3):
            c[wl(T4["pi3"][k], T4[m][k], hbk)] += 1
    out["T4_pi3_vs_VGGT"] = c
    c = {"win": 0, "loss": 0, "tie": 0}
    cm = {"win": 0, "loss": 0, "tie": 0}
    mloss = []
    for k in range(8):
        hbk = k % 2 == 1
        c[wl(T5["pi3"][k], T5["VGGT"][k], hbk)] += 1
        r = wl(T5["pi3"][k], T5["MoGe"][k], hbk)
        cm[r] += 1
        if r != "win":
            mloss.append(("Sintel Bonn KITTI NYU"[0:0] + ["Sintel AbsRel", "Sintel d1", "Bonn AbsRel", "Bonn d1", "KITTI AbsRel", "KITTI d1", "NYU AbsRel", "NYU d1"][k], T5["pi3"][k], T5["MoGe"][k], r))
    out["T5_pi3_vs_VGGT"] = c
    out["T5_pi3_vs_MoGe(v1)"] = {"counts": cm, "not_win": mloss}
    # 표 4: 모델 크기 대비
    out["T4_params_M"] = {"pi3": 959, "VGGT": 1260, "ratio": round(959 / 1260, 3)}
    return out


# ----------------------------------------------------------------------------- V4
def v4():
    out = {"T7": {}, "T8": {}}
    ds = ["ETH3D", "7-Scenes", "NRGBD"]
    for i, d in enumerate(ds):
        m1, m2, f = T7["Model1"][i], T7["Model2"][i], T7["Full"][i]
        # Acc mean, Comp mean 상대 변화 (낮을수록 좋음)
        out["T7"][d] = {
            "Acc_mean_M1": m1[0], "Acc_mean_M2": m2[0], "Acc_mean_Full": f[0],
            "rel_gain_scale_inv_pointmap(M1->M2)_Acc": round(1 - m2[0] / m1[0], 3),
            "rel_gain_affine_inv_pose(M2->Full)_Acc": round(1 - f[0] / m2[0], 3),
            "rel_gain_M1->Full_Acc": round(1 - f[0] / m1[0], 3),
            "Comp_mean_M1_M2_Full": [m1[2], m2[2], f[2]],
            "rel_gain_M2->Full_Comp": round(1 - f[2] / m2[2], 3),
            "NC_mean_M1_M2_Full": [m1[4], m2[4], f[4]],
        }
    for i, d in enumerate(ds):
        p, v, x = T8["pi3"][i], T8["VGGT"][i], T8["pi3+proxy"][i]
        out["T8"][d] = {
            "pi3_vs_VGGT_Acc": [p[0], v[0]], "pi3_vs_VGGT_Comp": [p[1], v[1]],
            "pi3_worse_than_VGGT_Acc_ratio": round(p[0] / v[0], 3), "pi3_worse_than_VGGT_Comp_ratio": round(p[1] / v[1], 3),
            "pi3+proxy_vs_VGGT_Acc_ratio": round(x[0] / v[0], 3), "pi3+proxy_vs_VGGT_Comp_ratio": round(x[1] / v[1], 3),
        }
    c = {"pi3_better": 0, "pi3_worse": 0}
    for i in range(3):
        for k in range(2):
            c["pi3_better" if T8["pi3"][i][k] < T8["VGGT"][i][k] else "pi3_worse"] += 1
    out["T8_pi3_without_proxy_vs_VGGT"] = c
    c = {"proxy_better": 0, "proxy_worse": 0}
    for i in range(3):
        for k in range(2):
            c["proxy_better" if T8["pi3+proxy"][i][k] < T8["VGGT"][i][k] else "proxy_worse"] += 1
    out["T8_pi3_with_proxy_vs_VGGT"] = c
    return out


# ----------------------------------------------------------------------------- V5
def v5():
    out = {}
    # 표 6은 N개 뷰를 번갈아 첫 뷰로 둔 N번의 평가에서 지표의 표준편차. 순열 등변이면 이론 값 0, 차이는 수치 오차뿐이다.
    out["ratio_VGGT_over_pi3_DTU_Acc"] = round(0.033 / 0.003, 1)
    out["ratio_VGGT_over_pi3_DTU_Comp"] = round(0.054 / 0.006, 1)
    out["ratio_VGGT_over_pi3_DTU_NC"] = round(0.007 / 0.001, 1)
    # 표준편차 대비 평균 (변동 계수): 표 3의 DTU 평균이 1.198 이므로 pi3 std 0.003은 0.25%, VGGT 0.033 / 1.338 = 2.5%
    out["cv_pi3_DTU_Acc"] = round(0.003 / 1.198, 4)
    out["cv_VGGT_DTU_Acc"] = round(0.033 / 1.338, 4)
    out["cv_VGGT_ETH3D_Acc"] = round(0.049 / 0.280, 3)
    out["cv_Fast3R_DTU_Acc"] = round(0.578 / 3.340, 3)
    out["cv_FLARE_DTU_Comp"] = round(1.346 / 3.174, 3)
    out["note"] = ("표 6의 VGGT std는 평균 대비 DTU Acc 2.5%, ETH3D Acc 17.5%(0.049/0.280)다. pi3는 DTU Acc 0.25%이고 ETH3D는 0.000이다. "
                   "이론상(식 2) 순열 등변이면 0이므로, pi3의 DTU 잔차 0.003이 무엇에서 오는지(GPU bf16 비결정성, ICP, 부분표집)는 논문에 없다.")
    # VGGT 기준 선택 분산이 pi3 대 VGGT 차이를 가리는지
    d_dtu = 1.338 - 1.198
    d_eth = 0.280 - 0.194
    out["gap_vs_vggt_std"] = {"DTU_Acc_gap": round(d_dtu, 3), "VGGT_std": 0.033, "gap_over_std": round(d_dtu / 0.033, 2),
                              "ETH3D_Acc_gap": round(d_eth, 3), "VGGT_std_ETH3D": 0.049, "gap_over_std_ETH3D": round(d_eth / 0.049, 2)}
    return out


# ----------------------------------------------------------------------------- V6
def wilson(p, n, z=1.96):
    p = p / 100 if p > 1 else p
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def v6():
    out = {}
    # 공식 평가 브랜치에서 센 표본 수 (seq-id-map, 커밋 97ce97b)
    cnt = {"RE10K_seqs": 1719, "CO3Dv2_seqs": 2506, "frames_per_seq": 10, "pairs_per_seq": 45,
           "7Scenes_seqs": 18, "7S_sparse_frames_per_seq": "3-5 (kf200)", "7S_dense_frames_per_seq": "13-25 (kf40)",
           "NRGBD_seqs": 9, "NRGBD_sparse_frames": "1-4 (kf500)", "NRGBD_dense_frames": "4-16 (kf100)", "DTU_seqs": 22,
           "DTU_frames": 10, "ETH3D_scenes": 13, "ETH3D_frames": "3-9", "Sintel_seqs": 14, "Bonn_seqs": 5}
    out["sample_counts_from_official_eval_branch"] = cnt
    # RTA@30, RRA@30 비율의 Wilson 구간, 시퀀스(1719)를 독립 단위로 보면 보수적인 상한 (시퀀스 안 45쌍은 상관)
    rows = []
    for m in ("CUT3R", "FLARE", "VGGT", "pi3"):
        rows.append({"model": m, "RE10K_RTA@30": T1[m][1], "wilson95_n=1719": wilson(T1[m][1], 1719),
                     "wilson95_n=1719*45(pairs, 독립 가정)": wilson(T1[m][1], 1719 * 45)})
    out["RE10K_RTA30_wilson"] = rows
    out["RE10K_RTA30_diffs"] = {"pi3-FLARE": round(95.62 - 95.23, 2), "pi3-CUT3R": round(95.62 - 95.10, 2), "pi3-VGGT": round(95.62 - 93.13, 2)}
    # 쌍 비율 차이의 z (독립 이진 가정, n = 시퀀스 수 1719; 짝지음이면 더 작은 오차)
    def zdiff(p1, p2, n):
        p1, p2 = p1 / 100, p2 / 100
        se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        return round((p1 - p2) / se, 2)
    out["RE10K_RTA30_z_unpaired_n=1719"] = {"pi3 vs FLARE": zdiff(95.62, 95.23, 1719), "pi3 vs CUT3R": zdiff(95.62, 95.10, 1719),
                                            "pi3 vs VGGT": zdiff(95.62, 93.13, 1719)}
    out["CO3D_AUC30_pi3_minus_VGGT"] = round(88.41 - 88.59, 2)
    # 점 지도: 장면 수 n 에서 로그 비율의 평균 z (짝지음, 장면별 로그 비율의 표준편차 sigma 가정)
    def lr(a, b):
        return math.log(a / b)
    cases = {
        "7S sparse Acc mean (pi3 .047 vs VGGT .044, n=18)": (lr(.047, .044), 18),
        "7S sparse Comp mean (.075 vs .056, n=18)": (lr(.075, .056), 18),
        "7S dense Acc mean (.016 vs .022, n=18)": (lr(.016, .022), 18),
        "NRGBD sparse Acc mean (.026 vs .051, n=9)": (lr(.026, .051), 9),
        "NRGBD dense Acc mean (.015 vs .017, n=9)": (lr(.015, .017), 9),
        "DTU Acc mean (1.198 vs 1.338, n=22)": (lr(1.198, 1.338), 22),
        "DTU Comp mean (1.849 vs 1.896, n=22)": (lr(1.849, 1.896), 22),
        "ETH3D Acc mean (.194 vs .280, n=13)": (lr(.194, .280), 13),
        "ETH3D Comp mean (.210 vs .305, n=13)": (lr(.210, .305), 13),
    }
    grid = {}
    for k, (d, n) in cases.items():
        grid[k] = {"mean_log_ratio": round(d, 3), "ratio": round(math.exp(d), 3),
                   "z_by_sigma": {str(s): round(d / (s / math.sqrt(n)), 2) for s in (0.3, 0.5, 0.8)},
                   "sigma_needed_for_z2": round(abs(d) * math.sqrt(n) / 2, 3)}
    out["pointmap_log_ratio_sensitivity"] = grid
    out["pointmap_note"] = ("장면별 점수가 공개되지 않아 sigma(장면별 로그 비율의 표준편차)는 가정이다. z>=2가 되려면 sigma가 'sigma_needed_for_z2' 이하여야 한다. "
                            "NRGBD(9장면)와 DTU(22장면) 같은 작은 표본에서는 sigma 0.5이면 z<2인 칸이 많다.")
    # 비디오 깊이: Sintel 14, Bonn 5 시퀀스 (영상 수)
    vd = {"Sintel AbsRel .233 vs .299 (n=14)": (lr(.233, .299), 14), "Bonn AbsRel .049 vs .057 (n=5)": (lr(.049, .057), 5),
          "Sintel ATE .074 vs .167 (n=14)": (lr(.074, .167), 14)}
    out["video_sensitivity"] = {k: {"mean_log_ratio": round(d, 3), "sigma_needed_for_z2": round(abs(d) * math.sqrt(n) / 2, 3),
                                    "z_by_sigma": {str(s): round(d / (s / math.sqrt(n)), 2) for s in (0.3, 0.5, 0.8)}}
                                for k, (d, n) in vd.items()}
    return out


# ----------------------------------------------------------------------------- V7
def block(d, mlp=4, ls=False, qkn_head=None, bias=True):
    p = 2 * d  # norm1
    p += d * 3 * d + 3 * d  # qkv
    p += d * d + d  # proj
    if qkn_head:
        p += 2 * 2 * qkn_head  # q_norm, k_norm (LayerNorm weight+bias)
    p += 2 * d  # norm2
    p += d * mlp * d + mlp * d + mlp * d * d + d  # mlp
    if ls:
        p += 2 * d
    return p


def v7():
    out = {}
    d = 1024
    # 인코더: DINOv2 ViT-L/14 reg (img 518, 레지스터 4, mask_token 삭제), LayerScale 있음(init_values=1.0)
    pe = 3 * 14 * 14 * d + d
    enc = pe + d + (37 * 37 + 1) * d + 4 * d + 24 * block(d, ls=True) + 2 * d
    dec = 36 * block(d, ls=True, qkn_head=64)  # init_values=0.01, qk_norm=True, 헤드 16개(head_dim 64)
    reg = 5 * d

    def tdec(out_dim):  # TransformerDecoder: projects(2048->1024) + 5 blocks + linear_out
        return (2 * d * d + d) + 5 * block(d) + (d * out_dim + out_dim)

    pt = tdec(1024) + (d * 3 * 196 + 3 * 196)  # LinearPts3d: proj(1024 -> 3*14*14)
    conf = tdec(1024) + (d * 1 * 196 + 196)
    cam_dec = tdec(512)
    c = 512
    res = 3 * (c * c + c)  # ResConvBlock: 3 Linear, 입력=출력이라 skip 없음
    cam_head = 2 * res + (c * c + c) * 2 + (c * 3 + 3) + (c * 9 + 9)  # res x2, more_mlps(2 Linear), fc_t, fc_rot
    parts = {"encoder_dinov2_vitl14_reg": enc, "alternating_decoder_36_blocks": dec, "register_tokens": reg,
             "point_decoder+head": pt, "conf_decoder+head": conf, "camera_decoder": cam_dec, "camera_head": cam_head}
    total = sum(parts.values())
    out["parts"] = parts
    out["total_closed_form"] = total
    out["HF_metadata_total_params"] = 958696738
    out["diff"] = total - 958696738
    out["rel_diff"] = (total - 958696738) / 958696738
    out["checkpoint_bytes_HF"] = 3834909248
    out["checkpoint_bytes_over_4"] = 3834909248 / 4
    out["paper_Table4_params_M"] = 959
    # VGGT 비교
    out["vs_VGGT_1256537516"] = {"ratio": round(total / 1256537516, 3), "frozen_encoder_M": round(enc / 1e6, 1),
                                 "trainable_after_encoder_freeze_M": round((total - enc) / 1e6, 1)}
    # 블록 하나 파라미터 (검산용)
    out["one_block_d1024_M"] = round(block(d) / 1e6, 3)
    # 전역 어텐션 MAC (N 뷰, 패치 P개/뷰, 18개 전역 블록): 4*T^2*d per block (QK^T 와 AV), T=N*(P+5)
    macs = {}
    for res_name, P in (("224x224", 256), ("518x518", 1369), ("518x294(ex)", 37 * 21)):
        for N in (2, 8, 24, 64, 256, 1024):
            T = N * (P + 5)
            glob = 18 * 2 * T * T * d  # QK^T, AV 각각 T^2 d MAC
            lin = 36 * (12 * d * d) * T  # 36 블록 qkv+proj+mlp 선형 MAC/토큰 = 12 d^2
            macs[f"{res_name} N={N}"] = {"tokens": T, "global_attn_GMAC": round(glob / 1e9, 1), "linear_GMAC": round(lin / 1e9, 1),
                                         "attn_share": round(glob / (glob + lin), 3)}
    out["decoder_macs"] = macs
    # 전역 어텐션이 선형층과 같아지는 토큰 수: 36 * 12 d^2 = 18 * 2 * T d -> T = 12 d
    out["attn_equals_linear_at_tokens"] = 12 * d
    # 모든 토큰에 걸리는 d=1024 블록 수 (헤드 제외): pi3는 인코더 24 + 교대 36 + 디코더 3x5, VGGT는 인코더 24 + 교대 48.
    # VGGT의 DPT 헤드(깊이, 점)와 카메라 헤드는 세지 않았다.
    out["block_equivalents_over_all_tokens"] = {"pi3": 24 + 36 + 3 * 5, "VGGT_without_DPT_heads": 24 + 48,
                                                "global_attention_blocks_pi3_over_VGGT": 18 / 24}
    out["official_benchmark_A800_bf16_pi3"] = {
        "224x224 N=4096": {"time_s": 520.14, "img_per_s": 7.9, "peak_vram_MB": 47781},
        "518x518 N=1024": {"time_s": 902.33, "img_per_s": 1.1, "peak_vram_MB": 61252},
        "note": "benchmark_pi3.json(2026-03-13)은 최대 N에서 잰 총 시간이다. 논문 표 4의 57.4 FPS(KITTI)는 N이 적혀 있지 않다."}
    return out


# ----------------------------------------------------------------------------- V8
def v8():
    """그림 4(자세 분포의 고유값)를 300 dpi로 잘라 눈금에서 읽은 값(오차 약 +-0.01, 회전 +-0.03). 절대 고유값이 아니라 비율로 비교한다."""
    reads = {"position": {"pi3": [0.245, 0.229, 0.037], "VGGT": [0.031, 0.026, 0.011]},
             "rotation": {"pi3": [1.88, 0.13, 0.07], "VGGT": [0.12, 0.04, 0.01]}}
    out = {"reads": reads}
    for kind, d in reads.items():
        for m, ev in d.items():
            tot = sum(ev)
            out[f"{kind}_{m}_shares"] = [round(x / tot, 3) for x in ev]
            out[f"{kind}_{m}_total_variance"] = round(tot, 3)
    out["total_variance_ratio_pi3_over_VGGT"] = {k: round(sum(v["pi3"]) / sum(v["VGGT"]), 1) for k, v in reads.items()}
    out["note"] = ("논문 서술('분산이 더 적은 주성분에 집중')은 절대 고유값 곡선이 아니라 정규화한 비율로 봐야 하는데, 읽은 값으로 비율을 내면 위치는 상위 2개 합이 "
                   "pi3 0.93 대 VGGT 0.84, 회전은 PC1이 0.90 대 0.71 이다. 절대 고유값은 pi3가 위치 7.5배, 회전 약 12배 더 커서 두 모델의 출력 단위(스케일)가 다르다. "
                   "분석 데이터셋, 프레임 수, 샘플 수는 본문에 없다.")
    return out


if __name__ == "__main__":
    R["V1_cd_definition_table10_vs_tables2_3"] = v1()
    R["V2_table1_vs_table9_and_vggt_own"] = v2()
    R["V3_win_loss_vs_VGGT"] = v3()
    R["V4_ablation_tables7_8"] = v4()
    R["V5_table6_std_meaning"] = v5()
    R["V6_sample_sizes_and_sensitivity"] = v6()
    R["V7_params_and_macs"] = v7()
    R["V8_fig4_eigenvalue_reads"] = v8()
    (HERE / "pi3_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    print(json.dumps(R, indent=1, ensure_ascii=False))
