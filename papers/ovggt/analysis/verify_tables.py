"""OVGGT(arXiv:2603.05959 v3) 표 재계산과 통계 점검. 논문에 인쇄된 값을 손으로 옮겨 계산한다(모델 추론 없음).

실행: python3 -I analysis/verify_tables.py  -> analysis/verify_tables_results.json
표 값은 논문 PDF에서 옮겼다. 원문과 대조해서 쓸 것. 시퀀스별 결과가 공개돼 있지 않아 시퀀스 단위 부트스트랩은 할 수 없고,
대신 (a) 칸 단위 승패, (b) 길이별 상대 이득, (c) 절제 표의 변동폭, (d) 평가 시퀀스 수에 대한 민감도를 낸다.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}

# ---------------------------------------------------------------- 표 1 (평균, 중앙값 순: Acc, Comp, NC)
# 칸 = (Acc_mean, Acc_med, Comp_mean, Comp_med, NC_mean, NC_med). None 은 OOM.
T1 = {
    ("7-Scenes", 200): {
        "Spann3R": (.215, .131, .122, .063, .535, .550), "CUT3R": (.087, .048, .045, .014, .566, .601),
        "Point3R": (.041, .019, .023, .006, .579, .622), "TTT3R": (.027, .015, .023, .005, .582, .627),
        "StreamVGGT": (.038, .014, .029, .007, .583, .628), "Evict3R": None,
        "Evict3R_dagger": (.037, .013, .027, .007, .584, .631), "InfiniteVGGT": (.046, .016, .031, .008, .582, .627),
        "Ours": (.024, .008, .021, .005, .587, .635)},
    ("7-Scenes", 500): {
        "Spann3R": (.343, .263, .154, .085, .515, .521), "CUT3R": (.194, .143, .092, .034, .527, .538),
        "Point3R": (.056, .025, .031, .012, .555, .584), "TTT3R": (.065, .037, .030, .006, .552, .578),
        "StreamVGGT": None, "Evict3R": None,
        "Evict3R_dagger": (.042, .016, .026, .005, .559, .589), "InfiniteVGGT": (.040, .015, .024, .005, .561, .593),
        "Ours": (.031, .011, .020, .003, .561, .593)},
    ("7-Scenes", 1000): {
        "Spann3R": (.340, .262, .154, .092, .508, .510), "CUT3R": (.240, .166, .102, .015, .513, .516),
        "Point3R": (.068, .028, .025, .006, .533, .549), "TTT3R": (.126, .080, .050, .010, .525, .535),
        "StreamVGGT": None, "Evict3R": None,
        "Evict3R_dagger": (.134, .059, .052, .009, .531, .545), "InfiniteVGGT": (.061, .031, .035, .014, .537, .554),
        "Ours": (.039, .014, .020, .003, .537, .554)},
    ("NRGBD", 100): {
        "Spann3R": (.111, .069, .045, .015, .636, .733), "CUT3R": (.039, .024, .013, .004, .645, .748),
        "Point3R": (.046, .028, .016, .004, .662, .775), "TTT3R": (.031, .019, .012, .004, .650, .756),
        "StreamVGGT": (.024, .014, .013, .003, .663, .777), "Evict3R": (.025, .015, .013, .003, .664, .781),
        "Evict3R_dagger": (.031, .020, .013, .003, .665, .791), "InfiniteVGGT": (.035, .022, .014, .003, .669, .787),
        "Ours": (.022, .014, .012, .003, .672, .796)},
    ("NRGBD", 300): {
        "Spann3R": (.346, .221, .175, .099, .558, .586), "CUT3R": (.244, .136, .081, .019, .575, .613),
        "Point3R": (.076, .042, .014, .004, .624, .707), "TTT3R": (.102, .043, .026, .005, .610, .678),
        "StreamVGGT": None, "Evict3R": None,
        "Evict3R_dagger": (.042, .026, .017, .004, .640, .739), "InfiniteVGGT": (.053, .031, .024, .005, .646, .751),
        "Ours": (.037, .022, .015, .003, .642, .740)},
    ("NRGBD", 500): {
        "Spann3R": (.516, .342, .225, .130, .552, .578), "CUT3R": (.328, .247, .157, .085, .562, .592),
        "Point3R": (.116, .049, .027, .004, .620, .698), "TTT3R": (.169, .082, .096, .015, .594, .647),
        "StreamVGGT": None, "Evict3R": None,
        "Evict3R_dagger": (.072, .040, .026, .006, .641, .739), "InfiniteVGGT": (.070, .046, .037, .008, .642, .743),
        "Ours": (.054, .032, .026, .006, .637, .732)},
}
STATS = ["Acc_mean", "Acc_med", "Comp_mean", "Comp_med", "NC_mean", "NC_med"]
LOWER_BETTER = [True, True, True, True, False, False]


def better(a, b, lower):
    """a 가 b 보다 나은가: 1, 같으면 0, 나쁘면 -1 (인쇄 정밀도 3자리 기준)."""
    if abs(a - b) < 1e-9:
        return 0
    return 1 if ((a < b) if lower else (a > b)) else -1


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return float(f"{min(p, 1.0):.3g}")


r1 = {"cells_vs": {}, "per_config_vs_best_other": {}, "per_config_vs_each": {}}
for ref in ("Evict3R_dagger", "InfiniteVGGT", "StreamVGGT", "TTT3R", "Point3R"):
    w = l = t = 0
    for cfg, rows in T1.items():
        if rows[ref] is None:
            continue
        for i, lb in enumerate(LOWER_BETTER):
            b = better(rows["Ours"][i], rows[ref][i], lb)
            w += b == 1
            l += b == -1
            t += b == 0
    r1["cells_vs"][ref] = {"wins": int(w), "ties": int(t), "losses": int(l), "sign_test_p(칸이 독립이 아니므로 참고용)": sign_test(w, l)}

# 설정별: Ours 를 (Ours 제외 모든 비-OOM 방법 중 가장 좋은 값) 과 비교한 상대 차이
for cfg, rows in T1.items():
    d = {}
    for i, (name, lb) in enumerate(zip(STATS, LOWER_BETTER)):
        others = {k: v[i] for k, v in rows.items() if k != "Ours" and v is not None}
        best_name = min(others, key=others.get) if lb else max(others, key=others.get)
        bv = others[best_name]
        ov = rows["Ours"][i]
        d[name] = {"ours": ov, "best_other": bv, "best_other_name": best_name,
                   "rel_%": round((ov - bv) / bv * 100, 1), "abs": round(ov - bv, 3)}
    r1["per_config_vs_best_other"][f"{cfg[0]}-{cfg[1]}"] = d
    # Evict3R† 와 InfiniteVGGT 대비 Acc 평균 비
    r1["per_config_vs_each"][f"{cfg[0]}-{cfg[1]}"] = {
        ref: {"Acc_mean_ratio": round(rows["Ours"][0] / rows[ref][0], 3), "Comp_mean_ratio": round(rows["Ours"][2] / rows[ref][2], 3),
              "NC_mean_diff": round(rows["Ours"][4] - rows[ref][4], 3)}
        for ref in ("Evict3R_dagger", "InfiniteVGGT") for rows in [T1[cfg]]}
# "길이가 길수록 이득이 커진다"를 Acc 평균 기준으로: Ours / 가장 좋은 다른 방법
r1["advantage_trend_Acc_mean_ratio_to_best_other"] = {
    ds: [r1["per_config_vs_best_other"][f"{ds}-{L}"]["Acc_mean"]["ours"] / r1["per_config_vs_best_other"][f"{ds}-{L}"]["Acc_mean"]["best_other"]
         for L in (Ls)] for ds, Ls in (("7-Scenes", (200, 500, 1000)), ("NRGBD", (100, 300, 500)))}
r1["advantage_trend_Acc_mean_ratio_to_best_other"] = {k: [round(x, 3) for x in v] for k, v in r1["advantage_trend_Acc_mean_ratio_to_best_other"].items()}
# 비-OOM 비교 가능한 NC: NRGBD 에서 Ours 가 InfiniteVGGT 보다 낮은 칸
r1["NC_nrgbd_ours_minus_infinite"] = {L: round(T1[("NRGBD", L)]["Ours"][4] - T1[("NRGBD", L)]["InfiniteVGGT"][4], 3) for L in (100, 300, 500)}
# 길이에 따른 Ours 자신의 Acc 평균 증가
r1["ours_Acc_mean_growth"] = {"7-Scenes 200->1000 (x5 길이)": round(T1[("7-Scenes", 1000)]["Ours"][0] / T1[("7-Scenes", 200)]["Ours"][0], 2),
                              "NRGBD 100->500 (x5 길이)": round(T1[("NRGBD", 500)]["Ours"][0] / T1[("NRGBD", 100)]["Ours"][0], 2)}
R["table1"] = r1

# ---------------------------------------------------------------- 표 2
T2 = {  # (Acc_mean, Acc_med, Comp_mean, Comp_med, NC_mean, NC_med)
    "ETH3D": {"CUT3R": (.940, .607, .709, .374, .718, .812), "TTT3R": (.598, .374, .585, .223, .728, .826),
              "StreamVGGT": (.601, .369, .442, .169, .791, .933), "Evict3R_dagger": (.605, .375, .442, .163, .792, .934),
              "InfiniteVGGT": (.603, .371, .444, .169, .792, .933), "Ours200": (.628, .396, .380, .121, .790, .934),
              "Ours400": (.535, .317, .394, .107, .793, .934)},
    "Long3D": {"CUT3R": (6.189, 2.405, 1.921, 1.535, .501, .497), "TTT3R": (7.341, 2.018, 1.455, 1.235, .509, .503),
               "StreamVGGT": None, "Evict3R_dagger": (4.928, 2.710, .715, .204, .507, .504),
               "InfiniteVGGT": (4.344, 3.668, .974, .205, .517, .525), "Ours200": (2.453, 1.794, .390, .060, .507, .509),
               "Ours400": (2.449, 1.675, .542, .151, .507, .509)},
}
r2 = {}
for ds, rows in T2.items():
    d = {}
    for i, name in enumerate(STATS):
        lb = LOWER_BETTER[i]
        others = {k: v[i] for k, v in rows.items() if v is not None and not k.startswith("Ours")}
        bn = min(others, key=others.get) if lb else max(others, key=others.get)
        d[name] = {"best_other": others[bn], "best_other_name": bn, "ours200": rows["Ours200"][i], "ours400": rows["Ours400"][i],
                   "ours200_rel_%": round((rows["Ours200"][i] - others[bn]) / others[bn] * 100, 1),
                   "ours400_rel_%": round((rows["Ours400"][i] - others[bn]) / others[bn] * 100, 1)}
    r2[ds] = d
r2["ETH3D_ours200_vs_StreamVGGT_Acc_mean_%"] = round((.628 - .601) / .601 * 100, 1)
r2["ETH3D_ours400_vs_StreamVGGT_Acc_mean_%"] = round((.535 - .601) / .601 * 100, 1)
r2["Long3D_mean_vs_median_order_flip"] = "InfiniteVGGT Acc: 평균 4.344 < Evict3R† 4.928 이지만 중앙값 3.668 > 2.710 (순서가 뒤바뀜, 장면 수가 적거나 꼬리가 두꺼움)"
r2["Long3D_Ours400_Comp_mean_vs_200"] = {"200K": .390, "400K": .542, "rel_%": round((.542 - .390) / .390 * 100, 1)}
R["table2"] = r2

# ---------------------------------------------------------------- 표 3
T3 = {
    "Bonn": {"StreamVGGT": {"abs": {100: .055}, "d1": {100: .974}}, "Evict3R_dagger": {"abs": {100: .063, 300: .072, 500: .072}, "d1": {100: .963, 300: .951, 500: .957}},
             "InfiniteVGGT": {"abs": {100: .056, 300: .073, 500: .070}, "d1": {100: .975, 300: .957, 500: .960}},
             "Ours": {"abs": {100: .055, 300: .071, 500: .067}, "d1": {100: .974, 300: .956, 500: .959}}},
    "KITTI": {"StreamVGGT": {"abs": {100: .166}, "d1": {100: .740}}, "Evict3R_dagger": {"abs": {100: .192, 300: .213, 500: .198}, "d1": {100: .693, 300: .700, 500: .705}},
              "InfiniteVGGT": {"abs": {100: .165, 300: .249, 500: .257}, "d1": {100: .742, 300: .556, 500: .577}},
              "Ours": {"abs": {100: .128, 300: .133, 500: .135}, "d1": {100: .839, 300: .844, 500: .839}}},
}
r3 = {}
for ds, rows in T3.items():
    o = rows["Ours"]
    d = {}
    for L in (100, 300, 500):
        inf = rows["InfiniteVGGT"]
        d[L] = {"AbsRel_ours_vs_Infinite_rel_%": round((o["abs"][L] - inf["abs"][L]) / inf["abs"][L] * 100, 1),
                "delta125_ours_minus_Infinite": round(o["d1"][L] - inf["d1"][L], 3)}
    r3[ds] = d
r3["KITTI_100_vs_StreamVGGT_AbsRel_rel_%"] = round((.128 - .166) / .166 * 100, 1)
r3["KITTI_100_vs_StreamVGGT_delta_diff"] = round(.839 - .740, 3)
r3["Bonn_delta125_ours_below_Infinite_all_lengths"] = all(T3["Bonn"]["Ours"]["d1"][L] < T3["Bonn"]["InfiniteVGGT"]["d1"][L] for L in (100, 300, 500))
r3["KITTI_ours_AbsRel_growth_100_to_500_%"] = round((.135 - .128) / .128 * 100, 1)
r3["Bonn_ours_AbsRel_growth_100_to_500_%"] = round((.067 - .055) / .055 * 100, 1)
R["table3"] = r3

# ---------------------------------------------------------------- 표 4, 5, 6, 7, S2, S3: 절제
T4 = {  # budget: 7-Scenes (Acc m, med, Comp m, med, NC m, med, CD), NRGBD (same)
    "100K": ((.059, .035, .030, .006, .565, .598, .043), (.037, .023, .013, .003, .636, .730, .041)),
    "200K": ((.026, .009, .020, .004, .571, .609, .032), (.037, .022, .015, .003, .642, .740, .042)),
    "500K": ((.025, .008, .021, .005, .570, .608, .033), (.038, .021, .017, .003, .640, .736, .043)),
    "750K": ((.027, .009, .022, .005, .571, .609, .035), (.041, .023, .018, .004, .639, .736, .046)),
    "1M": ((.028, .010, .023, .005, .572, .610, .036), (.044, .024, .019, .004, .642, .741, .048)),
}
r4 = {"7S_Acc_mean": {k: v[0][0] for k, v in T4.items()}, "NRGBD_Acc_mean": {k: v[1][0] for k, v in T4.items()},
      "NRGBD_Comp_mean": {k: v[1][2] for k, v in T4.items()}, "NRGBD_CD": {k: v[1][6] for k, v in T4.items()}}
r4["7S_Acc_mean_100K_vs_200K_ratio"] = round(.059 / .026, 2)
r4["7S_Acc_mean_1M_vs_200K_%"] = round((.028 - .026) / .026 * 100, 1)
r4["NRGBD_Acc_mean_1M_vs_100K_%"] = round((.044 - .037) / .037 * 100, 1)
r4["NRGBD_Comp_mean_1M_vs_100K_%"] = round((.019 - .013) / .013 * 100, 1)
r4["NRGBD_CD_1M_vs_100K_%"] = round((.048 - .041) / .041 * 100, 1)
r4["NRGBD_monotone_worse_with_budget_Acc_mean"] = [T4[k][1][0] for k in T4]
# CD 는 본문에 정의가 없다. (Acc+Comp)/2 와 비교
r4["CD_over_mean_of_Acc_Comp"] = {k: {"7S": round(v[0][6] / ((v[0][0] + v[0][2]) / 2), 2), "NRGBD": round(v[1][6] / ((v[1][0] + v[1][2]) / 2), 2)} for k, v in T4.items()}
# 표 1 NRGBD 300 Ours 와 표 4 200K 행 일치
r4["table1_NRGBD300_Ours_equals_table4_200K"] = T1[("NRGBD", 300)]["Ours"] == (T4["200K"][1][0], T4["200K"][1][1], T4["200K"][1][2], T4["200K"][1][3], T4["200K"][1][4], T4["200K"][1][5])
R["table4"] = r4

T5 = {  # alpha: 7S (Acc, Comp, NC, CD), NRGBD (Acc, Comp, NC, CD)
    "w/o(0.0)": ((.027, .021, .571, .033), (.039, .015, .643, .044)),
    "0.1": ((.027, .020, .571, .033), (.038, .014, .642, .044)),
    "0.3": ((.028, .021, .571, .033), (.037, .015, .644, .042)),
    "0.5": ((.026, .020, .571, .032), (.037, .015, .642, .042)),
    "0.9": ((.027, .019, .571, .033), (.039, .016, .648, .045)),
}
accs7 = [v[0][0] for v in T5.values()]
accsN = [v[1][0] for v in T5.values()]
R["table5"] = {"7S_Acc_by_alpha": dict(zip(T5, accs7)), "NRGBD_Acc_by_alpha": dict(zip(T5, accsN)),
               "7S_Acc_best_vs_without_%": round((.026 - .027) / .027 * 100, 1), "NRGBD_Acc_best_vs_without_%": round((.037 - .039) / .039 * 100, 1),
               "7S_Acc_range_within_smoothing": [min(accs7[1:]), max(accs7[1:])],
               "resolution_of_print": 0.001,
               "note": "7-Scenes Acc 는 .027 .027 .028 .026 .027 로 단조 증가가 아니고, α=0.9 는 NRGBD Acc 에서 평활화 없음과 같다(.039). 가장 큰 차이가 인쇄 해상도(0.001) 한 칸."}
T6 = {"0.1": (.021, .607, .024), "0.3": (.013, .606, .017), "0.5": (.009, .609, .013), "0.7": (.010, .609, .014), "0.9": (.012, .611, .016)}
R["table6"] = {"Acc_med_by_beta": {k: v[0] for k, v in T6.items()}, "beta0.1_vs_0.5_ratio": round(.021 / .009, 2),
               "note": "β 는 효과가 큼(0.1에서 2.3배). 단 α, β, B 모두 평가에 쓴 7-Scenes/NRGBD 에서 골랐다(표 4-6)."}
T7 = {"Pinit": {"far": (5.43, 4.19, 4.22), "near": (3.51, 2.81, 2.86)}, "Pinit+Phist": {"far": (10.15, 7.23, 7.23), "near": (5.35, 4.69, 4.76)}}
R["table7"] = {"ratio_full_over_init_far": [round(a / b, 2) for a, b in zip(T7["Pinit+Phist"]["far"], T7["Pinit"]["far"])],
               "ratio_full_over_init_near": [round(a / b, 2) for a, b in zip(T7["Pinit+Phist"]["near"], T7["Pinit"]["near"])],
               "note": "'거의 두 배'는 먼 범위(1.71-1.87배)에서만 맞고 가까운 범위는 1.52-1.67배. 기준(앵커 없음)의 절대값은 표에 없고 상대 개선율만 있다."}
S3 = {"Kmax": [1, 3, 5, 10], "RMSE": [1.553, 1.546, 1.552, 1.548], "d125": [.861, .863, .862, .863], "d105": [.091, .092, .091, .091], "F1": [.018, .019, .018, .018]}
R["tableS3"] = {"RMSE_range_%": round((max(S3["RMSE"]) - min(S3["RMSE"])) / min(S3["RMSE"]) * 100, 2), "d125_range": round(max(S3["d125"]) - min(S3["d125"]), 3),
                "note": "Kmax 1-10 사이 차이는 RMSE 0.5%, δ1.25 0.002 로 인쇄 해상도 수준이다. 'Kmax=3 에서 일관된 향상'은 구분되지 않는다."}
S2 = {"attn_weight": {"100": (.024, .020, .595, .035), "300": (.023, .022, .573, .032)},
      "qk": {"100": (.026, .020, .596, .035), "300": (.032, .022, .570, .037)},
      "ffn": {"100": (.023, .018, .595, .033), "300": (.026, .020, .571, .032)}}
R["tableS2"] = {"300f_Acc_ffn_vs_attn_%": round((.026 - .023) / .023 * 100, 1), "300f_Acc_ffn_vs_qk_%": round((.026 - .032) / .032 * 100, 1),
                "100f_Acc_ffn_vs_attn_%": round((.023 - .024) / .024 * 100, 1),
                "note": "300프레임에서 FFN 잔차는 어텐션 가중치 기준보다 Acc 13% 나쁘다(0.026 대 0.023). 100프레임의 우위는 0.001(인쇄 해상도). q·k 와 비교한 우위는 300프레임 19%."}

# ---------------------------------------------------------------- 표 S1: ATE 의 길이 증가
S1 = {"TUM": {"L": [100, 300, 500, 800, 1000], "Evict3R_dagger": [.017, .032, .045, .074, .083], "InfiniteVGGT": [.018, .034, .046, .061, .066], "Ours": [.014, .029, .039, .047, .058]},
      "ScanNet": {"L": [100, 300, 500, 800, 1000], "Evict3R_dagger": [.060, .184, .285, .430, .491], "InfiniteVGGT": [.056, .202, .329, .438, .478], "Ours": [.056, .198, .284, .385, .427]}}
rs1 = {}
for ds, d in S1.items():
    L = np.log(d["L"])
    for m in ("Evict3R_dagger", "InfiniteVGGT", "Ours"):
        y = np.log(d[m])
        b, a = np.polyfit(L, y, 1)
        pred = a + b * L
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        rs1[f"{ds}-{m}"] = {"exponent_b(ATE~L^b)": round(float(b), 2), "R2": round(float(r2), 3), "ATE_1k_over_100": round(d[m][-1] / d[m][0], 2)}
    rs1[f"{ds}-ours_vs_best_baseline_at_1k_%"] = round((d["Ours"][-1] - min(d["Evict3R_dagger"][-1], d["InfiniteVGGT"][-1])) / min(d["Evict3R_dagger"][-1], d["InfiniteVGGT"][-1]) * 100, 1)
    rs1[f"{ds}-ours_vs_best_baseline_at_300_%"] = round((d["Ours"][1] - min(d["Evict3R_dagger"][1], d["InfiniteVGGT"][1])) / min(d["Evict3R_dagger"][1], d["InfiniteVGGT"][1]) * 100, 1)
R["tableS1"] = rs1

# ---------------------------------------------------------------- 평가 시퀀스 수에 대한 민감도
# 시퀀스별 짝지은 차이의 SD 를 기준선 평균의 cv 배로 가정할 때, 상대 차이 rel 을 |z|>=1.96 으로 구분하려면 필요한 시퀀스 수 n = (1.96*cv/rel)^2
def need_n(rel, cv):
    return math.ceil((1.96 * cv / rel) ** 2)

sens = {}
cases = {"7-Scenes 200 Acc, Ours/Evict3R_dagger": (.024 - .037) / .037, "7-Scenes 1000 Acc, Ours/InfiniteVGGT": (.039 - .061) / .061,
         "NRGBD 500 Acc, Ours/InfiniteVGGT": (.054 - .070) / .070, "NRGBD 300 Acc, Ours/Evict3R_dagger": (.037 - .042) / .042,
         "NRGBD 100 Acc, Ours/StreamVGGT": (.022 - .024) / .024, "Bonn 500 AbsRel, Ours/InfiniteVGGT": (.067 - .070) / .070,
         "ETH3D Acc, Ours400/StreamVGGT": (.535 - .601) / .601, "ETH3D Acc, Ours200/StreamVGGT": (.628 - .601) / .601}
for k, rel in cases.items():
    sens[k] = {"rel_diff_%": round(rel * 100, 1), **{f"cv={cv}": need_n(abs(rel), cv) for cv in (0.5, 1.0, 1.5)}}
R["sensitivity_n_sequences"] = sens
R["sensitivity_note"] = "논문에 평가 시퀀스 수가 없다. 값은 '짝지은 차이의 SD = 기준선 평균 x cv' 가정에서 양측 5% 로 구분되는 최소 시퀀스 수."

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: R[k] for k in ("table1",)}, ensure_ascii=False, indent=1)[:3000])
