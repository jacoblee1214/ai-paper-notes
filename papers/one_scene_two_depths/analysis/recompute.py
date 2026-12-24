"""One Scene, Two Depths (arXiv:2606.29600) 인쇄된 표 재계산. 표준 라이브러리만 쓴다(난수, 모델 추론 없음).

실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json

입력은 논문 표 1(SRA), 표 2(ML-SRA), 표 3, 표 4, 표 5와 부록 표 A-D에 인쇄된 숫자다.
MD-3k는 3,161쌍(Same 1,783, Reverse 1,378)이고 이미지당 한 쌍이라 쌍 = 이미지다.
"""
import json
import math
from itertools import product
from pathlib import Path

N_ALL, N_SAME, N_REV = 3161, 1783, 1378
OUT = Path(__file__).resolve().parent / "recompute_results.json"

# 표 1: (Overall RGB SRA1, SRA2, LVP SRA1, SRA2, Reverse RGB SRA1, SRA2, LVP SRA1, SRA2, Same RGB, Same LVP, DA-2K RGB, LVP)
T1 = {
    "Marigold": (70.7, 79.9, 70.8, 77.4, 39.6, 60.4, 42.3, 57.7, 95.0, 92.6, 88.9, 78.9),
    "GeoWizard": (68.3, 83.8, 70.3, 78.7, 32.3, 67.7, 40.3, 59.7, 96.2, 93.4, 90.3, 85.0),
    "ZoeDepth": (58.7, 92.6, 74.6, 70.9, 12.0, 88.0, 54.3, 45.7, 94.9, 90.4, 86.7, 77.2),
    "DPT": (58.0, 91.9, 75.7, 71.1, 10.2, 89.8, 55.2, 44.8, 94.8, 91.5, 83.2, 72.2),
    "Depth Pro": (84.9, 69.6, 73.5, 76.8, 67.6, 32.4, 46.2, 53.8, 98.3, 94.6, 95.8, 84.1),
    "UniDepth-v2-L": (66.8, 86.6, 65.5, 85.4, 27.3, 72.7, 27.1, 72.9, 97.4, 95.1, 95.4, 92.2),
    "UniK3D-L": (64.3, 88.9, 67.1, 84.3, 21.8, 78.2, 30.3, 69.7, 97.2, 95.6, 93.1, 85.8),
    "DAv1-S": (56.8, 95.3, 60.6, 85.4, 5.8, 94.2, 21.5, 78.5, 96.1, 90.7, 88.7, 83.0),
    "DAv1-B": (56.8, 95.4, 58.8, 89.7, 5.8, 94.2, 14.6, 85.4, 96.3, 93.0, 89.9, 86.2),
    "DAv1-L": (56.6, 96.0, 59.2, 90.9, 4.8, 95.2, 13.6, 86.4, 96.6, 94.3, 89.5, 88.5),
    "DAv2-O-S": (71.6, 77.3, 81.4, 60.1, 43.4, 56.6, 74.4, 25.6, 93.3, 86.8, 82.3, 60.9),
    "DAv2-O-B": (70.3, 80.3, 77.2, 65.8, 38.5, 61.5, 63.1, 36.9, 94.8, 88.2, 89.7, 70.4),
    "DAv2-O-L": (70.4, 82.4, 71.5, 79.5, 36.2, 63.8, 40.8, 59.2, 96.7, 95.2, 93.7, 83.8),
    "DAv2-I-S": (80.4, 71.2, 70.0, 74.3, 60.6, 39.4, 45.1, 54.9, 95.8, 89.3, 88.5, 79.2),
    "DAv2-I-B": (83.1, 69.7, 72.6, 76.1, 65.3, 34.7, 46.0, 54.0, 96.8, 93.1, 91.8, 81.1),
    "DAv2-I-L": (85.2, 68.1, 68.1, 82.6, 69.6, 30.4, 33.5, 66.5, 97.3, 95.0, 94.8, 88.4),
    "DAv2-S": (78.0, 76.2, 61.5, 85.8, 52.0, 48.0, 22.1, 77.9, 98.0, 91.9, 95.1, 86.6),
    "DAv2-B": (82.4, 72.3, 60.5, 88.6, 61.7, 38.3, 17.7, 82.3, 98.5, 93.5, 96.7, 89.5),
    "DAv2-L": (84.0, 70.6, 60.2, 89.9, 65.3, 34.7, 15.9, 84.1, 98.5, 94.4, 96.9, 91.5),
}
MODELS = list(T1)

# 표 2: ML-SRA (Overall, Reverse, Same)
T2 = {
    "Marigold": (57.4, 15.3, 89.8), "GeoWizard": (59.5, 17.6, 91.9), "ZoeDepth": (68.8, 45.4, 86.8),
    "DPT": (70.2, 46.4, 88.7), "Depth Pro": (66.3, 31.1, 93.5), "UniDepth-v2-L": (61.3, 13.6, 93.7),
    "UniK3D-L": (58.9, 19.2, 93.9), "DAv1-S": (57.9, 17.7, 89.0), "DAv1-B": (56.6, 11.4, 91.5),
    "DAv1-L": (57.1, 10.9, 92.8), "DAv2-O-S": (63.0, 36.6, 83.5), "DAv2-O-B": (62.7, 32.9, 85.6),
    "DAv2-O-L": (60.4, 17.6, 93.4), "DAv2-I-S": (60.9, 27.7, 86.5), "DAv2-I-B": (63.7, 28.1, 91.2),
    "DAv2-I-L": (71.1, 42.5, 93.2), "DAv2-S": (67.2, 36.9, 90.7), "DAv2-B": (73.3, 48.2, 92.7),
    "DAv2-L": (75.5, 52.2, 93.6),
}

# 부록 표 D: (RGB alpha, LVP alpha, delta alpha)
TD = {
    "Marigold": (20.8, 15.4, -5.4), "GeoWizard": (35.4, 19.4, -16.0), "ZoeDepth": (76.0, -8.6, -84.6),
    "DPT": (79.6, -10.4, -90.0), "Depth Pro": (-35.2, 7.6, 42.8), "UniDepth-v2-L": (45.4, 45.8, 0.4),
    "UniK3D-L": (56.4, 39.4, -17.0), "DAv1-S": (88.4, 57.0, -31.4), "DAv1-B": (88.4, 70.8, -17.6),
    "DAv1-L": (90.4, 72.8, -17.6), "DAv2-O-S": (13.2, -48.8, -62.0), "DAv2-O-B": (23.0, -26.2, -49.2),
    "DAv2-O-L": (27.6, 18.4, -9.2), "DAv2-I-S": (-21.2, 9.8, 31.0), "DAv2-I-B": (-30.6, 8.0, 38.6),
    "DAv2-I-L": (-39.2, 33.0, 72.2), "DAv2-S": (-4.0, 55.8, 59.8), "DAv2-B": (-23.4, 64.6, 88.0),
    "DAv2-L": (-30.6, 68.2, 98.8),
}

# 표 4(Reverse, Same): LVP / Gaussian ML-SRA
T4_ORDER = ["Marigold", "GeoWizard", "ZoeDepth", "DPT", "DAv1-S", "DAv1-B", "DAv1-L", "DAv2-O-S", "DAv2-O-B",
            "DAv2-O-L", "DAv2-I-S", "DAv2-I-B", "DAv2-I-L", "DAv2-S", "DAv2-B", "DAv2-L"]
T4_LVP_REV = [15.3, 17.6, 45.4, 46.4, 17.7, 11.4, 10.9, 36.6, 32.9, 17.6, 27.7, 28.1, 42.5, 36.9, 48.2, 52.2]
T4_GAU_REV = [6.2, 6.0, 0.7, 0.3, 0.7, 0.3, 0.4, 5.7, 2.6, 0.6, 1.0, 0.7, 2.4, 3.6, 4.6, 4.5]
T4_LVP_SAME = [89.8, 91.9, 86.8, 88.7, 89.0, 91.5, 92.8, 83.5, 85.6, 93.4, 86.5, 91.2, 93.2, 90.7, 92.7, 93.6]
T4_GAU_SAME = [94.2, 95.3, 94.6, 94.3, 95.7, 96.1, 96.5, 92.6, 94.6, 96.4, 95.3, 96.6, 96.9, 97.8, 98.1, 98.2]

# 표 A (부록): 연산자별 (Overall, Reverse, Same)
TA = {
    "DAv2-O-S": {"LVP": (63.0, 36.6, 83.5), "Sobel": (60.0, 25.7, 86.5), "Fourier": (58.6, 25.1, 84.4), "Wavelet": (60.7, 28.7, 85.4)},
    "DAv2-O-B": {"LVP": (62.7, 32.9, 85.6), "Sobel": (60.3, 24.2, 88.2), "Fourier": (58.8, 23.7, 86.0), "Wavelet": (62.2, 30.6, 86.6)},
    "DAv2-O-L": {"LVP": (60.4, 17.6, 93.4), "Sobel": (59.5, 14.8, 94.0), "Fourier": (60.7, 18.1, 93.7), "Wavelet": (60.3, 17.8, 93.2)},
    "DAv2-I-S": {"LVP": (60.9, 27.7, 86.5), "Sobel": (64.3, 32.0, 89.3), "Fourier": (62.0, 25.2, 90.5), "Wavelet": (62.9, 30.0, 88.3)},
    "DAv2-I-B": {"LVP": (63.7, 28.1, 91.2), "Sobel": (64.1, 27.0, 92.8), "Fourier": (65.2, 29.7, 92.6), "Wavelet": (64.5, 29.5, 91.5)},
    "DAv2-I-L": {"LVP": (71.1, 42.5, 93.2), "Sobel": (67.3, 32.8, 94.0), "Fourier": (69.5, 38.5, 93.6), "Wavelet": (70.2, 39.8, 93.6)},
    "DAv2-S": {"LVP": (67.2, 36.9, 90.7), "Sobel": (69.8, 40.3, 92.6), "Fourier": (66.9, 33.2, 93.0), "Wavelet": (68.7, 40.3, 90.6)},
    "DAv2-B": {"LVP": (73.3, 48.2, 92.7), "Sobel": (72.2, 44.5, 93.7), "Fourier": (72.4, 43.0, 95.2), "Wavelet": (73.1, 47.8, 92.6)},
    "DAv2-L": {"LVP": (75.5, 52.2, 93.6), "Sobel": (73.9, 47.2, 94.5), "Fourier": (75.0, 49.1, 95.0), "Wavelet": (74.8, 50.4, 93.7)},
}
# 표 C: Reverse ML-SRA, LVP와 Canny Edge-1..4
TC = {"DAv2-S": [36.9, 24.2, 18.8, 17.3, 16.0], "DAv2-B": [48.2, 39.8, 32.4, 30.6, 28.1], "DAv2-L": [52.2, 49.4, 39.8, 37.3, 35.9]}
# 표 5(본문)의 DAv2-S/B/L Overall, Reverse, Same
T5 = {
    "DAv2-S": {"LVP": (67.2, 36.9, 90.7), "Sobel": (69.8, 40.3, 92.6), "Fourier": (66.9, 33.2, 93.0), "Wavelet": (68.7, 40.3, 90.6)},
    "DAv2-B": {"LVP": (73.3, 48.2, 92.7), "Sobel": (72.2, 44.5, 93.7), "Fourier": (72.4, 43.0, 95.2), "Wavelet": (73.1, 47.8, 92.6)},
    "DAv2-L": {"LVP": (75.5, 52.2, 93.6), "Sobel": (73.9, 47.2, 94.5), "Fourier": (75.0, 49.1, 95.0), "Wavelet": (74.8, 50.4, 93.7)},
}
# 부록 표 B: model -> dataset -> (RGB (AbsRel, d1, d2, d3), LVP (...))
TB = {
    "DAv1-S": {"NYU": ((0.140, 83.42, 94.65, 97.12), (0.172, 77.21, 92.70, 96.94)), "KITTI": ((0.361, 41.46, 78.41, 87.53), (0.377, 39.64, 74.64, 86.80)), "ETH3D": ((0.137, 83.68, 94.70, 97.66), (0.197, 72.77, 90.88, 96.33))},
    "DAv1-B": {"NYU": ((0.137, 83.83, 94.81, 97.14), (0.154, 80.67, 93.91, 97.13)), "KITTI": ((0.367, 40.42, 77.77, 87.29), (0.373, 40.11, 75.60, 86.85)), "ETH3D": ((0.132, 84.57, 94.91, 97.69), (0.185, 74.61, 91.74, 96.73))},
    "DAv1-L": {"NYU": ((0.137, 83.82, 94.83, 97.15), (0.153, 80.98, 93.90, 97.02)), "KITTI": ((0.364, 40.96, 78.13, 87.42), (0.370, 40.45, 76.66, 87.20)), "ETH3D": ((0.129, 85.05, 95.02, 97.75), (0.174, 76.77, 92.30, 96.85))},
    "DAv2-S": {"NYU": ((0.139, 83.87, 94.80, 97.05), (0.164, 78.45, 93.28, 97.12)), "KITTI": ((0.360, 41.87, 78.53, 87.63), (0.376, 39.93, 74.87, 86.99)), "ETH3D": ((0.142, 82.57, 94.09, 97.35), (0.190, 74.18, 91.36, 96.54))},
    "DAv2-B": {"NYU": ((0.140, 83.85, 94.83, 97.01), (0.154, 80.59, 93.97, 97.12)), "KITTI": ((0.364, 41.33, 77.92, 87.33), (0.367, 41.10, 76.34, 87.02)), "ETH3D": ((0.137, 83.53, 94.35, 97.43), (0.182, 75.38, 91.87, 96.77))},
    "DAv2-L": {"NYU": ((0.139, 83.92, 94.86, 97.00), (0.152, 81.04, 94.01, 97.04)), "KITTI": ((0.363, 41.26, 78.54, 87.61), (0.367, 41.35, 76.77, 87.10)), "ETH3D": ((0.136, 83.85, 94.44, 97.48), (0.177, 76.17, 92.09, 96.81))},
}


def wilson(p_pct, n, z=1.96):
    p = p_pct / 100.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def z_diff(p1, p2, n, rho=0.0):
    """두 비율(%) 차이의 z. 같은 n개 이미지에서 잰 값이면 rho는 두 판정의 상관(0이면 독립 가정)."""
    p1, p2 = p1 / 100.0, p2 / 100.0
    var = (p1 * (1 - p1) + p2 * (1 - p2) - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    return (p1 - p2) / math.sqrt(var) if var > 0 else float("nan")


def mix(rev, same):
    return (N_REV * rev + N_SAME * same) / N_ALL


def assignment(m):
    """논문 표 E: RGB의 Reverse가 아닌 benchmark 전체 alpha 부호로 정한다. Reverse와 Overall의 부호는 항상 같다."""
    t = T1[m]
    a_overall = t[1] - t[0]
    a_rev = t[5] - t[4]
    return ("fg" if a_overall < 0 else "bg"), ("fg" if a_rev < 0 else "bg")


def frechet_ml(m):
    """표 1의 SRA에서 ML-SRA의 Frechet 범위를 구한다(RGB는 배정된 층, LVP는 나머지 층).
    Reverse: RGB가 fg면 a = RGB SRA1, b = LVP SRA2. bg면 a = RGB SRA2, b = LVP SRA1.
    Same: 두 출력이 같은 목표를 맞혀야 하므로 a = RGB Same, b = LVP Same."""
    t = T1[m]
    side, _ = assignment(m)
    if side == "fg":
        a, b = t[4], t[7]
    else:
        a, b = t[5], t[6]
    rev_lo, rev_hi = max(0.0, a + b - 100), min(a, b)
    s_lo, s_hi = max(0.0, t[8] + t[9] - 100), min(t[8], t[9])
    return {
        "assign": side,
        "rev": [round(rev_lo, 2), round(rev_hi, 2)], "same": [round(s_lo, 2), round(s_hi, 2)],
        "overall": [round(mix(rev_lo, s_lo), 2), round(mix(rev_hi, s_hi), 2)],
        "rev_indep": round(a * b / 100.0, 2),
    }


def main():
    res = {}
    # 0) 산술
    res["ceiling"] = {"same_frac_pct": round(100 * N_SAME / N_ALL, 3), "reverse_frac_pct": round(100 * N_REV / N_ALL, 3),
                      "gain_of_DAv2L_over_ceiling": round(75.5 - 100 * N_SAME / N_ALL, 2),
                      "ceiling_real_duplicated_DAv2L_RGB": round(mix(0.0, 98.5), 2)}
    # 1) 표 1 내부 일치
    t1 = []
    for m in MODELS:
        t = T1[m]
        row = {"model": m}
        for tag, ov1, ov2, r1, r2, s in (("RGB", t[0], t[1], t[4], t[5], t[8]), ("LVP", t[2], t[3], t[6], t[7], t[9])):
            row[f"{tag}_mix_SRA1"] = round(mix(r1, s), 2)
            row[f"{tag}_mix_SRA2"] = round(mix(r2, s), 2)
            row[f"{tag}_dev_SRA1"] = round(ov1 - mix(r1, s), 2)
            row[f"{tag}_dev_SRA2"] = round(ov2 - mix(r2, s), 2)
            row[f"{tag}_rev_sum"] = round(r1 + r2, 2)
        t1.append(row)
    res["T1_mix_check"] = t1
    res["T1_max_abs_dev"] = round(max(abs(r[k]) for r in t1 for k in r if k.endswith(("dev_SRA1", "dev_SRA2"))), 2)
    res["T1_rev_sum_all_100"] = all(r["RGB_rev_sum"] == 100.0 and r["LVP_rev_sum"] == 100.0 for r in t1)
    # 2) 표 D와 표 1
    td = []
    for m in MODELS:
        t = T1[m]
        a_rgb, a_lvp = t[5] - t[4], t[7] - t[6]
        d = TD[m]
        td.append({"model": m, "alpha_rgb_T1": round(a_rgb, 1), "alpha_rgb_D": d[0], "alpha_lvp_T1": round(a_lvp, 1),
                   "alpha_lvp_D": d[1], "delta_T1": round(a_lvp - a_rgb, 1), "delta_D": d[2]})
    res["TD_vs_T1"] = td
    res["TD_max_abs_dev"] = round(max(max(abs(r["alpha_rgb_T1"] - r["alpha_rgb_D"]), abs(r["alpha_lvp_T1"] - r["alpha_lvp_D"]), abs(r["delta_T1"] - r["delta_D"])) for r in td), 2)
    # alpha 부호는 Overall과 Reverse에서 같은가
    res["alpha_sign_overall_vs_rev_same"] = all(((T1[m][1] - T1[m][0]) < 0) == ((T1[m][5] - T1[m][4]) < 0) for m in MODELS)
    # 3) alpha의 표본 오차 (Reverse, alpha = 100 - 2 SRA1, SE = 2 sqrt(p(1-p)/n))
    al = []
    for m in MODELS:
        t = T1[m]
        row = {"model": m}
        for tag, r1 in (("RGB", t[4]), ("LVP", t[6])):
            p = r1 / 100
            se = 200 * math.sqrt(p * (1 - p) / N_REV)
            a = 100 - 2 * r1
            row[f"alpha_{tag}"] = round(a, 1)
            row[f"se_{tag}"] = round(se, 2)
            row[f"z_{tag}"] = round(a / se, 2)
            row[f"sig_{tag}"] = abs(a / se) >= 1.96
        al.append(row)
    res["alpha_se"] = al
    res["alpha_sign_flips"] = [r["model"] for r in al if r["alpha_RGB"] * r["alpha_LVP"] < 0]
    res["alpha_sign_flips_both_sig"] = [r["model"] for r in al if r["alpha_RGB"] * r["alpha_LVP"] < 0 and r["sig_RGB"] and r["sig_LVP"]]
    res["alpha_abs_delta_ge_30"] = [r["model"] for r in al if abs(r["alpha_LVP"] - r["alpha_RGB"]) >= 30]
    res["alpha_not_sig"] = [(r["model"], tag, r[f"alpha_{tag}"], r[f"z_{tag}"]) for r in al for tag in ("RGB", "LVP") if not r[f"sig_{tag}"]]
    # 4) 표 2 내부 일치와 Frechet 범위
    t2 = []
    for m in MODELS:
        ov, rv, sm = T2[m]
        f = frechet_ml(m)
        t2.append({"model": m, "ML_overall": ov, "ML_rev": rv, "ML_same": sm, "mix_overall": round(mix(rv, sm), 2),
                   "mix_dev": round(ov - mix(rv, sm), 2), "assign": f["assign"],
                   "rev_range": f["rev"], "same_range": f["same"], "overall_range": f["overall"], "rev_independent": f["rev_indep"],
                   "rev_in_range": f["rev"][0] - 0.06 <= rv <= f["rev"][1] + 0.06,
                   "same_in_range": f["same"][0] - 0.06 <= sm <= f["same"][1] + 0.06,
                   "wilson_overall": wilson(ov, N_ALL), "wilson_rev": wilson(rv, N_REV), "wilson_same": wilson(sm, N_SAME)})
    res["T2_check"] = t2
    res["T2_mix_max_abs_dev"] = round(max(abs(r["mix_dev"]) for r in t2), 2)
    res["T2_rev_below_independence_count"] = sum(1 for r in t2 if r["ML_rev"] < r["rev_independent"])
    res["T2_rev_gap_to_independence"] = {r["model"]: round(r["ML_rev"] - r["rev_independent"], 1) for r in t2}
    # 라벨 없이 쓰는 불일치 탐지기: RGB와 LVP의 순서가 다르면 모호하다고 표시.
    # Reverse에서 배정된 (RGB, LVP) 쌍이 둘 다 맞으면 순서가 반드시 다르므로 TPR >= ML_rev.
    # Same에서 둘 다 맞으면 순서가 같으므로 불일치율(FPR) <= 100 - ML_same.
    res["disagree_flag"] = {r["model"]: {"tpr_lb": r["ML_rev"], "fpr_ub": round(100 - r["ML_same"], 1),
                                         "lr_plus_lb": round(r["ML_rev"] / (100 - r["ML_same"]), 1)} for r in t2}
    res["T2_all_in_frechet"] = all(r["rev_in_range"] and r["same_in_range"] for r in t2)
    res["T2_assign_side_overall_vs_rev"] = {m: assignment(m) for m in MODELS if assignment(m)[0] != assignment(m)[1]}
    # 5) 같은 모델이 아닌 두 RGB 출력의 쌍: Frechet 하한 (LVP 없음)
    pairs = []
    for fg, bg in product(MODELS, MODELS):
        a_r, a_s = T1[fg][4], T1[fg][8]   # fg 모델 RGB: Reverse에서 SRA1, Same SRA
        b_r, b_s = T1[bg][5], T1[bg][8]   # bg 모델 RGB: Reverse에서 SRA2, Same SRA
        lo_r, lo_s = max(0.0, a_r + b_r - 100), max(0.0, a_s + b_s - 100)
        pairs.append({"fg_model": fg, "bg_model": bg, "rev_lb": round(lo_r, 2), "same_lb": round(lo_s, 2), "overall_lb": round(mix(lo_r, lo_s), 2)})
    pairs.sort(key=lambda r: -r["overall_lb"])
    res["rgb_rgb_pairs_top5"] = pairs[:5]
    res["rgb_rgb_pairs_n_above_75_5"] = sum(1 for r in pairs if r["overall_lb"] > 75.5)
    res["rgb_rgb_pairs_n_total"] = len(pairs)
    # 같은 모델의 RGB x RGB는 의미 없음(같은 출력). 배정된 한 쌍만, DAv2-L (fg) x DAv1-L (bg)
    res["rgb_rgb_DAv2L_x_DAv1L"] = next(r for r in pairs if r["fg_model"] == "DAv2-L" and r["bg_model"] == "DAv1-L")
    res["rgb_rgb_DAv2B_x_DAv1B"] = next(r for r in pairs if r["fg_model"] == "DAv2-B" and r["bg_model"] == "DAv1-B")
    # 6) 쌍 비교 z (독립, rho = 0.3, 0.6)
    def zrow(label, p1, p2, n):
        return {"claim": label, "p1": p1, "p2": p2, "n": n, "diff": round(p1 - p2, 2),
                "z_rho0": round(z_diff(p1, p2, n, 0.0), 2), "z_rho03": round(z_diff(p1, p2, n, 0.3), 2), "z_rho06": round(z_diff(p1, p2, n, 0.6), 2)}
    res["pair_z"] = [
        zrow("DAv2-L 대 DAv2-B, Overall ML-SRA", 75.5, 73.3, N_ALL),
        zrow("DAv2-L 대 DAv2-B, Reverse ML-SRA", 52.2, 48.2, N_REV),
        zrow("DAv2-L 대 DPT, Overall", 75.5, 70.2, N_ALL),
        zrow("DAv2-L 대 DPT, Reverse", 52.2, 46.4, N_REV),
        zrow("DAv2-L 대 DAv2-I-L, Overall", 75.5, 71.1, N_ALL),
        zrow("LVP 대 Sobel (DAv2-L, Reverse)", 52.2, 47.2, N_REV),
        zrow("LVP 대 Fourier (DAv2-L, Reverse)", 52.2, 49.1, N_REV),
        zrow("LVP 대 Wavelet (DAv2-L, Reverse)", 52.2, 50.4, N_REV),
        zrow("LVP 대 Canny Edge-1 (DAv2-L, Reverse)", 52.2, 49.4, N_REV),
        zrow("LVP 대 Canny Edge-1 (DAv2-B, Reverse)", 48.2, 39.8, N_REV),
        zrow("LVP(DAv2-L) 대 마스크 보간 예측(DAv1-L), Overall", 75.5, 75.8, N_ALL),
        zrow("LVP(DAv2-L) 대 마스크 보간 예측(DAv1-L), Reverse", 52.2, 55.2, N_REV),
        zrow("LVP(DAv2-L) 대 마스크 보간 GT 오라클, Overall", 75.5, 82.5, N_ALL),
    ]
    # 7) 규모 효과: DAv2 계열별 S < B < L
    scal = {}
    for fam, names in (("DAv2", ["DAv2-S", "DAv2-B", "DAv2-L"]), ("DAv2-I", ["DAv2-I-S", "DAv2-I-B", "DAv2-I-L"]),
                       ("DAv2-O", ["DAv2-O-S", "DAv2-O-B", "DAv2-O-L"]), ("DAv1", ["DAv1-S", "DAv1-B", "DAv1-L"])):
        scal[fam] = {"overall": [T2[n][0] for n in names], "reverse": [T2[n][1] for n in names]}
    res["scaling_T2"] = scal
    # 8) 표 4, 5, A 내부 일치와 표 2 대조
    chk4 = []
    for i, m in enumerate(T4_ORDER):
        chk4.append({"model": m, "lvp_rev_eq_T2": T4_LVP_REV[i] == T2[m][1], "lvp_same_eq_T2": T4_LVP_SAME[i] == T2[m][2],
                     "gau_rev_lt_6.3": T4_GAU_REV[i] < 6.3, "gau_same_gt_lvp": T4_GAU_SAME[i] > T4_LVP_SAME[i]})
    res["T4_vs_T2"] = chk4
    res["T4_all_consistent"] = all(all(v for k, v in r.items() if k != "model") for r in chk4)
    res["T4_gau_rev_range"] = [min(T4_GAU_REV), max(T4_GAU_REV)]
    chkA = []
    best_count = 0
    for m, ops in TA.items():
        ov = {k: v[0] for k, v in ops.items()}
        winner = max(ov, key=ov.get)
        best_count += winner == "LVP"
        row = {"model": m, "LVP_eq_T2": ops["LVP"] == T2[m],
               "mix_dev_max": round(max(abs(v[0] - mix(v[1], v[2])) for v in ops.values()), 2),
               "overall_winner": winner, "overall_vals": ov,
               "rev_winner": max({k: v[1] for k, v in ops.items()}, key=lambda k: ops[k][1]),
               "rev_spread": round(max(v[1] for v in ops.values()) - min(v[1] for v in ops.values()), 1)}
        chkA.append(row)
    res["TA_check"] = chkA
    res["TA_LVP_best_overall_count_of_9"] = best_count
    res["T5_eq_TA"] = all(T5[m] == TA[m] for m in T5)
    res["TC_check"] = {m: {"LVP_eq_T2": v[0] == T2[m][1], "best_canny": max(v[1:]), "gap_LVP_minus_best_canny": round(v[0] - max(v[1:]), 1),
                           "z_rho0": round(z_diff(v[0], max(v[1:]), N_REV, 0.0), 2)} for m, v in TC.items()}
    # 9) 부록 표 B 범위 재계산
    absrel, d1, d2, d3 = [], [], [], []
    for m, ds in TB.items():
        for name, (rgb, lvp) in ds.items():
            absrel.append(round(lvp[0] - rgb[0], 3)); d1.append(round(lvp[1] - rgb[1], 2))
            d2.append(round(lvp[2] - rgb[2], 2)); d3.append(round(lvp[3] - rgb[3], 2))
    res["TB_ranges"] = {"n_comparisons": len(absrel), "dAbsRel": [min(absrel), max(absrel)], "dd1": [min(d1), max(d1)],
                        "dd2": [min(d2), max(d2)], "dd3": [min(d3), max(d3)],
                        "paper_claim": {"dAbsRel": [0.003, 0.060], "dd1": [-10.91, 0.09], "dd2": [-3.82, -0.85], "dd3": [-1.33, 0.11]}}
    # 10) Same 부분집합 대 DA-2K ("대체로 같은 수준"이라는 문장)
    gap = {m: round(T1[m][8] - T1[m][10], 1) for m in MODELS}
    res["same_minus_da2k_rgb"] = gap
    res["same_minus_da2k_stats"] = {"min": min(gap.values()), "max": max(gap.values()), "mean": round(sum(gap.values()) / len(gap), 2),
                                    "n_models_gap_ge_3": sum(1 for v in gap.values() if v >= 3.0)}
    # z for the mean model gap: n_same=1783 vs DA-2K n=2068 pairs (DA-2K 쌍 수는 DAv2 분석 03 절의 값)
    res["same_vs_da2k_example_z"] = {"DPT": round(z_diff(94.8, 83.2, 1783), 1), "DAv1-L": round(z_diff(96.6, 89.5, 1783), 1), "DAv2-L": round(z_diff(98.5, 96.9, 1783), 1)}
    # 11) LVP가 Same에서 잃는 정확도 (RGB Same - LVP Same)
    res["same_loss_lvp"] = {m: round(T1[m][8] - T1[m][9], 1) for m in MODELS}
    # 12) 무작위 기준
    res["random_pair_expected_ML_pct"] = 25.0
    res["null_lvp_noise_DAv2L_rev"] = round(0.5 * T1["DAv2-L"][4], 1)  # LVP가 정보 없는 50% 무작위라면: RGB fg 65.3% x 0.5

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # 요약 출력
    print("T1 mix max dev:", res["T1_max_abs_dev"], " Reverse SRA1+SRA2 all 100:", res["T1_rev_sum_all_100"])
    print("TD max dev:", res["TD_max_abs_dev"], " alpha sign consistent:", res["alpha_sign_overall_vs_rev_same"])
    print("alpha not sig:", res["alpha_not_sig"])
    print("flips:", len(res["alpha_sign_flips"]), res["alpha_sign_flips"], "both sig:", len(res["alpha_sign_flips_both_sig"]), "delta>=30:", len(res["alpha_abs_delta_ge_30"]))
    print("T2 mix max dev:", res["T2_mix_max_abs_dev"], " all in Frechet:", res["T2_all_in_frechet"])
    print("below indep:", res["T2_rev_below_independence_count"], res["T2_rev_gap_to_independence"])
    print("disagree:", {k: v for k, v in res["disagree_flag"].items() if k in ("DAv2-L", "DPT", "ZoeDepth", "DAv2-B")})
    print("assign mismatch:", res["T2_assign_side_overall_vs_rev"])
    for r in t2:
        if r["model"] in ("DAv2-L", "DAv2-B", "DPT", "ZoeDepth", "DAv1-L", "Marigold"):
            print(r["model"], r["ML_rev"], r["rev_range"], "indep", r["rev_independent"], "overall", r["ML_overall"], r["overall_range"], r["wilson_overall"])
    print("RGB x RGB top:", res["rgb_rgb_pairs_top5"], res["rgb_rgb_pairs_n_above_75_5"], "/", res["rgb_rgb_pairs_n_total"])
    print("DAv2L x DAv1L:", res["rgb_rgb_DAv2L_x_DAv1L"])
    for r in res["pair_z"]:
        print(r)
    print("T4:", res["T4_all_consistent"], res["T4_gau_rev_range"])
    print("TA LVP best:", res["TA_LVP_best_overall_count_of_9"], res["T5_eq_TA"], [(r["model"], r["LVP_eq_T2"], r["mix_dev_max"], r["rev_winner"], r["rev_spread"]) for r in chkA])
    print("TC:", res["TC_check"])
    print("TB:", res["TB_ranges"])
    print("Same-DA2K:", res["same_minus_da2k_stats"], res["same_vs_da2k_example_z"])
    print("ceiling:", res["ceiling"])


if __name__ == "__main__":
    main()
