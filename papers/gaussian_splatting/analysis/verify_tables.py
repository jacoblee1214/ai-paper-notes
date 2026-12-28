"""논문 표 1-9의 내부 일관성을 재계산한다(표준 라이브러리만 사용).

- 표 4-6(Mip-NeRF360 9개 장면)의 평균이 표 1의 값과 맞는가
- 표 7-9(Tanks&Temples 2개, Deep Blending 2개)의 평균이 표 1과 맞는가
- 표 2(합성 8개 장면)와 표 3(소거)의 평균 열
- 부록 D가 적은 자체 실행 Mip-NeRF360 평균(PSNR 27.58, SSIM 0.790, LPIPS 0.240)
- 표 1의 학습 시간과 본문 서술("35-45min")
- Ours-30K 대 Mip-NeRF360의 장면별 승패, 표 1의 저장 크기에서 Gaussian 수 역산
값은 논문 PDF(arXiv v1)의 표를 손으로 옮긴 것이다. 결과는 verify_results.json에 저장한다.
"""
import json
import os
from statistics import mean

M360 = ["bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai"]
ROWS = ["Plenoxels", "INGP-Base", "INGP-Big", "M-NeRF360(copied)", "M-NeRF360(own)", "Ours-7k", "Ours-30k"]

# 표 4 SSIM, 표 5 PSNR, 표 6 LPIPS: 장면 -> 7개 방법 순서(ROWS)
SSIM = {
    "bicycle": [0.496, 0.491, 0.512, 0.685, 0.685, 0.675, 0.771], "flowers": [0.431, 0.450, 0.486, 0.583, 0.584, 0.525, 0.605],
    "garden": [0.6063, 0.649, 0.701, 0.813, 0.809, 0.836, 0.868], "stump": [0.523, 0.574, 0.594, 0.744, 0.745, 0.728, 0.775],
    "treehill": [0.509, 0.518, 0.542, 0.632, 0.631, 0.598, 0.638], "room": [0.8417, 0.855, 0.871, 0.913, 0.910, 0.884, 0.914],
    "counter": [0.759, 0.798, 0.817, 0.894, 0.892, 0.873, 0.905], "kitchen": [0.648, 0.818, 0.858, 0.920, 0.917, 0.900, 0.922],
    "bonsai": [0.814, 0.890, 0.906, 0.941, 0.938, 0.910, 0.938],
}
PSNR = {
    "bicycle": [21.912, 22.193, 22.171, 24.37, 24.305, 23.604, 25.246], "flowers": [20.097, 20.348, 20.652, 21.73, 21.649, 20.515, 21.520],
    "garden": [23.4947, 24.599, 25.069, 26.98, 26.875, 26.245, 27.410], "stump": [20.661, 23.626, 23.466, 26.40, 26.175, 25.709, 26.550],
    "treehill": [22.248, 22.364, 22.373, 22.87, 22.929, 22.085, 22.490], "room": [27.594, 29.269, 29.690, 31.63, 31.467, 28.139, 30.632],
    "counter": [23.624, 26.439, 26.691, 29.55, 29.447, 26.705, 28.700], "kitchen": [23.420, 28.548, 29.479, 32.23, 31.989, 28.546, 30.317],
    "bonsai": [24.669, 30.337, 30.685, 33.46, 33.397, 28.850, 31.980],
}
LPIPS = {
    "bicycle": [0.506, 0.487, 0.446, 0.301, 0.305, 0.318, 0.205], "flowers": [0.521, 0.481, 0.441, 0.344, 0.346, 0.417, 0.336],
    "garden": [0.3864, 0.312, 0.257, 0.170, 0.171, 0.153, 0.103], "stump": [0.503, 0.450, 0.421, 0.261, 0.265, 0.287, 0.210],
    "treehill": [0.540, 0.489, 0.450, 0.339, 0.347, 0.404, 0.317], "room": [0.4186, 0.301, 0.261, 0.211, 0.213, 0.272, 0.220],
    "counter": [0.441, 0.342, 0.306, 0.204, 0.207, 0.254, 0.204], "kitchen": [0.447, 0.254, 0.195, 0.127, 0.128, 0.161, 0.129],
    "bonsai": [0.398, 0.227, 0.205, 0.176, 0.179, 0.244, 0.205],
}
# 표 7-9: 장면 -> 6개 방법(Plenoxels, INGP-Base, INGP-Big, Mip-NeRF360, Ours-7k, Ours-30k)
ROWS2 = ["Plenoxels", "INGP-Base", "INGP-Big", "Mip-NeRF360", "Ours-7k", "Ours-30k"]
SSIM2 = {"Truck": [0.774, 0.779, 0.800, 0.857, 0.840, 0.879], "Train": [0.663, 0.666, 0.689, 0.660, 0.694, 0.802],
         "DrJohnson": [0.787, 0.839, 0.854, 0.901, 0.853, 0.899], "Playroom": [0.802, 0.754, 0.779, 0.900, 0.896, 0.906]}
PSNR2 = {"Truck": [23.221, 23.260, 23.383, 24.912, 23.506, 25.187], "Train": [18.927, 20.170, 20.456, 19.523, 18.892, 21.097],
         "DrJohnson": [23.142, 27.750, 28.257, 29.140, 26.306, 28.766], "Playroom": [22.980, 19.483, 21.665, 29.657, 29.245, 30.044]}
LPIPS2 = {"Truck": [0.335, 0.274, 0.249, 0.159, 0.209, 0.148], "Train": [0.422, 0.386, 0.360, 0.354, 0.350, 0.218],
          "DrJohnson": [0.521, 0.381, 0.352, 0.237, 0.343, 0.244], "Playroom": [0.499, 0.465, 0.428, 0.252, 0.291, 0.241]}

# 표 1 (SSIM, PSNR, LPIPS, 학습, FPS, Mem)
TABLE1 = {
    "Mip-NeRF360": {
        "Plenoxels": (0.626, 23.08, 0.463, "25m49s", 6.79, "2.1GB"), "INGP-Base": (0.671, 25.30, 0.371, "5m37s", 11.7, "13MB"),
        "INGP-Big": (0.699, 25.59, 0.331, "7m30s", 9.43, "48MB"), "M-NeRF360": (0.792, 27.69, 0.237, "48h", 0.06, "8.6MB"),
        "Ours-7K": (0.770, 25.60, 0.279, "6m25s", 160, "523MB"), "Ours-30K": (0.815, 27.21, 0.214, "41m33s", 134, "734MB")},
    "Tanks&Temples": {
        "Plenoxels": (0.719, 21.08, 0.379, "25m5s", 13.0, "2.3GB"), "INGP-Base": (0.723, 21.72, 0.330, "5m26s", 17.1, "13MB"),
        "INGP-Big": (0.745, 21.92, 0.305, "6m59s", 14.4, "48MB"), "M-NeRF360": (0.759, 22.22, 0.257, "48h", 0.14, "8.6MB"),
        "Ours-7K": (0.767, 21.20, 0.280, "6m55s", 197, "270MB"), "Ours-30K": (0.841, 23.14, 0.183, "26m54s", 154, "411MB")},
    "Deep Blending": {
        "Plenoxels": (0.795, 23.06, 0.510, "27m49s", 11.2, "2.7GB"), "INGP-Base": (0.797, 23.62, 0.423, "6m31s", 3.26, "13MB"),
        "INGP-Big": (0.817, 24.96, 0.390, "8m", 2.79, "48MB"), "M-NeRF360": (0.901, 29.40, 0.245, "48h", 0.09, "8.6MB"),
        "Ours-7K": (0.875, 27.78, 0.317, "4m35s", 172, "386MB"), "Ours-30K": (0.903, 29.41, 0.243, "36m2s", 137, "676MB")},
}

# 표 2 (PSNR, 합성 NeRF): 장면 -> [Plenoxels, INGP-Base, Mip-NeRF, Point-NeRF, Ours-30K], 마지막 Avg는 논문 값
T2_SCENES = ["Mic", "Chair", "Ship", "Materials", "Lego", "Drums", "Ficus", "Hotdog"]
T2 = {"Mic": [33.26, 36.22, 36.51, 35.95, 35.36], "Chair": [33.98, 35.00, 35.14, 35.40, 35.83], "Ship": [29.62, 31.10, 30.41, 30.97, 30.80],
      "Materials": [29.14, 29.78, 30.71, 29.61, 30.00], "Lego": [34.10, 36.39, 35.70, 35.04, 35.78], "Drums": [25.35, 26.02, 25.48, 26.06, 26.15],
      "Ficus": [31.83, 33.51, 33.29, 36.13, 34.87], "Hotdog": [36.81, 37.40, 37.48, 37.30, 37.72]}
T2_AVG = [31.76, 33.18, 33.09, 33.30, 33.32]
T2_ROWS = ["Plenoxels", "INGP-Base", "Mip-NeRF", "Point-NeRF", "Ours-30K"]

# 표 3 (소거, PSNR): 열 -> [Limited-BW, Random Init, No-Split, No-SH, No-Clone, Isotropic, Full]
T3_ROWS = ["Limited-BW", "Random Init", "No-Split", "No-SH", "No-Clone", "Isotropic", "Full"]
T3 = {"Truck-5K": [14.66, 16.75, 18.31, 22.36, 22.29, 22.40, 22.71], "Garden-5K": [22.07, 20.90, 23.98, 25.22, 25.61, 25.49, 25.82],
      "Bicycle-5K": [20.77, 19.86, 22.21, 22.88, 22.15, 22.81, 23.18], "Truck-30K": [13.84, 18.02, 20.59, 24.39, 24.82, 23.89, 24.81],
      "Garden-30K": [22.88, 22.19, 26.11, 26.59, 27.47, 27.00, 27.70], "Bicycle-30K": [20.87, 21.05, 25.02, 25.08, 25.46, 24.81, 25.65]}
T3_AVG = {"Average-5K": [19.16, 19.17, 21.50, 23.48, 23.35, 23.56, 23.90], "Average-30K": [19.19, 20.42, 23.90, 25.35, 25.91, 25.23, 26.05]}


def secs(s):
    h = m_ = sec = 0
    if "h" in s:
        h, s = s.split("h")
        h = int(h)
    if "m" in s:
        m_, s = s.split("m")
        m_ = int(m_)
    if "s" in s:
        sec = int(s.replace("s", ""))
    return h * 3600 + m_ * 60 + sec


def avg_rows(data, scenes, n):
    return [mean(data[s][i] for s in scenes) for i in range(n)]


def main():
    out = {}
    # --- 표 4-6 평균 대 표 1
    avgs = {name: avg_rows(d, M360, 7) for name, d in [("SSIM", SSIM), ("PSNR", PSNR), ("LPIPS", LPIPS)]}
    out["m360_average_from_tables_4_6"] = {k: dict(zip(ROWS, [round(x, 4) for x in v])) for k, v in avgs.items()}
    idx = {"Plenoxels": 0, "INGP-Base": 1, "INGP-Big": 2, "M-NeRF360": 3, "Ours-7K": 5, "Ours-30K": 6}
    cmp1 = {}
    max_dev = {"SSIM": 0, "PSNR": 0, "LPIPS": 0}
    for method, i in idx.items():
        t1 = TABLE1["Mip-NeRF360"][method]
        row = {}
        for k, (name, j) in enumerate([("SSIM", 0), ("PSNR", 1), ("LPIPS", 2)]):
            a = avgs[name][i]
            row[name] = dict(table1=t1[j], recomputed=round(a, 4), diff=round(a - t1[j], 4))
            max_dev[name] = max(max_dev[name], abs(a - t1[j]))
        cmp1[method] = row
    out["m360_table1_vs_recomputed"] = cmp1
    out["m360_max_abs_deviation"] = {k: round(v, 4) for k, v in max_dev.items()}
    # 부록 D: 자체 실행 Mip-NeRF360 평균
    own = {k: round(avgs[k][4], 4) for k in avgs}
    out["m360_own_run_average_recomputed"] = own
    out["m360_own_run_average_appendix_D"] = {"PSNR": 27.58, "SSIM": 0.790, "LPIPS": 0.240}
    # --- 표 7-9 평균 대 표 1
    t2avg = {}
    for ds, scenes in [("Tanks&Temples", ["Truck", "Train"]), ("Deep Blending", ["DrJohnson", "Playroom"])]:
        res = {}
        for method, i in {"Plenoxels": 0, "INGP-Base": 1, "INGP-Big": 2, "M-NeRF360": 3, "Ours-7K": 4, "Ours-30K": 5}.items():
            t1 = TABLE1[ds][method]
            r = {}
            for name, d, j in [("SSIM", SSIM2, 0), ("PSNR", PSNR2, 1), ("LPIPS", LPIPS2, 2)]:
                a = mean(d[s][i] for s in scenes)
                r[name] = dict(table1=t1[j], recomputed=round(a, 4), diff=round(a - t1[j], 4))
            res[method] = r
        t2avg[ds] = res
    out["tt_db_table1_vs_recomputed"] = t2avg
    worst = max((abs(v["diff"]), ds, me, k) for ds, r in t2avg.items() for me, rr in r.items() for k, v in rr.items())
    out["tt_db_max_abs_deviation"] = dict(zip(["abs", "dataset", "method", "metric"], [round(worst[0], 4), *worst[1:]]))
    # --- 표 2 평균 열
    t2 = {}
    for i, name in enumerate(T2_ROWS):
        a = mean(T2[s][i] for s in T2_SCENES)
        t2[name] = dict(paper=T2_AVG[i], recomputed=round(a, 3), diff=round(a - T2_AVG[i], 3))
    out["table2_average"] = t2
    # --- 표 3 평균 열
    t3 = {}
    for col, key in [("Average-5K", ["Truck-5K", "Garden-5K", "Bicycle-5K"]), ("Average-30K", ["Truck-30K", "Garden-30K", "Bicycle-30K"])]:
        t3[col] = {r: dict(paper=T3_AVG[col][i], recomputed=round(mean(T3[k][i] for k in key), 3),
                           diff=round(mean(T3[k][i] for k in key) - T3_AVG[col][i], 3)) for i, r in enumerate(T3_ROWS)}
    out["table3_average"] = t3
    out["table3_text_claims"] = {
        "limited_bw_truck_30K_drop_dB": round(T3["Truck-30K"][6] - T3["Truck-30K"][0], 2),
        "limited_bw_truck_5K_drop_dB": round(T3["Truck-5K"][6] - T3["Truck-5K"][0], 2),
        "paper_text": "Truck에서 PSNR 11 dB 하락(7.3절)",
        "rows_beating_full_by_cell": [(r, k) for k, col in T3.items() for i, r in enumerate(T3_ROWS) if r != "Full" and col[i] > col[6]],
        "no_clone_minus_full_30K_avg": round(T3_AVG["Average-30K"][4] - T3_AVG["Average-30K"][6], 2),
        "isotropic_minus_full_30K_avg": round(T3_AVG["Average-30K"][5] - T3_AVG["Average-30K"][6], 2),
        "no_sh_minus_full_30K_avg": round(T3_AVG["Average-30K"][3] - T3_AVG["Average-30K"][6], 2),
        "scenes": 3, "runs_per_cell": 1,
    }
    # --- 학습 시간 서술
    times = {ds: secs(TABLE1[ds]["Ours-30K"][3]) / 60 for ds in TABLE1}
    out["ours30k_train_minutes_table1"] = {k: round(v, 1) for k, v in times.items()}
    out["ours30k_text_claim_35_45min_holds_for"] = [k for k, v in times.items() if 35 <= v <= 45]
    out["ours30k_range_outside_35_45min"] = {k: round(v, 1) for k, v in times.items() if not 35 <= v <= 45}
    out["mipnerf360_48h_vs_ours_speedup_x"] = {ds: round(secs("48h") / secs(TABLE1[ds]["Ours-30K"][3]), 1) for ds in TABLE1}
    # --- 장면별 승패: Ours-30K 대 Mip-NeRF360(복사 값, 자체 실행)
    wins = {}
    for label, j in [("copied", 3), ("own", 4)]:
        w = {"SSIM": [], "PSNR": [], "LPIPS": []}
        for s in M360:
            if SSIM[s][6] > SSIM[s][j]: w["SSIM"].append(s)
            if PSNR[s][6] > PSNR[s][j]: w["PSNR"].append(s)
            if LPIPS[s][6] < LPIPS[s][j]: w["LPIPS"].append(s)
        wins[label] = {k: dict(wins=len(v), scenes=v) for k, v in w.items()}
    out["m360_ours30k_scene_wins_vs_mipnerf360"] = wins
    w2 = {}
    for ds, scenes in [("Tanks&Temples", ["Truck", "Train"]), ("Deep Blending", ["DrJohnson", "Playroom"])]:
        w2[ds] = {"SSIM": [s for s in scenes if SSIM2[s][5] > SSIM2[s][3]], "PSNR": [s for s in scenes if PSNR2[s][5] > PSNR2[s][3]],
                  "LPIPS": [s for s in scenes if LPIPS2[s][5] < LPIPS2[s][3]]}
    out["tt_db_ours30k_scene_wins_vs_mipnerf360"] = w2
    out["m360_psnr_gap_ours30k_minus_mipnerf360_table1_dB"] = round(27.21 - 27.69, 2)
    out["m360_psnr_gap_ours30k_minus_own_run_dB"] = round(27.21 - 27.58, 2)
    out["m360_psnr_gap_per_scene_dB_vs_copied"] = {s: round(PSNR[s][6] - PSNR[s][3], 2) for s in M360}
    # --- 7K 대 30K, 속도·크기
    out["ours7k_vs_ours30k_psnr_m360"] = dict(p7=25.60, p30=27.21, gain_dB=round(27.21 - 25.60, 2))
    out["ours7k_bicycle_vs_mipnerf360_psnr"] = dict(ours7k=PSNR["bicycle"][5], mip=PSNR["bicycle"][3])
    # --- 저장 크기 -> Gaussian 수 (59 float32 = 236 B, 1 MB = 1e6 B 가정과 2^20 B 가정)
    n_gauss = {}
    for ds in TABLE1:
        for method in ["Ours-7K", "Ours-30K"]:
            mb = float(TABLE1[ds][method][5].replace("MB", ""))
            n_gauss[f"{ds}/{method}"] = dict(MB=mb, million_gaussians_decimal=round(mb * 1e6 / 236 / 1e6, 2),
                                             million_gaussians_mebibyte=round(mb * 2**20 / 236 / 1e6, 2))
    out["gaussians_implied_by_table1_memory"] = n_gauss
    out["table1_fps_speedup_ours30k_over_mipnerf360_m360"] = round(134 / 0.06, 0)
    out["table1_30fps_realtime_claim_holds_all_datasets"] = all(TABLE1[ds]["Ours-30K"][4] >= 30 for ds in TABLE1)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_results.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ["m360_max_abs_deviation", "tt_db_max_abs_deviation", "table2_average",
                                           "ours30k_range_outside_35_45min", "m360_own_run_average_recomputed"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
