"""Depth Anything 3 (arXiv:2511.10647v1) 표 재계산과 표본 오차 민감도. 표준 라이브러리만 쓴다.

모든 수치는 논문 표(괄호 안 번호)에서 옮겼다. 장면별 결과는 공개되지 않아서 짝지음 차이의 표준편차 σ_d 는 가정값이다.
실행: python3 -I analysis/table_check.py -> analysis/table_check_results.json
"""
import json
import math
from itertools import product
from pathlib import Path

OUT = Path(__file__).with_name("table_check_results.json")
R = {}

DS = ["HiRoom", "ETH3D", "DTU", "7Scenes", "ScanNet++"]
# 표 2: 자세 (Auc3, Auc30) x 5 데이터셋
T2 = {
    "DUSt3R": [17.6, 54.3, 4.30, 27.3, 4.00, 74.3, 6.90, 61.6, 8.10, 33.9],
    "Fast3R": [25.9, 77.0, 8.10, 44.4, 9.50, 79.1, 19.0, 78.6, 17.9, 72.5],
    "MapAnything": [17.9, 82.8, 19.2, 77.4, 6.50, 72.7, 12.6, 79.7, 20.2, 84.1],
    "Pi3": [67.0, 94.8, 35.2, 87.3, 62.5, 94.9, 25.5, 86.3, 50.7, 92.1],
    "VGGT": [49.1, 88.0, 26.3, 80.8, 79.2, 99.8, 23.9, 85.0, 62.6, 95.1],
    "DA3-Giant": [80.3, 95.9, 48.4, 91.2, 94.1, 99.4, 28.5, 86.8, 85.0, 98.1],
    "DA3-Large": [58.7, 94.2, 32.2, 86.9, 70.2, 96.7, 29.2, 86.6, 60.2, 94.7],
    "DA3-Base": [19.0, 83.2, 15.1, 74.6, 60.1, 95.9, 20.1, 82.9, 25.1, 83.4],
    "DA3-Small": [9.49, 75.2, 8.59, 62.1, 30.6, 91.2, 14.0, 78.7, 10.9, 71.9],
}
# 표 3: 재구성 (w/o p., w/ p.) x 5. DTU 는 Chamfer(mm, 낮을수록 좋음), 나머지 F1
T3 = {
    "DUSt3R": [30.1, 39.5, 19.7, 18.8, 7.60, 7.97, 26.6, 39.8, 18.9, 27.3],
    "Fast3R": [40.7, 48.2, 38.5, 50.3, 6.88, 8.20, 41.0, 49.8, 37.1, 53.7],
    "MapAnything": [32.4, 69.2, 54.8, 71.9, 7.91, 3.97, 44.8, 55.2, 39.4, 71.3],
    "Pi3": [75.8, 85.0, 72.7, 80.6, 3.28, 1.72, 44.2, 57.5, 63.1, 73.3],
    "VGGT": [56.7, 70.2, 57.2, 66.7, 2.05, 1.44, 47.9, 51.4, 66.4, 70.7],
    "DA3-Giant": [85.1, 95.6, 79.0, 87.1, 1.85, 1.85, 53.5, 56.5, 77.0, 79.3],
    "DA3-Large": [69.5, 87.1, 65.8, 75.2, 2.08, 1.23, 56.3, 49.2, 67.9, 75.7],
    "DA3-Base": [25.9, 71.4, 49.5, 66.7, 2.87, 2.36, 49.9, 50.6, 47.2, 67.8],
    "DA3-Small": [18.3, 52.2, 41.6, 63.4, 5.83, 2.49, 41.0, 46.8, 32.3, 53.8],
}
LOWER = {4, 5}  # T3 에서 DTU 두 칸은 낮을수록 좋음


def pct(a, b):
    return 100 * (a / b - 1)


def better(m, a, b, i, lower=False):
    return (a < b) if lower else (a > b)


def rel_gain(new, old, lower=False):
    return 100 * (old - new) / old if lower else 100 * (new / old - 1)


# ---------------------------------------------------------------- 1. 헤드라인 상대 개선율 재현
def headline():
    out = {}
    g = T2["DA3-Giant"]
    for base in ("VGGT", "Pi3"):
        b = T2[base]
        cells = [rel_gain(g[i], b[i]) for i in range(10)]
        auc3 = [cells[i] for i in range(0, 10, 2)]
        auc30 = [cells[i] for i in range(1, 10, 2)]
        out[f"pose_vs_{base}"] = {
            "per_cell_pct": [round(x, 1) for x in cells],
            "mean_all10": round(sum(cells) / 10, 1),
            "mean_auc3": round(sum(auc3) / 5, 1),
            "mean_auc30": round(sum(auc30) / 5, 1),
            "ratio_of_means_auc3": round(pct(sum(g[0::2]), sum(b[0::2])), 1),
            "ratio_of_means_all": round(pct(sum(g), sum(b)), 1),
        }
    g3 = T3["DA3-Giant"]
    for base in ("VGGT", "Pi3"):
        b = T3[base]
        cells = [rel_gain(g3[i], b[i], i in LOWER) for i in range(10)]
        wo = cells[0::2]
        wp = cells[1::2]
        out[f"recon_vs_{base}"] = {
            "per_cell_pct": [round(x, 1) for x in cells],
            "mean_w/o_pose_5": round(sum(wo) / 5, 1),
            "mean_w/_pose_5": round(sum(wp) / 5, 1),
            "mean_all10": round(sum(cells) / 10, 1),
            "mean_w/o_pose_excl_DTU": round((wo[0] + wo[1] + wo[3] + wo[4]) / 4, 1),
        }
    return out


R["headline_claims"] = headline()
R["headline_note"] = {
    "paper_abstract": {"pose_vs_VGGT": 35.7, "geometry_vs_VGGT": 23.6},
    "paper_sec7.1": {"geometry_vs_VGGT": 25.1, "geometry_vs_Pi3": 21.5, "AUC3_min_gain_vs_all": 8, "ScanNet++_gain_vs_2nd": 33},
}

# ---------------------------------------------------------------- 2. 설정 20칸에서 DA3-Giant 이 1위인 칸
def best_count(T, lower_set):
    names = [n for n in T if n != "DA3-Giant" and not n.startswith("DA3-")]  # 경쟁 방법(DA3 자신의 작은 모델 제외)
    wins, losses = [], []
    for i in range(10):
        lw = i in lower_set
        best_other = min(T[n][i] for n in names) if lw else max(T[n][i] for n in names)
        g = T["DA3-Giant"][i]
        ok = (g < best_other) if lw else (g > best_other)
        (wins if ok else losses).append(i)
    return wins, losses


w2, l2 = best_count(T2, set())
w3, l3 = best_count(T3, LOWER)
R["giant_wins_vs_competitors"] = {
    "pose_wins": len(w2), "pose_losses_idx(col=ds*2+metric)": l2,
    "recon_wins": len(w3), "recon_losses_idx": l3,
    "total_of_20": len(w2) + len(w3), "paper_claim": "18 of 20 (§1)",
    "loss_cells": [f"pose {DS[i // 2]} {'Auc3' if i % 2 == 0 else 'Auc30'}" for i in l2]
    + [f"recon {DS[i // 2]} {'w/o p.' if i % 2 == 0 else 'w/ p.'}" for i in l3],
    "winner_of_loss_cells": {
        "pose": {f"{DS[i // 2]}-{'Auc3' if i % 2 == 0 else 'Auc30'}": max((n for n in T2 if not n.startswith('DA3-')), key=lambda n: T2[n][i]) for i in l2},
        "recon": {f"{DS[i // 2]}-{'w/o' if i % 2 == 0 else 'w/'}": (min if i in LOWER else max)((n for n in T3 if not n.startswith('DA3-')), key=lambda n: T3[n][i]) for i in l3},
    },
}


def large_vs_vggt(T, lower_set):
    c = 0
    cells = []
    for i in range(10):
        lw = i in lower_set
        ok = T["DA3-Large"][i] < T["VGGT"][i] if lw else T["DA3-Large"][i] > T["VGGT"][i]
        cells.append(bool(ok))
        c += ok
    return c, cells


R["large_vs_vggt"] = {"pose": large_vs_vggt(T2, set()), "recon": large_vs_vggt(T3, LOWER),
                      "paper_claim": "five of ten settings (§7.1, 'DA3-Large ... 0.30B')"}

# AUC3 에서 모든 경쟁 방법 대비 최소 상대 개선, ScanNet++ 2위 대비
mins = []
for j, ds in enumerate(DS):
    g = T2["DA3-Giant"][2 * j]
    others = [T2[n][2 * j] for n in T2 if not n.startswith("DA3-")]
    mins.append((ds, round(pct(g, max(others)), 1)))
R["auc3_gain_vs_best_competitor"] = mins

# DTU Table 3: Giant w/ p. 와 w/o p. 가 같은 값 1.85 (공식 문서의 기대값은 1.7927 / 1.7488)
R["dtu_giant_identical_cells"] = {"paper": [T3["DA3-Giant"][4], T3["DA3-Giant"][5]], "repo_docs_BENCHMARK_expected": [1.7927, 1.7488]}

# ---------------------------------------------------------------- 3. 표 4 단안 δ1 (DA2 / VGGT / DA3 / Teacher)
T4 = {"DA2": [94.6, 97.9, 77.2, 86.5, 95.2], "VGGT": [91.7, 97.9, 67.9, 97.5, 95.3],
      "DA3": [95.3, 97.4, 75.5, 98.6, 95.4], "Teacher": [97.2, 97.9, 81.4, 99.8, 96.6]}
DA2_PAPER_L = [94.6, 97.9, 75.2, 86.5, 95.2]  # DA2 논문 표 2 ViT-L δ1: KITTI .946, NYU .979, Sintel .752, ETH3D .865, DIODE .952


def ranks(T, minimize=False):
    names = list(T)
    n = len(next(iter(T.values())))
    out = {k: [] for k in names}
    out_avg = {k: [] for k in names}
    for j in range(n):
        vals = {k: T[k][j] for k in names}
        for k in names:
            better_ct = sum(1 for o in names if (vals[o] < vals[k] if minimize else vals[o] > vals[k]))
            tie = sum(1 for o in names if vals[o] == vals[k])
            out[k].append(better_ct + 1)  # 경쟁(최소) 순위
            out_avg[k].append(better_ct + (tie + 1) / 2)  # 평균 순위
    return ({k: round(sum(v) / n, 2) for k, v in out.items()}, {k: round(sum(v) / n, 2) for k, v in out_avg.items()})


rk_min, rk_avg = ranks(T4)
R["table4"] = {
    "mean_delta1": {k: round(sum(v) / 5, 2) for k, v in T4.items()},
    "mean_delta1_without_ETH3D": {k: round((sum(v) - v[3]) / 4, 2) for k, v in T4.items()},
    "rank_min_rule": rk_min, "rank_avg_rule": rk_avg,
    "paper_rank": {"DA2": 2.60, "VGGT": 3.75, "DA3": 2.20, "Teacher": 1.00},
    "paper_rank_sum": round(2.60 + 3.75 + 2.20 + 1.00, 2), "proper_rank_sum": 10.0,
    "DA3_minus_DA2_per_dataset": [round(a - b, 1) for a, b in zip(T4["DA3"], T4["DA2"])],
    "DA3_minus_VGGT_per_dataset": [round(a - b, 1) for a, b in zip(T4["DA3"], T4["VGGT"])],
    "DA2_row_vs_DA2_paper_L": [round(a - b, 1) for a, b in zip(T4["DA2"], DA2_PAPER_L)],
    "mean_DA2_with_published_sintel": round(sum(DA2_PAPER_L) / 5, 2),
    "fig1_values": {"DA2": 90.3, "DA3": 92.4, "Teacher": 94.6},
}
T10 = {"DA2": [94.6, 97.9, 77.2, 86.5, 95.2], "mono-student": [97.1, 98.0, 82.3, 98.8, 96.5]}
R["table10"] = {"mean_delta1": {k: round(sum(v) / 5, 2) for k, v in T10.items()},
                "diff": [round(a - b, 1) for a, b in zip(T10["mono-student"], T10["DA2"])],
                "sintel_gain_pct_text_5.1": round(pct(82.3, 77.2), 1), "eth3d_gain_pct_text_over10": round(pct(98.8, 86.5), 1),
                "sintel_gain_pct_if_published_75.2": round(pct(82.3, 75.2), 1)}

# ---------------------------------------------------------------- 4. 표 6, 7
T6 = {  # [HiRoom Auc3, F1, ETH Auc3, F1, DTU Auc3, CD, 7S Auc3, F1, SN Auc3, F1]
    "depth+pcd+cam": [9.1, 12.8, 19.0, 60.4, 42.3, 4.918, 20.8, 43.4, 22.0, 43.0],
    "depth+cam": [10.8, 16.5, 9.9, 48.0, 23.3, 5.316, 13.0, 38.5, 13.3, 41.0],
    "depth+ray": [48.7, 60.3, 25.5, 65.4, 46.5, 3.919, 24.0, 46.5, 35.5, 53.4],
    "depth+ray+cam": [37.2, 45.4, 22.3, 59.4, 56.3, 3.066, 25.7, 45.6, 34.1, 56.5],
}
T7 = {
    "a.proposed": [39.2, 47.0, 21.0, 55.4, 45.8, 3.82, 26.2, 47.6, 30.3, 51.1],
    "b.VGGT-style": [3.72, 14.5, 2.31, 27.4, 1.38, 6.93, 0.97, 21.4, 2.03, 12.2],
    "c.FullAlt": [24.7, 29.3, 13.1, 51.9, 44.6, 4.23, 21.1, 48.6, 27.7, 47.5],
    "d.noDualDPT": [5.59, 11.5, 13.6, 33.4, 21.7, 5.14, 14.2, 49.4, 26.5, 46.6],
    "e.noTeacher": [11.2, 16.0, 16.2, 57.6, 52.5, 3.29, 23.3, 40.3, 26.2, 47.7],
}
CDIDX = 5
d6 = {"depth+ray_vs_depth+cam_auc3_rel_gain_pct": [round(pct(T6["depth+ray"][i], T6["depth+cam"][i]), 1) for i in (0, 2, 4, 6, 8)],
      "depth+ray+cam_minus_depth+ray": [round(a - b, 3) for a, b in zip(T6["depth+ray+cam"], T6["depth+ray"])]}
R["table6"] = d6
# 표 7(a) 와 표 6 depth+ray+cam 은 같은 구성(ViT-L, 카메라 토큰 없음)이라면 같아야 하는 행
R["table6_vs_table7a_same_config_if"] = [round(a - b, 3) for a, b in zip(T7["a.proposed"], T6["depth+ray+cam"])]


def quality_ratio(row, base):
    r = []
    for i, (v, b) in enumerate(zip(row, base)):
        r.append((b / v) if i == CDIDX else (v / b))
    return r


qr = quality_ratio(T7["b.VGGT-style"], T7["a.proposed"])
R["table7"] = {
    "VGGT_style_ratio_per_cell": [round(x, 3) for x in qr],
    "VGGT_style_mean_ratio_to_proposed": round(sum(qr) / 10, 3),
    "VGGT_style_mean_drop": round(1 - sum(qr) / 10, 3),
    "paper_text": "drops to 79.8% of our baseline",
    "noTeacher_vs_proposed_wins_for_teacher": sum(1 for i in range(10) if (T7["e.noTeacher"][i] > T7["a.proposed"][i]) == (i == CDIDX)),
    "noTeacher_minus_proposed": [round(a - b, 2) for a, b in zip(T7["e.noTeacher"], T7["a.proposed"])],
    "pose_cond_Auc3_like_F1_gain": {"f.w/o": [65.8, 63.2, 3.65, 58.4, 62.8], "g.w/": [73.8, 70.9, 2.14, 46.0, 65.7]},
}

# ---------------------------------------------------------------- 5. 표 8 파라미터 합과 표 2 파라미터
T8 = {"VGGT": (0.91, 0.064, 0.22), "DA3-Giant": (1.130, 0.050, 0.018), "DA3-Large": (0.300, 0.047, 0.008),
      "DA3-Base": (0.086, 0.015, 0.004), "DA3-Small": (0.022, 0.003, 0.001)}
T2P = {"VGGT": 1.19, "DA3-Giant": 1.10, "DA3-Large": 0.36, "DA3-Base": 0.11, "DA3-Small": 0.03}
R["table8_vs_table2_params_B"] = {k: {"sum_T8": round(sum(v), 3), "T2": T2P[k], "diff": round(sum(v) - T2P[k], 3)} for k, v in T8.items()}

# ---------------------------------------------------------------- 6. 표 11 메트릭 깊이 (δ1, AbsRel)
T11 = {
    "DepthPro": [(0.932, 0.093), (0.843, 0.121), (0.386, 0.349), (0.950, 0.126), (0.734, 0.173)],
    "Metric3Dv2": [(0.971, 0.067), (0.976, 0.051), (0.830, 0.138), (0.954, 0.132), (0.018, 0.154)],
    "UniDepthv1": [(0.980, 0.061), (0.978, 0.051), (0.234, 0.464), (0.971, 0.113), (0.570, 0.266)],
    "UniDepthv2": [(0.968, 0.064), (0.968, 0.076), (0.863, 0.152), (0.977, 0.111), (0.856, 0.123)],
    "DA3-metric": [(0.963, 0.070), (0.953, 0.086), (0.917, 0.104), (0.973, 0.105), (0.838, 0.128)],
}
DS11 = ["NYUv2", "KITTI", "ETH3D", "SUN-RGBD", "DIODE"]
best11 = {}
rk_d1 = {k: [] for k in T11}
for j, ds in enumerate(DS11):
    for metric, idx, lower in (("d1", 0, False), ("AbsRel", 1, True)):
        vals = {k: T11[k][j][idx] for k in T11}
        best = (min if lower else max)(vals, key=vals.get)
        best11[f"{ds}-{metric}"] = best
for k in T11:
    for j in range(5):
        v = T11[k][j][0]
        rk_d1[k].append(1 + sum(1 for o in T11 if T11[o][j][0] > v))
R["table11"] = {
    "best_per_column": best11,
    "DA3_metric_delta1_rank_by_dataset": rk_d1["DA3-metric"],
    "DA3_metric_cols_best": sum(1 for v in best11.values() if v == "DA3-metric"),
    "Metric3Dv2_DIODE_delta1_implied_inconsistent": "delta1=0.018 with AbsRel=0.154 (UniDepthv1 delta1 0.570 at AbsRel 0.266)",
    "teacher_ablation_teacher_minus_noteacher": {
        "NYUv2": {"d1": round(0.966 - 0.969, 3), "AbsRel": round(0.073 - 0.066, 3)},
        "KITTI": {"d1": round(0.947 - 0.965, 3), "AbsRel": round(0.086 - 0.067, 3), "AbsRel_rel_pct": round(pct(0.086, 0.067), 1)},
        "ETH3D": {"d1": round(0.906 - 0.907, 3), "AbsRel": 0.0},
        "SUN-RGBD": {"d1": round(0.973 - 0.975, 3), "AbsRel": round(0.104 - 0.099, 3)},
        "DIODE": {"d1": round(0.824 - 0.816, 3), "AbsRel": round(0.132 - 0.134, 3)},
    },
}

# ---------------------------------------------------------------- 7. 표 9
T9 = {"data": {"V2": (0.919, 0.087, 0.596), "V3": (0.929, 0.079, 0.508), "V3+mr": (0.938, 0.072, 0.452)},
      "geometry": {"Disparity": (0.919, 0.095, 1.033), "Pointmap": (0.912, 0.096, 0.693), "Depth": (0.918, 0.089, 0.637)},
      "loss": {"MAE": (0.918, 0.089, 0.637), "w/o Dist.Nor.": (0.918, 0.087, 0.600), "Full": (0.919, 0.087, 0.596)}}
R["table9"] = {
    "full_loss_equals_data_V2_row": T9["loss"]["Full"] == T9["data"]["V2"],
    "geometry_depth_equals_loss_MAE_row": T9["geometry"]["Depth"] == T9["loss"]["MAE"],
    "geometry_delta1_depth_minus_disparity": round(0.918 - 0.919, 3),
    "loss_full_minus_MAE": [round(a - b, 3) for a, b in zip(T9["loss"]["Full"], T9["loss"]["MAE"])],
    "data_V3mr_minus_V2": [round(a - b, 3) for a, b in zip(T9["data"]["V3+mr"], T9["data"]["V2"])],
}

# ---------------------------------------------------------------- 8. 표본 오차 민감도 (σ_d 가정)
def z_of(delta, sd, n):
    return delta / (sd / math.sqrt(n))


def n_need(delta, sd, z=2.0):
    return math.ceil((z * sd / delta) ** 2)


N_POSE = {"HiRoom": (24, 29), "ETH3D": (11, 11), "DTU": (13, 22), "7Scenes": (7, 7), "ScanNet++": (20, 20)}  # (코드 문서, 논문)
SD = {"auc3": (15, 25, 35), "auc30": (5, 10, 15), "f1": (10, 20, 30), "cd": (0.3, 0.6, 1.0)}
sens = {}
for j, ds in enumerate(DS):
    nc, npaper = N_POSE[ds]
    for base in ("VGGT", "Pi3"):
        for k, nm in ((0, "Auc3"), (1, "Auc30")):
            delta = T2["DA3-Giant"][2 * j + k] - T2[base][2 * j + k]
            key = "auc3" if k == 0 else "auc30"
            for sd in SD[key]:
                # 보수적으로 코드 문서의 장면 수(더 작은 쪽)를 사용
                sens[f"pose {ds} {nm} vs {base} sd={sd}"] = {"delta": round(delta, 2), "n": nc, "z": round(z_of(delta, sd, nc), 2), "n_for_z2": n_need(abs(delta), sd) if delta != 0 else None}
R["sensitivity_pose"] = sens
sens3 = {}
for j, ds in enumerate(DS):
    n = {"HiRoom": 24, "ETH3D": 11, "DTU": 22, "7Scenes": 7, "ScanNet++": 20}[ds]
    for base in ("VGGT",):
        for k, nm in ((0, "w/o p."), (1, "w/ p.")):
            i = 2 * j + k
            delta = T3["DA3-Giant"][i] - T3[base][i]
            key = "cd" if i in LOWER else "f1"
            for sd in SD[key]:
                sens3[f"recon {ds} {nm} vs {base} sd={sd}"] = {"delta": round(delta, 3), "n": n, "z": round(z_of(delta, sd, n), 2), "n_for_z2": n_need(abs(delta), sd)}
R["sensitivity_recon"] = sens3

# 요약: 가정 σ_d 중간값 / 가장 보수적(큰 값)에서 |z|>=2 인 칸 수 (DA3-Giant vs VGGT)
summ = {}
for lab, grid_i in (("optimistic_sd_low", 0), ("middle", 1), ("conservative_sd_high", 2)):
    cnt, tot = 0, 0
    cells = []
    for j, ds in enumerate(DS):
        for k in (0, 1):
            nc = N_POSE[ds][0]
            delta = T2["DA3-Giant"][2 * j + k] - T2["VGGT"][2 * j + k]
            sd = SD["auc3" if k == 0 else "auc30"][grid_i]
            z = z_of(delta, sd, nc)
            tot += 1
            ok = z >= 2
            cnt += ok
            cells.append((f"{ds}-{'Auc3' if k == 0 else 'Auc30'}", round(z, 2)))
    for j, ds in enumerate(DS):
        for k in (0, 1):
            i = 2 * j + k
            n = {"HiRoom": 24, "ETH3D": 11, "DTU": 22, "7Scenes": 7, "ScanNet++": 20}[ds]
            delta = T3["DA3-Giant"][i] - T3["VGGT"][i]
            sd = SD["cd" if i in LOWER else "f1"][grid_i]
            z = z_of(-delta if i in LOWER else delta, sd, n)
            tot += 1
            cnt += z >= 2
            cells.append((f"recon {ds}-{'wo' if k == 0 else 'w'}", round(z, 2)))
    summ[lab] = {"cells_z_ge_2": cnt, "of": tot, "cells": cells}
R["sensitivity_summary_giant_vs_vggt"] = summ

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps({k: R[k] for k in ("headline_claims", "giant_wins_vs_competitors", "large_vs_vggt", "auc3_gain_vs_best_competitor", "table4", "table10", "table7", "table6", "table6_vs_table7a_same_config_if", "table8_vs_table2_params_B", "table11", "table9")}, indent=1, ensure_ascii=False))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'cells'} for k, v in summ.items()}))
for k, v in summ.items():
    print(k, v["cells"])

# ---------------------------------------------------------------- 9. 공식 저장소 docs/BENCHMARK.md 의 DA3-GIANT 기대값과 논문 표 2, 3 (Giant) 대조
DOC_POSE_AUC3 = [80.30, 48.72, 94.08, 27.44, 84.70]
DOC_POSE_AUC30 = [95.92, 91.53, 99.39, 86.68, 98.27]
DOC_RECON_UNPOSED_F1 = {"HiRoom": 86.29, "ETH3D": 78.76, "7Scenes": 50.43, "ScanNet++": 78.31}
DOC_RECON_POSED_F1 = {"HiRoom": 95.46, "ETH3D": 86.85, "7Scenes": 56.35, "ScanNet++": 80.45}
g2 = T2["DA3-Giant"]
pa3 = [g2[i] for i in range(0, 10, 2)]
pa30 = [g2[i] for i in range(1, 10, 2)]
g3 = T3["DA3-Giant"]
R["docs_vs_paper_giant"] = {
    "auc3_doc_minus_paper": [round(a - b, 2) for a, b in zip(DOC_POSE_AUC3, pa3)],
    "auc30_doc_minus_paper": [round(a - b, 2) for a, b in zip(DOC_POSE_AUC30, pa30)],
    "recon_unposed_F1_doc_minus_paper": {"HiRoom": round(86.29 - g3[0], 2), "ETH3D": round(78.76 - g3[2], 2), "7Scenes": round(50.43 - g3[6], 2), "ScanNet++": round(78.31 - g3[8], 2)},
    "recon_posed_F1_doc_minus_paper": {"HiRoom": round(95.46 - g3[1], 2), "ETH3D": round(86.85 - g3[3], 2), "7Scenes": round(56.35 - g3[7], 2), "ScanNet++": round(80.45 - g3[9], 2)},
    "dtu_cd_doc_minus_paper": [round(1.7927 - g3[4], 3), round(1.7488 - g3[5], 3)],
    "max_abs_pose_diff": round(max(abs(a - b) for a, b in zip(DOC_POSE_AUC3 + DOC_POSE_AUC30, pa3 + pa30)), 2),
}
# README 의 ray_head / cam_head AUC3 표(DA3NESTED-GIANT-LARGE)와 논문 표 2 Giant AUC3 대조
RAY = [84.4, 52.6, 93.9, 29.5, 89.4]
CAM = [80.3, 48.4, 94.1, 28.5, 85.0]
R["ray_vs_cam_head_readme"] = {"paper_table2_giant_auc3": pa3, "readme_cam_head": CAM, "paper_equals_cam_head": pa3 == CAM,
                               "ray_minus_cam": [round(a - b, 1) for a, b in zip(RAY, CAM)], "ray_better_cells": sum(1 for a, b in zip(RAY, CAM) if a > b)}
# 학습 데이터 구성(표 1)
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps({k: R[k] for k in ("docs_vs_paper_giant", "ray_vs_cam_head_readme")}, indent=1))
