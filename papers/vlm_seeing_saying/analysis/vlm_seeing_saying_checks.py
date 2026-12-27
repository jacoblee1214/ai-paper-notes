"""vlm_seeing_saying: 논문 표(2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17)를 옮겨 적어 재계산한다.

하는 일: 평균·차이 재계산, 표 사이 일치 검사, Wilson 구간과 두 비율 z 검정(짝짓지 않음, 보수적),
         회복률, 층화 표(표 16) 합계 검사, 표 5의 상대 증가, 표 6의 표준편차 서술 검사.
하지 않는 일: 모델 추론, 학습, 다운로드, 표본 추출. 닫힌 식만 쓴다.
실행: OMP_NUM_THREADS=1 python3 analysis/vlm_seeing_saying_checks.py  -> analysis/vlm_seeing_saying_checks_results.json
모든 정확도는 퍼센트이고 한 칸은 200문항(과제별), 800문항(평균)이다(논문 3.3절, 4.1절).
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "vlm_seeing_saying_checks_results.json"
TASKS = ["MathVista", "MathVerse", "MathVision", "MMMU-Pro"]
N_TASK, N_ALL = 200, 800

# ---- 표 2: 모델 -> (base, probe, delta) x 4과제, 이어서 보고된 평균 (base, probe, delta)
T2 = {
    "Qwen3-VL-8B Instruct": ([82.5, 70.5, 49.5, 74.0], [55.0, 44.0, 31.0, 56.5], (69.1, 46.6, 22.5)),
    "Qwen3-VL-8B Thinking": ([84.5, 83.0, 56.0, 80.5], [36.5, 29.5, 27.0, 53.5], (76.0, 36.6, 39.4)),
    "Qwen3-VL-32B Instruct": ([87.5, 84.0, 60.0, 87.0], [59.0, 70.5, 43.5, 74.0], (79.6, 61.8, 17.9)),
    "Qwen3-VL-32B Thinking": ([94.5, 89.5, 67.0, 88.5], [33.0, 24.0, 32.0, 57.5], (84.9, 36.6, 48.3)),
    "Qwen3-VL-30B-A3B Instruct": ([84.5, 70.5, 49.0, 78.0], [49.5, 55.5, 29.5, 64.0], (70.5, 49.6, 20.9)),
    "Qwen3-VL-30B-A3B Thinking": ([88.5, 89.5, 62.5, 84.0], [18.0, 10.0, 24.5, 54.0], (81.1, 26.6, 54.5)),
    "Qwen3-VL-235B-A22B Instruct": ([89.0, 83.5, 62.5, 89.5], [62.5, 63.5, 40.5, 78.5], (81.1, 61.3, 19.9)),
    "Qwen3-VL-235B-A22B Thinking": ([93.5, 96.5, 74.0, 91.0], [29.5, 22.5, 31.0, 53.5], (88.8, 34.1, 54.6)),
    "ERNIE-4.5-VL-28B-A3B Instruct": ([76.0, 71.0, 33.5, 72.5], [33.0, 31.5, 18.5, 33.0], (63.3, 29.0, 34.3)),
    "ERNIE-4.5-VL-28B-A3B Thinking": ([87.5, 91.0, 60.5, 80.5], [16.5, 13.0, 27.5, 21.5], (79.9, 19.6, 60.3)),
    "Kimi-VL-A3B Instruct": ([75.0, 43.5, 26.0, 49.0], [31.0, 16.0, 17.0, 21.5], (48.4, 21.4, 27.0)),
    "Kimi-VL-A3B Thinking": ([87.5, 69.5, 52.5, 69.5], [28.5, 19.5, 26.0, 35.5], (69.8, 27.4, 42.4)),
    "Qwen2.5-VL-7B Instruct": ([72.5, 49.5, 25.5, 47.0], [37.5, 36.0, 15.5, 28.5], (48.6, 29.4, 19.3)),
    "OpenVLThinker-7B Thinking": ([77.5, 51.0, 25.0, 48.0], [42.5, 35.0, 15.5, 21.5], (50.4, 28.6, 21.8)),
    "VL-Rethinker-7B Thinking": ([79.0, 66.0, 31.5, 50.5], [33.0, 32.0, 26.5, 18.5], (56.8, 27.5, 29.3)),
}

# ---- 표 11: 모델 -> ("Ia" 열 4과제, "Ib" 열 4과제). 표 3은 그 평균(보고값 (Ia, Ib, 차이))
T11 = {
    "Qwen3-VL-8B Instruct": ([82.5, 70.5, 49.5, 74.0], [78.0, 71.0, 45.5, 75.5], (69.1, 67.5, 1.6)),
    "Qwen3-VL-8B Thinking": ([84.5, 83.0, 56.0, 80.5], [84.0, 86.5, 49.0, 83.5], (76.0, 75.8, 0.3)),
    "Qwen3-VL-32B Instruct": ([87.5, 84.0, 60.0, 87.0], [86.5, 89.5, 55.0, 87.0], (79.6, 79.5, 0.1)),
    "Qwen3-VL-32B Thinking": ([94.5, 89.5, 67.0, 88.5], [87.5, 91.5, 59.0, 89.0], (84.9, 81.8, 3.1)),
    "Qwen3-VL-30B-A3B Instruct": ([84.5, 70.5, 49.0, 78.0], [86.0, 73.0, 52.0, 79.0], (70.5, 72.5, -2.0)),
    "Qwen3-VL-30B-A3B Thinking": ([88.5, 89.5, 62.5, 84.0], [88.5, 92.0, 52.5, 83.0], (81.1, 79.0, 2.1)),
    "Qwen3-VL-235B-A22B Instruct": ([89.0, 83.5, 62.5, 89.5], [90.5, 87.0, 61.5, 92.0], (81.1, 82.8, -1.6)),
    "Qwen3-VL-235B-A22B Thinking": ([93.5, 96.5, 74.0, 91.0], [91.0, 94.5, 62.0, 90.0], (88.8, 84.4, 4.4)),
    "ERNIE-4.5-VL-28B-A3B Instruct": ([76.0, 71.0, 33.5, 72.5], [71.5, 70.5, 21.5, 64.5], (63.3, 57.0, 6.3)),
    "ERNIE-4.5-VL-28B-A3B Thinking": ([87.5, 91.0, 60.5, 80.5], [83.5, 90.0, 48.5, 82.0], (79.9, 76.0, 3.9)),
    "Kimi-VL-A3B Instruct": ([75.0, 43.5, 26.0, 49.0], [67.5, 46.5, 25.5, 45.5], (48.4, 46.3, 2.1)),
    "Kimi-VL-A3B Thinking": ([87.5, 69.5, 52.5, 69.5], [77.0, 71.5, 41.0, 72.0], (69.8, 65.4, 4.4)),
    "Qwen2.5-VL-7B Instruct": ([72.5, 49.5, 25.5, 47.0], [67.0, 58.5, 27.0, 45.5], (48.6, 49.5, -0.9)),
    "OpenVLThinker-7B Thinking": ([77.5, 51.0, 25.0, 48.0], [66.5, 52.0, 25.0, 46.5], (50.4, 47.5, 2.9)),
    "VL-Rethinker-7B Thinking": ([79.0, 66.0, 31.5, 50.5], [74.5, 59.5, 26.5, 44.5], (56.8, 51.3, 5.5)),
}

# ---- 표 4와 12: Qwen3-VL 8B와 235B의 (base, probe, multi-turn) 4과제와 표 4의 평균
T12 = {
    "Qwen3-VL-8B Instruct": ([82.5, 70.5, 49.5, 74.0], [55.0, 44.0, 31.0, 56.5], [68.4, 53.5, 42.0, 69.0], (69.1, 46.6, 58.2)),
    "Qwen3-VL-8B Thinking": ([84.5, 83.0, 56.0, 80.5], [36.5, 29.5, 27.0, 53.5], [71.5, 77.0, 47.0, 74.5], (76.0, 36.6, 67.5)),
    "Qwen3-VL-235B-A22B Instruct": ([89.0, 83.5, 62.5, 89.5], [62.5, 63.5, 40.5, 78.5], [83.2, 82.0, 55.0, 91.5], (81.1, 61.3, 77.9)),
    "Qwen3-VL-235B-A22B Thinking": ([93.5, 96.5, 74.0, 91.0], [29.5, 22.5, 31.0, 53.5], [83.2, 97.0, 71.5, 90.0], (88.8, 34.1, 85.4)),
}

# ---- 표 13: 유지한 추론 비율 0, .25, .5, .75, 1 -> 과제별
T13 = {
    "Qwen3-VL-8B Instruct": [[82.5, 76.5, 71.5, 58.5, 55.0], [70.5, 58.0, 50.5, 45.0, 44.0], [49.5, 42.5, 33.5, 31.0, 31.0], [74.0, 68.5, 61.5, 56.0, 56.5]],
    "Qwen3-VL-8B Thinking": [[84.5, 73.0, 54.0, 43.0, 36.5], [83.0, 56.0, 41.5, 32.5, 29.5], [56.0, 40.0, 34.0, 30.5, 27.0], [80.5, 68.5, 59.5, 54.0, 53.5]],
    "Qwen3-VL-235B-A22B Instruct": [[89.0, 84.0, 77.0, 68.5, 62.5], [83.5, 80.5, 77.0, 67.5, 63.5], [62.5, 56.5, 52.0, 45.0, 40.5], [89.5, 85.0, 80.0, 75.5, 78.5]],
    "Qwen3-VL-235B-A22B Thinking": [[93.5, 75.0, 53.5, 40.5, 29.5], [96.5, 58.5, 39.0, 27.0, 22.5], [74.0, 52.5, 47.0, 34.5, 31.0], [91.0, 84.0, 70.0, 61.0, 53.5]],
}

# ---- 표 16: (초기 정답 합계, 스왑 뒤 정답, 스왑 뒤 오답), (초기 오답 합계, 스왑 뒤 정답, 같은 오류, 새 오류)
T16 = {
    "Qwen3-VL-8B Instruct": ((540, 298, 242), (260, 75, 95, 90)),
    "Qwen3-VL-8B Thinking": ((606, 232, 374), (194, 61, 98, 35)),
    "Qwen3-VL-235B-A22B Instruct": ((662, 444, 218), (138, 46, 48, 44)),
    "Qwen3-VL-235B-A22B Thinking": ((675, 228, 447), (125, 45, 72, 8)),
}

# ---- 표 5: 층 4개 x (probe bef, aft, mt bef, mt aft). 첫 모델 8B(L18-21), 둘째 235B(L54-57)
T5 = {
    "Qwen3-VL-8B Instruct": [(2.23, 3.97, 2.09, 5.90), (1.81, 3.06, 1.70, 4.36), (2.05, 4.45, 2.19, 6.46), (2.24, 4.72, 2.44, 6.77)],
    "Qwen3-VL-8B Thinking": [(2.27, 3.92, 1.46, 4.71), (2.16, 3.33, 1.55, 4.00), (2.36, 4.66, 1.67, 5.64), (2.54, 4.98, 1.80, 6.49)],
    "Qwen3-VL-235B-A22B Instruct": [(1.23, 2.24, 1.13, 3.54), (1.42, 2.64, 1.34, 3.99), (0.64, 1.22, 0.62, 1.68), (0.84, 1.33, 0.88, 1.72)],
    "Qwen3-VL-235B-A22B Thinking": [(1.10, 1.96, 0.50, 2.49), (1.35, 2.41, 0.65, 2.85), (0.55, 0.99, 0.30, 1.28), (0.81, 1.20, 0.50, 1.21)],
}
T5_REPORTED_DELTA = {  # (probe delta, mt delta) 표에 적힌 값
    "Qwen3-VL-8B Instruct": [(1.73, 3.81), (1.26, 2.66), (2.40, 4.27), (2.48, 4.33)],
    "Qwen3-VL-8B Thinking": [(1.65, 3.24), (1.17, 2.45), (2.30, 3.97), (2.44, 4.70)],
    "Qwen3-VL-235B-A22B Instruct": [(1.02, 2.41), (1.22, 2.65), (0.58, 1.07), (0.49, 0.84)],
    "Qwen3-VL-235B-A22B Thinking": [(0.86, 2.00), (1.07, 2.21), (0.45, 0.98), (0.39, 0.71)],
}

T6 = {"Qwen3-VL-8B Instruct": (45.2, 3.1), "Qwen3-VL-8B Thinking": (38.9, 3.8),
      "Qwen3-VL-235B-A22B Instruct": (59.1, 4.0), "Qwen3-VL-235B-A22B Thinking": (36.5, 4.9)}
T8 = {"Qwen3-VL-8B Instruct": (46.6, 34.9), "Qwen3-VL-8B Thinking": (36.6, 35.2),
      "Qwen3-VL-235B-A22B Instruct": (61.3, 53.1), "Qwen3-VL-235B-A22B Thinking": (34.1, 35.3)}
T9 = {"Qwen3-VL-8B Instruct": (46.6, 54.5), "Qwen3-VL-8B Thinking": (36.6, 54.8)}
T15 = {  # probe 자연어, 높은 PPL 의미 있음, 높은 PPL 무의미, 시스템 토큰만, multi-turn
    "Qwen3-VL-8B Instruct": (46.6, 48.4, 0.0, 48.6, 58.2),
    "Qwen3-VL-8B Thinking": (36.6, 43.3, 0.0, 33.3, 67.5),
    "Qwen3-VL-235B-A22B Instruct": (61.3, 63.1, 0.0, 64.0, 77.9),
    "Qwen3-VL-235B-A22B Thinking": (34.1, 47.8, 0.0, 37.9, 85.4),
}
T17 = {"Qwen3-VL-8B Instruct": (69.4, 89.0), "Qwen3-VL-8B Thinking": (53.1, 91.6),
       "Qwen3-VL-235B-A22B Instruct": (70.4, 96.8), "Qwen3-VL-235B-A22B Thinking": (35.6, 98.3)}
T1 = {"MathVista": (0.95, 0.88, 0.12), "MathVerse": (0.97, 0.94, 0.06), "MathVision": (0.95, 0.86, 0.17), "MMMU-Pro": (0.94, 0.75, 0.19)}
T1_AVG = (0.95, 0.86, 0.14)


def mean(xs):
    return sum(xs) / len(xs)


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def p_two(z):
    return 2 * (1 - phi(abs(z)))


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def two_prop(p1, p2, n1, n2):
    """두 비율(퍼센트) 차이의 비합동(unpooled) 표준오차, z, 양측 p, 95% 구간 (짝짓지 않음: 같은 문항을 쓰므로 실제 SE는 더 작다)."""
    a, b = p1 / 100, p2 / 100
    se = math.sqrt(a * (1 - a) / n1 + b * (1 - b) / n2) * 100
    z = (p1 - p2) / se if se > 0 else float("inf")
    return {"diff": round(p1 - p2, 2), "se": round(se, 2), "z": round(z, 2), "p": p_two(z),
            "ci95": [round(p1 - p2 - 1.96 * se, 2), round(p1 - p2 + 1.96 * se, 2)]}


def r1(x):
    """논문은 반올림을 half-up으로 한 것처럼 보인다(예: 61.25 -> 61.3). 파이썬 round는 half-even이라 맞춘다."""
    return math.floor(x * 10 + 0.5 + 1e-9) / 10


def main():
    res = {}

    # ---- A. 표 2 재계산
    a = {}
    bad = []
    for m, (base, probe, rep) in T2.items():
        b_avg, p_avg = mean(base), mean(probe)
        d_task = [round(x - y, 1) for x, y in zip(base, probe)]
        row = {"base_avg": r1(b_avg), "probe_avg": r1(p_avg), "delta_avg": r1(b_avg - p_avg),
               "reported": rep, "delta_by_task": d_task}
        if abs(r1(b_avg) - rep[0]) > 0.06 or abs(r1(p_avg) - rep[1]) > 0.06 or abs(r1(b_avg - p_avg) - rep[2]) > 0.06:
            bad.append(m)
        lo, hi = wilson(round(p_avg / 100 * N_ALL), N_ALL)
        row["probe_wilson95"] = [r1(lo * 100), r1(hi * 100)]
        a[m] = row
    res["A_table2_recompute"] = {"rows": a, "mismatch_models": bad}

    # ---- B. 표 11의 Ia 열이 표 2의 Base와 같은가 (코드 README: exp1 = M(I_b, Q) = Acc_base)
    b_same = all(T11[m][0] == T2[m][0] for m in T2)
    b_avg_mismatch = []
    b_gap = {}
    for m, (ia, ib, rep) in T11.items():
        ra, rb = mean(ia), mean(ib)
        if abs(r1(ra) - rep[0]) > 0.06 or abs(r1(rb) - rep[1]) > 0.06 or abs(r1(ra - rb) - rep[2]) > 0.06:
            b_avg_mismatch.append((m, r1(ra), r1(rb), r1(ra - rb), rep))
        t = two_prop(ra, rb, N_ALL, N_ALL)
        b_gap[m] = {"gap_first_minus_second": r1(ra - rb), "unpaired_se": t["se"], "ci95_unpaired": t["ci95"],
                    "cells_gt0_of_4": sum(1 for x, y in zip(ia, ib) if x > y)}
    cells = [(x - y) for m, (ia, ib, _) in T11.items() for x, y in zip(ia, ib)]
    res["B_table3_11"] = {
        "table11_first_column_equals_table2_base_all_60_cells": b_same,
        "avg_mismatch": b_avg_mismatch,
        "per_model_gap": b_gap,
        "cells_total": len(cells), "cells_first_greater": sum(1 for c in cells if c > 0),
        "cells_equal": sum(1 for c in cells if c == 0), "mean_cell_gap": r1(mean(cells)),
        "max_abs_cell_gap": max(abs(c) for c in cells),
        "per_model_mean_gap_range": [min(g["gap_first_minus_second"] for g in b_gap.values()),
                                     max(g["gap_first_minus_second"] for g in b_gap.values())],
        "note": "코드 README는 I_b가 원본 벤치마크 이미지이고 Acc_base = exp1 = M(I_b, Q)라고 적는다. 표 2의 Base는 표 11의 첫 열(Ia 라벨)과 같으므로, 표 3과 11의 열 라벨(Ia, Ib)은 본문·코드와 뒤바뀌어 있다.",
    }
    # 라벨을 바로잡은 상황: 두 번째 열이 M(I_a, Q)(수정 이미지). 수정 이미지가 평균 얼마나 어려운가
    gaps_model = [g["gap_first_minus_second"] for g in b_gap.values()]
    res["B_table3_11"]["mean_model_gap"] = r1(mean(gaps_model))
    res["B_table3_11"]["models_gap_ci_excludes_0_unpaired"] = [m for m, g in b_gap.items() if g["ci95_unpaired"][0] > 0 or g["ci95_unpaired"][1] < 0]

    # ---- C. 표 4 vs 표 12, 회복률
    c = {}
    for m, (base, probe, multi, rep) in T12.items():
        row = {"base": r1(mean(base)), "probe": r1(mean(probe)), "multi": r1(mean(multi)), "reported": rep}
        if (abs(row["base"] - rep[0]) > 0.06 or abs(row["probe"] - rep[1]) > 0.06 or abs(row["multi"] - rep[2]) > 0.06):
            row["mismatch"] = True
        gap = row["base"] - row["probe"]
        row["recovery_fraction"] = round((row["multi"] - row["probe"]) / gap, 3)
        row["multi_minus_base"] = r1(row["multi"] - row["base"])
        row["multi_vs_base_unpaired"] = two_prop(row["multi"], row["base"], N_ALL, N_ALL)
        c[m] = row
    res["C_table4_12_recovery"] = c

    # ---- D. 표 13: 0% = Base, 100% = Probe, 단조성
    d = {}
    for m, rows in T13.items():
        cols = [[r[i] for r in rows] for i in range(5)]
        avg = [r1(mean(x)) for x in cols]
        mono_cells = sum(1 for r in rows if all(r[i] >= r[i + 1] for i in range(4)))
        base = T2.get(m, (None,))[0]
        probe = T2.get(m, (None, None))[1]
        d[m] = {"avg_by_ratio": avg, "strictly_nonincreasing_tasks_of_4": mono_cells,
                "ratio0_equals_table2_base": [r[0] for r in rows] == base,
                "ratio1_equals_table2_probe": [r[4] for r in rows] == probe,
                "drop_0_to_25pct_share_of_total": round((avg[0] - avg[1]) / (avg[0] - avg[4]), 3)}
    res["D_table13_context"] = d

    # ---- E. 모델별 Instruct vs Thinking: 같은 계열 쌍
    pairs = [("Qwen3-VL-8B", 0, 1), ("Qwen3-VL-32B", 2, 3), ("Qwen3-VL-30B-A3B", 4, 5),
             ("Qwen3-VL-235B-A22B", 6, 7), ("ERNIE-4.5-VL-28B-A3B", 8, 9), ("Kimi-VL-A3B", 10, 11)]
    names = list(T2.keys())
    e = []
    for fam, i, j in pairs:
        mi, mt = names[i], names[j]
        pi, pt = T2[mi][2][1], T2[mt][2][1]
        bi, bt = T2[mi][2][0], T2[mt][2][0]
        di, dt = T2[mi][2][2], T2[mt][2][2]
        z = two_prop(pt, pi, N_ALL, N_ALL)
        e.append({"family": fam, "delta_instruct": di, "delta_thinking": dt, "delta_ratio": round(dt / di, 2),
                  "probe_instruct": pi, "probe_thinking": pt, "probe_thinking_minus_instruct": z,
                  "base_instruct": bi, "base_thinking": bt,
                  "relative_retained_instruct": round(pi / bi, 3), "relative_retained_thinking": round(pt / bt, 3)})
    qwen25 = {"Qwen2.5-VL-7B Instruct probe": T2["Qwen2.5-VL-7B Instruct"][2][1],
              "OpenVLThinker-7B probe": T2["OpenVLThinker-7B Thinking"][2][1],
              "VL-Rethinker-7B probe": T2["VL-Rethinker-7B Thinking"][2][1],
              "deltas": [T2[k][2][2] for k in ("Qwen2.5-VL-7B Instruct", "OpenVLThinker-7B Thinking", "VL-Rethinker-7B Thinking")]}
    res["E_thinking_vs_instruct"] = {"pairs": e, "qwen25_lineage": qwen25,
                                     "pairs_thinking_probe_lower_significant": [p["family"] for p in e if p["probe_thinking_minus_instruct"]["z"] < -1.96],
                                     "pairs_thinking_probe_higher": [p["family"] for p in e if p["probe_thinking_minus_instruct"]["z"] > 0]}

    # ---- F. 규모: Qwen3 Thinking의 probe 정확도와 Δ
    th = [("8B", "Qwen3-VL-8B Thinking"), ("32B", "Qwen3-VL-32B Thinking"), ("30B-A3B", "Qwen3-VL-30B-A3B Thinking"), ("235B", "Qwen3-VL-235B-A22B Thinking")]
    ins = [("8B", "Qwen3-VL-8B Instruct"), ("32B", "Qwen3-VL-32B Instruct"), ("30B-A3B", "Qwen3-VL-30B-A3B Instruct"), ("235B", "Qwen3-VL-235B-A22B Instruct")]
    res["F_scale"] = {
        "thinking": {k: {"base": T2[m][2][0], "probe": T2[m][2][1], "delta": T2[m][2][2]} for k, m in th},
        "instruct": {k: {"base": T2[m][2][0], "probe": T2[m][2][1], "delta": T2[m][2][2]} for k, m in ins},
        "thinking_8B_vs_235B_probe": two_prop(T2["Qwen3-VL-235B-A22B Thinking"][2][1], T2["Qwen3-VL-8B Thinking"][2][1], N_ALL, N_ALL),
        "instruct_8B_vs_235B_probe": two_prop(T2["Qwen3-VL-235B-A22B Instruct"][2][1], T2["Qwen3-VL-8B Instruct"][2][1], N_ALL, N_ALL),
    }

    # ---- G. 과제별 Δ (이질성)
    g = {}
    for m in names:
        base, probe, _ = T2[m]
        g[m] = {t: r1(x - y) for t, x, y in zip(TASKS, base, probe)}
    thinking_names = [n for n in names if "Thinking" in n]
    res["G_task_heterogeneity"] = {
        "delta_by_task": g,
        "mean_delta_thinking_by_task": {t: r1(mean([g[n][t] for n in thinking_names])) for t in TASKS},
        "mean_delta_instruct_by_task": {t: r1(mean([g[n][t] for n in names if "Thinking" not in n])) for t in TASKS},
    }

    # ---- H. 표 16
    h = {}
    for m, ((nc, cc, ci), (ni, ic, same, new)) in T16.items():
        row = {"init_correct_sums_ok": nc == cc + ci, "init_incorrect_sums_ok": ni == ic + same + new,
               "n_total": nc + ni, "probe_acc_from_strata": round((cc + ic) / (nc + ni) * 100, 2),
               "flip_rate_among_init_correct": round(ci / nc, 3), "flip_wilson95": [round(x, 3) for x in wilson(ci, nc)],
               "correct_after_swap_given_init_correct": round(cc / nc, 3),
               "correct_after_swap_given_init_incorrect": round(ic / ni, 3),
               "same_error_share_of_persistent": round(same / (same + new), 3),
               "same_error_wilson95": [round(x, 3) for x in wilson(same, same + new)],
               "persistent_n": same + new}
        h[m] = row
    res["H_table16_strata"] = h

    # ---- I. 표 5 상대 증가
    i_ = {}
    mism = []
    for m, layers in T5.items():
        rp, rm = [], []
        for li, (pb, pa, mb, ma) in enumerate(layers):
            rp.append(round(pa / pb, 2))
            rm.append(round(ma / mb, 2))
            rep = T5_REPORTED_DELTA[m][li]
            if abs(round(pa - pb, 2) - rep[0]) > 0.02 or abs(round(ma - mb, 2) - rep[1]) > 0.02:
                mism.append((m, li, round(pa - pb, 2), rep[0], round(ma - mb, 2), rep[1]))
        i_[m] = {"probe_aft_over_bef": rp, "mt_aft_over_bef": rm,
                 "mean_probe_ratio": round(mean(rp), 2), "mean_mt_ratio": round(mean(rm), 2)}
    res["I_table5_attention"] = {"rows": i_, "delta_mismatch": mism,
                                "text_claims": "L55 235B-Thinking probe ∆ 1.07 대 MT 2.21, L21 8B-Thinking 2.44 대 4.70: 표와 일치"}

    # ---- J. 표 6 표준편차 서술
    j = {}
    for m, (mu, sd) in T6.items():
        se_bin = math.sqrt(mu / 100 * (1 - mu / 100) / N_ALL) * 100
        j[m] = {"mean": mu, "sd_reported": sd, "binomial_se_n800": round(se_bin, 2),
                "sd_over_binomial_se": round(sd / se_bin, 2)}
    res["J_table6_prompts"] = {"rows": j, "text_claim_sd_le": 1.1, "table_sd_min": min(v[1] for v in T6.values()),
                               "table_sd_max": max(v[1] for v in T6.values()),
                               "main_prompt_vs_10prompt_mean": {m: (T2[m][2][1], T6[m][0]) for m in T6}}

    # ---- K. 표 8, 9, 15, 17
    k8 = {m: two_prop(s, n, N_ALL, N_ALL) for m, (s, n) in T8.items()}
    k9 = {}
    for m, (p, amp) in T9.items():
        base = T2[m][2][0]
        k9[m] = {"gain": two_prop(amp, p, N_ALL, N_ALL), "share_of_gap_recovered": round((amp - p) / (base - p), 3),
                 "multi_turn_share": round((T12[m][3][2] - p) / (base - p), 3)}
    k15 = {}
    for m, (nl, hp, hm, st, mt) in T15.items():
        k15[m] = {"highppl_meaningful_gain": two_prop(hp, nl, N_ALL, N_ALL), "system_token_gain": two_prop(st, nl, N_ALL, N_ALL),
                  "multi_turn_gain": r1(mt - nl)}
    res["K_ablations"] = {"table8_natural_vs_standard(standard - natural 부호 아님, natural - standard)": {m: two_prop(n, s, N_ALL, N_ALL) for m, (s, n) in T8.items()},
                          "table9_amplification": k9, "table15": k15,
                          "table17_probe_minus_multi": {m: r1(b - a) for m, (a, b) in T17.items()}}

    # ---- L. 기타 산술
    res["L_misc"] = {
        "table1_means": [round(mean([T1[t][i] for t in TASKS]), 4) for i in range(3)], "table1_reported": T1_AVG,
        "human_study_wilson95_250of250": [round(x, 4) for x in wilson(250, 250)],
        "human_per_volunteer_wilson95_50of50": [round(x, 4) for x in wilson(50, 50)],
        "gemini_multi_vs_base": two_prop(86.1, 88.5, N_ALL, N_ALL),
        "binomial_se_n800_at_p": {str(p): round(math.sqrt(p * (1 - p) / N_ALL) * 100, 2) for p in (0.2, 0.35, 0.5, 0.8)},
        "binomial_se_n200_at_p": {str(p): round(math.sqrt(p * (1 - p) / N_TASK) * 100, 2) for p in (0.2, 0.5, 0.8)},
        "ernie_instruct_mathvision_first_vs_second": two_prop(33.5, 21.5, N_TASK, N_TASK),
        "tasks_n": N_TASK, "all_n": N_ALL,
    }

    # ---- M. Ra 길이를 맞춘 비교(그림 2, 3의 사례 한 건에서 읽은 길이, 읽기 오차 약 ±150 토큰)
    ra_len = {"Qwen3-VL-8B": {"Instruct": 2750, "Thinking": 4800}, "Qwen3-VL-235B-A22B": {"Instruct": 720, "Thinking": 2100}}
    ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
    mm = {}
    for fam, L in ra_len.items():
        inst = res["D_table13_context"][f"{fam} Instruct"]["avg_by_ratio"]
        thk = res["D_table13_context"][f"{fam} Thinking"]["avg_by_ratio"]
        out = {"ra_tokens_read_from_fig": L}
        for dl in (-150, 0, 150):
            r = min(1.0, max(0.0, (L["Instruct"] + dl) / L["Thinking"]))
            k = min(int(r / 0.25), 3)
            t = (r - ratios[k]) / 0.25
            thinking_at_matched = thk[k] + t * (thk[k + 1] - thk[k])
            out[f"thinking_acc_at_instruct_length_shift{dl}"] = {"ratio": round(r, 3), "acc": r1(thinking_at_matched)}
        out["instruct_acc_at_full_ra"] = inst[4]
        out["thinking_acc_at_full_ra"] = thk[4]
        mm[fam] = out
    res["M_matched_length"] = {"rows": mm, "caveat": "사례 한 건의 길이, 선형 보간, 평균 길이는 논문에 없음. 대략적 점검일 뿐 증명이 아님."}

    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)
    print("A mismatch:", res["A_table2_recompute"]["mismatch_models"])
    print("B first col == table2 base:", b_same, "| avg mismatch:", b_avg_mismatch)
    print("B cells first>second:", res["B_table3_11"]["cells_first_greater"], "/", len(cells), "mean cell gap", res["B_table3_11"]["mean_cell_gap"])
    print("B models CI excl 0:", res["B_table3_11"]["models_gap_ci_excludes_0_unpaired"])
    for m, r in c.items():
        print("C", m, r["recovery_fraction"], r["multi_minus_base"])
    for m, r in d.items():
        print("D", m, r["avg_by_ratio"], r["strictly_nonincreasing_tasks_of_4"], r["ratio0_equals_table2_base"], r["ratio1_equals_table2_probe"], r["drop_0_to_25pct_share_of_total"])
    for p in e:
        print("E", p["family"], p["delta_ratio"], p["probe_thinking_minus_instruct"]["diff"], p["probe_thinking_minus_instruct"]["z"])
    print("E sig lower:", res["E_thinking_vs_instruct"]["pairs_thinking_probe_lower_significant"], "higher:", res["E_thinking_vs_instruct"]["pairs_thinking_probe_higher"])
    print("F", res["F_scale"]["thinking_8B_vs_235B_probe"], res["F_scale"]["instruct_8B_vs_235B_probe"])
    print("G", res["G_task_heterogeneity"]["mean_delta_thinking_by_task"], res["G_task_heterogeneity"]["mean_delta_instruct_by_task"])
    for m, r in h.items():
        print("H", m, r)
    for m, r in i_.items():
        print("I", m, r)
    print("I mismatch", mism)
    print("J", res["J_table6_prompts"])
    print("K8", {m: (v["diff"], v["z"]) for m, v in k8.items()})
    print("K9", k9)
    print("K15", k15)
    print("L", res["L_misc"])
    print("M", json.dumps(res["M_matched_length"]["rows"]))


if __name__ == "__main__":
    main()
