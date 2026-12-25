"""Matryoshka Multimodal Models (arXiv:2405.17430 v2) 인쇄된 표 재계산. 모델 추론, 학습, 몬테카를로 없음(닫힌 식과 산술만).

실행(저장소 루트):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I matryoshka_mm/analysis/recompute.py
결과는 같은 폴더의 recompute_results.json 에 쓴다. 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓸 것.

절 구성
  S1 표 사이 중복 값 일치, 본문 숫자 주장 산술(토큰 합, 차이, 상대 증가)
  S2 토큰 수별 곡선의 단조성(표 1, 표 2의 M3와 SS, 표 3) 과 위반의 표본 오차
  S3 M3 대 SS(표 2) 40칸 차이, 부호 검정, 평균
  S4 "~9 토큰이면 충분" 주장(표 1, 표 2의 9 대 최대 토큰)의 표본 오차
  S5 오라클(표 2): 유니언 경계, 토큰 수 정합, 우연 유니언, 여섯 벤치마크 부분집합 탐색
  S6 문항 수 복원(MMBench 등)과 표 4의 중복 값
  S7 효율 산술(표 9 FLOPs, 롤라인 무릎), 학습 계산량 식, 토큰 수 산술(표 3, 5)
  S8 절제 표(5, 6, 7, 8)의 차이와 표본 오차
"""
import itertools
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def r2(x):
    return round(float(x), 2)


# ---------------------------------------------------------------------------
# 표 값 (논문 v2 PDF에서 옮김). 토큰 수 순서는 큰 쪽에서 작은 쪽: 576,144,36,9,1
# ---------------------------------------------------------------------------
SC = [576, 144, 36, 9, 1]

# 표 1 LLaVA-1.5-M3 (7B)
T1 = {
    "MMBench": [65.9, 66.4, 64.8, 63.1, 59.5],
    "GQA": [61.9, 61.3, 60.3, 58.0, 52.6],
    "POPE": [87.4, 87.0, 85.5, 83.4, 78.4],
    "VizWiz": [54.9, 53.1, 52.8, 51.9, 49.4],
    "SEEDBench": [60.6, 59.7, 58.0, 55.4, 50.1],
}
T1_BASE = {"MMBench": 64.8, "GQA": 62.0, "POPE": 85.9, "VizWiz": 54.4, "SEEDBench": 60.5}  # LLaVA-1.5-7B, 576

BENCH2 = ["TextVQA", "AI2D", "ChartQA", "DocVQA", "MMBench", "POPE", "ScienceQA", "MMMU"]
# 표 2: 행 = 토큰 수(576,144,36,9,1), 열 = BENCH2
T2_SS = [
    [64.53, 64.83, 59.28, 75.40, 66.58, 87.02, 72.29, 34.3],
    [62.16, 65.77, 55.28, 67.69, 67.78, 87.66, 72.15, 36.4],
    [58.15, 65.90, 45.40, 56.89, 67.01, 86.75, 71.87, 36.2],
    [50.95, 65.06, 37.76, 44.21, 65.29, 85.62, 72.37, 36.8],
    [38.39, 63.76, 28.96, 33.11, 61.43, 82.83, 72.32, 35.3],
]
T2_M3 = [
    [63.13, 66.71, 58.96, 72.61, 67.96, 87.20, 72.46, 34.0],
    [62.61, 68.07, 57.04, 66.48, 69.50, 87.67, 72.32, 36.1],
    [58.71, 67.36, 50.24, 55.94, 68.56, 87.29, 72.11, 36.8],
    [51.97, 66.77, 42.00, 43.52, 67.35, 86.17, 71.85, 35.2],
    [38.92, 64.57, 31.04, 31.63, 62.97, 83.38, 71.19, 34.8],
]
T2_ORACLE_TOK = [31.39, 11.54, 41.78, 64.09, 8.90, 6.08, 7.43, 22.85]
T2_ORACLE_PERF = [70.51, 76.36, 70.76, 81.73, 74.35, 94.29, 76.07, 50.44]


def col(M, j):
    return [row[j] for row in M]


# 표 3 비디오 (토큰 합 2880,720,180,45,5)
VSC = [2880, 720, 180, 45, 5]
T3_NAMES = ["MSVD", "MSRVTT", "ActivityNet", "NextQA", "IntentQA", "EgoSchema"]
T3_BASE = [78.8, 63.7, 54.3, 63.1, 60.3, 35.8]  # LLaVA-NeXT-7B 2880
T3 = [
    [78.2, 64.5, 53.9, 63.1, 58.8, 36.8],
    [79.0, 64.5, 55.0, 62.6, 59.6, 37.2],
    [77.9, 63.7, 55.0, 61.4, 59.3, 37.6],
    [75.8, 63.0, 53.2, 59.5, 58.7, 38.8],
    [73.5, 62.7, 50.8, 56.5, 56.7, 36.2],
]

# 표 4 (MMBench, LLaVA-NeXT)
T4 = {
    "M3": [67.96, 69.50, 68.56, 67.35, 62.97],
    "avgpool": [67.18, 61.68, 50.77, 45.45, 19.33],
    "spatial": [67.18, 65.81, 60.05, 45.45, 26.29],
    "sequential": [67.18, 60.14, 44.76, 31.96, 22.42],
}
# 표 5
T5 = {
    "2x2_144": dict(zip(["TextVQA", "AI2D", "ChartQA", "DocVQA", "MMBench", "POPE", "ScienceQA"], [62.61, 68.07, 57.04, 66.48, 69.50, 87.67, 72.32])),
    "3x3_144": dict(zip(["TextVQA", "AI2D", "ChartQA", "DocVQA", "MMBench", "POPE", "ScienceQA"], [64.73, 67.75, 58.84, 70.59, 69.50, 87.67, 72.22])),
    "2x2_576": dict(zip(["TextVQA", "AI2D", "ChartQA", "DocVQA", "MMBench", "POPE", "ScienceQA"], [63.13, 66.71, 58.96, 72.61, 67.96, 87.20, 72.46])),
}
# 표 6: 샘플링 절제 (TextVQA, MMBench, AI2D), 열 = avg, seq, spatial
T6 = {
    "TextVQA": {"avg": [63.13, 62.61, 58.71, 51.97, 38.92], "seq": [59.37, 55.80, 52.79, 44.05, 28.03], "spatial": [60.45, 58.33, 52.39, 44.19, 29.91]},
    "MMBench": {"avg": [67.96, 69.50, 68.56, 67.35, 62.97], "seq": [64.60, 64.18, 63.92, 63.14, 59.36], "spatial": [64.43, 64.52, 64.69, 62.11, 57.47]},
    "AI2D": {"avg": [66.71, 68.07, 67.36, 66.77, 64.57], "seq": [65.61, 64.90, 64.51, 63.70, 63.21], "spatial": [64.96, 64.96, 64.02, 63.92, 63.08]},
}
# 표 7: w/ LLM, w/o LLM
T7 = {
    "TextVQA": ([63.13, 62.61, 58.71, 51.97, 38.92], [61.16, 57.79, 49.75, 36.15, 19.72]),
    "MMBench": ([67.96, 69.50, 68.56, 67.35, 62.97], [63.66, 65.21, 63.92, 61.08, 51.80]),
    "AI2D": ([66.71, 68.07, 67.36, 66.77, 64.57], [63.92, 63.73, 62.89, 62.05, 60.59]),
    "DocVQA": ([72.61, 66.48, 55.94, 43.52, 31.63], [69.15, 59.77, 44.08, 28.36, 17.37]),
}
# 표 8: 열 = (init 없음, 평균 없음), (init 있음, 평균 없음), (init 없음, 평균 있음), (init 있음, 평균 있음)
T8 = {
    "TextVQA": {
        "scratch_random": [60.36, 59.61, 54.86, 46.84, 33.78],
        "init_random": [62.25, 61.02, 55.91, 47.04, 33.68],
        "scratch_avg": [61.01, 59.80, 55.32, 48.80, 36.05],
        "init_avg": [63.13, 62.61, 58.71, 51.97, 38.92],
    },
    "AI2D": {
        "scratch_random": [62.40, 63.67, 63.67, 63.02, 61.53],
        "init_random": [65.06, 65.61, 65.32, 64.83, 63.21],
        "scratch_avg": [65.84, 65.77, 66.68, 65.38, 63.37],
        "init_avg": [66.71, 68.07, 67.36, 66.77, 64.57],
    },
}
# 표 9 (부록 B)
T9 = {576: (8.0, 58.1, 21.6, 3.8), 144: (2.2, 19.5, 15.0, 0.7), 36: (0.9, 18.0, 13.8, 0.3), 9: (0.5, 17.7, 13.6, 0.2), 1: (0.4, 17.6, 13.5, 0.1)}

# 문항 수 (대부분 공개 통계, 확신도는 03 서두 표). 값은 이 분석의 가정이고 민감도는 별도 표시.
NQ = {
    "MMBench": 1164, "GQA": 12578, "POPE": 9000, "VizWiz": 8000, "SEEDBench": 14233,
    "TextVQA": 5000, "AI2D": 3088, "ChartQA": 2500, "DocVQA": 5349, "ScienceQA": 4241, "MMMU": 900,
    "MSVD": 13157, "MSRVTT": 72821, "ActivityNet": 8000, "NextQA": 4996, "IntentQA": 2134, "EgoSchema": 500,
}
NQ_ALT = {"MMBench": 4377}  # 민감도: 순환 평가 변형을 모두 센 행 수(복원 결과 1164가 맞고 4377은 맞지 않음, S6)


# ---------------------------------------------------------------------------
# 표본 오차 (honeybee 03과 같은 방식: 독립 이항 상한, 짝지음 최선 하한)
# ---------------------------------------------------------------------------
def se_unp(p1, p2, n):
    a, b = p1 / 100, p2 / 100
    return 100 * math.sqrt(a * (1 - a) / n + b * (1 - b) / n)


def se_best(p1, p2, n):
    d = abs(p1 - p2) / 100
    return 100 * math.sqrt(max(d * (1 - d), 1e-12) / n)


def zpair(p1, p2, n):
    d = abs(p1 - p2)
    return d / se_unp(p1, p2, n), d / se_best(p1, p2, n)


def zr(p1, p2, n):
    zu, zb = zpair(p1, p2, n)
    return {"d": r2(p1 - p2), "z_unp": r2(zu), "z_best": r2(zb)}


# ---------------------------------------------------------------------------
# S1 표 사이 일치, 본문 숫자
# ---------------------------------------------------------------------------
s1 = {}
m3_mm = col(T2_M3, BENCH2.index("MMBench"))
s1["T2_M3_equals_T4_M3"] = m3_mm == T4["M3"]
s1["T2_M3_equals_T6_avg"] = all(col(T2_M3, BENCH2.index(b)) == T6[b]["avg"] for b in T6)
s1["T2_M3_equals_T7_withLLM"] = all(col(T2_M3, BENCH2.index(b)) == T7[b][0] for b in T7)
s1["T2_M3_equals_T8_init_avg"] = all(col(T2_M3, BENCH2.index(b)) == T8[b]["init_avg"] for b in T8)
s1["T5_2x2_144_equals_T2_M3_144"] = all(T5["2x2_144"][b] == T2_M3[1][BENCH2.index(b)] for b in T5["2x2_144"])
s1["T5_2x2_576_equals_T2_M3_576"] = all(T5["2x2_576"][b] == T2_M3[0][BENCH2.index(b)] for b in T5["2x2_576"])
s1["T4_576_three_baselines_equal"] = T4["avgpool"][0] == T4["spatial"][0] == T4["sequential"][0]
s1["T4_baseline576_vs_T2_SS576_MMBench"] = [T4["avgpool"][0], T2_SS[0][BENCH2.index("MMBench")], r2(T4["avgpool"][0] - T2_SS[0][BENCH2.index("MMBench")])]
s1["T4_avgpool9_equals_spatial9"] = [T4["avgpool"][3], T4["spatial"][3]]
s1["T5_identical_cells_3x3_vs_2x2_144"] = [b for b in T5["2x2_144"] if T5["2x2_144"][b] == T5["3x3_144"][b]]
# 본문 5.2절 4.4: 3x3 대 2x2 개선폭
s1["T5_gain_3x3_minus_2x2_144"] = {b: r2(T5["3x3_144"][b] - T5["2x2_144"][b]) for b in ["TextVQA", "ChartQA", "DocVQA"]}
s1["T5_gain_z"] = {b: zr(T5["3x3_144"][b], T5["2x2_144"][b], NQ[b]) for b in ["TextVQA", "ChartQA", "DocVQA"]}
s1["T5_3x3_144_minus_2x2_576"] = {b: zr(T5["3x3_144"][b], T5["2x2_576"][b], NQ[b]) for b in T5["2x2_576"]}
# 오라클 개선폭: 본문 "at least 10%"(4.4절), 서론 "8% points"
gain_pts = {b: r2(T2_ORACLE_PERF[j] - T2_M3[0][j]) for j, b in enumerate(BENCH2)}
gain_rel = {b: r2(100 * (T2_ORACLE_PERF[j] / T2_M3[0][j] - 1)) for j, b in enumerate(BENCH2)}
gain_pts_ss = {b: r2(T2_ORACLE_PERF[j] - T2_SS[0][j]) for j, b in enumerate(BENCH2)}
s1["oracle_gain_pts_vs_M3_576"] = gain_pts
s1["oracle_gain_rel_pct_vs_M3_576"] = gain_rel
s1["oracle_gain_pts_vs_SS_576"] = gain_pts_ss
s1["oracle_gain_pts_below_10"] = [b for b in BENCH2 if gain_pts[b] < 10]
s1["oracle_gain_rel_below_10"] = [b for b in BENCH2 if gain_rel[b] < 10]
s1["oracle_tokens_range"] = [min(T2_ORACLE_TOK), max(T2_ORACLE_TOK)]
# 영상 4.3절: 720 또는 180이 2880보다 높은 벤치마크 수
better = []
for j, nm in enumerate(T3_NAMES):
    if max(T3[1][j], T3[2][j]) > T3[0][j]:
        better.append(nm)
s1["video_720_or_180_beats_2880"] = better
s1["video_M3_2880_minus_LLaVA_NeXT"] = {nm: r2(T3[0][j] - T3_BASE[j]) for j, nm in enumerate(T3_NAMES)}
s1["video_9_vs_2880_diff"] = {nm: r2(T3[3][j] - T3[0][j]) for j, nm in enumerate(T3_NAMES)}
R["S1"] = s1

# ---------------------------------------------------------------------------
# S2 단조성
# ---------------------------------------------------------------------------
def mono(series, n, scales):
    """series: 큰 토큰 -> 작은 토큰 순 정확도. 인접 쌍마다 (세밀->굵게) 변화."""
    rows = []
    for i in range(len(series) - 1):
        a, b = series[i], series[i + 1]
        zu, zb = zpair(a, b, n)
        rows.append({"from": scales[i], "to": scales[i + 1], "drop": r2(a - b), "violation": b > a, "z_unp": r2(zu), "z_best": r2(zb)})
    return rows


s2 = {"T1": {}, "T2_M3": {}, "T2_SS": {}, "T3": {}}
for b, s in T1.items():
    s2["T1"][b] = mono(s, NQ[b], SC)
for j, b in enumerate(BENCH2):
    s2["T2_M3"][b] = mono(col(T2_M3, j), NQ[b], SC)
    s2["T2_SS"][b] = mono(col(T2_SS, j), NQ[b], SC)
for j, nm in enumerate(T3_NAMES):
    s2["T3"][nm] = mono(col(T3, j), NQ[nm], VSC)


def summarize(group):
    tot = vio = vio_u = vio_b = 0
    maxv = 0.0
    for b, rows in group.items():
        for r in rows:
            tot += 1
            if r["violation"]:
                vio += 1
                maxv = max(maxv, -r["drop"])
                if r["z_unp"] > 1.96:
                    vio_u += 1
                if r["z_best"] > 1.96:
                    vio_b += 1
    nonmono = [b for b, rows in group.items() if any(r["violation"] for r in rows)]
    return {"pairs": tot, "violations": vio, "viol_z_unp_gt_1.96": vio_u, "viol_z_best_gt_1.96": vio_b, "max_violation_pts": r2(maxv), "nonmonotone_benchmarks": nonmono}


s2["summary"] = {k: summarize(s2[k]) for k in ["T1", "T2_M3", "T2_SS", "T3"]}
# 가장 큰 정확도가 어느 토큰 수에서 나오나(M3, SS)
s2["argmax_scale"] = {
    "T2_M3": {b: SC[max(range(5), key=lambda i: col(T2_M3, j)[i])] for j, b in enumerate(BENCH2)},
    "T2_SS": {b: SC[max(range(5), key=lambda i: col(T2_SS, j)[i])] for j, b in enumerate(BENCH2)},
}
# MMBench의 최대값(144)과 576의 차이
s2["MMBench_M3_144_vs_576"] = zr(69.50, 67.96, NQ["MMBench"])
s2["MMBench_M3_144_vs_576_n4377_sensitivity"] = zr(69.50, 67.96, NQ_ALT["MMBench"])
R["S2"] = s2

# ---------------------------------------------------------------------------
# S3 M3 대 SS
# ---------------------------------------------------------------------------
s3 = {"cells": {}, "negative_cells": [], "sig_neg_unp": [], "sig_pos_unp": [], "sig_pos_best": [], "sig_neg_best": []}
diffs = {s: [] for s in SC}
for i, sc in enumerate(SC):
    for j, b in enumerate(BENCH2):
        m, ss = T2_M3[i][j], T2_SS[i][j]
        z = zr(m, ss, NQ[b])
        s3["cells"][f"{b}@{sc}"] = z
        diffs[sc].append(m - ss)
        if z["d"] < 0:
            s3["negative_cells"].append(f"{b}@{sc}")
            if z["z_unp"] > 1.96:
                s3["sig_neg_unp"].append(f"{b}@{sc}")
            if z["z_best"] > 1.96:
                s3["sig_neg_best"].append(f"{b}@{sc}")
        else:
            if z["z_unp"] > 1.96:
                s3["sig_pos_unp"].append(f"{b}@{sc}")
            if z["z_best"] > 1.96:
                s3["sig_pos_best"].append(f"{b}@{sc}")
s3["n_negative"] = len(s3["negative_cells"])
s3["n_cells"] = 40
# 부호 검정(양쪽, 확률 1/2): 음수 칸 수
k = s3["n_negative"]
n_c = 40
pk = sum(math.comb(n_c, i) for i in range(0, k + 1)) / 2 ** n_c
s3["sign_test_P(neg<=k)"] = round(pk, 4)
s3["macro_mean_diff_by_scale"] = {str(sc): r2(sum(v) / len(v)) for sc, v in diffs.items()}
# 매크로 평균의 표준오차(벤치마크 독립 가정, 문항 기준 SE 합성): 독립 상한과 최선 하한
macro = {}
for i, sc in enumerate(SC):
    var_u = sum(se_unp(T2_M3[i][j], T2_SS[i][j], NQ[b]) ** 2 for j, b in enumerate(BENCH2)) / 64
    var_b = sum(se_best(T2_M3[i][j], T2_SS[i][j], NQ[b]) ** 2 for j, b in enumerate(BENCH2)) / 64
    mean = sum(diffs[sc]) / 8
    macro[str(sc)] = {"mean": r2(mean), "se_unp": r2(math.sqrt(var_u)), "se_best": r2(math.sqrt(var_b)), "z_unp": r2(mean / math.sqrt(var_u))}
s3["macro_with_se"] = macro
# 벤치마크별 5개 토큰 수 평균 차이
s3["by_benchmark_mean_diff"] = {b: r2(sum(T2_M3[i][j] - T2_SS[i][j] for i in range(5)) / 5) for j, b in enumerate(BENCH2)}
s3["DocVQA_all_five_negative"] = all(T2_M3[i][BENCH2.index("DocVQA")] < T2_SS[i][BENCH2.index("DocVQA")] for i in range(5))
# 576 열의 M3-SS 표준편차(같은 토큰 수, 같은 구조의 두 모델이 벤치마크마다 얼마나 갈리나)
d576 = diffs[576]
mu = sum(d576) / 8
s3["sd_of_M3_minus_SS_at_576"] = r2(math.sqrt(sum((x - mu) ** 2 for x in d576) / 7))
allcells = [x for v in diffs.values() for x in v]
mu2 = sum(allcells) / 40
s3["sd_of_all_40_diffs"] = r2(math.sqrt(sum((x - mu2) ** 2 for x in allcells) / 39))
# 논문 문구 "M3 is at least as good as SS": 칸별로 -1.0 이하인 칸
s3["cells_below_minus_1pt"] = [f"{b}@{sc}" for i, sc in enumerate(SC) for j, b in enumerate(BENCH2) if T2_M3[i][j] - T2_SS[i][j] <= -1.0]
s3["cells_above_plus_1pt"] = [f"{b}@{sc}" for i, sc in enumerate(SC) for j, b in enumerate(BENCH2) if T2_M3[i][j] - T2_SS[i][j] >= 1.0]
R["S3"] = s3

# ---------------------------------------------------------------------------
# S4 "~9 토큰" 주장
# ---------------------------------------------------------------------------
s4 = {"T1_9_vs_576": {}, "T2_M3_9_vs_576": {}, "T2_M3_36_vs_576": {}, "T3_45_vs_2880": {}}
for b, s in T1.items():
    s4["T1_9_vs_576"][b] = zr(s[3], s[0], NQ[b])
for j, b in enumerate(BENCH2):
    s4["T2_M3_9_vs_576"][b] = zr(T2_M3[3][j], T2_M3[0][j], NQ[b])
    s4["T2_M3_36_vs_576"][b] = zr(T2_M3[2][j], T2_M3[0][j], NQ[b])
for j, nm in enumerate(T3_NAMES):
    s4["T3_45_vs_2880"][nm] = zr(T3[3][j], T3[0][j], NQ[nm])
# 구별 가능한(독립 상한 z>1.96) 하락이 있는 벤치마크
s4["T1_9_sig_drop_unp"] = [b for b, v in s4["T1_9_vs_576"].items() if v["d"] < 0 and v["z_unp"] > 1.96]
s4["T2_9_sig_drop_unp"] = [b for b, v in s4["T2_M3_9_vs_576"].items() if v["d"] < 0 and v["z_unp"] > 1.96]
s4["T3_45_sig_drop_unp"] = [b for b, v in s4["T3_45_vs_2880"].items() if v["d"] < 0 and v["z_unp"] > 1.96]
# LLaVA-1.5-M3 576 대 LLaVA-1.5-7B (표 1 기준선)
s4["T1_M3576_vs_LLaVA15"] = {b: zr(T1[b][0], T1_BASE[b], NQ[b]) for b in T1}
R["S4"] = s4

# ---------------------------------------------------------------------------
# S5 오라클
# ---------------------------------------------------------------------------
s5 = {"bench": {}}
for j, b in enumerate(BENCH2):
    a = [x / 100 for x in col(T2_M3, j)[::-1]]  # 토큰 1,9,36,144,576 순
    tokens = [1, 9, 36, 144, 576]
    O = T2_ORACLE_PERF[j] / 100
    T = T2_ORACLE_TOK[j]
    # 유니언 경계: U_k는 앞 k개 스케일 중 하나라도 맞춘 비율. max(a) <= U_k <= min(O, 누적합)
    Umax = []  # 가장 이른 성장(토큰 최소)
    Umin = []  # 가장 늦은 성장(토큰 최대)
    for k in range(5):
        Umax.append(min(O, sum(a[: k + 1])))
        Umin.append(max(a[: k + 1]))
    Umin[-1] = O
    Umax[-1] = O

    def tok(U):
        prev = 0.0
        t = 0.0
        for k in range(5):
            t += tokens[k] * (U[k] - prev)
            prev = U[k]
        return t

    Tlo, Thi = tok(Umax), tok(Umin)
    fail = 1 - O
    s5["bench"][b] = {
        "max_single_scale": r2(100 * max(a)), "oracle": r2(100 * O), "oracle_minus_max_single": r2(100 * (O - max(a))),
        "union_upper_sum_of_acc": r2(100 * min(1.0, sum(a))),
        "T_correct_only_range": [r2(Tlo), r2(Thi)], "T_reported": T,
        "T_in_range_if_failures_cost_1": bool(Tlo + fail * 1 - 0.01 <= T <= Thi + fail * 1 + 0.01),
        "T_in_range_if_failures_excluded": bool(Tlo - 0.01 <= T <= Thi + 0.01),
        "failure_share_pct": r2(100 * fail),
        "extra_tokens_if_failures_cost_576": r2(fail * 576),
    }
# 우연 유니언: k개 선택지에서 독립 무작위 추측 다섯 번의 유니언
s5["chance_union_5"] = {str(k): r2(100 * (1 - (1 - 1 / k) ** 5)) for k in (2, 3, 4, 5)}
# 여섯 벤치마크 부분집합: 서론 "평균 8.9 토큰, 8%p 개선"에 맞는 조합
combos = []
for sub in itertools.combinations(range(8), 6):
    mt = sum(T2_ORACLE_TOK[j] for j in sub) / 6
    g_m3 = sum(T2_ORACLE_PERF[j] - T2_M3[0][j] for j in sub) / 6
    g_ss = sum(T2_ORACLE_PERF[j] - T2_SS[0][j] for j in sub) / 6
    combos.append(([BENCH2[j] for j in sub], r2(mt), r2(g_m3), r2(g_ss)))
s5["six_subset_with_mean_tokens_8_to_10"] = [c for c in combos if 8.0 <= c[1] <= 10.0]
s5["six_subset_with_gain_7.5_to_8.5_vs_M3"] = [c for c in combos if 7.5 <= c[2] <= 8.5]
s5["mean_tokens_all8"] = r2(sum(T2_ORACLE_TOK) / 8)
s5["mean_gain_all8_vs_M3_576"] = r2(sum(gain_pts.values()) / 8)
s5["mean_gain_all8_vs_SS_576"] = r2(sum(gain_pts_ss.values()) / 8)
# 서론의 "six common benchmarks used in LLaVA-NeXT" 후보: 본문 표 2의 8개 중 TextVQA, AI2D, ChartQA, DocVQA, MMBench, POPE 등
six_ll = ["TextVQA", "AI2D", "ChartQA", "DocVQA", "MMBench", "POPE"]
idx = [BENCH2.index(b) for b in six_ll]
s5["six_first_listed"] = {"mean_tokens": r2(sum(T2_ORACLE_TOK[j] for j in idx) / 6), "gain_vs_M3": r2(sum(T2_ORACLE_PERF[j] - T2_M3[0][j] for j in idx) / 6)}
R["S5"] = s5

# ---------------------------------------------------------------------------
# S6 문항 수 복원
# ---------------------------------------------------------------------------
def find_n(values, dec, lo, hi):
    tol = 0.5 * 10 ** (-dec) + 1e-9
    ok = []
    for n in range(lo, hi + 1):
        good = True
        for v in values:
            k = round(v * n / 100)
            if abs(100 * k / n - v) > tol:
                good = False
                break
        if good:
            ok.append(n)
    return ok


mm_vals = set(T4["M3"] + T4["avgpool"] + T4["spatial"] + T4["sequential"] + T6["MMBench"]["seq"] + T6["MMBench"]["spatial"] + T7["MMBench"][1] + col(T2_SS, BENCH2.index("MMBench")) + col(T2_M3, BENCH2.index("MMBench")))
s6 = {"MMBench_values_n": len(mm_vals)}
ok = find_n(sorted(mm_vals), 2, 500, 9999)
s6["MMBench_n_candidates_500_9999"] = ok[:40]
s6["MMBench_n_count_in_range"] = len(ok)
s6["MMMU_900_ok_1decimal"] = all(abs(100 * round(v * 9) / 900 - v) <= 0.05 + 1e-9 for v in col(T2_M3, 7) + col(T2_SS, 7))
s6["ScienceQA_2017_ok"] = 2017 in find_n(sorted(set(col(T2_M3, 6) + col(T2_SS, 6) + [72.22])), 2, 1000, 6000)
s6["MMBench_4377_ok"] = 4377 in ok
s6["MMBench_1164_ok"] = 1164 in ok
# 우연히 맞을 확률의 참고: 값 하나가 임의의 n에서 k/n 격자에 걸릴 확률 ~ n*0.01/100 ... 큰 n에서는 모두 통과
# 임의의 n(1000-9999)이 이 55개 값을 모두 통과할 확률의 대략: 격자 간격 100/n 가 0.01보다 작으면 항상 통과
s6["note_gridspacing_at_4377"] = r2(100 / 4377)
for b, n0, vals, dec in [
    ("AI2D", 3088, [66.71, 68.07, 67.36, 66.77, 64.57, 64.83, 65.77, 65.90, 65.06, 63.76, 67.75, 63.92, 63.73, 62.89, 62.05, 60.59, 65.61, 64.90, 64.51, 63.70, 63.21, 64.96, 64.02, 63.92, 63.08, 62.40, 63.67, 63.02, 61.53, 65.06, 65.32, 64.83, 65.84, 65.77, 66.68, 65.38, 63.37], 2),
    ("ChartQA", 2500, col(T2_M3, 2) + col(T2_SS, 2) + [58.84], 2),
    ("ScienceQA", 4241, col(T2_M3, 6) + col(T2_SS, 6) + [72.22], 2),
]:
    okb = find_n(sorted(set(vals)), dec, 1000, 6000)
    s6[b] = {"assumed_n": n0, "assumed_n_ok": n0 in okb, "n_candidates_1000_6000": okb[:15], "count": len(okb)}
R["S6"] = s6

# ---------------------------------------------------------------------------
# S7 효율 산술
# ---------------------------------------------------------------------------
s7 = {}
N_LLM = 6.738e9  # LLaMA-7B 계열(Vicuna v1.5 7B) 파라미터 수
N_CLIP = 303.18e6  # CLIP ViT-L/14-336 비전 타워(이 저장소 llava/ 분석에서 확인한 값)
rows = []
for v, (fl, ms, mem, act) in T9.items():
    T = v + 30
    f = 2 * N_LLM * T / 1e12
    rows.append({"vis": v, "tokens_with_text": T, "flops_2NT_TFLOP": r2(f), "table_flops_TB": fl, "ratio": r2(fl / f), "implied_TFLOPS": r2(fl / (ms / 1000)), "table_ms": ms})
s7["T9_rows"] = rows
s7["T9_weights_GB_fp16"] = r2(N_LLM * 2 / 1e9)
s7["T9_mem_minus_weights_GB"] = {str(v): r2(mem - N_LLM * 2 / 1e9) for v, (fl, ms, mem, act) in T9.items()}
s7["T9_speedup_vs_576"] = {str(v): r2(T9[576][1] / T9[v][1]) for v in T9}
s7["T9_flops_ratio_vs_576"] = {str(v): r2(T9[576][0] / T9[v][0]) for v in T9}
# 롤라인 무릎: 가중치 읽기 시간 = 계산 시간이 되는 토큰 수 T* = peak_flops / bandwidth (fp16, 2N FLOP 대 2N 바이트)
hw = {"V100(125T,900G)": (125e12, 900e9), "A100-80G(312T,2039G)": (312e12, 2039e9), "H100-SXM(989T,3350G)": (989e12, 3350e9)}
s7["knee_tokens_incl_text"] = {k: round(p / b) for k, (p, b) in hw.items()}
s7["knee_visual_tokens_if_text_30"] = {k: round(p / b) - 30 for k, (p, b) in hw.items()}
s7["V100_weight_read_ms"] = r2(N_LLM * 2 / 900e9 * 1000)
s7["V100_compute_ms_576"] = r2(2 * N_LLM * 606 / 125e12 * 1000)
# 비전 인코더는 M3가 줄이지 못함: CLIP ViT-L/14-336 FLOPs 대 LLM prefill FLOPs
clip_f = 2 * N_CLIP * 577 + 24 * 4 * 577 ** 2 * 1024  # 선형 + 자기 어텐션 근사
proj_f = 2 * (1024 * 4096 + 4096 * 4096) * 576
s7["CLIP_encoder_TFLOP"] = r2(clip_f / 1e12)
s7["MLP_projector_TFLOP"] = r2(proj_f / 1e12)
s7["endtoend_TFLOP"] = {str(v): r2((clip_f + proj_f) / 1e12 + 2 * N_LLM * (v + 30) / 1e12) for v in T9}
s7["endtoend_ratio_576_over_1"] = r2(s7["endtoend_TFLOP"]["576"] / s7["endtoend_TFLOP"]["1"])
# 학습 계산량: 코드는 스케일마다 전체 순전파(비전 인코더 포함)를 한 번씩 실행하고 손실을 1/5로 평균
tok_scales = [1, 9, 36, 144, 576]
tr = {}
for t in (50, 150, 300, 500):
    m3 = sum(s + t for s in tok_scales)
    ss1 = 576 + t
    tr[str(t)] = {"M3_per_sample_LLM_tokens": m3, "SS576_per_sample": ss1, "ratio_M3_over_one_SS576": r2(m3 / ss1), "five_SS_total": m3, "ratio_M3_over_five_SS": 1.0}
s7["train_llm_tokens_per_sample"] = tr
s7["train_visual_tokens_ratio_vs_576"] = r2(sum(tok_scales) / 576)
# 비디오와 격자 토큰 산술
s7["video_tokens"] = {"5x576": 5 * 576, "5x144": 5 * 144, "5x36": 5 * 36, "5x9": 5 * 9, "5x1": 5 * 1}
s7["grid_tokens"] = {"2x2_base+4_144": 5 * 144, "3x3_base+9_144": 10 * 144, "2x2_base+4_576": 5 * 576}
s7["tokens_3x3_vs_2x2_576_ratio"] = r2(1440 / 2880)
# 서론의 "2880 프레임 x 1 토큰 또는 5 프레임 x 576 토큰"
s7["intro_2880_vs_5x576"] = [2880 * 1, 5 * 576]
# 풀링 항등: 2x2 풀링 세 번의 합성 = 8x8 평균? 격자 24 -> 12 -> 6 -> 3, 3x3 풀링 -> 1 (직접 풀링과 같은지 대수적으로)
s7["pool_chain_blocks"] = {"24->12->6->3->1": [2, 2, 2, 3], "product": 2 * 2 * 2 * 3, "direct_24_to_3_block": 24 // 3, "direct_24_to_1_block": 24}
s7["pool_chain_equals_direct"] = (2 * 2 * 2 == 24 // 3) and (2 * 2 * 2 * 3 == 24)
R["S7"] = s7

# ---------------------------------------------------------------------------
# S8 절제 표
# ---------------------------------------------------------------------------
s8 = {}
# 표 7: LLM 동결 하락
s8["T7_freeze_drop"] = {b: [zr(w[i], wo[i], NQ[b]) for i in range(5)] for b, (w, wo) in T7.items()}
s8["T7_drop_range"] = {b: [r2(min(w[i] - wo[i] for i in range(5))), r2(max(w[i] - wo[i] for i in range(5)))] for b, (w, wo) in T7.items()}
# 표 6: 평균 풀링 대 순차/공간 (같은 M3 학습)
s8["T6_avg_minus_best_alt"] = {b: [r2(T6[b]["avg"][i] - max(T6[b]["seq"][i], T6[b]["spatial"][i])) for i in range(5)] for b in T6}
s8["T6_avg_minus_best_alt_z_best"] = {b: [r2(zpair(T6[b]["avg"][i], max(T6[b]["seq"][i], T6[b]["spatial"][i]), NQ[b])[1]) for i in range(5)] for b in T6}
s8["T6_avg_minus_best_alt_z_unp"] = {b: [r2(zpair(T6[b]["avg"][i], max(T6[b]["seq"][i], T6[b]["spatial"][i]), NQ[b])[0]) for i in range(5)] for b in T6}
# 표 8: init, 평균 손실
t8 = {}
for b, d in T8.items():
    t8[b] = {
        "avg_minus_random_given_init": [zr(d["init_avg"][i], d["init_random"][i], NQ[b]) for i in range(5)],
        "init_minus_scratch_given_avg": [zr(d["init_avg"][i], d["scratch_avg"][i], NQ[b]) for i in range(5)],
    }
s8["T8"] = t8
# 표 4: M3 대 추론 시 휴리스틱
s8["T4_M3_minus_best_heuristic"] = [r2(T4["M3"][i] - max(T4["avgpool"][i], T4["spatial"][i], T4["sequential"][i])) for i in range(5)]
# 표 4와 표 2의 SS 대비 (훈련 없는 방식 대신 SS가 공정한 비교)
s8["T4_M3_minus_SS_MMBench"] = [zr(T4["M3"][i], T2_SS[i][BENCH2.index("MMBench")], NQ["MMBench"]) for i in range(5)]
R["S8"] = s8

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print("wrote", OUT)
