"""When Sinks Help or Hurt (arXiv:2604.03316) 공개 결과 파일 재계산.

입력은 저자가 공개한 집계 CSV(released_data/, Apache-2.0)와 논문 인쇄 표의 상수뿐이다.
모델 호출, 추론, 학습, 합성 시뮬레이션은 없다. 모든 값은 CSV의 결정적 산술이다.

하는 일
  1. 표 1(학습 게이트·오라클), 표 S3(복구율)을 CSV에서 다시 만든다.
  2. MMStar 기준선 집계 불일치(셀 micro, 기준선 macro)의 크기를 마지막 층(L28-31)에서 추정한다.
  3. 표본 수를 격자 간격에서 역산하고, 쌍비교 표준오차와 유의 임계(순증가 문항 수)를 낸다.
  4. 통제 비교: 같은 층에서 입력과 무관한 상수 게이트(s=0.5, 최적 상수)와 학습 게이트를 비교한다.
  5. 선택 편향 바닥: 효과가 거의 없는 마지막 층에서 '11개 중 최대'가 얼마나 올라가는지.
  6. 3그룹 오라클의 추가 이득(0.195 %p)을 탐색 격자 크기가 커진 효과와 비교한다.
  7. CLEVR 탐침: V-sink, L-sink, 전체 일반 토큰, 5토큰 부분표본을 층별로 비교한다.
  8. 광범위 최적(상위 1·2위 차이) 인용값 73%, 42%를 다시 센다.
실행(저장소 루트): OMP_NUM_THREADS=1 tools/memguard.sh 1024 python3 -I lvlm_attention_sinks/analysis/recompute.py
출력: lvlm_attention_sinks/analysis/recompute_results.json
"""
import csv
import json
import math
import os
import statistics as st
from collections import defaultdict

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "released_data")
MM = ["CP", "FG", "IR", "LR", "Math", "ST"]
CV = ["Count", "Relation", "Depth", "Distance"]
LONG = {"coarse perception": "CP", "fine-grained perception": "FG", "instance reasoning": "IR",
        "logical reasoning": "LR", "math": "Math", "science & technology": "ST",
        "Count [2D]": "Count", "Relation [2D]": "Relation", "Depth [3D]": "Depth", "Distance [3D]": "Distance"}
GATES = [round(i / 10, 1) for i in range(11)]
OUT = {}


def rd(name, bom=False):
    with open(os.path.join(DATA, name), encoding="utf-8-sig" if bom else "utf-8") as f:
        return list(csv.DictReader(f))


grid = {}  # (sub, layer, s) -> delta
base = {}
acc = {}
for r in rd("llava15_oracle_grid.csv"):
    k = (r["subtask"], int(r["layer"]), float(r["s_vit"]))
    grid[k] = float(r["delta_acc"])
    acc[k] = float(r["accuracy"])
    base[r["subtask"]] = float(r["baseline_acc"])
learned = {(r["subtask"], int(r["layer"])): float(r["delta_acc"]) for r in rd("llava15_learned_gate_delta.csv")}

# ---------------------------------------------------------------- 표본 수 역산
# 정확도 격자 간격 = 100/n. 인접 값의 최소 양의 차이로 n을 구한다.
n_item = {}
for s in MM + CV:
    vals = sorted({round(v, 4) for (sub, _, _), v in acc.items() if sub == s})
    diffs = [b - a for a, b in zip(vals, vals[1:]) if b - a > 1e-6]
    step = min(diffs)
    n_item[s] = round(100 / step)
OUT["n_from_grid_step"] = n_item
# 공개 규모(HF datasets-server 크기 조회, 2026-12-21): MMStar 1500(6x250), CV-Bench 2638(2D 1438, 3D 1200)
OUT["n_public_benchmark"] = {"MMStar": 1500, "CVBench": 2638}

# ---------------------------------------------------------------- 1. 표 1 재계산
T1 = {  # 층: (오라클 MMStar, 오라클 CVB, 오라클 n>=0, 학습 MMStar, 학습 CVB, 학습 n>=0)
    3: (3.19, 2.76, 9, 0.34, 1.67, 8), 7: (2.26, 2.66, 9, 1.00, 0.49, 8), 10: (2.13, 3.98, 7, 0.72, 2.14, 8),
    13: (1.06, 0.99, 7, -0.24, 0.33, 6), 19: (0.39, 2.60, 8, 0.76, 0.50, 10), 23: (-0.14, 1.06, 7, 0.34, 0.19, 9),
    24: (-0.54, 0.32, 5, 0.27, -0.02, 7), 30: (-0.07, 0.88, 8, 0.47, 0.10, 8)}


def lmean(layer):
    return (st.mean(learned[(s, layer)] for s in MM), st.mean(learned[(s, layer)] for s in CV),
            sum(learned[(s, layer)] >= 0 for s in MM + CV))


def omean(layer):
    om = {s: max(grid[(s, layer, g)] for g in GATES) for s in MM + CV}
    return (st.mean(om[s] for s in MM), st.mean(om[s] for s in CV), sum(v >= 0 for v in om.values()))


t1 = {}
mism = 0
for L, row in T1.items():
    o, l = omean(L), lmean(L)
    t1[L] = {"paper": row, "recomputed_oracle": [round(x, 2) for x in o], "recomputed_learned": [round(x, 2) for x in l]}
    for a, b in zip(row[:2] + row[3:5], [o[0], o[1], l[0], l[1]]):
        mism += abs(a - b) > 0.011
    mism += (row[2] != o[2]) + (row[5] != l[2])
OUT["table1"] = t1
OUT["table1_mismatch_cells_of_48"] = mism

# 표 S3 복구율 (L2 제외, 학습 최고층은 논문이 적은 층)
S3 = {"FG": (6.49, "L4", 2.37, "L4"), "IR": (5.94, "L10", 2.15, "L6"), "LR": (7.07, "L4", 2.32, "L7"),
      "Math": (3.11, "L19", 2.26, "L7"), "ST": (12.02, "L6", 5.66, "L10"), "Count": (3.93, "L8", 2.54, "L10"),
      "Depth": (6.17, "L19", 4.33, "L10"), "Distance": (5.50, "L6", 3.83, "L3"), "Relation": (3.85, "L4", 2.46, "L9")}
s3 = {}
for s, (o, ol, l, ll) in S3.items():
    layers = [x for x in range(32) if x != 2]
    ob = max(max(grid[(s, x, g)] for g in GATES) for x in layers)
    lb = max(learned[(s, x)] for x in layers)
    s3[s] = {"paper_oracle": o, "csv_oracle": round(ob, 2), "paper_learned": l, "csv_learned": round(lb, 2),
             "paper_recovery_pct": round(100 * l / o, 1), "csv_recovery_pct": round(100 * lb / ob, 1)}
OUT["table_S3"] = s3

# ---------------------------------------------------------------- 2. MMStar 기준선 불일치 크기
late = [28, 29, 30, 31]
off = {}
for s in MM + CV:
    v = [grid[(s, L, g)] for L in late for g in GATES]
    q1, q3 = st.quantiles(v, n=4)[0], st.quantiles(v, n=4)[2]
    l31 = [grid[(s, 31, g)] for g in GATES]
    off[s] = {"median_L28_31": round(st.median(v), 2), "IQR": [round(q1, 2), round(q3, 2)],
              "L31_range_over_11_gates": [round(min(l31), 2), round(max(l31), 2)],
              "learned_L31": learned[(s, 31)]}
OUT["offset_diagnostic"] = off
OUT["cp_all_cells"] = {"n_cells": 352, "n_positive": sum(grid[("CP", L, g)] > 0 for L in range(32) for g in GATES),
                       "max_delta": max(grid[("CP", L, g)] for L in range(32) for g in GATES),
                       "median_delta": st.median(grid[("CP", L, g)] for L in range(32) for g in GATES)}
# 오프셋 보정 후(추정): 각 MMStar 하위과제에서 L28-31 중앙값을 빼고 층별 최대를 다시 본다
corr = {}
for s in MM:
    o = off[s]["median_L28_31"]
    best = max((grid[(s, L, g)] - o, L, g) for L in range(32) for g in GATES)
    corr[s] = {"paper_oracle_best": round(max(grid[(s, L, g)] for L in range(32) for g in GATES), 2),
               "offset": o, "corrected_best": round(best[0], 2), "layer": best[1], "gate": best[2]}
OUT["offset_corrected_best"] = corr
mm_off = st.mean(off[s]["median_L28_31"] for s in MM)
OUT["mmstar_mean_offset"] = round(mm_off, 2)

# ---------------------------------------------------------------- 3. 쌍비교 표준오차와 임계
def paired_se_pp(n, d):  # 불일치 비율 d(두 모델 사이에서 정답이 달라지는 문항 비율), 순증가의 표준오차(%p)
    return 100 * math.sqrt(d / n)


se = {}
for d in (0.02, 0.05, 0.10, 0.15):
    mm_se = 100 * math.sqrt(sum(d / n_item[s] for s in MM)) / 6
    cv_se = 100 * math.sqrt(sum(d / n_item[s] for s in CV)) / 4
    se[str(d)] = {"MMStar_macro6": round(mm_se, 2), "CVBench_macro4": round(cv_se, 2),
                  "MMStar_L10_z": round(0.72 / mm_se, 2), "CVBench_L10_z": round(2.14 / cv_se, 2),
                  "FG_n250": round(paired_se_pp(n_item["FG"], d), 2)}
OUT["paired_se_by_discordance"] = se
# +0.72 %p (MMStar 6x250 균등 가중) = 순증가 문항 수 10.8, McNemar 근사에서 p<0.05가 되려면 b+c <= 순증가^2/3.84
net = 0.72 / 100 * 1500
OUT["mmstar_L10_net_questions"] = round(net, 1)
OUT["mmstar_L10_max_discordant_for_p05"] = round(net ** 2 / 3.8416, 1)

# 단일 층 선택 편향: 32층 중 최대 기대값 (iid 가정, 결정적 분위수 근사)
exp_max32 = stats.norm.ppf(1 - 1 / 32 * 0.5)  # 중앙값 근사에 가까운 Blom형 값
OUT["expected_max_of_32_sigma"] = round(float(exp_max32), 2)

# ---------------------------------------------------------------- 학습 게이트 층 분포 (표 1은 층을 시험 자료로 고름)
lm = [lmean(L) for L in range(32)]
OUT["learned_per_layer"] = {
    "MMStar_mean": round(st.mean(x[0] for x in lm), 3), "MMStar_sd_over_layers": round(st.pstdev(x[0] for x in lm), 3),
    "MMStar_n_positive_layers": sum(x[0] > 0 for x in lm),
    "CVBench_mean": round(st.mean(x[1] for x in lm), 3), "CVBench_sd_over_layers": round(st.pstdev(x[1] for x in lm), 3),
    "CVBench_n_positive_layers": sum(x[1] > 0 for x in lm),
    "MMStar_layers_3_19_mean": round(st.mean(lm[L][0] for L in range(3, 20)), 3),
    "CVBench_layers_3_19_mean": round(st.mean(lm[L][1] for L in range(3, 20)), 3),
    "MMStar_max": [round(max(x[0] for x in lm), 2), max(range(32), key=lambda L: lm[L][0])],
    "CVBench_max": [round(max(x[1] for x in lm), 2), max(range(32), key=lambda L: lm[L][1])],
    "L2": [round(lm[2][0], 2), round(lm[2][1], 2)],
}
OUT["learned_per_layer_values"] = {L: [round(lm[L][0], 2), round(lm[L][1], 2)] for L in range(32)}

# ---------------------------------------------------------------- 4. 상수 게이트 통제 (CVBench는 집계 불일치 없음)
ctrl = {}
for L in range(32):
    cv05 = st.mean(grid[(s, L, 0.5)] for s in CV)
    best_const = max((st.mean(grid[(s, L, g)] for s in CV), g) for g in GATES)
    oracle_task = st.mean(max(grid[(s, L, g)] for g in GATES) for s in CV)
    ctrl[L] = {"learned": round(lm[L][1], 2), "const_s0.5": round(cv05, 2),
               "best_const": round(best_const[0], 2), "best_const_s": best_const[1], "oracle_per_task": round(oracle_task, 2)}
OUT["cvbench_control_by_layer"] = ctrl
OUT["cvbench_control_summary"] = {
    "L10": ctrl[10], "L3": ctrl[3], "L19": ctrl[19], "L2": ctrl[2],
    "layers_learned_gt_best_const": [L for L in range(32) if ctrl[L]["learned"] > ctrl[L]["best_const"]],
    "layers_learned_gt_const05": [L for L in range(32) if ctrl[L]["learned"] > ctrl[L]["const_s0.5"]],
    "mean_over_layers_3_19": {k: round(st.mean(ctrl[L][k] for L in range(3, 20)), 2)
                              for k in ("learned", "const_s0.5", "best_const", "oracle_per_task")},
}
# 과제별 부호: 층 L10에서 상수 s=0.5와 학습 게이트의 과제별 값
OUT["L10_by_subtask"] = {s: {"learned": learned[(s, 10)], "const_s0.5": round(grid[(s, 10, 0.5)], 2),
                             "oracle": round(max(grid[(s, 10, g)] for g in GATES), 2)} for s in MM + CV}
OUT["L2_by_subtask"] = {s: {"learned": learned[(s, 2)], "const_s0.5": round(grid[(s, 2, 0.5)], 2)} for s in MM + CV}

# ---------------------------------------------------------------- 5. 선택 편향 바닥
floor = {}
for s in MM + CV:
    ex = []
    for L in late:
        v = [grid[(s, L, g)] for g in GATES]
        ex.append(max(v) - st.median(v))
    floor[s] = {"n": n_item[s], "mean_max_minus_median_L28_31": round(st.mean(ex), 2),
                "one_question_pp": round(100 / n_item[s], 2)}
OUT["selection_floor_late_layers"] = floor
# 전체 층 격자에서 층 평균 '11개 중 최대 - 중앙값'
spread = {s: round(st.mean(max(grid[(s, L, g)] for g in GATES) - st.median(grid[(s, L, g)] for g in GATES)
                           for L in range(32)), 2) for s in MM + CV}
OUT["max_minus_median_all_layers"] = spread

# ---------------------------------------------------------------- 8. 광범위 최적
gaps = []
for s in MM + CV:
    for L in range(32):
        v = sorted((grid[(s, L, g)] for g in GATES), reverse=True)
        gaps.append(v[0] - v[1])
OUT["broad_optimum"] = {"n": len(gaps), "frac_lt_0.5": round(sum(g < 0.5 for g in gaps) / len(gaps), 3),
                        "frac_lt_0.2": round(sum(g < 0.2 for g in gaps) / len(gaps), 3),
                        "paper": [0.73, 0.42]}
# 마지막 층 주변(L28-31, 거의 평탄)에서 같은 통계: 평탄한 지형이면 '상위 1·2위 차이가 작다'는 것이 자명함
g_late = []
for s in MM + CV:
    for L in late:
        v = sorted((grid[(s, L, g)] for g in GATES), reverse=True)
        g_late.append(v[0] - v[1])
OUT["broad_optimum_late_layers"] = {"frac_lt_0.5": round(sum(g < 0.5 for g in g_late) / len(g_late), 3),
                                    "frac_lt_0.2": round(sum(g < 0.2 for g in g_late) / len(g_late), 3)}

# ---------------------------------------------------------------- 6. 3그룹 추가 이득과 탐색 격자
s2 = {(LONG[r["task_type"]], int(r["layer_range"].split("-")[0][1:])): float(r["top1_gain_acc"]) * 100
      for r in rd("llava15_oracle_summary_2group.csv", True)}
s3g = {(LONG[r["task_type"]], int(r["layer_range"].split("-")[0][1:])): float(r["top1_gain_acc"]) * 100
       for r in rd("llava15_oracle_summary_3group.csv", True)}
diff = [s3g[k] - s2[k] for k in s3g if k in s2 and k[0] != "CP"]
OUT["three_group"] = {"n_pairs": len(diff), "mean_extra_gain_pp": round(st.mean(diff), 3), "paper": 0.195,
                      "frac_extra_gt_0": round(sum(x > 1e-9 for x in diff) / len(diff), 3),
                      "grid_size_2group": 11, "grid_size_3group": 11 * 11}
# 선택 바닥과 비교: 같은 평탄 구간(L28-31)의 '11개 중 최대 - 11개 중앙값' 평균은 위 floor에 있음
OUT["three_group_vs_floor"] = {
    "mean_floor_late_layers_pp": round(st.mean(floor[s]["mean_max_minus_median_L28_31"] for s in MM[1:] + CV), 2)}

# ---------------------------------------------------------------- 7. CLEVR 탐침
pr = defaultdict(list)
for r in rd("clevr_probing_per_layer.csv"):
    if r["value"] != "":
        pr[(r["attribute"], r["group"], int(r["layer"]))].append(float(r["value"]))
probe = {}
for a in ("Count", "Size", "Color", "Shape"):
    rows = {}
    for g in ("vit", "llm", "ord", "ord_sub"):
        v = [st.mean(pr[(a, g, L)]) for L in range(32) if (a, g, L) in pr and (g != "llm" or L >= 2)]
        rows[g] = round(st.mean(v), 3)
    wins = {"vit_gt_ord_sub": sum(st.mean(pr[(a, "vit", L)]) > st.mean(pr[(a, "ord_sub", L)]) for L in range(32)),
            "vit_gt_ord_full": sum(st.mean(pr[(a, "vit", L)]) > st.mean(pr[(a, "ord", L)]) for L in range(32)),
            "llm_gt_ord_sub": sum(st.mean(pr[(a, "llm", L)]) > st.mean(pr[(a, "ord_sub", L)]) for L in range(2, 32)),
            "llm_gt_ord_full": sum(st.mean(pr[(a, "llm", L)]) > st.mean(pr[(a, "ord", L)]) for L in range(2, 32))}
    probe[a] = {"layer_mean": rows, "layers_won": wins,
                "L10": {g: round(st.mean(pr[(a, g, 10)]), 3) for g in ("vit", "llm", "ord", "ord_sub")},
                "ord_sub_seed_sd_L10": round(st.pstdev(pr[(a, "ord_sub", 10)]), 4),
                "ord_sub_seed_sd_mean_over_layers": round(st.mean(st.pstdev(pr[(a, "ord_sub", L)]) for L in range(32)), 4)}
OUT["probing"] = probe

# ---------------------------------------------------------------- 표 2·3·S4·S5 산술
OUT["arith"] = {
    "table2_single_sums_vs_stack": {
        "MMStar_sum_singles_L3_L7_L10_L19": round(0.34 + 1.00 + 0.72 + 0.76, 2), "MMStar_stack4": 0.74,
        "CVBench_sum_singles": round(1.67 + 0.49 + 2.14 + 0.50, 2), "CVBench_stack4": 2.47,
        "MMStar_stack5": 1.55, "CVBench_stack5": 3.08},
    "greedy_order_by_table1_sum": {L: round(T1[L][3] + T1[L][4], 2) for L in (3, 7, 10, 19)},
    "param_count": {"lsg_4096_64_2_with_bias": 4096 * 64 + 64 + 64 * 2 + 2, "layernorm": 2 * 4096,
                    "lsg_total": 4096 * 64 + 64 + 64 * 2 + 2 + 2 * 4096, "lora_r8_qkvo": 4 * 2 * 4096 * 8,
                    "five_layers": 5 * (4096 * 64 + 64 + 64 * 2 + 2 + 2 * 4096)},
    "table3_best_prior_vs_lsg_L10": {"MMStar": round(0.72 - 0.25, 2), "CVBench": round(2.14 - 0.75, 2)},
    "baseline_means": {
        "MMStar_6": round(st.mean(base[s] for s in MM), 2),
        "CVBench_macro4": round(st.mean(base[s] for s in CV), 2),
        "CVBench_micro": round(sum(base[s] * n_item[s] for s in CV) / sum(n_item[s] for s in CV), 2)},
}


# ---------------------------------------------------------------- 추가: 표 1 행 층의 선택 기준, 그림 5의 블록별 최고값, 층 분포
blocks = [range(4 * b, 4 * b + 4) for b in range(8)]
row_layers = {0: 3, 1: 7, 2: 10, 3: 13, 4: 19, 5: 23, 6: 24, 7: 30}
sel = {}
for b, rng in enumerate(blocks):
    by_learned = max(rng, key=lambda L: lm[L][0] + lm[L][1])
    by_oracle = max(rng, key=lambda L: omean(L)[0] + omean(L)[1])
    by_learned_cv = max(rng, key=lambda L: lm[L][1])
    sel[f"L{4*b}-{4*b+3}"] = {"table1_row": row_layers[b], "argmax_learned_sum": by_learned,
                              "argmax_oracle_sum": by_oracle, "argmax_learned_CVBench": by_learned_cv}
OUT["table1_row_layer_selection"] = sel
fig5 = {}
for s in ("CP", "FG", "LR"):
    o = off[s]["median_L28_31"] if s in MM else 0.0
    fig5[s] = {f"L{4*b}-{4*b+3}": [round(max(grid[(s, L, g)] for L in rng for g in GATES), 2),
                                    round(max(grid[(s, L, g)] for L in rng for g in GATES) - o, 2)]
               for b, rng in enumerate(blocks)}
OUT["fig5_block_best_[paper_basis, offset_corrected]"] = fig5
excl2 = [lm[L][1] for L in range(32) if L != 2]
OUT["learned_per_layer_excl_L2"] = {"CVBench_mean": round(st.mean(excl2), 3), "CVBench_sd": round(st.pstdev(excl2), 3),
                                    "CVBench_max_z_excl_L2": round((max(excl2) - st.mean(excl2)) / st.pstdev(excl2), 2),
                                    "MMStar_max_z": round((max(x[0] for x in lm) - st.mean(x[0] for x in lm)) /
                                                          st.pstdev(x[0] for x in lm), 2),
                                    "L10_CVBench_z_excl_L2": round((2.14 - st.mean(excl2)) / st.pstdev(excl2), 2),
                                    "L10_MMStar_z": round((0.72 - st.mean(x[0] for x in lm)) / st.pstdev(x[0] for x in lm), 2)}
OUT["L10_gate_curve_CVBench"] = {s: [round(grid[(s, 10, g)], 2) for g in GATES] for s in CV}
# s=0.5 상수 게이트(학습 게이트의 초기 상태와 같은 개입)가 오라클 이득을 얼마나 내는지: CVBench, 층 3-19
share = []
for L in range(3, 20):
    for s in CV:
        o = max(grid[(s, L, g)] for g in GATES)
        if o > 0.5:
            share.append((grid[(s, L, 0.5)], o))
OUT["const05_vs_oracle_CVBench_L3_19"] = {"n_cells_oracle_gt_0.5": len(share),
                                            "frac_const05_ge_half_of_oracle": round(sum(c >= 0.5 * o for c, o in share) / len(share), 3),
                                            "frac_const05_negative": round(sum(c < 0 for c, o in share) / len(share), 3)}

# ---------------------------------------------------------------- 교차 구조 격자(표 S10 오라클 재계산, 거친 지각의 부호)
ca = rd("cross_arch_oracle_grid.csv")
MMK = ["mmstar_coarse", "mmstar_fine", "mmstar_instance", "mmstar_logical", "mmstar_math", "mmstar_sci"]
CVK = ["cvbench_count", "cvbench_relation", "cvbench_depth", "cvbench_distance"]
cross = {}
for track, L, name in (("A", "20", "Phi3+CLIP @L20"), ("B", "4", "Qwen2.5+SigLIP @L4")):
    b = [r for r in ca if r["track"] == track and r["layer"] == "baseline"][0]
    cells = [r for r in ca if r["track"] == track and r["layer"] == L]
    allc = [r for r in ca if r["track"] == track and r["layer"] != "baseline"]
    cross[name] = {
        "oracle_per_task_mean_MMStar": round(st.mean(max((float(r[k]) - float(b[k])) * 100 for r in cells) for k in MMK), 2),
        "oracle_per_task_mean_CVBench": round(st.mean(max(float(r[k]) - float(b[k]) for r in cells) for k in CVK), 2),
        "coarse_cells_positive_frac_all_layers": round(sum(float(r["mmstar_coarse"]) > float(b["mmstar_coarse"]) for r in allc) / len(allc), 3),
        "coarse_max_delta_all_cells": round(max((float(r["mmstar_coarse"]) - float(b["mmstar_coarse"])) * 100 for r in allc), 2)}
OUT["cross_arch_check"] = cross
OUT["cross_arch_paper_S10_oracle"] = {"Phi3+CLIP @L20": [0.73, 1.95], "Qwen2.5+SigLIP @L4": [1.67, 1.10]}

# ---------------------------------------------------------------- 고정 배열로 보는 키 배율 격자 (결정적 산술, 모의실험 아님)
import numpy as np

# 마지막 토큰의 pre-softmax 로짓(=q·k/sqrt(d)) 예시 한 벌: [BOS, 질문 토큰, V-sink 1개, 일반 시각 토큰 6개]
logit = np.array([6.0, 1.0, 8.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0])
grp = np.array(["txt", "txt", "v", "r", "r", "r", "r", "r", "r"])


def attn(sv, sr):
    s = np.where(grp == "v", sv, np.where(grp == "r", sr, 1.0))
    z = logit * s  # 키 배율은 q·k를 그대로 배율하므로 로짓에 곱해진다
    e = np.exp(z - z.max())
    return e / e.sum()


toy = {}
for sv, sr in [(1.0, 1.0), (0.5, 0.5), (0.9, 0.1), (0.1, 0.9), (1.0, 0.0), (0.0, 1.0)]:
    a = attn(sv, sr)
    toy[f"s_vit={sv}, s_rest={sr}"] = {"mass_BOS_text": round(float(a[:2].sum()), 3), "mass_Vsink": round(float(a[2]), 3),
                                       "mass_rest_visual": round(float(a[3:].sum()), 3)}
OUT["toy_key_scaling"] = {"note": "논문 격자는 s_rest=1-s_vit(Eq. 6, 부록 A.3)이므로 (1,1)이 격자에 없다. 아래는 고정 로짓 9개의 결정적 산술.",
                          "rows": toy}

# ---------------------------------------------------------------- Wilson 95% 구간 (기준선)
def wilson(p, n, z=1.959964):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


OUT["wilson_baseline"] = {"MMStar_33.27_n1500": wilson(0.3327, 1500),
                          "CVBench_micro_56.79_n2638": wilson(0.5679, 2638),
                          **{s: {"acc": base[s], "n": n_item[s], "ci": wilson(base[s] / 100, n_item[s])} for s in MM + CV}}

with open(os.path.join(HERE, "recompute_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)
print("ok", len(json.dumps(OUT)))
