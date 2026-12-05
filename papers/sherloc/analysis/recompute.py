"""SHERLOC 논문(arXiv:2606.24820, EMNLP 2026 판)의 인쇄된 표를 다시 계산한다.

문항별 결과가 공개되어 있지 않아(공식 저장소는 위치 찾기 코드만 있고 결과·수리 실행 코드 없음)
표와 본문에 인쇄된 수치만으로 정합, 짝지은 검정 복원, 구간 계산을 한다.
입력은 아래 상수(논문 표에서 옮긴 값)뿐이고 파일을 읽지 않는다.
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy. 수 초, 메모리 수십 MB)

모델 호출, 에이전트 실행은 없다.
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm, spearmanr, binomtest

HERE = Path(__file__).resolve().parent
OUT = {}

# ---------------------------------------------------------------- 논문 표 11 (Verified 500문항, 해결률 %)
CELLS = [
    # 모델, 틀, base, masked, shuffled, sherloc, qf, oracle
    ("Qwen3-Coder-30B", "SWE-Agent", 44.7, 45.4, 40.2, 54.0, 52.2, 76.0),
    ("Qwen3-Coder-30B", "OpenHands", 49.4, 46.0, 40.2, 53.0, 52.4, 73.4),
    ("Qwen3-Coder-Next", "SWE-Agent", 45.2, 41.2, 43.2, 53.2, 52.0, 64.6),
    ("Qwen3-Coder-Next", "OpenHands", 44.6, 44.6, 39.2, 53.2, 54.6, 68.4),
    ("Qwen3-Next-80B", "SWE-Agent", 38.8, 41.6, 33.8, 49.4, 50.6, 71.0),
    ("Qwen3-Next-80B", "OpenHands", 38.6, 38.2, 39.2, 50.4, 47.8, 68.4),
    ("MiniMax-M2.5", "SWE-Agent", 74.4, 74.5, 61.0, 70.4, 76.6, 89.2),
    ("MiniMax-M2.5", "OpenHands", 72.2, 71.8, 64.0, 67.2, 72.8, 87.8),
    ("Qwen3-Coder-480B", "SWE-Agent", 63.0, 61.8, 58.6, 63.0, 64.0, 86.2),
    ("Qwen3-Coder-480B", "OpenHands", 61.6, 62.8, 57.8, 62.6, 62.8, 82.6),
]
N = 500


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [100 * (c - h), 100 * (c + h)]


# ---------------------------------------------------------------- T1 표 11이 500문항 정수인가
t1 = []
for m, f, *vals in CELLS:
    for name, v in zip(["base", "masked", "shuffled", "sherloc", "qf", "oracle"], vals):
        k = v * N / 100
        nearest = round(k)
        t1.append({"cell": f"{m}/{f}", "col": name, "pct": v, "k_if_500": round(k, 2),
                   "integer_500": abs(k - nearest) < 1e-6,
                   "k_499": [kk for kk in (round(v * 499 / 100 - 0.6), round(v * 499 / 100), round(v * 499 / 100 + 0.6))
                             if abs(round(100 * kk / 499, 1) - v) < 1e-9][:1]})
non_int = [r for r in t1 if not r["integer_500"]]
OUT["T1_integrality"] = {
    "n_values": len(t1),
    "non_integer_for_500": [{"cell": r["cell"], "col": r["col"], "pct": r["pct"], "k_499": r["k_499"]} for r in non_int],
}

# ---------------------------------------------------------------- T2 셀별 차이와 평균
def d(i, j):
    return [round(c[j] - c[i], 1) for c in CELLS]

base_i, mask_i, shuf_i, sher_i, qf_i, orc_i = 2, 3, 4, 5, 6, 7
d_sher = d(base_i, sher_i)
d_qf = d(base_i, qf_i)
d_best = [max(a, b) for a, b in zip(d_sher, d_qf)]
d_mask = d(base_i, mask_i)
d_shuf = d(base_i, shuf_i)
d_orc = d(base_i, orc_i)
strong = [6, 7, 8, 9]  # MiniMax, 480B
weak = [0, 1, 2, 3, 4, 5]
OUT["T2_deltas"] = {
    "sherloc": d_sher, "qf": d_qf, "best_of_two": d_best, "masked": d_mask, "shuffled": d_shuf, "oracle": d_orc,
    "mean_sherloc": round(float(np.mean(d_sher)), 2),
    "mean_qf": round(float(np.mean(d_qf)), 2),
    "mean_best_of_two": round(float(np.mean(d_best)), 2),
    "mean_masked": round(float(np.mean(d_mask)), 2),
    "mean_shuffled": round(float(np.mean(d_shuf)), 2),
    "mean_oracle": round(float(np.mean(d_orc)), 2),
    "mean_sherloc_weak6": round(float(np.mean([d_sher[i] for i in weak])), 2),
    "mean_sherloc_strong4": round(float(np.mean([d_sher[i] for i in strong])), 2),
    "mean_best_weak6": round(float(np.mean([d_best[i] for i in weak])), 2),
    "mean_best_strong4": round(float(np.mean([d_best[i] for i in strong])), 2),
    "shuffled_below_base_cells": int(sum(x < 0 for x in d_shuf)),
    "sherloc_ge_base_cells": int(sum(x >= 0 for x in d_sher)),
    "reported_mean_best": 5.95, "reported_mean_unfiltered": 4.39,
    "note": "30B/SWE-Agent의 표 11 차이는 +9.3(표 14는 +9.6). 44.7%는 500문항 정수가 아님(499문항이면 223/499=44.69%).",
}
# 선택 편향: 셀마다 SHERLOC과 QF 중 큰 값을 고른 평균은 두 값의 평균보다 크다
OUT["T2_deltas"]["selection_gain_best_vs_mean_of_two"] = round(
    float(np.mean(d_best) - np.mean([(a + b) / 2 for a, b in zip(d_sher, d_qf)])), 2)

# ---------------------------------------------------------------- T3 표 14(짝지은 차이, 부트스트랩 CI, Holm McNemar) 복원
T14 = [
    # delta, lo, hi, p_adj(보고)
    (9.6, 5.4, 13.8, 8.6e-5), (3.6, -0.4, 7.6, 0.277),
    (8.0, 3.8, 12.2, 0.0022), (8.6, 4.2, 13.0, 0.0014),
    (10.6, 6.4, 14.8, 2.5e-5), (11.8, 7.8, 16.0, 8.2e-7),
    (-4.0, -7.6, -0.4, 0.135), (-5.0, -8.2, -1.8, 0.0168),
    (0.0, -3.4, 3.4, 1.0), (1.0, -2.6, 4.6, 1.0),
]
rows = []
praw = []
for (dl, lo, hi, padj), c in zip(T14, CELLS):
    diff = round(dl * N / 100)  # b - c
    se = (hi - lo) / 2 / 1.96 / 100
    disc = (N * se) ** 2 + diff ** 2 / N  # 불일치 쌍 수 b+c = N^2 se^2 + d^2/N
    disc_i = max(abs(diff), round(disc))
    chi = (max(abs(diff) - 1, 0)) ** 2 / disc_i
    p = float(chi2.sf(chi, 1))
    b = (disc_i + diff) // 2
    cc = disc_i - b
    exact = float(binomtest(int(b), int(disc_i), 0.5).pvalue) if disc_i else 1.0
    praw.append(p)
    rows.append({"cell": f"{c[0]}/{c[1]}", "delta_pp": dl, "diff_b_minus_c": diff, "implied_discordant": int(disc_i),
                 "implied_b": int(b), "implied_c": int(cc), "p_raw_cc_mcnemar": p, "p_exact": exact,
                 "reported_p_holm": padj})
adj = holm(praw)
for r, a in zip(rows, adj):
    r["p_holm_recomputed"] = a
    ra, rb = r["reported_p_holm"], a
    r["log10_ratio"] = None if (ra <= 0 or rb <= 0) else round(float(np.log10(rb / ra)), 2)
    r["same_side_of_0.05"] = (ra < 0.05) == (rb < 0.05)
OUT["T3_paired_reconstruction"] = {
    "method": "표 14의 Δ와 부트스트랩 95% 구간 폭으로 불일치 쌍 수 b+c를 역산하고 연속성 보정 McNemar와 Holm(10셀)을 다시 계산해 보고된 p와 비교",
    "rows": rows,
    "n_same_side": int(sum(r["same_side_of_0.05"] for r in rows)),
    "significant_pos_reported": [r["cell"] for r in rows if r["reported_p_holm"] < 0.05 and r["delta_pp"] > 0],
    "significant_neg_reported": [r["cell"] for r in rows if r["reported_p_holm"] < 0.05 and r["delta_pp"] < 0],
}

# 불일치 비율(전 셀 평균)
OUT["T3_paired_reconstruction"]["mean_discordant_fraction"] = round(float(np.mean([r["implied_discordant"] / N for r in rows])), 3)

# 표 14 외: 양의 셀이 5/10, 음의 셀 1/10(Holm 뒤). 효과의 이질성
base = np.array([c[2] for c in CELLS])
dsh = np.array(d_sher)
sp = spearmanr(base, dsh)
OUT["T3_heterogeneity"] = {
    "spearman_delta_vs_baseline_resolve": [round(float(sp.statistic), 3), round(float(sp.pvalue), 4)],
    "baseline_hit1_by_cell": [0.772, 0.752, 0.562, 0.562, 0.760, 0.752, 0.896, 0.824, 0.868, 0.816],
}
hit1 = np.array(OUT["T3_heterogeneity"]["baseline_hit1_by_cell"])
sp2 = spearmanr(hit1, dsh)
OUT["T3_heterogeneity"]["spearman_delta_vs_baseline_hit1"] = [round(float(sp2.statistic), 3), round(float(sp2.pvalue), 4)]
OUT["T3_heterogeneity"]["note"] = "10셀은 같은 500문항을 공유해 독립이 아니다. 기술 통계로만 읽는다."

# ---------------------------------------------------------------- T4 품질 구간 산술
# 4.7: 480B/OpenHands 셀, 임계 4.0 위/아래
n_above, n_below = 317, 182
base_above, sher_above = 74.8, 80.4
base_below, sher_below = 38.5, 31.3
tot_base = (n_above * base_above + n_below * base_below) / 499
tot_sher = (n_above * sher_above + n_below * sher_below) / 499
did = (sher_above - sher_below) - (base_above - base_below)
gain_above, gain_below = sher_above - base_above, sher_below - base_below


def newcombe_unpaired(p1, p2, n):  # 짝지음을 모를 때의 보수적(넓은) 구간
    se = sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    dd = p2 - p1
    return [round(100 * (dd - 1.96 * se), 1), round(100 * (dd + 1.96 * se), 1)]


# 그림 7 / 표 10의 같은 셀
buckets = {"Low": (55, 20.0), "Medium": (73, 31.5), "High": (101, 38.6), "VeryHigh": (270, 75.9)}
tot_fig7 = sum(n * r / 100 for n, r in buckets.values())
# 표 10
T10 = [(2.0, 455, 59.1, 59.3), (2.5, 419, 61.6, 61.6), (3.0, 395, 62.8, 62.5), (3.5, 352, 67.6, 65.8),
       (4.0, 317, 71.3, 67.8), (4.5, 230, 79.6, 69.9), (5.0, 177, 83.1, 69.2)]
t10_rows = []
for th, acc, pas, ov in T10:
    ov_re = (acc * pas + (499 - acc) * 61.6) / 499
    ov_honest = None
    t10_rows.append({"threshold": th, "accepted": acc, "pass_pct": pas, "overall_reported": ov,
                     "overall_recomputed_with_61.6_fallback": round(ov_re, 1)})
at40 = [r for r in T10 if r[0] == 4.0][0]
# 기각 집합의 기준선 해결률을 4.7절 값(38.5%)으로 쓰면
honest = (at40[1] * at40[2] + (499 - at40[1]) * 38.5) / 499
# 표 10의 2.0 행: 통과 455개가 59.1% -> 해결 수, 기각 44개가 Low 구간 비율(20%)이면
res_acc_2 = 455 * 59.1 / 100
implied_total_480_oh = res_acc_2 + 44 * 0.20
OUT["T4_quality_buckets"] = {
    "sec47_split": {
        "n_above": n_above, "n_below": n_below,
        "baseline_total_implied": round(tot_base, 2), "sherloc_total_implied": round(tot_sher, 2),
        "table11_baseline": 61.6, "table11_sherloc": 62.6,
        "gain_above_pp": round(gain_above, 1), "gain_below_pp": round(gain_below, 1),
        "baseline_gap_above_minus_below_pp": round(base_above - base_below, 1),
        "sherloc_gap_above_minus_below_pp": round(sher_above - sher_below, 1),
        "diff_in_diff_pp": round(did, 1),
        "unpaired_conservative_ci_above": newcombe_unpaired(base_above / 100, sher_above / 100, n_above),
        "unpaired_conservative_ci_below": newcombe_unpaired(base_below / 100, sher_below / 100, n_below),
        "note": "짝지음 정보가 없어 독립 두 비율의 구간(넓은 쪽)이다. 짝지으면 좁아지지만 문항별 자료가 필요하다.",
    },
    "fig7_implied_total_sherloc_480B_OH_pct": round(100 * tot_fig7 / 499, 1),
    "fig7_bucket_rates": buckets,
    "table10_rows": t10_rows,
    "table10_at_4.0_overall_with_rejected_baseline_38.5": round(honest, 1),
    "table10_row2.0_implied_total_resolved_pct": round(100 * implied_total_480_oh / 499, 1),
    "table11_480B_OH_sherloc": 62.6,
    "inconsistency_note": "그림 7과 표 10(같은 셀, 같은 499개)이 내는 SHERLOC 전체 해결률은 약 55.7%인데 표 11과 4.7절의 위/아래 분할은 62.6%이다. 4.7절은 임계 이상 해결률을 80.4%, 표 10은 71.3%로 적는다.",
    "table10_fallback_bias": "표 10의 전체 해결률은 기각된 문항의 대체값으로 전체 기준선 61.6%를 쓴다. 기각 문항의 실제 기준선은 38.5%(4.7절)라 과대 추정이다.",
}

# 다문항 버그 71문항 (+5.6%p)
OUT["T4_multifile"] = {
    "n": 71, "k_sherloc": round(0.324 * 71, 2), "k_base": round(0.268 * 71, 2),
    "net_if_single_cell": 4,
    "min_exact_mcnemar_p_if_single_cell": float(binomtest(4, 4, 0.5).pvalue),
    "pooled_10cells_k": [round(0.324 * 710, 1), round(0.268 * 710, 1)],
    "note": "단일 셀이면 순이득 4문항이라 한쪽으로만 갈려도(b=4, c=0) 정확 McNemar p=0.125로 유의할 수 없다. 10셀 합이면 710 셀-문항이고 셀이 독립이 아니다. 본문이 어느 쪽인지 적지 않는다.",
}

# 표 13: 청크 완전 포함 (371문항 중 144 / 227)
OUT["T4_chunk_cov"] = {
    "n_complete": 144, "n_incomplete": 227,
    "mean_complete_over_cells": round(float(np.mean([81.9, 79.2, 74.3, 76.4, 75.0, 78.5, 93.1, 92.4, 86.1, 88.2])), 2),
    "mean_incomplete_over_cells": round(float(np.mean([55.1, 54.6, 55.5, 56.4, 51.5, 51.1, 73.6, 70.9, 66.1, 64.3])), 2),
    "note": "기준선(주입 없음)의 같은 구간 해결률이 없어 난이도 교란을 분리할 수 없다. 4.7절의 위/아래 분할에서는 기준선 격차(74.8 대 38.5)가 이미 36.3%p였다.",
}

# ---------------------------------------------------------------- T5 위치 찾기 비교(짝지음 없는 보수적 구간)
def two_prop(p1, p2, n1, n2):
    se = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p1 - p2) / se
    return {"diff_pp": round(100 * (p1 - p2), 2), "z": round(z, 2), "p_two_sided": float(2 * norm.sf(abs(z))),
            "ci95_pp": [round(100 * (p1 - p2 - 1.96 * se), 1), round(100 * (p1 - p2 + 1.96 * se), 1)]}


OUT["T5_localization"] = {
    "lite_sherloc_vs_swerank": two_prop(0.8433, 0.8321, 300, 300),
    "lite_sherloc_wilson95_pct": [round(x, 1) for x in wilson(round(0.8433 * 300), 300)],
    "verified_sherloc235_vs_tooltrain32": two_prop(0.8127, 0.6803, 500, 500),
    "verified_sherloc30_vs_tooltrain32": two_prop(0.7507, 0.6803, 500, 500),
    "note": "SHERLOC은 3 시드 평균(±표준편차), 비교 대상은 단일 실행. 비교 대상의 문항별 결과가 없어 독립 두 비율로 본 보수적 구간. 235B 대 32B는 백본이 다르다.",
    "lite_exact_vs_recall_bound": {
        "recall_pct": 84.33, "exact_match_pct": 78.08,
        "reading": "Lite의 정답 파일은 1개. 재현율은 예측 파일 집합에 정답이 들어 있으면 1이고(코드 evaluation/sherloc.py), 정확 일치(78.08)는 예측이 정답 한 파일뿐인 경우다. 상위 1개 파일이 정답인 비율은 이 둘 사이 어딘가다.",
        "gap_pp": round(84.33 - 78.08, 2),
        "min_top1_equal_to_swerank_needs": "상위 1개 정확도가 83.21 이상이려면 예측 파일이 여러 개인 문항 6.25%p 중 5.13%p 이상에서 첫 파일이 정답이어야 함",
    },
}

# ---------------------------------------------------------------- T6 비용
loc_tok_delta = [-35.4, -35.2, -33.7, -36.6, -61.9, -26.3, -9.2, -31.5, -65.8, -31.3]
full_delta = [-30.3, -20.3, -7.3, 1.4, -48.4, -33.0, -22.5, -12.3, -48.4, -9.9]
full_base = [622.4, 1630.5, 3025.9, 3221.4, 617.0, 626.8, 1556.3, 1591.3, 1157.0, 2067.5]
full_after = [433.6, 1299.4, 2805.6, 3267.8, 318.3, 420.1, 1206.1, 1395.0, 596.5, 1862.9]
OUT["T6_cost"] = {
    "mean_loc_token_delta_pct": round(float(np.mean(loc_tok_delta)), 2),
    "mean_full_token_delta_pct_unweighted": round(float(np.mean(full_delta)), 2),
    "full_token_delta_pct_token_weighted": round(100 * (sum(full_after) / sum(full_base) - 1), 1),
    "cells_with_full_token_increase": int(sum(x > 0 for x in full_delta)),
    "recomputed_delta_from_k_tokens": [round(100 * (a / b - 1), 1) for a, b in zip(full_after, full_base)],
    "localizer_tokens_per_instance_k": 28.6,
    "localizer_gpu_hours_per_500": 107.0,
    "repair_gpu_hours_total": 7900.0,
    "repair_runs_in_table11_excl_qf": 5 * 10,  # base, masked, shuffled, sherloc, oracle
    "repair_gpu_hours_per_run_if_50_runs": round(7900 / 50, 1),
    "localizer_vs_avg_repair_run_gpu_hours": round(107.0 / (7900 / 50), 2),
    "note": "토큰 수는 모델 크기를 가리지 않는다. 표 15의 전체 파이프라인은 235B 사고 모델의 토큰 28.6k를 30B-480B 수리 모델의 토큰과 같은 값으로 더한다. GPU 시간으로 보면 위치 찾기(500문항 107시간)는 수리 실행 하나의 평균(7,900/50=158시간, 논문의 6조건을 모두 쳐도 약 132시간)의 68-81%다(실행마다 GPU 수가 달라 대략치).",
    "localizer_vs_avg_repair_run_gpu_hours_if_60": round(107.0 / (7900 / 60), 2),
}

# ---------------------------------------------------------------- T7 약한 위치 찾기(30B) 주입 (표 12)
T12 = [("Qwen3-Coder-30B", "SWE-Agent", 44.7, 43.8), ("Qwen3-Coder-30B", "OpenHands", 49.4, 42.2),
       ("Qwen3-Coder-Next", "SWE-Agent", 45.2, 49.2), ("Qwen3-Coder-Next", "OpenHands", 44.6, 45.4)]
t12 = []
for m, f, b, s in T12:
    dd = round(s - b, 1)
    # 보수적: 불일치 비율 T3 평균(약 0.17) 가정 시 SE
    disc_frac = OUT["T3_paired_reconstruction"]["mean_discordant_fraction"]
    se_p = sqrt(disc_frac / N)  # b+c 비율 가정, d^2 항 무시
    z = (dd / 100) / se_p
    t12.append({"cell": f"{m}/{f}", "delta_pp": dd, "z_if_discordant_frac_equals_T3_mean": round(z, 2)})
OUT["T7_weaker_localizer"] = {"rows": t12,
                              "note": "문항별 자료가 없어 표 14 평균 불일치 비율을 가정한 z. 근사일 뿐이며 30B/OpenHands -7.2%p가 가장 크다."}

# ---------------------------------------------------------------- T8 소규모 절제의 표본 오차 (SWE-Gym 100문항)
OUT["T8_ablation_n100"] = {
    "exact_match_all_tools_pct": 37.0,
    "wilson95_exact_match_all_tools": [round(x, 1) for x in wilson(37, 100)],
    "max_abs_exact_delta_pp": 6.0,
    "reading": "정확 일치 37/100의 Wilson 구간 폭이 약 18%p. 절제 표의 -7.0(F1)이나 -6.0(정확 일치)은 짝지은 구간 없이 단일 실행 100문항이라 방향만 본다.",
}


# ---------------------------------------------------------------- T9 섞은 진단이 같은 저장소 것일 확률 (표 6의 저장소별 문항 수)
REPO_N = [1, 8, 32, 22, 22, 231, 19, 34, 75, 44, 10, 2]
tot = sum(REPO_N)
p_same = sum(n * (n - 1) for n in REPO_N) / (tot * (tot - 1))  # 다른 문항을 무작위로 뽑을 때 같은 저장소일 확률
OUT["T9_shuffle_same_repo"] = {
    "n_total": tot, "p_same_repo_if_uniform_other_instance": round(p_same, 3),
    "note": "섞은 진단은 '다른 무작위 문항'의 위치와 진단이다. 저장소 구성(표 6)으로 보면 약 1/4은 같은 저장소(Django 46%)라 그럴듯해 보일 수 있고 나머지는 다른 저장소의 파일 경로라 열어 보면 곧 무관함이 드러난다. 같은 문항의 그럴듯한 오답(D2)이 아니다.",
}

# ---------------------------------------------------------------- T10 패치 없는 검증기(4.7절): 선택 281개, 정밀도 79.0%, 재현율 70.0%, 좋은 소견 317/499
sel, prec, rec, pos, tot_f = 281, 0.790, 0.700, 317, 499
tp = round(sel * prec)
fp = sel - tp
fn = pos - tp
tn = tot_f - tp - fp - fn
acc = (tp + tn) / tot_f
pe = (sel / tot_f) * (pos / tot_f) + (1 - sel / tot_f) * (1 - pos / tot_f)
OUT["T10_verifier"] = {
    "tp": tp, "fp": fp, "fn": fn, "tn": tn, "recall_check": round(tp / pos, 3), "accuracy": round(acc, 3),
    "cohen_kappa": round((acc - pe) / (1 - pe), 2),
    "accepted_but_low_quality_fraction": round(fp / sel, 3),
    "base_rate_good": round(pos / tot_f, 3),
    "note": "검증기가 통과시킨 소견 281개 중 약 59개(21%)가 정답 패치를 본 판정자 기준 임계 미만이다(검증기-판정자 불일치, 정밀도와 재현율에서 역산).",
}

(HERE / "recompute_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: OUT[k] for k in ["T1_integrality", "T2_deltas"]}, indent=1, ensure_ascii=False)[:2500])
for r in OUT["T3_paired_reconstruction"]["rows"]:
    print(r["cell"], r["delta_pp"], r["implied_discordant"], f"{r['p_raw_cc_mcnemar']:.2e}", f"{r['p_holm_recomputed']:.2e}", r["reported_p_holm"], r["same_side_of_0.05"])
print(OUT["T3_heterogeneity"])
print(json.dumps(OUT["T4_quality_buckets"], indent=1, ensure_ascii=False)[:3500])
print(OUT["T4_multifile"]); print(OUT["T5_localization"]); print(OUT["T6_cost"]); print(OUT["T7_weaker_localizer"])
