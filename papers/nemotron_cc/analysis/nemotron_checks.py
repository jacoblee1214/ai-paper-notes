"""Nemotron-CC 표 재계산과 통계 점검. 표준 라이브러리만 쓰는 결정적 산술(표본 추출 없음).

실행: python3 analysis/nemotron_checks.py   (결과: analysis/nemotron_checks_results.json)
입력값은 모두 Anthology 판(= arXiv v2) 본문 표와 부록, 그림 4에서 읽은 값(fig4_reads.json)이다.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = {}

# ---------------------------------------------------------------- 평가 문항 수(가정)
# 논문은 문항 수를 적지 않는다. lm-evaluation-harness 기본 분할을 가정한다.
TASKS = ["ARC-E", "ARC-C", "HS", "W", "RACE", "PIQA", "SIQA", "CSQA", "OBQA", "MMLU"]
NQ = dict(zip(TASKS, [2376, 1172, 10042, 1267, 1045, 1838, 1954, 1221, 500, 14042]))
R["assumed_n_questions"] = NQ


def se(p, n):
    return math.sqrt(p * (1 - p) / n) * 100  # p는 0-1, 결과는 %p


def z_to_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


# ---------------------------------------------------------------- 표 1
t1 = {"Trafilatura-filtered": (994, 80), "Justext-filtered": (1380, 104), "Justext": (1804, 127)}
base_hq = t1["Trafilatura-filtered"][1]
R["table1"] = {
    k: {"tokens_B": v[0], "hq_B": v[1], "hq_frac_pct": round(v[1] / v[0] * 100, 2),
        "hq_gain_vs_traf_pct": round((v[1] / base_hq - 1) * 100, 1)} for k, v in t1.items()}
R["table1"]["filter_removes_hq_pct"] = round((104 / 127 - 1) * 100, 1)       # 본문 -18.1%
R["table1"]["note_table_says"] = {"Justext-filtered": 28.6, "Justext": 57.4, "text_minus": -18.1}
# 표의 28.6%와 57.4%가 같은 분모 x에서 나오는지: x = 104/1.286, 127/1.574
R["table1"]["implied_denominator_B"] = [round(104 / 1.286, 2), round(127 / 1.574, 2)]

# ---------------------------------------------------------------- 표 2, 독립 가정과 비교
t2 = {"High(19)": 553, "Medium-High(18)": 504, "Medium(12-17)": 2023, "Medium-Low(7-11)": 894, "Low(0-6)": 402}
t2_pct = {"High(19)": 12.63, "Medium-High(18)": 11.52, "Medium(12-17)": 46.24, "Medium-Low(7-11)": 20.43, "Low(0-6)": 9.18}
tot = sum(t2.values())
R["table2"] = {"sum_B": tot, "pct_recomputed": {k: round(v / tot * 100, 2) for k, v in t2.items()},
               "pct_paper": t2_pct, "pct_sum_paper": round(sum(t2_pct.values()), 2)}
# 분류기 셋이 서로 독립이고 각자 20개 분위(5%씩)라면 max 앙상블의 버킷 분포
ind = {
    "P(max=19)": 1 - (19 / 20) ** 3,
    "P(max>=18)": 1 - (18 / 20) ** 3,
    "P(max<=11)": (12 / 20) ** 3,
    "P(max<=6)": (7 / 20) ** 3,
}
obs = {"P(max=19)": t2_pct["High(19)"], "P(max>=18)": t2_pct["High(19)"] + t2_pct["Medium-High(18)"],
       "P(max<=11)": t2_pct["Low(0-6)"] + t2_pct["Medium-Low(7-11)"], "P(max<=6)": t2_pct["Low(0-6)"]}
# 완전 상관(셋이 같은 점수)이면 max=19는 5%, max>=18은 10%, max<=11은 60%, max<=6은 35%
perfect = {"P(max=19)": 5.0, "P(max>=18)": 10.0, "P(max<=11)": 60.0, "P(max<=6)": 35.0}
R["table2_ensemble_vs_independence"] = {
    k: {"independent_pct": round(ind[k] * 100, 2), "paper_token_pct": obs[k], "perfectly_correlated_pct": perfect[k]}
    for k in ind}

# ---------------------------------------------------------------- 표 3, 4
syn = {"Low:Wikipedia": (403.0, 336.3), "High:Wikipedia": (451.3, 372.9), "High:DiverseQA": (451.3, 499.5),
       "High:Distill": (451.3, 157.6), "High:ExtractKnowledge": (451.3, 303.6), "High:KnowledgeList": (451.3, 203.2)}
hi_syn = sum(v[1] for k, v in syn.items() if k.startswith("High"))
lo_syn = syn["Low:Wikipedia"][1]
R["table3"] = {
    "high_synth_sum_B": round(hi_syn, 1), "low_synth_B": lo_syn, "total_synth_B": round(hi_syn + lo_syn, 1),
    "expansion_per_prompt": {k: round(v[1] / v[0], 3) for k, v in syn.items()},
    "high_overall_expansion": round(hi_syn / 451.3, 2), "total_raw_used_B": 403.0 + 451.3,
    "raw_used_share_of_real_pct": round((403.0 + 451.3) / tot * 100, 1),
    "high_bucket_B_table2_vs_raw_B_table3": [553, 451.3, round(451.3 / 553 * 100, 1)],
    "low_bucket_B_table2_vs_raw_B_table3": [402, 403.0],
}
# Diverse QA는 원문 조각 뒤에 질문-답을 붙인 문서다(§2.3, 공식 코드 DiverseQAPostProcessingStage). 그러면 499.5B 중 원문 복사분은 최대 451.3B
R["diverse_qa_composition"] = {
    "synthetic_B": 499.5, "raw_input_B": 451.3, "ratio": round(499.5 / 451.3, 3),
    "qa_pairs_B_if_all_segments_kept": round(499.5 - 451.3, 1),
    "qa_pairs_share_of_diverse_qa_pct_if_all_kept": round((499.5 - 451.3) / 499.5 * 100, 1),
    "qa_pairs_share_of_HQ_subset_1052B_pct": round((499.5 - 451.3) / 1052.5 * 100, 1),
    "verbatim_real_in_HQ_subset_B_upper": round(553 + 451.3, 1),
    "note": "원문을 모두 남겼다고 보면 QA 쌍은 48B 이상. 일부 조각이 폐기되었다면 QA 쪽 몫이 더 큼. 표 3의 확장 배율 1.107은 QA를 단독 출력으로 낸 경우(출력 상한 600토큰, 입력 최대 1000토큰)와 맞지 않고 원문 포함과 맞음",
}
R["table4"] = {
    "real_plus_synth_B": [tot, round(hi_syn + lo_syn, 1), round(tot + hi_syn + lo_syn, 1)],
    "paper_total_T": 6.3,
    "HQ_subset_B_recomputed": [553, 499.5, round(553 + 499.5, 1)],
    "HQ_subset_paper_T": {"total": 1.1, "unique": 0.6, "synthetic": 0.5},
    "unique_ratio_vs_DCLM": round(4.4 / 1.0, 2), "unique_ratio_vs_FWE2": round(4.4 / 1.1, 2), "unique_ratio_vs_FWE": round(4.4 / 0.2, 1),
    "unique_share_of_total_pct": {"FWE2": round(1.1 / 5.4 * 100, 1), "FWE": round(0.2 / 1.3 * 100, 1), "DCLM": round(1.0 / 3.8 * 100, 1)},
}

# ---------------------------------------------------------------- 에폭 산술
# 1T 실험: 73%가 CC 부분(표 12) = 730B 토큰
draw_1t = 0.73 * 1000  # B
R["epochs_1T_run"] = {
    "cc_draw_B": draw_1t,
    "DCLM(3.8T total)": round(draw_1t / 3800, 3), "DCLM(1.0T unique)": round(draw_1t / 1000, 3),
    "FWE2(5.4T total)": round(draw_1t / 5400, 3), "FWE2(1.1T unique)": round(draw_1t / 1100, 3),
    "Nemotron-CC(6.3T)": round(draw_1t / 6300, 3), "Nemotron-CC-HQ(1.1T)": round(draw_1t / 1100, 3),
    "note": "모든 1T 비교가 1에폭 미만이라 데이터 제약 영역이 아니다",
}
# 15T 실험(부록 E)
p1 = 9.0 * 0.59
p2 = 6.0 * 0.31
R["run_15T"] = {
    "phase1_cc_T": round(p1, 3), "phase2_cc_T": round(p2, 3), "sum_T": round(p1 + p2, 3), "share_of_15T_pct": round((p1 + p2) / 15 * 100, 1),
    "avg_epochs_over_6.3T": round((p1 + p2) / 6.3, 3),
    "epochs_if_DCLM_alone(1.0T unique)": round((p1 + p2) / 1.0, 2),
    "epochs_if_FWE2_alone(1.1T unique)": round((p1 + p2) / 1.1, 2),
    "epochs_if_FWE_alone(0.2T unique)": round((p1 + p2) / 0.2, 1),
    # 2단계는 HQ만(실제+합성), 1단계는 중·중상·상(실제+합성)이라는 서술에서 가능한 풀 크기(B)
    "phase2_pool_B_high_real_plus_high_synth": round(553 + hi_syn, 1),
    "phase2_epochs_over_that_pool": round(p2 * 1000 / (553 + hi_syn), 2),
    "phase1_pool_B_medium_to_high_real_plus_high_synth": round(2023 + 504 + 553 + hi_syn, 1),
    "phase1_epochs_over_that_pool": round(p1 * 1000 / (2023 + 504 + 553 + hi_syn), 2),
    "non_CC_tokens_T": round(15 - (p1 + p2), 2),
}

# 반복 가치 식(data_constrained 폴더의 식 5·6): D_eff = U + U R*(1 - exp(-R/R*)), R = 반복 횟수 = 에폭 - 1
def d_eff(draw_T, unique_T, r_star):
    r = max(draw_T / unique_T - 1.0, 0.0)
    return unique_T + unique_T * r_star * (1 - math.exp(-r / r_star))


draw = 7.17
R["repeat_value_15T"] = {"draw_T": draw, "R_star_D_paper": 15.39, "R_star_D_low_ci": 6.0, "rows": {}}
for name, u in [("DCLM(1.0T)", 1.0), ("FWE2(1.1T)", 1.1), ("FWE(0.2T)", 0.2), ("Nemotron-CC(6.3T, 합성 포함 전부 고유로 간주)", 6.3)]:
    row = {}
    for lab, rs in [("R*=15.39", 15.39), ("R*=6.0", 6.0)]:
        e = d_eff(draw, u, rs)
        row[lab] = {"effective_T": round(e, 2), "efficiency_pct": round(e / draw * 100, 1)}
    R["repeat_value_15T"]["rows"][name] = row
R["repeat_value_15T"]["note"] = "Muennighoff 외의 식을 그대로 가져온 산술. 그들의 적합 범위와 데이터 유형이 달라 외삽이다"

# 표 9: HQ 풀 크기와 반복(추정). Table 1의 Justext 1,804B(13개 스냅샷, 중복 제거 후)에 HQ 비율을 곱하고 73%를 곱한다
pool = 1804.0
t9_hq = {"FineWeb-Edu": 0.08, "DCLM": 0.11, "Ours-mistral": 0.09, "Ours-nemotron-340B": 0.14, "Ours-ensembled": 0.25}
R["table9_pool_epochs_estimate"] = {
    k: {"pool_B": round(pool * f, 0), "epochs_of_730B": round(draw_1t / (pool * f), 2)} for k, f in t9_hq.items()}
R["table9_pool_epochs_estimate"]["assumption"] = "HQ(%)를 토큰 비율로 읽고 1T 중 73%를 HQ 풀에서만 뽑았다고 가정(서술이 모호)"

# ---------------------------------------------------------------- 평가 표
T5 = {
    "FineWebEdu-2": [71.9, 44.7, 75.4, 67.0, 36.8, 79.5, 45.2, 25.5, 43.8, 42.4, 53.2],
    "FineWebEdu": [73.6, 48.0, 70.7, 64.6, 38.0, 76.4, 43.5, 30.0, 44.4, 42.9, 53.2],
    "DCLM": [74.7, 47.0, 76.3, 69.1, 36.5, 79.7, 45.6, 44.1, 44.0, 53.4, 57.0],
    "Nemotron-CC": [75.3, 50.7, 75.9, 67.8, 37.9, 80.5, 45.1, 47.7, 44.2, 53.0, 57.8],
    "Nemotron-CC-HQ": [78.8, 52.9, 76.6, 69.4, 36.4, 80.1, 46.6, 55.8, 45.4, 59.0, 60.1],
}
T6 = {"Llama3.1-8B": [82.4, 55.0, 79.3, 74.7, 39.1, 81.2, 48.3, 70.6, 46.0, 65.3, 64.2],
      "Nemotron-CC-15T": [82.7, 58.1, 80.8, 73.8, 37.8, 81.1, 47.4, 69.9, 45.4, 70.3, 64.7]}
T9 = {"FineWeb-Edu": [77.7, 50.1, 74.9, 67.3, 39.5, 78.8, 45.8, 53.6, 43.0, 55.4, 59.0],
      "DCLM": [76.0, 49.2, 76.5, 70.2, 38.2, 80.8, 33.9, 55.2, 45.8, 56.0, 58.4],
      "Ours-mistral": [75.8, 49.2, 75.9, 66.9, 37.5, 80.1, 46.2, 46.9, 44.8, 53.2, 58.1],
      "Ours-nemotron-340B": [76.3, 50.3, 75.6, 67.5, 37.8, 80.2, 34.3, 54.0, 46.2, 54.9, 58.0],
      "Ours-ensembled": [78.0, 49.7, 75.3, 67.1, 37.2, 79.6, 45.7, 56.8, 44.8, 56.4, 59.4]}
T10 = {"LQ-Base": [67.7, 41.8, 75.2, 67.1, 37.4, 78.8, 45.3, 36.9, 41.0, 48.2, 52.5],
       "LQ-Synthetic": [71.3, 45.2, 75.0, 66.9, 37.4, 79.4, 46.2, 41.6, 42.8, 47.1, 54.0],
       "HQ-Base": [74.2, 47.7, 74.8, 66.9, 37.3, 78.2, 46.0, 47.3, 43.6, 53.4, 55.8],
       "HQ-Synthetic": [76.7, 49.2, 74.5, 67.3, 38.2, 78.8, 45.2, 47.9, 45.8, 53.6, 56.7]}
T7 = {"Trafilatura filtered": (55.4, 60.6), "Justext filtered": (54.1, 60.9), "Justext unfiltered": (55.5, 60.3), "Justext HQ-unfiltered": (57.5, 60.6)}


def avg(vals, idx):
    return sum(vals[i] for i in idx) / len(idx)


ALL10 = list(range(10))
IDX = {t: i for i, t in enumerate(TASKS)}
no_mmlu = [i for i in ALL10 if TASKS[i] != "MMLU"]
no_wino = [i for i in ALL10 if TASKS[i] != "W"]
no_siqa = [i for i in ALL10 if TASKS[i] != "SIQA"]

# "Avg" 열이 어느 과제 집합의 평균인지 찾기(정확도 한 자리 반올림이 모든 행에서 맞는 집합)
from itertools import combinations
def find_sets(T, k_range=range(5, 11)):
    out = []
    for k in k_range:
        for c in combinations(range(10), k):
            if all(abs(avg(v, c) - v[10]) <= 0.0501 for v in T.values()):
                out.append([TASKS[i] for i in c])
    return out
R["avg_column_definition"] = {
    "Table5": find_sets(T5), "Table6": find_sets(T6), "Table9": find_sets(T9), "Table10": find_sets(T10),
}
R["avg_recalc_10task"] = {
    "Table5": {k: round(avg(v, ALL10), 2) for k, v in T5.items()}, "Table6": {k: round(avg(v, ALL10), 2) for k, v in T6.items()},
    "Table9": {k: round(avg(v, ALL10), 2) for k, v in T9.items()}, "Table10": {k: round(avg(v, ALL10), 2) for k, v in T10.items()},
}
R["avg_paper"] = {"Table5": {k: v[10] for k, v in T5.items()}, "Table9": {k: v[10] for k, v in T9.items()}, "Table10": {k: v[10] for k, v in T10.items()}}


def diff_test(a, b, idx, name):
    """a - b, 과제별 차이, SE(독립 가정, 문항 표본 오차만), 평균 차이의 SE"""
    rows = {}
    var_sum = 0.0
    for i in idx:
        t = TASKS[i]
        p1_, p2_ = a[i] / 100, b[i] / 100
        s = math.sqrt(se(p1_, NQ[t]) ** 2 + se(p2_, NQ[t]) ** 2)
        d = a[i] - b[i]
        rows[t] = {"diff": round(d, 2), "se": round(s, 2), "z": round(d / s, 2), "p": z_to_p(d / s)}
        var_sum += s ** 2
    mean_d = avg(a, idx) - avg(b, idx)
    s_mean = math.sqrt(var_sum) / len(idx)
    # Holm
    ps = sorted((v["p"], t) for t, v in rows.items())
    m = len(ps)
    holm = {}
    running = 0.0
    for r_, (p, t) in enumerate(ps):
        adj = min(1.0, (m - r_) * p)
        running = max(running, adj)
        holm[t] = running
    for t in rows:
        rows[t]["holm_p"] = holm[t]
        rows[t]["p"] = float(f"{rows[t]['p']:.3g}")
        rows[t]["holm_p"] = float(f"{rows[t]['holm_p']:.3g}")
    return {"name": name, "tasks": rows, "mean_diff": round(mean_d, 2), "mean_diff_se": round(s_mean, 2),
            "mean_diff_z": round(mean_d / s_mean, 2), "n_tasks": len(idx)}


R["t5_HQ_vs_DCLM"] = diff_test(T5["Nemotron-CC-HQ"], T5["DCLM"], ALL10, "HQ - DCLM")
R["t5_NCC_vs_DCLM"] = diff_test(T5["Nemotron-CC"], T5["DCLM"], ALL10, "Nemotron-CC - DCLM")
R["t5_HQ_vs_FWE"] = diff_test(T5["Nemotron-CC-HQ"], T5["FineWebEdu"], ALL10, "HQ - FineWebEdu")
R["t6_ours_vs_llama"] = diff_test(T6["Nemotron-CC-15T"], T6["Llama3.1-8B"], ALL10, "ours15T - Llama3.1")

# 초록 서술 대조
hq, dc = T5["Nemotron-CC-HQ"], T5["DCLM"]
R["claims_abstract"] = {
    "HQ_minus_DCLM_MMLU": round(hq[9] - dc[9], 1), "HQ_minus_DCLM_avg": round(hq[10] - dc[10], 1),
    "ours_minus_Llama_MMLU": round(T6["Nemotron-CC-15T"][9] - T6["Llama3.1-8B"][9], 1),
    "ours_minus_Llama_ARC-C": round(T6["Nemotron-CC-15T"][1] - T6["Llama3.1-8B"][1], 1),
    "ours_minus_Llama_avg": round(T6["Nemotron-CC-15T"][10] - T6["Llama3.1-8B"][10], 1),
    "tasks_where_HQ_below_DCLM": [TASKS[i] for i in ALL10 if hq[i] < dc[i]],
    "tasks_where_HQ_below_FWE": [TASKS[i] for i in ALL10 if hq[i] < T5["FineWebEdu"][i]],
    "tasks_where_ours15T_below_Llama": [TASKS[i] for i in ALL10 if T6["Nemotron-CC-15T"][i] < T6["Llama3.1-8B"][i]],
}
# 이득의 구성: 객관식 지식 과제 5개(MMLU, CSQA, ARC-E, ARC-C, OBQA)
mc = ["MMLU", "CSQA", "ARC-E", "ARC-C", "OBQA"]
rest = [t for t in TASKS if t not in mc]
gain = {t: hq[IDX[t]] - dc[IDX[t]] for t in TASKS}
R["t5_gain_decomposition_HQ_vs_DCLM"] = {
    "per_task": {t: round(g, 1) for t, g in gain.items()},
    "avg_gain_from_mc5_pts": round(sum(gain[t] for t in mc) / 10, 2),
    "avg_gain_from_other5_pts": round(sum(gain[t] for t in rest) / 10, 2),
    "mc5_share_pct": round(sum(gain[t] for t in mc) / sum(gain.values()) * 100, 1),
}
gain_ncc = {t: T5["Nemotron-CC"][IDX[t]] - dc[IDX[t]] for t in TASKS}
R["t5_gain_decomposition_NCC_vs_DCLM"] = {t: round(g, 1) for t, g in gain_ncc.items()}

# 표 7: 추출기와 필터(MMLU는 문항 SE로, 평균은 8개 과제 SE 근사)
p_ref = [T5["DCLM"][IDX[t]] for t in ["ARC-E", "ARC-C", "HS", "W", "RACE", "PIQA", "CSQA", "OBQA"]]
n_ref = [NQ[t] for t in ["ARC-E", "ARC-C", "HS", "W", "RACE", "PIQA", "CSQA", "OBQA"]]
se_avg8 = math.sqrt(sum(se(p / 100, n) ** 2 for p, n in zip(p_ref, n_ref))) / 8
se_mmlu = se(0.55, NQ["MMLU"])
R["table7"] = {
    "se_MMLU_single_pt": round(se_mmlu, 2), "se_avg8_single_pt": round(se_avg8, 2),
    "pairs": {},
}
names7 = list(T7)
for a_, b_ in [("Justext HQ-unfiltered", "Justext unfiltered"), ("Justext HQ-unfiltered", "Justext filtered"),
               ("Justext unfiltered", "Justext filtered"), ("Trafilatura filtered", "Justext filtered"),
               ("Justext unfiltered", "Trafilatura filtered")]:
    dm = T7[a_][0] - T7[b_][0]
    da = T7[a_][1] - T7[b_][1]
    R["table7"]["pairs"][f"{a_} - {b_}"] = {
        "MMLU_diff": round(dm, 1), "MMLU_z": round(dm / (math.sqrt(2) * se_mmlu), 2),
        "avg8_diff": round(da, 1), "avg8_z": round(da / (math.sqrt(2) * se_avg8), 2)}

# 표 8: 겹침
inter, fwe_only, dclm_only = 1_152_821, 4_022_294, 6_184_540
union = inter + fwe_only + dclm_only
R["table8"] = {
    "union": union, "union_paper": 11_359_655, "sum_check": union == 11_359_655,
    "pct": [round(x / union * 100, 2) for x in (inter, fwe_only, dclm_only)],
    "FWE_total": inter + fwe_only, "DCLM_total": inter + dclm_only,
    "overlap_share_of_FWE_pct": round(inter / (inter + fwe_only) * 100, 1),
    "overlap_share_of_DCLM_pct": round(inter / (inter + dclm_only) * 100, 1),
    "jaccard_pct": round(inter / union * 100, 2),
}

# 표 9: 평균 정의에 따른 순위 변화
def rank(T, idx):
    return sorted(((round(avg(v, idx), 2), k) for k, v in T.items()), reverse=True)
R["table9"] = {
    "rank_paper_avg": sorted(((v[10], k) for k, v in T9.items()), reverse=True),
    "rank_9task_no_MMLU": rank(T9, no_mmlu), "rank_10task": rank(T9, ALL10), "rank_9task_no_SIQA": rank(T9, no_siqa),
    "SIQA_values": {k: v[IDX["SIQA"]] for k, v in T9.items()},
    "SIQA_chance_3choice_pct": 33.3,
}
ens, dcl = T9["Ours-ensembled"], T9["DCLM"]
R["table9"]["ens_minus_DCLM_no_SIQA_9task"] = round(avg(ens, no_siqa) - avg(dcl, no_siqa), 2)
R["table9"]["ens_minus_FWE_9task_no_MMLU"] = round(avg(ens, no_mmlu) - avg(T9["FineWeb-Edu"], no_mmlu), 2)
R["table9"]["ens_vs_FWE_test_10task"] = diff_test(ens, T9["FineWeb-Edu"], ALL10, "ens - FWE")["mean_diff_z"]
R["table9"]["ens_vs_DCLM_test_10task"] = diff_test(ens, dcl, ALL10, "ens - DCLM")["mean_diff_z"]
R["table9"]["ens_vs_FWE_MMLU_z"] = diff_test(ens, T9["FineWeb-Edu"], ALL10, "")["tasks"]["MMLU"]["z"]
R["table9"]["ens_vs_FWE_no_SIQA_mean_z"] = diff_test(ens, T9["FineWeb-Edu"], no_siqa, "")["mean_diff_z"]

# 표 10: 합성 효과
R["table10"] = {
    "avg9_no_wino": {k: round(avg(v, no_wino), 2) for k, v in T10.items()},
    "gain_LQ_synth_paper": round(T10["LQ-Synthetic"][10] - T10["LQ-Base"][10], 2),
    "gain_LQ_synth_10task": round(avg(T10["LQ-Synthetic"], ALL10) - avg(T10["LQ-Base"], ALL10), 2),
    "gain_HQ_synth_paper": round(T10["HQ-Synthetic"][10] - T10["HQ-Base"][10], 2),
    "gain_HQ_synth_10task": round(avg(T10["HQ-Synthetic"], ALL10) - avg(T10["HQ-Base"], ALL10), 2),
    "LQ_synth_vs_base": diff_test(T10["LQ-Synthetic"], T10["LQ-Base"], ALL10, "LQ-Synth - LQ-Base"),
    "HQ_synth_vs_base": diff_test(T10["HQ-Synthetic"], T10["HQ-Base"], ALL10, "HQ-Synth - HQ-Base"),
    "text_claim_range_1.80_to_4.75": {t: round(T10["LQ-Synthetic"][IDX[t]] - T10["LQ-Base"][IDX[t]], 1) for t in ["ARC-E", "ARC-C", "OBQA", "CSQA"]},
}
# 합성 평균(HQ-Synthetic)이 LQ-Base 대비 어디서 오는지: 서로 다른 데이터 혼합이므로 단일 비교만

# ---------------------------------------------------------------- 그림 4 (그림에서 읽은 값)
fig4 = json.loads((ROOT / "analysis" / "fig4_reads.json").read_text())
vals = fig4["bucket_avg_acc"]
b = {int(k): v for k, v in vals.items()}
R["fig4"] = {
    "values": b, "b19_minus_b18": round(b[19] - b[18], 2), "b18_minus_b12": round(b[18] - b[12], 2),
    "range_12_to_17": round(max(b[i] for i in range(12, 18)) - min(b[i] for i in range(12, 18)), 2),
    "monotone_12_to_19": all(b[i] <= b[i + 1] for i in range(12, 19)),
    "note": "13개 과제 평균(부록 C). 과제 목록·문항 수를 몰라 문항 SE는 10개 과제 근사로 대신한다",
}
# 10개 과제 평균(정확도 약 55%) 문항 SE 근사: 같은 모델 쌍이 같은 문항을 푸는 독립 가정(상한)
p_mid = [0.45] * 10
se_avg10 = math.sqrt(sum(se(p, NQ[t]) ** 2 for p, t in zip(p_mid, TASKS))) / 10
R["fig4"]["se_avg10_single_pt_approx"] = round(se_avg10, 2)
R["fig4"]["b19_minus_b18_over_se_diff"] = round((b[19] - b[18]) / (math.sqrt(2) * se_avg10), 2)
R["fig4"]["b18_minus_b12_over_se_diff"] = round((b[18] - b[12]) / (math.sqrt(2) * se_avg10), 2)
R["fig4"]["buckets_shown"] = "12-19 (8개). 0-11의 점수와 5등급 경계 7, 12 근거는 그림에 없음"

# ---------------------------------------------------------------- 합성 비용 추정(FLOPs, 하한)
N_gen = 12.2e9   # Mistral NeMo 12B
N_tr = 8.0e9     # 8B 모델(근사)
in_tok = 403.0e9 + 451.3e9 * 5          # 저품질 1개 프롬프트, 고품질 5개 프롬프트의 입력(프롬프트 머리말 제외)
out_tok = (hi_syn + lo_syn) * 1e9
flops_syn = 2 * N_gen * (in_tok + out_tok)
hq_in = 451.3e9
hq_out = 499.5e9
flops_qa = 2 * N_gen * (hq_in + hq_out)
train_1T = 6 * N_tr * 1e12
train_15T = 6 * N_tr * 15e12
R["synthesis_cost_estimate"] = {
    "assumptions": "Mistral NeMo 12B(12.2B), 순전파 2N FLOPs/토큰(어텐션·KV 무시), 입력은 원문 토큰만(프롬프트 머리말 제외), 8B는 6ND",
    "input_tokens_B": round(in_tok / 1e9, 1), "output_tokens_B": round(out_tok / 1e9, 1),
    "synthesis_FLOPs": float(f"{flops_syn:.3g}"), "train_8B_1T_FLOPs": float(f"{train_1T:.3g}"), "train_8B_15T_FLOPs": float(f"{train_15T:.3g}"),
    "synthesis_over_1T_run": round(flops_syn / train_1T, 2), "synthesis_over_15T_run": round(flops_syn / train_15T, 3),
    "DiverseQA_only_FLOPs": float(f"{flops_qa:.3g}"), "DiverseQA_over_1T_run": round(flops_qa / train_1T, 2),
    "annealing_bucket_eval_20x50B_over_1T_run": round(20 * 50e9 * 6 * N_tr / train_1T, 2),
    "H100_hours_per_1T_run_paper": 1024 * 40,
}

# ---------------------------------------------------------------- 실행 수 집계
R["runs_8B_1T_counted_from_tables"] = {"Table5": 5, "Table7": 4, "Table9": 5, "Table10": 4, "sum": 18,
                                       "single_run_each_stated": False,
                                       "note": "시드 반복은 어느 표에도 언급이 없다"}

(ROOT / "analysis" / "nemotron_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print("ok", len(R))
