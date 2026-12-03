"""원문 Table 1·3(제로샷), Table 10(전체), Table 2(attention 층 수), Table 4·5(블록·머리 절제)의 재계산.
표 값은 원문 텍스트에서 옮겼다. 벤치마크 표본 수는 lm-evaluation-harness 표준 분할의 크기이며 원문에는 적혀 있지 않은 우리의 가정이다.
결과는 table_results.json. CPU, 1초 미만.
"""
import json
import math
import os
import sys

COLS = ["pile_ppl", "lambada_ppl", "lambada_acc", "hellaswag", "piqa", "arc_e", "arc_c", "winogrande", "openbookqa", "average"]
ACC = COLS[2:9]  # Average의 7개 정확도 열 (원문 부록 D.3: LAMBADA, HellaSwag, PIQA, Arc-C, Arc-E, WinoGrande, OpenBookQA)
# 표본 수 가정(lm-eval 표준 분할): lambada_openai 5153, hellaswag val 10042, piqa val 1838, arc_easy test 2376, arc_challenge test 1172, winogrande val 1267, openbookqa test 500
NS = {"lambada_acc": 5153, "hellaswag": 10042, "piqa": 1838, "arc_e": 2376, "arc_c": 1172, "winogrande": 1267, "openbookqa": 500}

T10 = {
    'Hybrid H3-130M': (None, 89.48, 25.8, 31.7, 64.2, 44.4, 24.2, 50.6, 27.0, 38.2),
    'Pythia-160M': (29.64, 38.1, 33.0, 30.2, 61.4, 43.2, 24.1, 51.9, 29.2, 39.0),
    'Mamba-130M': (10.56, 16.07, 44.3, 35.2, 64.5, 48.0, 24.2, 51.9, 28.8, 42.4),
    'Mamba-2-130M': (10.48, 16.86, 43.9, 35.3, 64.9, 47.4, 24.2, 52.1, 30.6, 42.6),
    'Hybrid H3-360M': (None, 12.58, 48.0, 41.5, 68.1, 51.4, 24.7, 54.1, 31.6, 45.6),
    'Pythia-410M': (9.95, 10.84, 51.4, 40.6, 66.9, 52.1, 24.6, 53.8, 30.0, 45.6),
    'Mamba-370M': (8.28, 8.14, 55.6, 46.5, 69.5, 55.1, 28.0, 55.3, 30.8, 48.7),
    'Mamba-2-370M': (8.21, 8.02, 55.8, 46.9, 70.5, 54.9, 26.9, 55.7, 32.4, 49.0),
    'Pythia-1B': (7.82, 7.92, 56.1, 47.2, 70.7, 57.0, 27.1, 53.5, 31.4, 49.0),
    'Mamba-790M': (7.33, 6.02, 62.7, 55.1, 72.1, 61.2, 29.5, 56.1, 34.2, 53.0),
    'Mamba-2-780M': (7.26, 5.86, 61.7, 54.9, 72.0, 61.0, 28.5, 60.2, 36.2, 53.5),
    'GPT-Neo 1.3B': (None, 7.5, 57.2, 48.9, 71.1, 56.2, 25.9, 54.9, 33.6, 49.7),
    'Hybrid H3-1.3B': (None, 11.25, 49.6, 52.6, 71.3, 59.2, 28.1, 56.9, 34.4, 50.3),
    'OPT-1.3B': (None, 6.64, 58.0, 53.7, 72.4, 56.7, 29.6, 59.5, 33.2, 51.9),
    'Pythia-1.4B': (7.51, 6.08, 61.7, 52.1, 71.0, 60.5, 28.5, 57.2, 30.8, 51.7),
    'RWKV4-1.5B': (7.7, 7.04, 56.4, 52.5, 72.4, 60.5, 29.4, 54.6, 34.0, 51.4),
    'Mamba-1.4B': (6.8, 5.04, 65.0, 59.1, 74.2, 65.5, 32.8, 61.5, 36.4, 56.4),
    'Mamba-2-1.3B': (6.66, 5.02, 65.7, 59.9, 73.2, 64.3, 33.3, 60.9, 37.8, 56.4),
    'GPT-Neo 2.7B': (None, 5.63, 62.2, 55.8, 72.1, 61.1, 30.2, 57.6, 33.2, 53.2),
    'Hybrid H3-2.7B': (None, 7.92, 55.7, 59.7, 73.3, 65.6, 32.3, 61.4, 33.6, 54.5),
    'OPT-2.7B': (None, 5.12, 63.6, 60.6, 74.8, 60.8, 31.3, 61.0, 35.2, 55.3),
    'Pythia-2.8B': (6.73, 5.04, 64.7, 59.3, 74.0, 64.1, 32.9, 59.7, 35.2, 55.7),
    'RWKV4-3B': (7.0, 5.24, 63.9, 59.6, 73.7, 67.8, 33.1, 59.6, 37.0, 56.4),
    'Mamba-2.8B': (6.22, 4.23, 69.2, 66.1, 75.2, 69.7, 36.3, 63.5, 39.6, 59.9),
    'Mamba-2-2.7B': (6.09, 4.1, 69.7, 66.6, 76.4, 69.6, 36.4, 64.0, 38.8, 60.2),
    'GPT-J-6B': (None, 4.1, 68.3, 66.3, 75.4, 67.0, 36.6, 64.1, 38.2, 59.4),
    'OPT-6.7B': (None, 4.25, 67.7, 67.2, 76.3, 65.6, 34.9, 65.5, 37.4, 59.2),
    'Pythia-6.9B': (6.51, 4.45, 67.1, 64.0, 75.2, 67.3, 35.5, 61.3, 38.0, 58.3),
    'RWKV4-7.4B': (6.31, 4.38, 67.2, 65.5, 76.1, 67.8, 37.5, 61.0, 40.2, 59.3),
}

T1 = {
    'Pythia-1B': (7.82, 7.92, 56.1, 47.2, 70.7, 57.0, 27.1, 53.5, 31.4, 49.0),
    'Mamba-790M': (7.33, 6.02, 62.7, 55.1, 72.1, 61.2, 29.5, 56.1, 34.2, 53.0),
    'Mamba-2-780M': (7.26, 5.86, 61.7, 54.9, 72.0, 61.0, 28.5, 60.2, 36.2, 53.5),
    'Hybrid H3-1.3B': (None, 11.25, 49.6, 52.6, 71.3, 59.2, 28.1, 56.9, 34.4, 50.3),
    'Pythia-1.4B': (7.51, 6.08, 61.7, 52.1, 71.0, 60.5, 28.5, 57.2, 30.8, 51.7),
    'RWKV4-1.5B': (7.7, 7.04, 56.4, 52.5, 72.4, 60.5, 29.4, 54.6, 34.0, 51.4),
    'Mamba-1.4B': (6.8, 5.04, 65.0, 59.1, 74.2, 65.5, 32.8, 61.5, 36.4, 56.4),
    'Mamba-2-1.3B': (6.66, 5.02, 65.7, 59.9, 73.2, 64.3, 33.3, 60.9, 37.8, 56.4),
    'Hybrid H3-2.7B': (None, 7.92, 55.7, 59.7, 73.3, 65.6, 32.3, 61.4, 33.6, 54.5),
    'Pythia-2.8B': (6.73, 5.04, 64.7, 59.3, 74.0, 64.1, 32.9, 59.7, 35.2, 55.7),
    'RWKV4-3B': (7.0, 5.24, 63.9, 59.6, 73.7, 67.8, 33.1, 59.6, 37.0, 56.4),
    'Mamba-2.8B': (6.22, 4.23, 69.2, 66.1, 75.2, 69.7, 36.3, 63.5, 39.6, 59.9),
    'Mamba-2-2.7B': (6.09, 4.1, 69.7, 66.6, 76.4, 69.6, 36.4, 64.0, 38.8, 60.2),
}

T3 = {
    'Transformer++': (6.13, 3.99, 70.3, 66.4, 75.2, 67.7, 37.8, 63.9, 40.4, 60.2),
    'Mamba-2': (6.09, 4.1, 69.7, 66.6, 76.4, 69.6, 36.4, 64.0, 38.8, 60.2),
    'Mamba-2-MLP': (6.13, 4.18, 69.3, 65.0, 76.4, 68.1, 37.0, 63.1, 38.2, 59.6),
    'Mamba-2-Attention': (5.95, 3.85, 71.1, 67.8, 75.8, 69.9, 37.8, 65.3, 39.0, 61.0),
    'Mamba-2-MLP-Attention': (6.0, 3.95, 70.0, 66.6, 75.4, 70.6, 38.6, 64.6, 39.2, 60.7),
}

# Mamba 논문(arXiv:2312.00752) Table 3의 Mamba 행(LAMBADA ppl, LAMBADA acc, HellaSwag, PIQA, Arc-E, Arc-C, WinoGrande). mamba/analysis/table3_recompute.py에서 옮김
MAMBA1_PAPER = {
    "Mamba-130M": (16.07, 44.3, 35.3, 64.5, 48.0, 24.3, 51.9),
    "Mamba-370M": (8.14, 55.6, 46.5, 69.5, 55.1, 28.0, 55.3),
    "Mamba-790M": (6.02, 62.7, 55.1, 72.1, 61.2, 29.5, 56.1),
    "Mamba-1.4B": (5.04, 64.9, 59.1, 74.2, 65.5, 32.8, 61.5),
    "Mamba-2.8B": (4.23, 69.2, 66.1, 75.2, 69.7, 36.3, 63.5),
}
# Table 2: 350M, 48층, 7B 토큰, attention 층 수별 Pile 검증 perplexity
T2 = {0: 8.60, 1: 8.38, 2: 8.32, 3: 8.29, 4: 8.29, 5: 8.28, 6: 8.26, 7: 8.27, 9: 8.28, 11: 8.30, 15: 8.34, 24: 8.50, "Transformer++": 8.68}

R = {}
col = lambda row, name: row[COLS.index(name)]


def se(p, n):
    p = p / 100
    return 100 * math.sqrt(p * (1 - p) / n)


def avg7(row):
    return sum(col(row, c) for c in ACC) / 7


def diff(a, b):
    """모델 a - b: 열별 차이, 독립 근사 z, 평균 차이와 그 z (동일 문항이라 독립 가정은 SE를 키우는 쪽)."""
    d, z, v = {}, {}, 0.0
    for c in ACC:
        s2 = se(col(a, c), NS[c]) ** 2 + se(col(b, c), NS[c]) ** 2
        d[c] = round(col(a, c) - col(b, c), 2)
        z[c] = round(d[c] / math.sqrt(s2), 2)
        v += s2
    da = avg7(a) - avg7(b)
    return {"col_diff": d, "col_z": z, "avg_diff": round(da, 2), "avg_se": round(math.sqrt(v) / 7, 2), "avg_z": round(da / (math.sqrt(v) / 7), 2),
            "lambada_ppl_diff": round(col(a, "lambada_ppl") - col(b, "lambada_ppl"), 2)}


# (1) Average 열 재계산 (Table 10, 29행; Table 3, 5행)
chk = {}
for name, row in {**T10, **T3}.items():
    c = avg7(row)
    chk[name] = {"reported": col(row, "average"), "recomputed": round(c, 2), "abs_diff": round(abs(c - col(row, "average")), 2)}
R["average_check_table10_and_3"] = chk
R["average_max_abs_diff"] = max(v["abs_diff"] for v in chk.values())
R["average_rows_off_by_more_than_0.06"] = [k for k, v in chk.items() if v["abs_diff"] > 0.06]

# (2) Table 1 대 Table 10: 같은 모델의 값이 같은가 / Table 3의 Mamba-2와 Table 10의 Mamba-2-2.7B
mism = []
for n, v in T1.items():
    if tuple(T10[n]) != tuple(v):
        mism.append(n)
R["table1_rows_differing_from_table10"] = mism
R["table3_mamba2_equals_table10_mamba2_2.7B"] = tuple(T3["Mamba-2"]) == tuple(T10["Mamba-2-2.7B"])

# (3) Mamba-2 대 Mamba(Table 10 안), 크기별
pairs = [("130M", "Mamba-2-130M", "Mamba-130M"), ("370M", "Mamba-2-370M", "Mamba-370M"), ("780M/790M", "Mamba-2-780M", "Mamba-790M"),
         ("1.3B/1.4B", "Mamba-2-1.3B", "Mamba-1.4B"), ("2.7B/2.8B", "Mamba-2-2.7B", "Mamba-2.8B")]
m21 = {}
wins = 0
for sz, a, b in pairs:
    r = diff(T10[a], T10[b])
    r["reported_avg_diff"] = round(col(T10[a], "average") - col(T10[b], "average"), 2)
    r["columns_mamba2_better(of 7 acc)"] = sum(1 for c in ACC if r["col_diff"][c] > 0)
    r["columns_mamba2_worse(of 7 acc)"] = sum(1 for c in ACC if r["col_diff"][c] < 0)
    r["pile_ppl_diff"] = round(col(T10[a], "pile_ppl") - col(T10[b], "pile_ppl"), 2)
    m21[sz] = r
    wins += r["reported_avg_diff"] > 0
R["mamba2_vs_mamba1"] = m21
R["mamba2_strictly_higher_reported_average_in_sizes(of 5)"] = wins

# (4) Mamba-2 대 Pythia: 같은 크기와 두 배 크기
pp = [("Mamba-2-130M", ["Pythia-160M", "Pythia-410M"]), ("Mamba-2-370M", ["Pythia-410M", "Pythia-1B"]),
      ("Mamba-2-780M", ["Pythia-1B", "Pythia-1.4B"]), ("Mamba-2-1.3B", ["Pythia-1.4B", "Pythia-2.8B"]), ("Mamba-2-2.7B", ["Pythia-2.8B", "Pythia-6.9B"])]
m2p = {}
for a, bs in pp:
    for b in bs:
        r = diff(T10[a], T10[b])
        m2p[f"{a} vs {b}"] = {"avg_diff": r["avg_diff"], "avg_z": r["avg_z"], "reported_avg_diff": round(col(T10[a], "average") - col(T10[b], "average"), 2),
                              "cols_where_z_abs_gt_1.96": [c for c in ACC if abs(r["col_z"][c]) > 1.96]}
R["mamba2_vs_pythia"] = m2p

# (5) 초록·서문: Mamba-2 2.7B가 Mamba-2.8B, Pythia-2.8B, Pythia-6.9B를 앞선다
R["claim_2.7B_beats"] = {b: diff(T10["Mamba-2-2.7B"], T10[b])["avg_diff"] for b in ("Mamba-2.8B", "Pythia-2.8B", "Pythia-6.9B", "GPT-J-6B", "OPT-6.7B", "RWKV4-7.4B")}
R["claim_2.7B_beats_z"] = {b: diff(T10["Mamba-2-2.7B"], T10[b])["avg_z"] for b in ("Mamba-2.8B", "Pythia-2.8B", "Pythia-6.9B", "GPT-J-6B", "OPT-6.7B", "RWKV4-7.4B")}

# (6) Mamba 논문 Table 3의 Mamba 값과 이 논문 Table 10의 Mamba 값
cmp_ = {}
for k, v in MAMBA1_PAPER.items():
    here = T10[k]
    cmp_[k] = {c: round(col(here, c) - x, 2) for c, x in zip(COLS[1:8], v) if abs(col(here, c) - x) > 1e-9}
R["mamba1_rows_here_minus_mamba1_paper(nonzero only)"] = cmp_

# (7) Table 3 하이브리드
t3 = {}
for name in ("Mamba-2", "Mamba-2-MLP", "Mamba-2-Attention", "Mamba-2-MLP-Attention"):
    r = diff(T3[name], T3["Transformer++"])
    t3[name + " vs Transformer++"] = {"avg_diff": r["avg_diff"], "avg_z": r["avg_z"], "col_diff": r["col_diff"], "pile_ppl_diff": round(col(T3[name], "pile_ppl") - col(T3["Transformer++"], "pile_ppl"), 2)}
r = diff(T3["Mamba-2-Attention"], T3["Mamba-2"])
t3["Mamba-2-Attention vs Mamba-2"] = {"avg_diff": r["avg_diff"], "avg_z": r["avg_z"], "col_diff": r["col_diff"], "col_z": r["col_z"], "pile_ppl_diff": round(col(T3["Mamba-2-Attention"], "pile_ppl") - col(T3["Mamba-2"], "pile_ppl"), 2)}
R["table3_hybrids"] = t3

# (8) Table 2
base = T2[0]
best = min((k for k in T2 if k != "Transformer++"), key=lambda k: T2[k])
R["table2"] = {"best_num_attn": best, "best_ppl": T2[best], "attn_fraction_at_best": round(best / 48, 3),
               "ppl_range_for_3_to_9_attn": [min(T2[k] for k in (3, 4, 5, 6, 7, 9)), max(T2[k] for k in (3, 4, 5, 6, 7, 9))],
               "improvement_vs_pure_mamba2_at_best": round(base - T2[best], 2), "relative_improvement_pct": round(100 * (base - T2[best]) / base, 2),
               "pure_mamba2_vs_transformer++": round(T2[0] - T2["Transformer++"], 2),
               "attn_layers_within_0.03_of_best": [k for k in T2 if k != "Transformer++" and T2[k] - T2[best] <= 0.03 + 1e-9]}

# (9) Table 5 / 4의 차이 크기 (시드 수는 원문에 없음)
R["table5_ppl_spreads"] = {"125M_MIS_vs_best_other": round(11.66 - 11.66, 2), "125M_MQA_minus_MVA": round(12.62 - 11.66, 2), "125M_MKA_minus_MVA": round(12.59 - 11.66, 2),
                           "360M_MQA_minus_MVA": round(9.33 - 8.73, 2), "360M_MKA_minus_MVA": round(9.36 - 8.73, 2), "125M_MHA_minus_MVA(as printed)": round(12.06 - 11.66, 2)}
R["table4_ppl"] = {"mamba1_block": 11.76, "+norm": 11.54, "parallel_no_norm": 11.66, "mamba2_block": 11.49, "parallel_effect_no_norm": round(11.76 - 11.66, 2), "norm_effect_parallel": round(11.66 - 11.49, 2)}

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "table_results.json"), "w") as f:
    json.dump(R, f, indent=1, ensure_ascii=False)
print(json.dumps(R, indent=1, ensure_ascii=False))
