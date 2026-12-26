"""Chain-of-Thought Prompting (arXiv:2201.11903 v6) 표 재계산과 검산.

입력은 논문 부록 표 1–7의 인쇄값(아래 상수, 손으로 옮김)이고 모델 호출은 없다. 결과는 analysis/recompute_results.json.
  §1 표 사이 정합(표 1 대 표 2, 표 3 가중평균 대 표 2 MAWPS, 표 6·7 대 표 2·4·5, 본문 숫자 대 표)
  §2 정확도 격자 검사(문항 수 N에서 인쇄값이 가능한 비율인지), N 미기재 과제의 N 후보
  §3 표본 오차: 칸별 Wilson 구간, 사고 사슬 대 표준 격차의 비짝 z(보수적), Holm 보정
  §4 "규모에서 나타남" 점검: 규모별 부호·유의성, 우연 수준 아래 칸, 로짓 척도 증가분, 기하 합성 모형
  §5 예시·주석자 민감도(표 6·7), 절제(표 6·7)
  §6 SOTA 주장과 선행 최고 대 사고 사슬 격차
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   (numpy, scipy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- 표 2 (산술), 표준 / 사고 사슬
ARITH_COLS = ["GSM8K", "SVAMP", "ASDiv", "AQuA", "MAWPS"]
ARITH_N = {"GSM8K": 1319, "SVAMP": 1000, "ASDiv": 2096, "AQuA": 254, "MAWPS": 562 + 508 + 395 + 600}
SUB_N = {"SingleOp": 562, "SingleEq": 508, "AddSub": 395, "MultiArith": 600}
# (계열, 크기 B, 이름): [(표준, CoT) x 5 열]
T2 = {
    ("UL2", 20): [(4.1, 4.4), (10.1, 12.5), (16.0, 16.9), (20.5, 23.6), (16.6, 19.1)],
    ("LaMDA", 0.42): [(2.6, 0.4), (2.5, 1.6), (3.2, 0.8), (23.5, 8.3), (3.2, 0.9)],
    ("LaMDA", 2): [(3.6, 1.9), (3.3, 2.4), (4.1, 3.8), (22.9, 17.7), (3.9, 3.1)],
    ("LaMDA", 8): [(3.2, 1.6), (4.3, 3.4), (5.9, 5.0), (22.8, 18.6), (5.3, 4.8)],
    ("LaMDA", 68): [(5.7, 8.2), (13.6, 18.8), (21.8, 23.1), (22.3, 20.2), (21.6, 30.6)],
    ("LaMDA", 137): [(6.5, 14.3), (29.5, 37.5), (40.1, 46.6), (25.5, 20.6), (43.2, 57.9)],
    ("GPT-3", 0.35): [(2.2, 0.5), (1.4, 0.8), (2.1, 0.8), (18.1, 8.7), (2.4, 1.1)],
    ("GPT-3", 1.3): [(2.4, 0.5), (1.5, 1.7), (2.6, 1.4), (12.6, 4.3), (3.1, 1.7)],
    ("GPT-3", 6.7): [(4.0, 2.4), (6.1, 3.1), (8.6, 3.6), (15.4, 13.4), (8.8, 3.5)],
    ("GPT-3", 175): [(15.6, 46.9), (65.7, 68.9), (70.3, 71.3), (24.8, 35.8), (72.7, 87.1)],
    ("Codex", None): [(19.7, 63.1), (69.9, 76.4), (74.0, 80.4), (29.5, 45.3), (78.7, 92.6)],
    ("PaLM", 8): [(4.9, 4.1), (15.1, 16.8), (23.7, 25.2), (19.3, 21.7), (26.2, 30.5)],
    ("PaLM", 62): [(9.6, 29.9), (48.2, 46.7), (58.7, 61.9), (25.6, 22.4), (61.8, 80.3)],
    ("PaLM", 540): [(17.9, 56.9), (69.4, 79.0), (72.1, 73.9), (25.2, 35.8), (79.2, 93.3)],
}
# 표 3 MAWPS 부분집합 (표준, CoT) x [SingleOp, SingleEq, AddSub, MultiArith]
T3 = {
    ("UL2", 20): [(24.9, 27.2), (18.0, 20.2), (18.5, 18.2), (5.0, 10.7)],
    ("LaMDA", 0.42): [(2.8, 1.0), (2.4, 0.4), (1.9, 0.7), (5.8, 1.5)],
    ("LaMDA", 2): [(4.6, 4.1), (2.4, 3.3), (2.7, 3.2), (5.8, 1.8)],
    ("LaMDA", 8): [(8.0, 7.0), (4.5, 4.4), (3.4, 5.2), (5.2, 2.4)],
    ("LaMDA", 68): [(36.5, 40.8), (23.9, 26.0), (17.3, 23.2), (8.7, 32.4)],
    ("LaMDA", 137): [(73.2, 76.2), (48.8, 58.7), (43.0, 51.9), (7.6, 44.9)],
    ("GPT-3", 0.35): [(3.2, 1.8), (2.0, 0.2), (2.0, 1.5), (2.3, 0.8)],
    ("GPT-3", 1.3): [(5.3, 3.0), (2.4, 1.6), (2.3, 1.5), (2.2, 0.5)],
    ("GPT-3", 6.7): [(13.5, 3.9), (8.7, 4.9), (8.6, 2.5), (4.5, 2.8)],
    ("GPT-3", 175): [(90.9, 88.8), (82.7, 86.6), (83.3, 81.3), (33.8, 91.7)],
    ("Codex", None): [(93.1, 91.8), (86.8, 93.1), (90.9, 89.1), (44.0, 96.2)],
    ("PaLM", 8): [(41.8, 46.6), (29.5, 28.2), (29.4, 31.4), (4.2, 15.8)],
    ("PaLM", 62): [(87.9, 85.6), (77.2, 83.5), (74.7, 78.2), (7.3, 73.7)],
    ("PaLM", 540): [(94.1, 94.1), (86.5, 92.3), (93.9, 91.9), (42.2, 94.7)],
}
# 표 1 (다섯 모델): 표준, CoT, CoT+계산기, 괄호 안 차이
T1 = {
    "UL2 20B": ("UL2", 20, [(4.1, 4.4, 0.3, 6.9), (10.1, 12.5, 2.4, 28.3), (16.0, 16.9, 0.9, 34.3), (20.5, 23.6, 3.1, 23.6), (16.6, 19.1, 2.5, 42.7)]),
    "LaMDA 137B": ("LaMDA", 137, [(6.5, 14.3, 7.8, 17.8), (29.5, 37.5, 8.0, 42.1), (40.1, 46.6, 6.5, 53.4), (25.5, 20.6, -4.9, 20.6), (43.2, 57.9, 14.7, 69.3)]),
    "GPT-3 175B": ("GPT-3", 175, [(15.6, 46.9, 31.3, 49.6), (65.7, 68.9, 3.2, 70.3), (70.3, 71.3, 1.0, 71.1), (24.8, 35.8, 11.0, 35.8), (72.7, 87.1, 14.4, 87.5)]),
    "Codex": ("Codex", None, [(19.7, 63.1, 43.4, 65.4), (69.9, 76.4, 6.5, 77.0), (74.0, 80.4, 6.4, 80.0), (29.5, 45.3, 15.8, 45.3), (78.7, 92.6, 13.9, 93.3)]),
    "PaLM 540B": ("PaLM", 540, [(17.9, 56.9, 39.0, 58.6), (69.4, 79.0, 9.6, 79.8), (72.1, 73.9, 1.8, 72.6), (25.2, 35.8, 10.6, 35.8), (79.2, 93.3, 14.2, 93.5)]),
}
PRIOR_BEST = {"GSM8K": 55.0, "SVAMP": 57.4, "ASDiv": 75.3, "AQuA": 37.9, "MAWPS": 88.4}

# ----------------------------------------------------------------------------- 표 4, 5 (상식, 기호), (표준, CoT)
T4_COLS = ["CSQA", "StrategyQA", "Date", "Sports", "SayCan"]
T4 = {
    ("UL2", 20): [(34.2, 51.4), (59.0, 53.3), (13.5, 14.0), (57.9, 65.3), (20.0, 41.7)],
    ("LaMDA", 0.42): [(20.1, 19.2), (46.4, 24.9), (1.9, 1.6), (50.0, 49.7), (7.5, 7.5)],
    ("LaMDA", 2): [(20.2, 19.6), (52.6, 45.2), (8.0, 6.8), (49.3, 57.5), (8.3, 8.3)],
    ("LaMDA", 8): [(19.0, 20.3), (54.1, 46.8), (9.5, 5.4), (50.0, 52.1), (28.3, 33.3)],
    ("LaMDA", 68): [(37.0, 44.1), (59.6, 62.2), (15.5, 18.6), (55.2, 77.5), (35.0, 42.5)],
    ("LaMDA", 137): [(53.6, 57.9), (62.4, 65.4), (21.5, 26.8), (59.5, 85.8), (43.3, 46.6)],
    ("GPT-3", 0.35): [(14.7, 15.2), (20.6, 0.9), (4.3, 0.9), (33.8, 41.6), (12.5, 0.8)],
    ("GPT-3", 1.3): [(12.0, 19.2), (45.8, 35.7), (4.0, 1.4), (0.0, 26.9), (20.8, 9.2)],
    ("GPT-3", 6.7): [(19.0, 24.0), (53.6, 50.0), (8.9, 4.9), (0.0, 4.4), (17.5, 35.0)],
    ("GPT-3", 175): [(79.5, 73.5), (65.9, 65.4), (43.8, 52.1), (69.6, 82.4), (81.7, 87.5)],
    ("Codex", None): [(82.3, 77.9), (67.1, 73.2), (49.0, 64.8), (71.7, 98.5), (85.8, 88.3)],
    ("PaLM", 8): [(19.8, 24.9), (55.6, 53.5), (12.9, 13.1), (55.1, 75.2), (34.2, 40.0)],
    ("PaLM", 62): [(65.4, 68.1), (58.4, 63.4), (29.8, 44.7), (72.1, 93.6), (65.8, 70.0)],
    ("PaLM", 540): [(78.1, 79.9), (68.6, 77.8), (49.0, 65.3), (80.5, 95.4), (80.8, 91.7)],
}
T5_COLS = ["Concat2", "Concat3", "Concat4", "Coin2", "Coin3", "Coin4"]
T5 = {
    ("UL2", 20): [(0.6, 18.8), (0.0, 0.2), (0.0, 0.0), (70.4, 67.1), (51.6, 52.2), (48.7, 50.4)],
    ("LaMDA", 0.42): [(0.3, 1.6), (0.0, 0.0), (0.0, 0.0), (52.9, 49.6), (50.0, 50.5), (49.5, 49.1)],
    ("LaMDA", 2): [(2.3, 6.0), (0.0, 0.0), (0.0, 0.0), (54.9, 55.3), (47.4, 48.7), (49.8, 50.2)],
    ("LaMDA", 8): [(1.5, 11.5), (0.0, 0.0), (0.0, 0.0), (52.9, 55.5), (48.2, 49.6), (51.2, 50.6)],
    ("LaMDA", 68): [(4.4, 52.0), (0.0, 0.8), (0.0, 2.5), (56.2, 83.2), (50.4, 69.1), (50.9, 59.6)],
    ("LaMDA", 137): [(5.8, 77.5), (0.0, 34.4), (0.0, 13.5), (49.0, 99.6), (50.7, 91.0), (49.1, 74.5)],
    ("PaLM", 8): [(2.6, 18.8), (0.0, 0.0), (0.0, 0.2), (60.0, 74.4), (47.3, 57.1), (50.9, 51.8)],
    ("PaLM", 62): [(6.8, 85.0), (0.0, 59.6), (0.0, 13.4), (91.4, 96.8), (43.9, 91.0), (38.3, 72.4)],
    ("PaLM", 540): [(7.6, 99.4), (0.2, 94.8), (0.0, 63.0), (98.1, 100.0), (49.3, 98.6), (54.8, 90.2)],
}

# ----------------------------------------------------------------------------- 표 6, 7 (LaMDA 137B; 평균 ± 순서 SD, 5 시드)
T6_COLS = ["GSM8K", "SVAMP", "ASDiv", "MAWPS"]
T6_N = {"GSM8K": 1319, "SVAMP": 1000, "ASDiv": 2096, "MAWPS": 2065}
T6 = {
    "standard": [(6.5, 0.4), (29.5, 0.6), (40.1, 0.6), (43.2, 0.9)],
    "cot": [(14.3, 0.4), (36.7, 0.4), (46.6, 0.7), (57.9, 1.5)],
    "equation_only": [(5.4, 0.2), (35.1, 0.4), (45.9, 0.6), (50.1, 1.0)],
    "variable_compute_only": [(6.4, 0.3), (28.0, 0.6), (39.4, 0.4), (41.3, 1.1)],
    "reasoning_after_answer": [(6.1, 0.4), (30.7, 0.9), (38.6, 0.6), (43.6, 1.0)],
    "annotator_B": [(15.5, 0.6), (35.2, 0.4), (46.5, 0.4), (58.2, 1.0)],
    "annotator_C": [(17.6, 1.0), (37.5, 2.0), (48.7, 0.7), (60.1, 2.0)],
    "concise": [(11.1, 0.3), (38.7, 0.8), (48.0, 0.3), (59.6, 0.7)],
    "gsm8k_alpha": [(12.6, 0.6), (32.8, 1.1), (44.1, 0.9), (53.9, 1.1)],
    "gsm8k_beta": [(12.7, 0.5), (34.8, 1.1), (46.9, 0.6), (60.9, 0.8)],
    "gsm8k_gamma": [(12.6, 0.7), (35.6, 0.5), (44.4, 2.6), (54.2, 4.7)],
}
T7_COLS = ["Date", "Sports", "SayCan", "Concat", "Coin"]
T7 = {
    "standard": [(21.5, 0.6), (59.5, 3.0), (80.8, 1.8), (5.8, 0.6), (49.0, 2.1)],
    "cot": [(26.8, 2.1), (85.8, 1.8), (91.7, 1.4), (77.5, 3.8), (99.6, 0.3)],
    "variable_compute_only": [(21.3, 0.7), (61.6, 2.2), (74.2, 2.3), (7.2, 1.6), (50.7, 0.7)],
    "reasoning_after_answer": [(20.9, 1.0), (63.0, 2.0), (83.3, 0.6), (0.0, 0.0), (50.2, 0.5)],
    "annotator_B": [(27.4, 1.7), (75.4, 2.7), (88.3, 1.4), (76.0, 1.9), (77.5, 7.9)],
    "annotator_C": [(25.5, 2.5), (81.1, 3.6), (85.0, 1.8), (68.1, 2.2), (71.4, 11.1)],
}

# 본문·부록에 적힌 숫자(검산 대상)
TEXT_CLAIMS = {
    "fig9_62B_errors": {"semantic": (20, 6), "one_step": (18, 12), "other": (7, 4)},  # (오류 수, 540B가 고친 수)
    "D2_pct": {"calculator_only": 8, "symbol_mapping": 16, "one_step_missing": 22, "major": 54},
    "D2_major_count_of_50": 27,
}

results = {}


def pct_to_k(p, n):
    """인쇄값 p(%, 소수 1자리)를 반올림 또는 버림으로 만드는 정수 k의 집합."""
    ks = []
    for k in range(0, n + 1):
        v = 100.0 * k / n
        if abs(round(v + 1e-9, 1) - p) < 1e-6 or abs(math.floor(v * 10 + 1e-9) / 10 - p) < 1e-6:
            ks.append(k)
    return ks


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def two_prop_z(p1, p2, n1, n2):
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / n1 + 1 / n2))
    return (p2 - p1) / se


def holm(pvals, alpha=0.05):
    idx = np.argsort(pvals)
    m = len(pvals)
    rej = [False] * m
    for rank, i in enumerate(idx):
        if pvals[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


# =========================================================================== §1 표 사이 정합
def sec1():
    out = {}
    # (a) 표 1 대 표 2, 괄호 차이 재계산
    bad = []
    for name, (fam, size, rows) in T1.items():
        for col, (s, c, d, calc) in zip(ARITH_COLS, rows):
            s2, c2 = T2[(fam, size)][ARITH_COLS.index(col)]
            if (s, c) != (s2, c2):
                bad.append([name, col, "표1", (s, c), "표2", (s2, c2)])
            if abs(round(c - s, 1) - d) > 0.051:
                bad.append([name, col, "괄호 차이 인쇄", d, "재계산", round(c - s, 1)])
    out["table1_vs_table2_mismatches"] = bad
    # (b) 표 3 부분집합 가중평균 대 표 2 MAWPS
    rows = []
    for key, sub in T3.items():
        for j, label in enumerate(["standard", "cot"]):
            w = sum(SUB_N[n] * v[j] for n, v in zip(SUB_N, sub)) / sum(SUB_N.values())
            printed = T2[key][4][j]
            rows.append({"model": f"{key[0]} {key[1]}", "prompt": label, "weighted": round(w, 2), "printed_MAWPS": printed, "diff": round(w - printed, 2)})
    out["mawps_weighted_vs_printed"] = rows
    out["mawps_max_abs_diff"] = max(abs(r["diff"]) for r in rows)
    out["mawps_n_over_0.3"] = sum(abs(r["diff"]) > 0.3 for r in rows)
    # (c) 표 6·7 대 표 2·4·5 (LaMDA 137B)
    mism = []
    for i, col in enumerate(T6_COLS):
        j = ARITH_COLS.index(col)
        s2, c2 = T2[("LaMDA", 137)][j]
        if T6["standard"][i][0] != s2:
            mism.append([col, "standard", T6["standard"][i][0], s2])
        if T6["cot"][i][0] != c2:
            mism.append([col, "cot", T6["cot"][i][0], c2])
    for i, col in enumerate(["Date", "Sports", "SayCan", "Concat", "Coin"]):
        if col in T4_COLS:
            s4, c4 = T4[("LaMDA", 137)][T4_COLS.index(col)]
            # 표 7의 SayCan은 PaLM(본문)
            ref = T4[("PaLM", 540)][T4_COLS.index(col)] if col == "SayCan" else (s4, c4)
            if (T7["standard"][i][0], T7["cot"][i][0]) != ref:
                mism.append([col, "표7 대 표4", (T7["standard"][i][0], T7["cot"][i][0]), ref])
        else:
            k = 0 if col == "Concat" else 3
            ref = T5[("LaMDA", 137)][k]
            if (T7["standard"][i][0], T7["cot"][i][0]) != ref:
                mism.append([col, "표7 대 표5", (T7["standard"][i][0], T7["cot"][i][0]), ref])
    out["table6_7_vs_main_tables"] = mism
    # (d) 본문·부록 숫자 합
    f9 = TEXT_CLAIMS["fig9_62B_errors"]
    tot = sum(v[0] for v in f9.values())
    fixed = sum(v[1] for v in f9.values())
    out["fig9"] = {"total_errors": tot, "fixed_by_540B": fixed, "fixed_fraction": round(fixed / tot, 3),
                   "by_category_fixed_fraction": {k: round(v[1] / v[0], 3) for k, v in f9.items()}}
    d2 = TEXT_CLAIMS["D2_pct"]
    out["D2"] = {"sum_minor_categories": d2["calculator_only"] + d2["symbol_mapping"] + d2["one_step_missing"],
                 "major": d2["major"], "major_count_27_of_50_pct": 100 * 27 / 50,
                 "calculator_8pct_is_k_of_50": 0.08 * 50, "symbol_16pct_k": 0.16 * 50, "onestep_22pct_k": 0.22 * 50}
    # 표 1 대 부록 D.2 문장: LaMDA 137B GSM8K + 계산기
    out["lamda_gsm8k_calc"] = {"table1_ext_calc": 17.8, "appendix_D2_text": 17.3}
    # 본문 숫자 대 표 4
    out["strategyqa_text_vs_table4"] = {"text_PaLM540B_CoT": 75.6, "table4_and_fig7_PaLM540B_CoT": 77.8, "text_prior_best": 69.4}
    out["aqua_within_2pct_claim"] = {"PaLM_CoT": 35.8, "prior": 37.9, "gap": round(37.9 - 35.8, 1)}
    out["asdiv_gap"] = round(75.3 - 73.9, 1)
    return out


# =========================================================================== §2 정확도 격자
def sec2():
    """LaMDA 값은 5개 시드(예시 순서)의 평균이라 정수 k/N 격자에 없으므로 제외하고, 단일 실행인 UL2, GPT-3, Codex, PaLM만 검사한다."""
    out = {}
    single = lambda key: key[0] != "LaMDA"
    known = dict(ARITH_N)
    known.update(SUB_N)
    bad = {}
    for ci, col in enumerate(ARITH_COLS):
        n = known[col]
        miss, tot = [], 0
        for key, row in T2.items():
            if not single(key):
                continue
            for j, v in enumerate(row[ci]):
                tot += 1
                if not pct_to_k(v, n):
                    miss.append([f"{key[0]} {key[1]}", ["standard", "cot"][j], v])
        bad[col] = {"N": n, "checked_cells": tot, "unreachable_cells": miss}
    for ci, col in enumerate(SUB_N):
        n = SUB_N[col]
        miss, tot = [], 0
        for key, row in T3.items():
            if not single(key):
                continue
            for j, v in enumerate(row[ci]):
                tot += 1
                if not pct_to_k(v, n):
                    miss.append([f"{key[0]} {key[1]}", ["standard", "cot"][j], v])
        bad[col] = {"N": n, "checked_cells": tot, "unreachable_cells": miss}
    out["known_N_lattice"] = bad
    # 대조: LaMDA(5-시드 평균)의 AQuA 값 10개 중 k/254 격자 위에 있는 개수(격자 간격 0.39, 우연히 맞을 확률 약 25%)
    lam = [bool(pct_to_k(v, 254)) for key, row in T2.items() if key[0] == "LaMDA" for v in row[3]]
    out["lamda_aqua_on_lattice"] = [sum(lam), len(lam)]

    def consistent_Ns(values, cands):
        return [n for n in cands if all(pct_to_k(v, n) for v in values)]

    # SingleEq의 N 후보 (인쇄 508과 모순되는 칸이 있어서)
    vals = [v for key, row in T3.items() if single(key) for v in row[1]]
    out["SingleEq_candidate_N_300_800"] = consistent_Ns(vals, range(300, 801))[:20]
    cands = list(range(60, 1301))
    cols = {}
    for tbl, columns, T in [("T4", T4_COLS, T4), ("T5", T5_COLS, T5)]:
        for ci, col in enumerate(columns):
            vals = [v for key, row in T.items() if single(key) for v in row[ci]]
            ns = consistent_Ns(vals, cands)
            cols[col] = {"n_values": len(vals), "consistent_N_count_60_1300": len(ns), "smallest_consistent": ns[:10]}
    out["unknown_N_candidates"] = cols
    ext = {"Date": [359, 369], "Sports": [976, 986, 1000], "StrategyQA": [2289, 2290], "CSQA": [1221], "SayCan": [120]}
    chk = {}
    for col, ns in ext.items():
        ci = T4_COLS.index(col)
        vals = [v for key, row in T4.items() if single(key) for v in row[ci]]
        chk[col] = {str(n): all(pct_to_k(v, n) for v in vals) for n in ns}
    out["external_N_check_unverified_memory"] = chk
    return out


# =========================================================================== §3 표본 오차
def sec3():
    out = {}
    cells = []  # 산술 + MAWPS 부분집합
    for key, row in T2.items():
        for ci, col in enumerate(ARITH_COLS):
            s, c = row[ci]
            n = ARITH_N[col]
            cells.append(("T2", key, col, n, s, c))
    for key, row in T3.items():
        for ci, col in enumerate(SUB_N):
            s, c = row[ci]
            cells.append(("T3", key, col, SUB_N[col], s, c))
    zs, ps = [], []
    for t, key, col, n, s, c in cells:
        z = two_prop_z(s / 100, c / 100, n, n)
        zs.append(z)
        ps.append(2 * (1 - stats.norm.cdf(abs(z))))
    rej = holm(ps)
    res = []
    for (t, key, col, n, s, c), z, p, r in zip(cells, zs, ps, rej):
        res.append({"table": t, "model": f"{key[0]} {key[1]}", "col": col, "N": n, "std": s, "cot": c, "diff": round(c - s, 1),
                    "z_unpaired": round(z, 2), "p": float(f"{p:.3g}"), "holm_sig": bool(r), "sign": "+" if c > s else "-" if c < s else "0"})
    out["cells"] = res
    out["n_cells"] = len(res)
    out["n_holm_sig_pos"] = sum(1 for r in res if r["holm_sig"] and r["diff"] > 0)
    out["n_holm_sig_neg"] = sum(1 for r in res if r["holm_sig"] and r["diff"] < 0)
    out["n_not_sig"] = sum(1 for r in res if not r["holm_sig"])
    out["n_unadjusted_p05_pos"] = sum(1 for r in res if r["p"] < 0.05 and r["diff"] > 0)
    out["n_unadjusted_p05_neg"] = sum(1 for r in res if r["p"] < 0.05 and r["diff"] < 0)
    # 크기 구간별: 규모 >= 60B 대 < 60B (Codex, UL2 제외)
    def fam_ok(m):
        return m.startswith(("LaMDA", "GPT-3", "PaLM"))

    def big(m):
        return float(m.split()[1]) >= 60

    for label, f in [("small_lt60B", lambda m: fam_ok(m) and not big(m)), (">=60B", lambda m: fam_ok(m) and big(m))]:
        sub = [r for r in res if f(r["model"])]
        out[f"summary_{label}"] = {"cells": len(sub), "sig_pos": sum(1 for r in sub if r["holm_sig"] and r["diff"] > 0),
                                   "sig_neg": sum(1 for r in sub if r["holm_sig"] and r["diff"] < 0),
                                   "ns": sum(1 for r in sub if not r["holm_sig"]),
                                   "mean_diff": round(float(np.mean([r["diff"] for r in sub])), 2)}
    # Wilson 반폭: GSM8K, AQuA 등 최대 반폭
    hw = {}
    for col in ARITH_COLS:
        n = ARITH_N[col]
        hw[col] = {"N": n, "max_half_width_pp": round(max((wilson(round(p / 100 * n), n)[1] - wilson(round(p / 100 * n), n)[0]) * 50 for p in [50.0]), 2),
                   "half_width_at_15pp": round((wilson(round(0.15 * n), n)[1] - wilson(round(0.15 * n), n)[0]) * 50, 2),
                   "half_width_at_57pp": round((wilson(round(0.57 * n), n)[1] - wilson(round(0.57 * n), n)[0]) * 50, 2)}
    out["wilson_half_widths"] = hw
    # N 미기재 과제(표 4, 5)에서 비짝 z >= 1.96이 되는 N* (양쪽 같은 N)
    def n_star(s, c):
        d = abs(c - s) / 100
        pbar = (s + c) / 200
        if d == 0:
            return None
        return math.ceil(2 * 1.96**2 * pbar * (1 - pbar) / d**2)

    nstar = []
    for tbl, cols, T in [("T4", T4_COLS, T4), ("T5", T5_COLS, T5)]:
        for key, row in T.items():
            for ci, col in enumerate(cols):
                s, c = row[ci]
                nstar.append({"table": tbl, "model": f"{key[0]} {key[1]}", "col": col, "std": s, "cot": c, "diff": round(c - s, 1), "N_star": n_star(s, c)})
    out["n_star_cells"] = nstar
    # PaLM 540B 상식·기호 격차의 N*
    out["n_star_PaLM540"] = [r for r in nstar if r["model"] == "PaLM 540"]
    return out


# =========================================================================== §4 규모 점검
def sec4():
    out = {}
    # (a) 계열별 유의 + 가 처음 나타나는 크기 (산술 열마다)
    s3 = sec3()
    by = {}
    for r in s3["cells"]:
        if r["table"] != "T2":
            continue
        by.setdefault((r["model"].split()[0], r["col"]), []).append(r)
    first_sig = {}
    for (fam, col), rows in by.items():
        if fam in ("UL2", "Codex"):
            continue
        rows = sorted(rows, key=lambda r: float(r["model"].split()[1]))
        first = next((r["model"] for r in rows if r["holm_sig"] and r["diff"] > 0), None)
        first_sig[f"{fam}/{col}"] = {"first_sig_positive": first, "diffs": [(r["model"].split()[1], r["diff"], r["holm_sig"]) for r in rows]}
    out["first_significant_gain"] = first_sig
    # (b) 우연 수준 아래 칸 (파싱 실패 징후)
    below = []
    # AQuA는 보기 5개 -> 우연 20%
    for key, row in T2.items():
        for j, v in enumerate(row[3]):
            n = ARITH_N["AQuA"]
            k = round(v / 100 * n)
            lo, hi = wilson(k, n)
            if hi < 0.20:
                below.append({"task": "AQuA(5지선다, 우연 20%)", "model": f"{key[0]} {key[1]}", "prompt": ["standard", "cot"][j], "value": v, "wilson_hi": round(100 * hi, 1)})
    # 이진 과제(StrategyQA, Sports): 우연 50%, N 미기재 -> 값이 우연 50%보다 낮은 칸과 N=100 가정 이항 p
    for ci, col in [(1, "StrategyQA"), (3, "Sports")]:
        for key, row in T4.items():
            for j, v in enumerate(row[ci]):
                if v < 45.0:
                    k = round(v / 100 * 100)
                    p = float(stats.binom.cdf(k, 100, 0.5))
                    below.append({"task": f"{col}(이진, 우연 50%)", "model": f"{key[0]} {key[1]}", "prompt": ["standard", "cot"][j], "value": v, "binom_p_if_N100": float(f"{p:.2g}")})
    out["below_chance_cells"] = below
    # 우연 수준 추측만 하는 모델이 파싱 가능한 답을 내는 비율 u를 가정할 때, 정확도 = chance * u. 따라서 u <= acc / chance (위 칸에서 파싱 불가 비율의 하한 1 - acc/chance)
    unparsed = []
    for tag, ci, chance, T in [("AQuA", 3, 20.0, T2), ("StrategyQA", 1, 50.0, T4), ("Sports", 3, 50.0, T4)]:
        for key, row in T.items():
            for j, v in enumerate(row[ci]):
                if v < chance * 0.9:
                    unparsed.append({"task": tag, "model": f"{key[0]} {key[1]}", "prompt": ["standard", "cot"][j], "acc": v,
                                     "unparsed_lower_bound_pct": round(100 * (1 - v / chance), 1)})
    out["unparsed_lower_bound_if_chance_guess"] = unparsed
    # SayCan 7.5%: 이산 동작열이라 우연 수준 미정의 -> 제외
    # (c) 로짓 척도 증가분(10배 규모당) : 계열 내 인접 크기
    def decades(a, b):
        return math.log10(b / a)

    logit_rows = {}
    for fam in ["LaMDA", "GPT-3", "PaLM"]:
        keys = sorted([k for k in T2 if k[0] == fam], key=lambda k: k[1])
        for ci, col in enumerate(ARITH_COLS):
            for j, lab in enumerate(["standard", "cot"]):
                seq = [(k[1], T2[k][ci][j]) for k in keys]
                inc = []
                for (a, pa), (b, pb) in zip(seq, seq[1:]):
                    inc.append({"from_to": f"{a}->{b}", "decades": round(decades(a, b), 2), "dlogit": round(logit(pb / 100) - logit(pa / 100), 2),
                                "dlogit_per_decade": round((logit(pb / 100) - logit(pa / 100)) / decades(a, b), 2)})
                logit_rows[f"{fam}/{col}/{lab}"] = inc
    out["logit_increments"] = logit_rows
    # 사고 사슬 - 표준의 로짓 격차(규모별): PaLM, LaMDA
    gap = {}
    for fam in ["LaMDA", "GPT-3", "PaLM"]:
        keys = sorted([k for k in T2 if k[0] == fam], key=lambda k: k[1])
        for ci, col in enumerate(ARITH_COLS):
            gap[f"{fam}/{col}"] = [(k[1], round(logit(T2[k][ci][1] / 100) - logit(T2[k][ci][0] / 100), 2)) for k in keys]
    out["logit_gap_cot_minus_std"] = gap
    # PaLM GSM8K: CoT 이득 중 62B에서 이미 얻은 비율
    pg = {}
    for ci, col in enumerate(ARITH_COLS):
        g8 = T2[("PaLM", 8)][ci][1] - T2[("PaLM", 8)][ci][0]
        g62 = T2[("PaLM", 62)][ci][1] - T2[("PaLM", 62)][ci][0]
        g540 = T2[("PaLM", 540)][ci][1] - T2[("PaLM", 540)][ci][0]
        pg[col] = {"gain_8B": round(g8, 1), "gain_62B": round(g62, 1), "gain_540B": round(g540, 1), "share_of_540B_gain_at_62B": round(g62 / g540, 2) if g540 > 0 else None}
    out["palm_gain_by_size"] = pg
    # (d) 기호 과제 길이 일반화: 기하 합성 모형 (L=2 정확도에서 예측) 대 관측
    geo = {}
    for key in [("PaLM", 62), ("PaLM", 540), ("LaMDA", 137), ("LaMDA", 68)]:
        row = T5[key]
        a2, a3, a4 = row[0][1] / 100, row[1][1] / 100, row[2][1] / 100
        geo[f"{key[0]} {key[1]} concat"] = {"observed": [round(100 * a2, 1), round(100 * a3, 1), round(100 * a4, 1)],
                                          "geometric_pred_from_L2": [round(100 * a2, 1), round(100 * a2 ** 1.5, 1), round(100 * a2 ** 2, 1)]}
        # 동전 던지기: 독립 뒤집기 오류 e 하에서 acc = 0.5(1+(1-2e)^L)
        c2, c3, c4 = row[3][1] / 100, row[4][1] / 100, row[5][1] / 100
        s2 = 2 * c2 - 1
        r = s2 ** 0.5 if s2 > 0 else 0.0
        geo[f"{key[0]} {key[1]} coin"] = {"observed": [round(100 * c2, 1), round(100 * c3, 1), round(100 * c4, 1)],
                                        "independent_flip_error_pred": [round(100 * c2, 1), round(100 * 0.5 * (1 + r**3), 1), round(100 * 0.5 * (1 + r**4), 1)]}
    out["length_generalization_geometric"] = geo
    # 표준 프롬프트 동전 던지기: L=2 정확도 대 L=3,4
    out["coin_standard_prompt"] = {f"{k[0]} {k[1]}": [T5[k][3][0], T5[k][4][0], T5[k][5][0]] for k in [("PaLM", 540), ("PaLM", 62), ("UL2", 20)]}
    # (e) 크기 축 해상도: 계열별 크기 수와 인접 크기 비
    res = {}
    for fam in ["LaMDA", "GPT-3", "PaLM"]:
        sizes = sorted(k[1] for k in T2 if k[0] == fam)
        res[fam] = {"sizes": sizes, "ratios": [round(b / a, 1) for a, b in zip(sizes, sizes[1:])]}
    out["size_axis"] = res
    # (f) 같은 크기 다른 모델: Codex 대 text-davinci-002 (둘 다 175B 급이라고 가정), GSM8K
    out["codex_vs_davinci"] = {"GSM8K": {"davinci002": T2[("GPT-3", 175)][0][1], "codex": T2[("Codex", None)][0][1],
                                          "z_unpaired": round(two_prop_z(T2[("GPT-3", 175)][0][1] / 100, T2[("Codex", None)][0][1] / 100, 1319, 1319), 2)}}
    return out


# =========================================================================== §5 민감도·절제
def sec5():
    out = {}
    sens = {}
    for i, col in enumerate(T6_COLS):
        n = T6_N[col]
        std, cot = T6["standard"][i][0], T6["cot"][i][0]
        variants = {k: v[i][0] for k, v in T6.items() if k in ("annotator_B", "annotator_C", "concise", "gsm8k_alpha", "gsm8k_beta", "gsm8k_gamma", "cot")}
        lo_k = min(variants, key=variants.get)
        hi_k = max(variants, key=variants.get)
        se1 = math.sqrt(cot / 100 * (1 - cot / 100) / n) * 100
        order_sd = T6["cot"][i][1]
        sens[col] = {"N": n, "std": std, "cot_main": cot, "min_variant": [lo_k, variants[lo_k]], "max_variant": [hi_k, variants[hi_k]],
                     "variant_range_pp": round(variants[hi_k] - variants[lo_k], 1), "gain_main_pp": round(cot - std, 1),
                     "min_variant_gain_pp": round(variants[lo_k] - std, 1),
                     "range_over_gain": round((variants[hi_k] - variants[lo_k]) / (cot - std), 2),
                     "order_sd_main": order_sd, "sampling_se_pp": round(se1, 2),
                     "all_variants_above_std": all(v > std for v in variants.values()),
                     "min_variant_z_vs_std": round(two_prop_z(std / 100, variants[lo_k] / 100, n, n), 2)}
    out["table6_exemplar_sensitivity"] = sens
    # 표 7 (N 미기재): 범위
    s7 = {}
    for i, col in enumerate(T7_COLS):
        std, cot = T7["standard"][i][0], T7["cot"][i][0]
        v = {k: vv[i][0] for k, vv in T7.items() if k in ("cot", "annotator_B", "annotator_C")}
        s7[col] = {"std": std, "cot_A": cot, "B": v["annotator_B"], "C": v["annotator_C"], "range_pp": round(max(v.values()) - min(v.values()), 1),
                   "gain_A": round(cot - std, 1), "min_gain": round(min(v.values()) - std, 1), "sd_A": T7["cot"][i][1], "sd_B": T7["annotator_B"][i][1], "sd_C": T7["annotator_C"][i][1]}
    out["table7_annotator_sensitivity"] = s7
    # 절제: 표준에 대한 격차(z), CoT 격차 대비 회복 비율
    abl = {}
    for i, col in enumerate(T6_COLS):
        n = T6_N[col]
        std, cot = T6["standard"][i][0], T6["cot"][i][0]
        for k in ("equation_only", "variable_compute_only", "reasoning_after_answer"):
            v = T6[k][i][0]
            abl[f"{col}/{k}"] = {"value": v, "minus_std": round(v - std, 1), "z_vs_std": round(two_prop_z(std / 100, v / 100, n, n), 2),
                                 "share_of_cot_gain": round((v - std) / (cot - std), 2)}
    out["table6_ablations"] = abl
    # 표 6: SD 대비 표본 오차
    out["order_sd_vs_sampling_se"] = {col: {"order_sd_cot": T6["cot"][i][1], "sampling_se_pp": round(math.sqrt(T6["cot"][i][0] / 100 * (1 - T6["cot"][i][0] / 100) / T6_N[col]) * 100, 2)} for i, col in enumerate(T6_COLS)}
    return out


# =========================================================================== §6 SOTA 대조
def sec6():
    out = {}
    pal = {col: T2[("PaLM", 540)][ci] for ci, col in enumerate(ARITH_COLS)}
    rows = {}
    for col, (s, c) in pal.items():
        pb = PRIOR_BEST[col]
        n = ARITH_N[col]
        z = two_prop_z(pb / 100, c / 100, n, n)
        zs = two_prop_z(pb / 100, s / 100, n, n)
        rows[col] = {"prior": pb, "palm_std": s, "palm_cot": c, "cot_minus_prior": round(c - pb, 1), "z_cot_vs_prior_unpaired": round(z, 2),
                     "std_minus_prior": round(s - pb, 1), "z_std_vs_prior": round(zs, 2), "N": n}
    out["palm540_vs_prior_best"] = rows
    # GSM8K 이진 정확 구간
    k = round(0.569 * 1319)
    out["gsm8k_palm_cot_wilson"] = [round(100 * x, 1) for x in wilson(k, 1319)]
    # 선행 최고 55%: 다른 논문의 수치(Cobbe 2021, GPT-3 175B 파인튜닝 + 검증기). 같은 1,319 문항의 시험 집합 가정시 짝지음 불가
    out["gsm8k_gap_to_prior_in_se"] = round(1.9 / (math.sqrt(2) * math.sqrt(0.569 * 0.431 / 1319) * 100), 2)
    # SayCan(N=120, 본문 표 7 캡션)의 PaLM 540B 격차: 표 4의 80.8 -> 91.7
    z = two_prop_z(0.808, 0.917, 120, 120)
    out["saycan_palm540_N120"] = {"z_unpaired": round(z, 2), "p": float(f"{2 * (1 - stats.norm.cdf(abs(z))):.3g}"),
                                  "wilson_std": [round(100 * x, 1) for x in wilson(97, 120)], "wilson_cot": [round(100 * x, 1) for x in wilson(110, 120)]}
    return out


if __name__ == "__main__":
    results["sec1_consistency"] = sec1()
    results["sec2_lattice"] = sec2()
    results["sec3_sampling_error"] = sec3()
    results["sec4_scale"] = sec4()
    results["sec5_sensitivity"] = sec5()
    results["sec6_sota"] = sec6()
    (ROOT / "analysis" / "recompute_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    r = results
    print("§1 표1-표2 불일치:", r["sec1_consistency"]["table1_vs_table2_mismatches"])
    print("§1 MAWPS 가중 최대 차:", r["sec1_consistency"]["mawps_max_abs_diff"], "0.3 초과:", r["sec1_consistency"]["mawps_n_over_0.3"], "/", len(r["sec1_consistency"]["mawps_weighted_vs_printed"]))
    print("§1 표6·7 불일치:", r["sec1_consistency"]["table6_7_vs_main_tables"])
    print("§1 fig9:", r["sec1_consistency"]["fig9"])
    print("§2 격자 불가:", {k: (v["N"], len(v["unreachable_cells"]), v["checked_cells"]) for k, v in r["sec2_lattice"]["known_N_lattice"].items()})
    print("§2 LaMDA 격자 위 비율:", r["sec2_lattice"]["lamda_aqua_on_lattice"], "SingleEq N 후보:", r["sec2_lattice"]["SingleEq_candidate_N_300_800"])
    print("§2 N 후보:", {k: (v["consistent_N_count_60_1300"], v["smallest_consistent"][:5]) for k, v in r["sec2_lattice"]["unknown_N_candidates"].items()})
    print("§2 외부 N:", r["sec2_lattice"]["external_N_check_unverified_memory"])
    s3 = r["sec3_sampling_error"]
    print("§3 셀", s3["n_cells"], "Holm +", s3["n_holm_sig_pos"], "-", s3["n_holm_sig_neg"], "ns", s3["n_not_sig"])
    print("§3 구간", s3["summary_small_lt60B"], s3["summary_>=60B"])
    print("§6", json.dumps(r["sec6_sota"], ensure_ascii=False))
