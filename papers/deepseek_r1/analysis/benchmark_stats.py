"""벤치마크 표의 통계 검토. 결과는 benchmark_stats_results.json.

문항별 결과가 공개되지 않아 인쇄된 표의 값과 벤치마크 문항 수만으로 할 수 있는 계산만 한다.
  S1. AIME 2024(30문항): 점수의 문항 군집 불확실성(Wilson, 최대 분산 경계)과 두 모델 차이의 최소 검출 차이
  S2. McNemar 정확 검정: 30문항에서 몇 문항 차이가 나야 p<0.05인지
  S3. cons@64 값이 k/30의 배수인지(표 15, 16, 서술)
  S4. 표 8의 R1 대 o1-1217, 표 16의 증류 대 RL, 표 3의 단계 간 차이가 독립 근사 표본 오차의 몇 배인지
  S5. 표 3, 표 12, 표 8, 표 15 사이의 중복 값 일치, README 표와의 불일치

문항 수는 논문에 적힌 것(MATH-500은 500, AIME는 부록 C의 MATH 층별 문항 수)과, 공개 벤치마크 문서의 값(논문에 없음)을 구분해 적는다.
실행: python3 -I analysis/benchmark_stats.py   (numpy, scipy, 1초 미만)
"""
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy import stats

OUT = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------ S1
N_AIME = 30
s1 = {}
for name, m in [("R1", 79.8), ("o1-1217", 79.2), ("R1-Zero", 77.9), ("R1-Dev3", 78.1), ("R1-Dev2", 74.0), ("R1-Dev1", 59.0),
                ("o1-mini", 63.6), ("V3", 39.2), ("Distill-Qwen-32B", 72.6), ("Qwen2.5-32B-Zero", 47.0), ("GPT-4o", 9.3)]:
    p = m / 100
    k = round(p * N_AIME)
    lo, hi = wilson(p * N_AIME, N_AIME)               # 정수 k로 반올림하지 않고 p*n으로 근사
    s1[name] = {"pass1": m, "wilson95_if_30_independent_questions": [round(100 * lo, 1), round(100 * hi, 1)],
                "max_question_SD_pp": round(100 * sqrt(p * (1 - p)), 1),
                "SE_max_cluster_pp": round(100 * sqrt(p * (1 - p) / N_AIME), 1)}
OUT["S1_aime2024_cluster_uncertainty"] = s1

# 표본 추출(질문 고정, 64회 샘플) 잡음만: 질문별 통과율 p_i, 분산 sum p_i(1-p_i)/(64*30^2). 상한은 모든 p_i=0.5
OUT["S1_sampling_only_SE_pp_upper_k64"] = round(100 * sqrt(0.25 / (64 * 30)), 2)
OUT["S1_sampling_only_SE_pp_upper_k16"] = round(100 * sqrt(0.25 / (16 * 30)), 2)
# 최소 검출 차이(80% 검정력, 양측 5%), 질문 단위 대응표본. SD_q는 질문별 통과율의 표준편차(0.4는 m=0.8의 이진 상한)
mdd = {}
for sd in (0.3, 0.4):
    for rho in (0.0, 0.5, 0.8, 0.9):
        mdd[f"SD_q={sd},rho={rho}"] = round(100 * (1.96 + 0.84) * sqrt(2 * (1 - rho)) * sd / sqrt(N_AIME), 1)
OUT["S1_minimum_detectable_diff_pp_paired_30q"] = mdd

# ------------------------------------------------------------------ S2 McNemar 정확 검정
def mcnemar_exact_p(b, c):
    n = b + c
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n)

tab = {}
for n_disc in (4, 6, 8, 10, 12, 16, 20):
    # p<0.05가 되는 가장 작은 순차(b-c)
    best = None
    for b in range(n_disc, -1, -1):
        c = n_disc - b
        if b > c and mcnemar_exact_p(b, c) < 0.05:
            best = (b, c, b - c, mcnemar_exact_p(b, c))
    tab[str(n_disc)] = None if best is None else {"b": best[0], "c": best[1], "net_questions": best[2], "net_pp_of_30": round(100 * best[2] / 30, 1), "p": round(best[3], 4)}
OUT["S2_mcnemar_30q_smallest_net_diff_for_p_lt_0.05_by_discordant_count"] = tab
OUT["S2_note"] = "문항 단위 이진 결과(예: cons@64의 정오)에서 두 모델이 갈리는 문항이 n개일 때 필요한 최소 순차 문항 수와 AIME 30문항 기준 퍼센트포인트."

# ------------------------------------------------------------------ S3 cons@64 격자
cons = {"GPT-4o": 13.4, "Claude-3.5-Sonnet": 26.7, "o1-mini": 80.0, "o1-0912": 83.3, "QwQ-32B-Preview": 60.0, "Qwen2.5-32B-Zero": 60.0,
        "R1-Zero (v1, v2 서술)": 86.7, "R1 (E.4 서술)": 86.7, "Distill-Qwen-1.5B": 52.7, "Distill-Qwen-7B": 83.3, "Distill-Qwen-14B": 80.0,
        "Distill-Qwen-32B": 83.3, "Distill-Llama-8B": 80.0, "Distill-Llama-70B": 86.7}
grid = {}
for k, v in cons.items():
    nearest = round(v * 30 / 100)
    grid[k] = {"reported": v, "nearest_k_of_30": nearest, "k/30_percent": round(100 * nearest / 30, 2),
               "on_grid_at_1dp": abs(round(100 * nearest / 30, 1) - v) < 0.051}
OUT["S3_cons64_on_30question_grid"] = grid
OUT["S3_off_grid"] = [k for k, g in grid.items() if not g["on_grid_at_1dp"]]

# ------------------------------------------------------------------ S4 독립 근사 z
def z_two(p1, n1, p2, n2):
    p1, p2 = p1 / 100, p2 / 100
    se = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p1 - p2) / se
    return round(100 * (p1 - p2), 1), round(100 * se, 2), round(z, 2), round(2 * (1 - stats.norm.cdf(abs(z))), 4)

S4 = {}
# 문항 수: 논문에 적힌 것 = MATH-500 500. 아래 나머지는 공개 벤치마크 문서의 값으로 논문에 없다.
N = {"AIME24": 30, "MATH500": 500, "GPQA-D": 198, "SWE-V": 500, "IFEval": 541, "SimpleQA": 4326, "MMLU": 14042, "MMLU-Pro": 12032, "MMLU-Redux": 3000}
OUT["S4_item_counts_used"] = {"paper_states": {"MATH500": 500, "AIME24": "30 (AIME I+II 2024, 논문에 숫자 없음)"},
                              "external_public_docs_not_in_paper": {k: v for k, v in N.items() if k not in ("MATH500", "AIME24")}}
S4["R1 vs o1-1217, AIME24 79.8/79.2"] = z_two(79.8, 30, 79.2, 30)
S4["R1 vs o1-1217, MATH-500 97.3/96.4"] = z_two(97.3, 500, 96.4, 500)
S4["R1 vs o1-1217, GPQA-D 71.5/75.7"] = z_two(71.5, 198, 75.7, 198)
S4["R1 vs o1-1217, SWE-V 49.2/48.9"] = z_two(49.2, 500, 48.9, 500)
S4["R1 vs o1-1217, MMLU 90.8/91.8"] = z_two(90.8, 14042, 91.8, 14042)
S4["R1 vs V3, AIME24 79.8/39.2"] = z_two(79.8, 30, 39.2, 30)
S4["R1 vs V3, MMLU-Pro 84.0/75.9"] = z_two(84.0, 12032, 75.9, 12032)
S4["Distill-32B vs Qwen2.5-32B-Zero, AIME24 72.6/47.0"] = z_two(72.6, 30, 47.0, 30)
S4["Distill-32B vs Qwen2.5-32B-Zero, MATH-500 94.3/91.6"] = z_two(94.3, 500, 91.6, 500)
S4["Distill-32B vs Qwen2.5-32B-Zero, GPQA-D 62.1/55.0"] = z_two(62.1, 198, 55.0, 198)
S4["Dev3 vs R1, AIME24 78.1/79.8"] = z_two(79.8, 30, 78.1, 30)
S4["Dev2 vs Dev3, AIME24 74.0/78.1"] = z_two(78.1, 30, 74.0, 30)
S4["R1 vs R1-Zero, AIME24 79.8/77.9"] = z_two(79.8, 30, 77.9, 30)
S4["R1 vs R1-Zero, GPQA-D 71.5/75.8 (Zero가 높음)"] = z_two(75.8, 198, 71.5, 198)
S4["AIME25 R1 11.3/15 vs o1 12.0/15"] = z_two(100 * 11.3 / 15, 15, 100 * 12.0 / 15, 15)
OUT["S4_unpaired_z_each_entry__diff_pp_SE_pp_z_p"] = S4
OUT["S4_note"] = ("문항 단위 짝지음이 없어 독립 근사를 썼다. 같은 문항을 푸는 두 모델의 짝지은 비교는 SE가 더 작으므로(상관이 양) 이 z는 보수적이고, "
                  "반대로 AIME 30문항처럼 문항 모집단으로 일반화하려는 비교에는 독립 근사가 맞는 쪽이다. 두 경우를 구분해 본문에 쓴다.")

# ------------------------------------------------------------------ S5 교차 일치
T3 = {  # 표 3: R1-Zero, Dev1, Dev2, Dev3, R1
 "MMLU": [88.8, 89.1, 91.2, 91.0, 90.8], "MMLU-Redux": [85.6, 90.0, 93.0, 93.1, 92.9], "MMLU-Pro": [68.9, 74.1, 83.8, 83.1, 84.0],
 "DROP": [89.1, 89.8, 91.1, 88.7, 92.2], "IF-Eval": [46.6, 71.7, 72.0, 78.1, 83.3], "GPQA-D": [75.8, 66.1, 70.7, 71.2, 71.5],
 "SimpleQA": [30.3, 17.8, 28.2, 24.9, 30.1], "FRAMES": [82.3, 78.5, 81.8, 81.9, 82.5], "AlpacaEval2": [24.7, 50.1, 55.8, 62.1, 87.6],
 "ArenaHard": [53.6, 77.0, 73.2, 75.6, 92.3], "LCB": [50.0, 57.5, 63.5, 64.6, 65.9], "CF-pct": [80.4, 84.5, 90.5, 92.1, 96.3],
 "CF-rating": [1444, 1534, 1687, 1746, 2029], "SWE-V": [43.2, 39.6, 44.6, 45.6, 49.2], "Aider": [12.2, 6.7, 25.6, 44.8, 53.3],
 "AIME24": [77.9, 59.0, 74.0, 78.1, 79.8], "MATH-500": [95.9, 94.2, 95.9, 95.4, 97.3], "CNMO": [88.1, 58.0, 73.9, 77.3, 78.8],
 "CLUEWSC": [93.1, 92.8, 92.6, 91.6, 92.8], "C-Eval": [92.8, 85.7, 91.9, 86.4, 91.8], "C-SimpleQA": [66.4, 58.8, 64.2, 66.9, 63.7]}
T8_R1 = {"MMLU": 90.8, "MMLU-Redux": 92.9, "MMLU-Pro": 84.0, "DROP": 92.2, "IF-Eval": 83.3, "GPQA-D": 71.5, "SimpleQA": 30.1, "FRAMES": 82.5,
         "AlpacaEval2": 87.6, "ArenaHard": 92.3, "LCB": 65.9, "CF-pct": 96.3, "CF-rating": 2029, "SWE-V": 49.2, "Aider": 53.3,
         "AIME24": 79.8, "MATH-500": 97.3, "CNMO": 78.8, "CLUEWSC": 92.8, "C-Eval": 91.8, "C-SimpleQA": 63.7}
T12_ZERO = {"MMLU": 88.8, "MMLU-Redux": 85.6, "MMLU-Pro": 68.9, "DROP": 89.1, "IF-Eval": 46.6, "GPQA-D": 75.8, "SimpleQA": 30.3, "FRAMES": 82.3,
            "AlpacaEval2": 24.7, "ArenaHard": 53.6, "LCB": 50.0, "CF-pct": 80.4, "CF-rating": 1444, "SWE-V": 43.2, "Aider": 12.2,
            "AIME24": 77.9, "MATH-500": 95.9, "CNMO": 88.1, "CLUEWSC": 93.1, "C-Eval": 92.8, "C-SimpleQA": 66.4}
T12_R1 = dict(T8_R1)
mism = []
for k, v in T3.items():
    if v[4] != T8_R1[k]: mism.append(("T3 R1 vs T8 R1", k, v[4], T8_R1[k]))
    if v[0] != T12_ZERO[k]: mism.append(("T3 Zero vs T12 Zero", k, v[0], T12_ZERO[k]))
OUT["S5_table3_vs_table8_vs_table12_mismatches"] = mism
# 단계 간 최대 변화
drops = {k: round(v[1] - v[0], 1) for k, v in T3.items() if k not in ("CF-rating",)}
OUT["S5_R1Zero_to_Dev1_changes"] = dict(sorted(drops.items(), key=lambda kv: kv[1])[:6])
# v1 대 v2의 R1-Zero 값
OUT["S5_R1Zero_v1_vs_v2"] = {"AIME24 pass@1": [71.0, 77.9], "AIME24 cons@64": [86.7, 86.7], "MATH-500": [95.9, 95.9], "GPQA-D": [73.3, 75.8],
                             "LCB": [50.0, 50.0], "Codeforces rating": [1444, 1444], "note": "AIME와 GPQA만 바뀌고 LCB와 Codeforces는 소수점까지 같다"}
# README(GitHub)와 논문의 불일치
OUT["S5_github_readme_vs_paper"] = {
    "QwQ-32B-Preview AIME24 pass@1": {"paper(v1,v2 표 15, 16)": 50.0, "README": 44.0, "cons@64 both": 60.0},
    "Claude-3.5-Sonnet LiveCodeBench": {"paper 표 8, 표 15": 38.9, "README main table": 33.8, "README distilled table": 38.9},
    "GPT-4o LiveCodeBench": {"paper 표 8, 표 15": 32.9, "README main table": 34.2, "README distilled table": 32.9},
    "MMLU metric label": {"paper": "EM", "README": "Pass@1"},
    "repo snapshot": "deepseek-ai/DeepSeek-R1 main 커밋 0cf7856 (2025-04-09), README + DeepSeek_R1.pdf(v1) + figures/benchmark.jpg",
}
# QwQ 격자: 44.0 vs 50.0 -> 질문 단위 환산
OUT["S5_qwq_44_vs_50_in_questions_of_30"] = {"44.0": round(0.44 * 30, 1), "50.0": 15.0, "gap_questions": round(0.06 * 30, 1)}

Path(__file__).with_name("benchmark_stats_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: OUT[k] for k in ("S1_minimum_detectable_diff_pp_paired_30q", "S2_mcnemar_30q_smallest_net_diff_for_p_lt_0.05_by_discordant_count", "S3_off_grid",
                                      "S4_unpaired_z_each_entry__diff_pp_SE_pp_z_p", "S5_table3_vs_table8_vs_table12_mismatches")}, ensure_ascii=False, indent=1))
print(json.dumps(OUT["S1_aime2024_cluster_uncertainty"], ensure_ascii=False)[:900])
