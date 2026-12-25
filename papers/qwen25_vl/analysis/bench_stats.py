"""논문 표 3, 4, 5, 6, 7, 8, 9의 내부 정합, 다른 보고서와의 값 대조, 표본 오차 구간 (표준 라이브러리만, 수 초).

- 표의 수치는 `paper/paper.txt`(arXiv v1, 표지 날짜 2025-03-05)에서 옮겼다.
- 문항 수 n은 논문에 없다. 아래 N 표는 공개 데이터셋 통계를 기억으로 적은 것이며, `qwen2_vl/analysis/bench_stats.py`에서
  HF datasets-server `size` API로 확인한 값(MMMU, AI2D, DocVQA, InfoVQA, ChartQA, TextVQA, OCRBench, RealWorldQA, MMBench,
  MMStar, MathVista, MMVet, MathVision)은 `hf_checked`, 나머지는 `recalled`(이번 세션에서 조회하지 않음)로 표시한다.
- MDE = 2.80 * sqrt(d / n) (쌍 비교, d = 두 모델이 다르게 답하는 문항 비율, 검정력 80%, 양측 5%). d = 0.2를 기본으로 한다.
  문항별 출력이 없어 d는 알 수 없다. 서로 다른 보고서에서 가져온 기준선은 쌍 정보가 없으므로 비쌍 z 검정도 함께 적는다.
- 점수가 정확도가 아닌 벤치마크(ANLS, GPT 판정, mAP, 합산)는 `approx`로 두고 참고용으로만 쓴다.

실행: python3 analysis/bench_stats.py   (결과: analysis/bench_results.json)
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("bench_results.json")


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def mde(n, d=0.2):
    return 100 * 2.80 * math.sqrt(d / n)


def z_unpaired(p1, p2, n):
    se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return (p1 - p2) / se if se else float("nan")


R = {}

# ---------------------------------------------------------------- 표 3 (열: Prev, Claude, GPT-4o, InternVL2.5-78B, Qwen2-VL-72B, Q2.5-72B, 7B, 3B)
COLS3 = ["prev_open", "claude35", "gpt4o", "internvl25_78b", "qwen2vl_72b", "q25_72b", "q25_7b", "q25_3b"]
T3 = {
    "MMMU val": [70.1, 68.3, 69.1, 70.1, 64.5, 70.2, 58.6, 53.1],
    "MMMU-Pro overall": [48.6, 51.5, 51.9, 48.6, 46.2, 51.1, 38.3, 31.56],
    "MathVista mini": [72.3, 67.7, 63.8, 72.3, 70.5, 74.8, 68.2, 62.3],
    "MATH-Vision full": [32.2, None, 30.4, 32.2, 25.9, 38.1, 25.1, 21.2],
    "MathVerse mini": [51.7, None, 50.2, 51.7, None, 57.6, 49.2, 47.6],
    "MegaBench": [47.4, 52.1, 54.2, 45.6, 46.8, 51.3, 36.8, 28.9],
    "MMBench-EN test": [88.3, 82.6, 83.4, 88.3, 86.9, 88.6, 83.5, 79.1],
    "MMBench-CN test": [88.5, 83.5, 82.1, 88.5, 86.7, 87.9, 83.4, 78.1],
    "MMBench-V1.1-EN test": [87.4, 80.9, 83.1, 87.4, 86.1, 88.4, 82.6, 77.4],
    "MMStar": [69.5, 65.1, 64.7, 69.5, 68.3, 70.8, 63.9, 55.9],
    "MME sum": [2494, 1920, 2328, 2494, 2483, 2448, 2347, 2157],
    "MuirBench": [63.5, None, 68.0, 63.5, None, 70.7, 59.6, 47.7],
    "BLINK val": [63.8, None, 68.0, 63.8, None, 64.4, 56.4, 47.6],
    "CRPE relation": [78.8, None, 76.6, 78.8, None, 79.2, 76.4, 73.6],
    "HallBench avg": [58.1, 55.5, 55.0, 57.4, 58.1, 55.2, 52.9, 46.3],
    "MTVQA": [31.9, 25.7, 27.8, 31.9, 30.9, 31.7, 29.2, 24.8],
    "RealWorldQA avg": [78.7, 60.1, 75.4, 78.7, 77.8, 75.7, 68.5, 65.4],
    "MME-RealWorld en": [62.9, 51.6, 45.2, 62.9, None, 63.2, 57.4, 53.1],
    "MMVet turbo": [74.0, 70.1, 69.1, 72.3, 74.0, 76.2, 67.1, 61.8],
    "MM-MT-Bench": [7.4, 7.5, 7.72, None, 6.59, 7.6, 6.3, 5.7],
}
# 표 3의 "Previous Open-source SoTA" 열이 어느 열과 같은가
R["table3_prev_source"] = {}
for k, v in T3.items():
    prev = v[0]
    same = [COLS3[i] for i in (3, 4) if v[i] == prev]
    R["table3_prev_source"][k] = same or ["(다른 모델: 표에 열 없음)"]

# 72B 대 각 기준선: 행별 순위
rows = []
for k, v in T3.items():
    cand = {c: x for c, x in zip(COLS3, v) if x is not None and c not in ("prev_open", "q25_7b", "q25_3b")}
    best_other = max((x, c) for c, x in cand.items() if c != "q25_72b")
    q = v[5]
    rows.append({"bench": k, "q72": q, "best_other": best_other[0], "best_other_col": best_other[1], "diff": round(q - best_other[0], 2),
                 "q72_vs_qwen2vl72": None if v[4] is None else round(q - v[4], 2)})
R["table3_rank"] = rows
R["table3_summary"] = {
    "rows": len(rows),
    "q72_best_of_all": sum(1 for r in rows if r["diff"] > 0),
    "q72_tied_best": sum(1 for r in rows if r["diff"] == 0),
    "q72_below_best": [(r["bench"], r["diff"], r["best_other_col"]) for r in rows if r["diff"] < 0],
    "below_qwen2vl72": [(r["bench"], r["q72_vs_qwen2vl72"]) for r in rows if r["q72_vs_qwen2vl72"] is not None and r["q72_vs_qwen2vl72"] < 0],
}
# 규모 단조성 (72B >= 7B >= 3B)
R["table3_scale_violations"] = [k for k, v in T3.items() if not (v[5] >= v[6] >= v[7])]

# ---------------------------------------------------------------- 다른 보고서와의 대조: Qwen2-VL 보고서(표 2)의 같은 벤치마크
# 값은 qwen2_vl/analysis/bench_stats.py의 T2 (Qwen2-VL 논문 v2 표 2)에서 옮겼다. 열: Claude-3.5, GPT-4o, Qwen2-VL-72B
QV2 = {
    "MMMU val": (68.3, 69.1, 64.5), "MMMU-Pro overall": (51.5, 51.9, 46.2), "MathVista mini": (67.7, 63.8, 70.5),
    "MATH-Vision full": (None, 30.4, 25.9), "MMBench-EN test": (79.7, 83.4, 86.9), "MMBench-CN test": (80.7, 82.1, 86.7),
    "MMStar": (62.2, 63.9, 68.3), "RealWorldQA avg": (60.1, 75.4, 77.8), "MMVet turbo": (66.0, 69.1, 74.0),
    "DocVQA test": (95.2, 92.8, 96.5), "AI2D w.M.": (80.2, 84.6, 88.1), "ChartQA test Avg.": (90.8, 85.7, 88.3), "OCRBench": (788, 736, 877),
}
T5 = {  # Claude, Gemini1.5Pro, GPT-4o, InternVL2.5-78B, Q72, Q7, Q3
    "DocVQA test": [95.2, 93.1, 91.1, 95.1, 96.4, 95.7, 93.9],
    "AI2D w.M.": [81.2, 88.4, 84.6, 89.1, 88.7, 83.9, 81.6],
    "ChartQA test Avg.": [90.8, 87.2, 86.7, 88.3, 89.5, 87.3, 84.0],
    "OCRBench": [788, 754, 736, 854, 885, 864, 797],
    "TextVQA val": [76.5, 78.8, 77.4, 83.4, 83.5, 84.9, 79.3],
    "InfoVQA test": [74.3, 81.0, 80.7, 84.1, 87.3, 82.6, 77.1],
    "SEED-Bench-2-Plus": [71.7, 70.8, 72.0, 71.3, 73.0, 70.4, 67.6],
    "CC-OCR": [62.5, 73.0, 66.9, 64.7, 79.8, 77.8, 74.5],
    "VCR en-hard EM": [41.7, 28.1, 73.2, None, 79.8, 80.5, 37.5],
}
T5_QV2_PAIRS = {  # Qwen2-VL 보고서에서의 같은 모델 값 (Claude, GPT-4o) 와 Qwen2.5-VL 보고서 값
    "DocVQA test": (95.2, 92.8, 95.2, 91.1), "AI2D w.M.": (80.2, 84.6, 81.2, 84.6), "ChartQA test Avg.": (90.8, 85.7, 90.8, 86.7), "OCRBench": (788, 736, 788, 736),
}
drift = []
for k, (cl2, gp2, q2v) in QV2.items():
    if k in T3:
        v = T3[k]
        cl25, gp25, q2v25 = v[1], v[2], v[4]
    elif k in T5_QV2_PAIRS:
        cl2_, gp2_, cl25, gp25 = T5_QV2_PAIRS[k]
        q2v25 = None
    else:
        continue
    drift.append({"bench": k, "claude_qwen2vl_report": cl2, "claude_qwen25_report": cl25, "claude_delta": None if cl2 is None or cl25 is None else round(cl25 - cl2, 2),
                  "gpt4o_qwen2vl_report": gp2, "gpt4o_qwen25_report": gp25, "gpt4o_delta": None if gp2 is None or gp25 is None else round(gp25 - gp2, 2),
                  "qwen2vl72_qwen2vl_report": q2v, "qwen2vl72_qwen25_report": q2v25})
R["baseline_drift"] = drift
R["baseline_drift_summary"] = {
    "claude_changed": [(d["bench"], d["claude_delta"]) for d in drift if d["claude_delta"] not in (None, 0)],
    "gpt4o_changed": [(d["bench"], d["gpt4o_delta"]) for d in drift if d["gpt4o_delta"] not in (None, 0)],
    "qwen2vl72_changed": [d["bench"] for d in drift if d["qwen2vl72_qwen25_report"] is not None and d["qwen2vl72_qwen25_report"] != d["qwen2vl72_qwen2vl_report"]],
    "n_compared_claude": sum(1 for d in drift if d["claude_delta"] is not None),
    "n_compared_gpt4o": sum(1 for d in drift if d["gpt4o_delta"] is not None),
}

# ---------------------------------------------------------------- 문항 수와 구간 (정확도형만)
# 이름: (n, 근거, 종류, 점수 배율, Qwen2.5-VL-72B, 최고 기준선(값, 이름))
N = {
    "MMMU val": (900, "hf_checked", "acc", 1, 70.2, (70.1, "InternVL2.5-78B")),
    "MathVista mini": (1000, "hf_checked", "acc", 1, 74.8, (72.3, "InternVL2.5-78B")),
    "MATH-Vision full": (3040, "hf_checked", "acc", 1, 38.1, (32.2, "InternVL2.5-78B")),
    "MMBench-EN test": (6666, "hf_checked", "acc", 1, 88.6, (88.3, "InternVL2.5-78B")),
    "MMStar": (1500, "hf_checked", "acc", 1, 70.8, (69.5, "InternVL2.5-78B")),
    "RealWorldQA avg": (765, "hf_checked", "acc", 1, 75.7, (78.7, "InternVL2.5-78B")),
    "MuirBench": (2600, "recalled", "acc", 1, 70.7, (68.0, "GPT-4o")),
    "BLINK val": (1901, "recalled", "acc", 1, 64.4, (68.0, "GPT-4o")),
    "DocVQA test": (5188, "hf_checked", "approx(ANLS)", 1, 96.4, (95.2, "Claude-3.5")),
    "InfoVQA test": (3288, "hf_checked", "approx(ANLS)", 1, 87.3, (84.1, "InternVL2.5-78B")),
    "AI2D w.M.": (3088, "hf_checked", "acc", 1, 88.7, (89.1, "InternVL2.5-78B")),
    "ChartQA test": (2500, "hf_checked", "approx(relaxed)", 1, 89.5, (90.8, "Claude-3.5")),
    "TextVQA val": (5000, "hf_checked", "approx(VQA acc)", 1, 83.5, (83.4, "InternVL2.5-78B")),
    "OCRBench": (1000, "hf_checked", "acc(맞은 문항 수)", 0.1, 885, (854, "InternVL2.5-78B")),
    "SEED-Bench-2-Plus": (2300, "recalled", "acc", 1, 73.0, (72.0, "GPT-4o")),
    "RefCOCO val": (10834, "recalled", "acc@0.5", 1, 92.7, (93.7, "InternVL2.5-78B")),
    "RefCOCO testA": (5657, "recalled", "acc@0.5", 1, 94.6, (95.6, "InternVL2.5-78B")),
    "RefCOCO testB": (5095, "recalled", "acc@0.5", 1, 89.7, (92.5, "InternVL2.5-78B")),
    "RefCOCO+ val": (10758, "recalled", "acc@0.5", 1, 88.9, (90.4, "InternVL2.5-78B")),
    "RefCOCO+ testA": (5726, "recalled", "acc@0.5", 1, 92.2, (94.7, "InternVL2.5-78B")),
    "RefCOCO+ testB": (4889, "recalled", "acc@0.5", 1, 83.7, (86.9, "InternVL2.5-78B")),
    "RefCOCOg val": (4896, "recalled", "acc@0.5", 1, 89.9, (92.7, "InternVL2.5-78B")),
    "RefCOCOg test": (9602, "recalled", "acc@0.5", 1, 90.3, (92.2, "InternVL2.5-78B")),
    "CountBench": (491, "recalled", "acc", 1, 93.6, (91.2, "Molmo-72B")),
    "ScreenSpot": (1272, "recalled", "acc", 1, 87.1, (89.2, "Aguvis-72B")),
    "ScreenSpot Pro": (1581, "recalled", "acc", 1, 43.6, (23.6, "Aguvis-72B")),
    "OSWorld (SR)": (369, "recalled", "SR(과제 수)", 1, 8.83, (14.90, "Claude")),
    "AndroidWorld (SR)": (116, "recalled", "SR(과제 수)", 1, 35.0, (34.5, "GPT-4o (SoM)")),
}
R["intervals"] = []
for k, (n, src, kind, scale, q, (b, bname)) in N.items():
    pq, pb = q * scale / 100, b * scale / 100
    row = {"bench": k, "n": n, "n_source": src, "kind": kind, "q72": q, "best_other": b, "best_other_name": bname,
           "diff_pts": round((q - b) * scale, 2), "q72_wilson": wilson(pq, n), "best_wilson": wilson(pb, n),
           "ci_overlap": not (wilson(pq, n)[0] > wilson(pb, n)[1] or wilson(pb, n)[0] > wilson(pq, n)[1]),
           "mde_d02": round(mde(n, 0.2), 2), "mde_d01": round(mde(n, 0.1), 2), "mde_d03": round(mde(n, 0.3), 2),
           "z_unpaired": round(z_unpaired(pq, pb, n), 2)}
    row["outside_mde_d02"] = abs(row["diff_pts"]) > row["mde_d02"]
    R["intervals"].append(row)

# ---------------------------------------------------------------- 표 6 (grounding): 열 Gemini, GDINO, Molmo72, InternVL78, Q72, Q7, Q3
T6 = {
    "Refcoco val": [73.2, 90.6, None, 93.7, 92.7, 90.0, 89.1], "Refcoco testA": [72.9, 93.2, None, 95.6, 94.6, 92.5, 91.7],
    "Refcoco testB": [74.6, 88.2, None, 92.5, 89.7, 85.4, 84.0], "Refcoco+ val": [62.5, 88.2, None, 90.4, 88.9, 84.2, 82.4],
    "Refcoco+ testA": [63.9, 89.0, None, 94.7, 92.2, 89.1, 88.0], "Refcoco+ testB": [65.0, 75.9, None, 86.9, 83.7, 76.9, 74.1],
    "Refcocog val": [75.2, 86.1, None, 92.7, 89.9, 87.2, 85.2], "Refcocog test": [76.2, 87.0, None, 92.2, 90.3, 87.2, 85.7],
    "ODinW": [36.7, 55.0, None, 31.7, 43.1, 37.3, 37.5], "PointGrounding": [None, None, 69.2, None, 67.5, 67.3, 58.3],
}
names6 = ["Gemini1.5Pro", "GroundingDINO", "Molmo-72B", "InternVL2.5-78B", "Q72", "Q7", "Q3"]
g = []
for k, v in T6.items():
    others = [(x, names6[i]) for i, x in enumerate(v[:4]) if x is not None]
    top = max(others)
    g.append({"bench": k, "q72": v[4], "best_other": top[0], "best_other_name": top[1], "diff": round(v[4] - top[0], 2),
              "q72_rank_among_all_columns": 1 + sum(1 for x in v[:4] if x is not None and x > v[4])})
R["table6_rank"] = g
R["table6_summary"] = {"rows": len(g), "q72_first": sum(1 for r in g if r["diff"] > 0),
                       "refcoco_rows_below_internvl": sum(1 for r in g[:8] if r["diff"] < 0),
                       "mean_gap_to_internvl_on_8_rec_rows": round(sum(T6[k][4] - T6[k][3] for k in list(T6)[:8]) / 8, 2),
                       "odinw_gap_to_gdino": round(43.1 - 55.0, 1), "pointgrounding_gap_to_molmo": round(67.5 - 69.2, 1)}

# ---------------------------------------------------------------- 표 9 (agent)
R["table9_notes"] = {
    "android_control_high_em": {"q72": 67.36, "aguvis": 66.4, "diff": round(67.36 - 66.4, 2), "text_claim": "all offline benchmarks with a large gap"},
    "android_control_low_em": {"q72": 93.7, "aguvis": 84.4, "diff": round(93.7 - 84.4, 2)},
    "osworld": {"q72": 8.83, "claude": 14.90, "text_claim": "comparable performance on OSWorld"},
    "screenspot": {"q72": 87.1, "aguvis": 89.2, "diff": round(87.1 - 89.2, 2)},
    "som_asymmetry": "AndroidWorld, MobileMiniWob++: GPT-4o, Gemini, Claude, Qwen2-VL은 SoM 입력, Qwen2.5-VL은 SoM 없음. 입력 형식이 다른 비교",
    "formatting": "Android Control HighEM 67.36 (소수 둘째 자리), MMMU-Pro 3B 31.56: 다른 칸은 소수 한 자리",
}

# ---------------------------------------------------------------- 표 4 (텍스트): 열 L70B, L405B, Q2-72B, Q2.5-72B, Q2.5-VL-72B
T4 = {"MMLU-Pro": [66.4, 73.3, 64.4, 71.1, 71.2], "MMLU-redux": [83.0, 86.2, 81.6, 86.8, 85.9], "LiveBench-0831": [46.6, 53.2, 41.5, 52.3, 57.0],
      "GPQA": [46.7, 51.1, 42.4, 49.0, 49.0], "MATH": [68.0, 73.8, 69.0, 83.1, 83.0], "GSM8K": [95.1, 96.8, 93.2, 95.8, 95.3],
      "HumanEval": [80.5, 89.0, 86.0, 86.6, 87.8], "MultiPL-E": [68.2, 73.5, 69.2, 75.1, 79.5], "IFEval": [83.6, 86.0, 77.6, 84.1, 86.3]}
R["table4"] = {k: {"vl72": v[4], "text_only_qwen25_72b": v[3], "diff_vs_text_only": round(v[4] - v[3], 2), "best_other": max(v[:4]),
                   "vl_is_best": v[4] >= max(v[:4])} for k, v in T4.items()}
R["table4_summary"] = {"vl_best": sum(1 for r in R["table4"].values() if r["vl_is_best"]), "rows": len(T4),
                       "vl_below_text_only": [k for k, r in R["table4"].items() if r["diff_vs_text_only"] < 0],
                       "mean_diff_vs_text_only": round(sum(r["diff_vs_text_only"] for r in R["table4"].values()) / len(T4), 2)}

# ---------------------------------------------------------------- 표 5, 8 규모 단조성과 본문 수치
R["table5_scale_violations"] = [k for k, v in T5.items() if not (v[4] >= v[5] and (v[6] is None or v[5] >= v[6]))]
T8 = {  # Gemini, GPT-4o, Q72, Q7, Q3
    "Video-MME w/o sub": [75.0, 71.9, 73.3, 65.1, 61.5], "Video-MME w sub": [81.3, 77.2, 79.1, 71.6, 67.6], "Video-MMMU": [53.9, 61.2, 60.2, 47.4, None],
    "MMVU val": [65.4, 67.4, 62.9, 50.1, None], "MVBench": [60.5, 64.6, 70.4, 69.6, 67.0], "MMBench-Video": [1.30, 1.63, 2.02, 1.79, 1.63],
    "LongVideoBench val": [64.0, 66.7, 60.7, 56.0, 54.2], "LVBench": [33.1, 30.8, 47.3, 45.3, 43.3], "EgoSchema test": [71.2, 72.2, 76.2, 65.0, 64.8],
    "PerceptionTest test": [None, None, 73.2, 70.5, 66.9], "MLVU M-Avg": [None, 64.6, 74.6, 70.2, 68.2], "TempCompass Avg": [67.1, 73.8, 74.8, 71.7, 64.4],
    "Charades-STA mIoU": [None, 35.7, 50.9, 43.6, 38.8],
}
R["table8"] = {k: {"q72": v[2], "best_other": max(x for x in v[:2] if x is not None), "diff": round(v[2] - max(x for x in v[:2] if x is not None), 2)}
               for k, v in T8.items() if any(x is not None for x in v[:2])}
R["table8_summary"] = {"q72_below_best_other": [(k, r["diff"]) for k, r in R["table8"].items() if r["diff"] < 0],
                       "q72_above": [(k, r["diff"]) for k, r in R["table8"].items() if r["diff"] > 0],
                       "mvbench_3b_vs_gpt4o": 67.0 - 64.6, "gemini_missing_on": [k for k, v in T8.items() if v[0] is None]}
# 본문-표 정합 점검
R["text_vs_table"] = [
    {"claim": "§3.1: MMMU-Pro 51.1 'surpassing the previous open-source SoTA ... comparable to GPT-4o'", "table": "prev 48.6, Claude 51.5, GPT-4o 51.9, Q72 51.1", "verdict": "open-source 대비는 +2.5, 폐쇄 모델 둘보다 낮음(-0.4, -0.8)"},
    {"claim": "§3.3.1: MMBench-EN-V1.1 88.4% 'surpassing InternVL2.5 (78B) and Claude-3.5'", "table": "InternVL 87.4, Claude 80.9", "verdict": "표와 일치 (+1.0, +7.5)"},
    {"claim": "§3.3.1: 'Qwen2.5-VL-72B ... MME-RealWorld 63.2 SoTA'", "table": "prev 62.9, InternVL 62.9", "verdict": "표와 일치 (+0.3)"},
    {"claim": "§3.3.3: 'Qwen2.5-VL achieves leading performance across different benchmarks from box-grounding, point-grounding to counting'",
     "table": "Table 6: RefCOCO 계열 8행 모두 InternVL2.5-78B가 앞, ODinW는 Grounding DINO 55.0 > 43.1, PointGrounding은 Molmo-72B 69.2 > 67.5", "verdict": "표와 다름: 72B가 1위인 행은 10행 중 0행 (counting만 1위)"},
    {"claim": "§3.3.5: 'significantly outperforms baselines across all offline evaluation benchmarks with a large gap'", "table": "Android Control High EM 67.36 vs Aguvis-72B 66.4 (+0.96), ScreenSpot 87.1 < Aguvis 89.2", "verdict": "Low EM(+9.3)만 큰 차이. High EM은 +1.0"},
    {"claim": "§3.3.5: 'achieve comparable performance on OSWorld'", "table": "Q72 8.83, Claude 14.90, Aguvis-72B 10.26, GPT-4o 5.03", "verdict": "Claude보다 6.1p 낮음, Aguvis보다 낮음. 'comparable'은 GPT-4o와만 성립"},
    {"claim": "§3.2: 'exhibits leading performance on pure text tasks'", "table": "표 4: 9행 중 가장 높은 행 3 (LiveBench, MultiPL-E, IFEval)", "verdict": "부분: MMLU-Pro, MMLU-redux, GPQA, MATH(-0.1 vs Qwen2.5-72B), GSM8K, HumanEval에서 다른 모델이 앞. 텍스트 전용 Qwen2.5-72B 대비 평균 +1.23 (LiveBench +4.7, MultiPL-E +4.4가 끌어올림)"},
    {"claim": "§3.3.4: 'LVBench, MLVU ... significantly outperforming GPT-4o'", "table": "LVBench 47.3 vs 30.8, MLVU 74.6 vs 64.6", "verdict": "표와 일치"},
    {"claim": "§3.3.2: OCRBench_v2 '9.6% and 20.6%' above Gemini 1.5-Pro", "table": "61.5-51.9=9.6, 63.7-43.1=20.6", "verdict": "산술 일치(퍼센트포인트, 상대 증가율 아님)"},
    {"claim": "§3.3.3: CountBench 93.6 'detect then count'-style prompt", "table": "Molmo-72B 91.2, Claude 89.7", "verdict": "기준선에 같은 프롬프트를 썼는지 논문에 없음"},
    {"claim": "§3.3.4: 영상 벤치마크 프레임 768개, 영상 토큰 24,576개 상한", "table": "-", "verdict": "산술: 둘이 동시에 걸리면 격자당 64토큰 = 프레임당 224x224 (03 §1)"},
]
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps({k: R[k] for k in ["table3_summary", "table3_scale_violations", "baseline_drift_summary", "table6_summary", "table4_summary", "table5_scale_violations", "table8_summary"]}, ensure_ascii=False, indent=1))
for r in R["intervals"]:
    print("%-20s n=%-6d %-6s q=%.1f best=%.1f(%s) diff=%+.2f MDE=%.2f out=%s z=%.2f ciOverlap=%s" % (r["bench"], r["n"], r["n_source"][:3], r["q72"], r["best_other"], r["best_other_name"][:8], r["diff_pts"], r["mde_d02"], r["outside_mde_d02"], r["z_unpaired"], r["ci_overlap"]))
