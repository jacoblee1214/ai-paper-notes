"""표 2–5 재계산과 통계 점검 (표준 라이브러리만, 수 초).

1. 표 2(요약)와 표 3·5(상세)의 같은 칸이 같은 값인지 대조한다.
2. '단일 이미지 단계(SI)'와 'OneVision 단계(OV)'의 차이 = 논문이 가진 단계 기여 증거의 전부. 모델 크기 셋(0.5B, 7B, 72B)
   x 벤치마크마다 차이, 독립 표준오차, 쌍 비교 최소 검출 효과(MDE), 크기 사이 이질성(차이의 차이)을 계산한다.
3. 72B가 GPT-4V와 GPT-4o 사이라는 본문 주장(표 2)을 칸마다 세어 본다.
4. ScienceQA의 7B 대 72B 역전과 SeedBench GPT-4V·GPT-4o 값의 MMVet 복사 의심을 정리한다.

- 표의 수치는 `paper/paper.txt`(arXiv v3)에서 옮겼다. 문항 수 n은 논문에 없다. Hugging Face datasets-server `size` API(2026-12-25 조회)와
  lmms-eval 과제 설정으로 채웠고 확인하지 못한 곳은 assumed 또는 None이다.
- 쌍 비교 MDE = 2.80*sqrt(d/n) (d = 두 모델이 다르게 답하는 문항 비율, 검정력 80%, 양측 5%). d = 0.2를 기본, 0.1·0.3을 민감도로 둔다.
  문항별 출력이 공개되지 않아 d는 알 수 없다. 점수가 정확도가 아닌 벤치마크(ANLS, GPT 판정 점수 등)는 kind에 표시하고 참고용으로만 쓴다.
- 독립 표준오차 sqrt(p1(1-p1)/n + p2(1-p2)/n)은 같은 문항을 쓰는 비교에서는 쌍 비교보다 커서, 소음을 크게 잡는 쪽(차이가 유의하지 않다고 하기 쉬운 쪽)이다.

실행: python3 analysis/bench_stats.py   (결과: analysis/bench_results.json)
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("bench_results.json")
R = {}

SIZES = ["0.5B", "7B", "72B"]

# 이름: (n, n 근거, 종류, SI[0.5B,7B,72B], OV[0.5B,7B,72B]) -- 표 3의 점수. DocVQA, InfoVQA는 test 값(val/test 중 뒤).
T3 = {
    "AI2D": (3088, "lmms-lab-encoder/ai2d test (HF size API)", "acc", [54.2, 81.6, 85.1], [57.1, 81.4, 85.6]),
    "ChartQA": (2500, "lmms-lab-encoder/ChartQA test (HF size API)", "approx(relaxed acc)", [61.0, 78.8, 84.9], [61.4, 80.0, 83.7]),
    "DocVQA test": (5188, "DocVQA test (HF size API)", "approx(ANLS)", [71.2, 86.9, 91.8], [70.0, 87.5, 91.3]),
    "InfoVQA test": (3288, "InfographicVQA test (HF size API)", "approx(ANLS)", [41.3, 65.3, 74.6], [41.8, 68.8, 74.9]),
    "MathVerse (vision-mini)": (788, "testmini 3,940 / 5 versions (assumed)", "acc(GPT 추출 포함)", [17.3, 26.9, 37.7], [17.9, 26.2, 39.1]),
    "MathVista testmini": (1000, "AI4Math/MathVista testmini (HF size API)", "acc(GPT-3.5 추출)", [34.6, 56.1, 66.5], [34.8, 63.2, 67.5]),
    "MMBench en-dev": (4329, "MMBench en dev (HF size API)", "acc(GPT 보조 채점)", [43.8, 81.7, 86.6], [52.1, 80.8, 85.9]),
    "MMMU val": (900, "MMMU validation (HF size API)", "acc", [31.2, 47.3, 57.4], [31.4, 48.8, 56.8]),
    "MMVet": (218, "lmms-lab-encoder/MMVet (HF size API)", "approx(GPT 판정 연속 점수)", [26.9, 58.8, 60.0], [29.1, 57.5, 63.7]),
    "MMStar": (1500, "Lin-Chen/MMStar val (HF size API)", "acc", [36.3, 60.9, 65.2], [37.5, 61.7, 66.1]),
    "SeedBench image": (17990, "lmms-lab-encoder/SEED-Bench test (HF size API)", "acc", [63.4, 74.8, 77.6], [65.5, 75.4, 78.0]),
    "ScienceQA img": (2017, "ScienceQA-IMG test (HF size API)", "acc", [67.8, 96.6, 91.3], [67.2, 96.0, 90.3]),
    "RealWorldQA": (765, "lmms-lab-encoder/RealWorldQA (HF size API)", "acc", [53.7, 65.5, 73.8], [55.6, 66.3, 71.9]),
    "Vibe-Eval": (269, "RekaAI/VibeEval (HF size API)", "approx(Reka 판정)", [34.9, 47.2, 46.7], [33.8, 51.7, 50.7]),
    "ImageDC": (100, "과제 이름 dc100_en (n=100, 논문 설정 미기재)", "approx(GPT 판정)", [83.0, 85.7, 91.5], [83.3, 88.9, 91.2]),
    "LLaVA-Wilder small": (None, "문항 수 확인 못함", "approx(GPT 판정)", [51.5, 69.1, 72.9], [55.0, 67.8, 72.0]),
    "MM-LiveBench 2406": (None, "문항 수 확인 못함", "approx(GPT 판정)", [43.2, 75.8, 84.4], [49.9, 77.1, 81.5]),
}

# 표 5 (영상) SI와 OV. 열: ActNet-QA, EgoSchema, MLVU, MVBench, NextQA, PercepTest, SeedBench(video), VideoChatGPT, VideoDC, VideoMME(wo), LongVideoBench
T5_COLS = ["ActivityNetQA", "EgoSchema", "MLVU", "MVBench", "NExT-QA", "PerceptionTest", "SeedBench video", "VideoChatGPT", "VideoDC", "VideoMME wo-sub", "LongVideoBench"]
T5 = {
    "0.5B SI": [49.0, 33.1, 47.9, 43.3, 53.6, 48.6, 43.4, 3.08, 3.51, 41.7, 41.9],
    "0.5B OV": [50.5, 26.8, 50.3, 45.5, 57.2, 49.2, 44.2, 3.12, 3.55, 44.0, 45.8],
    "7B SI": [55.1, 52.9, 60.2, 51.2, 61.6, 54.9, 51.1, 3.54, 3.51, 55.0, 54.3],
    "7B OV": [56.6, 60.1, 64.7, 56.7, 79.4, 57.1, 56.9, 3.51, 3.75, 58.2, 56.4],
    "72B SI": [62.1, 58.6, 60.9, 57.1, 67.2, 62.3, 60.9, 3.55, 3.66, 64.8, 58.3],
    "72B OV": [62.3, 62.0, 68.0, 59.4, 80.2, 66.9, 62.1, 3.62, 3.60, 66.2, 61.3],
}
# 영상 벤치마크 문항 수 (확인한 것만)
T5_N = {"MLVU": (2174, "sy1998/MLVU_dev test (HF size API; 논문은 어느 분할인지 미기재)")}

# ---- 1. 표 2 대 표 3·5 대조 --------------------------------------------------------------
# 표 2의 같은 벤치마크 값 [0.5B, 7B, 72B]
T2 = {
    "AI2D": [57.1, 81.4, 85.6], "ChartQA": [61.4, 80.0, 83.7], "DocVQA test": [70.0, 87.5, 91.3], "InfoVQA test": [41.8, 68.8, 74.9],
    "MathVerse (vision-mini)": [17.9, 26.2, 39.1], "MathVista testmini": [34.8, 63.2, 67.5], "MMBench en-dev": [52.1, 80.8, 85.9],
    "MMMU val": [31.4, 48.8, 56.8], "MMVet": [29.1, 57.5, 63.7], "MMStar": [37.5, 61.7, 66.1], "SeedBench image": [65.5, 75.4, 78.0],
    "ScienceQA img": [67.2, 96.0, 90.3], "RealWorldQA": [55.6, 66.3, 71.9], "Vibe-Eval": [33.8, 51.7, 50.7], "ImageDC": [83.3, 88.2, 91.2],
    "LLaVA-Wilder small": [55.0, 67.8, 72.0], "MM-LiveBench 2406": [49.9, 77.1, 81.5],
}
T2_VID = {  # 표 2 영상 칸 [0.5B, 7B, 72B]
    "ActivityNetQA": [50.5, 56.6, 62.3], "EgoSchema": [26.8, 60.1, 62.0], "MLVU": [50.3, 64.7, 68.0], "MVBench": [45.5, 56.7, 59.4],
    "PerceptionTest": [49.2, 57.1, 66.9], "SeedBench video": [44.2, 56.9, 62.1], "VideoChatGPT": [3.12, 3.49, 3.62],
    "VideoMME wo-sub": [44.0, 58.2, 66.2], "LongVideoBench": [45.8, 56.3, 63.2],
}
mism = []
checked = 0
for name, vals in T2.items():
    for i, k in enumerate(SIZES):
        checked += 1
        a, b = vals[i], T3[name][4][i]
        if abs(a - b) > 1e-9:
            mism.append({"benchmark": name, "size": k, "table2": a, "table3": b, "diff": round(a - b, 3)})
for name, vals in T2_VID.items():
    col = T5_COLS.index(name)
    for i, k in enumerate(SIZES):
        checked += 1
        a, b = vals[i], T5[f"{k} OV"][col]
        if abs(a - b) > 1e-9:
            mism.append({"benchmark": name, "size": k, "table2": a, "table5": b, "diff": round(a - b, 3)})
R["table2_vs_detail"] = {"cells_checked": checked, "mismatches": mism, "n_mismatch": len(mism)}


# ---- 2. SI 대 OV ----------------------------------------------------------------------------
def se_indep(p1, p2, n):
    return math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n) * 100


def mde(n, d):
    return None if n is None else 100 * 2.80 * math.sqrt(d / n)


R["si_vs_ov_image"] = []
for name, (n, nsrc, kind, si, ov) in T3.items():
    row = {"benchmark": name, "n": n, "n_source": nsrc, "kind": kind, "si": si, "ov": ov, "delta": [round(o - s, 2) for s, o in zip(si, ov)]}
    if n:
        row["se_indep"] = [round(se_indep(s / 100, o / 100, n), 2) for s, o in zip(si, ov)]
        row["z_indep"] = [round((o - s) / se_indep(s / 100, o / 100, n), 2) for s, o in zip(si, ov)]
        row["mde_d0.2"] = round(mde(n, 0.2), 2)
        row["outside_mde_d0.2"] = [abs(o - s) >= mde(n, 0.2) for s, o in zip(si, ov)]
        # 이질성: 크기 사이 차이의 차이 (7B - 72B, 7B - 0.5B)의 독립 z
        d = row["delta"]
        se = row["se_indep"]
        row["hetero_7B_minus_72B"] = {"diff": round(d[1] - d[2], 2), "z": round((d[1] - d[2]) / math.hypot(se[1], se[2]), 2)}
        row["hetero_7B_minus_0.5B"] = {"diff": round(d[1] - d[0], 2), "z": round((d[1] - d[0]) / math.hypot(se[1], se[0]), 2)}
    R["si_vs_ov_image"].append(row)

# 이진 정확도로 볼 수 있는 것만 요약
acc_rows = [r for r in R["si_vs_ov_image"] if r["n"] and r["kind"] in ("acc", "acc(GPT-3.5 추출)", "acc(GPT 추출 포함)", "acc(GPT 보조 채점)")]
summary = {}
for i, k in enumerate(SIZES):
    ds = [r["delta"][i] for r in acc_rows]
    summary[k] = {"n_benchmarks": len(ds), "mean_delta": round(sum(ds) / len(ds), 2),
                  "n_positive": sum(d > 0 for d in ds), "n_negative": sum(d < 0 for d in ds),
                  "n_outside_mde_d0.2": sum(r["outside_mde_d0.2"][i] for r in acc_rows),
                  "n_outside_and_positive": sum(r["outside_mde_d0.2"][i] and r["delta"][i] > 0 for r in acc_rows),
                  "n_outside_and_negative": sum(r["outside_mde_d0.2"][i] and r["delta"][i] < 0 for r in acc_rows)}
R["si_vs_ov_image_summary_acc_only"] = {"benchmarks": [r["benchmark"] for r in acc_rows], **summary}

# 영상: OV - SI (정확도 벤치마크만)
R["si_vs_ov_video"] = {}
for i, k in enumerate(SIZES):
    si, ov = T5[f"{k} SI"], T5[f"{k} OV"]
    R["si_vs_ov_video"][k] = {c: round(o - s, 2) for c, s, o in zip(T5_COLS, si, ov)}
vid_acc = [c for c in T5_COLS if c not in ("VideoChatGPT", "VideoDC")]
R["si_vs_ov_video_summary"] = {k: {"n": len(vid_acc), "n_positive": sum(R["si_vs_ov_video"][k][c] > 0 for c in vid_acc),
                                    "mean_delta": round(sum(R["si_vs_ov_video"][k][c] for c in vid_acc) / len(vid_acc), 2)} for k in SIZES}
R["si_vs_ov_video_notes"] = {
    "0.5B EgoSchema": "SI 33.1 -> OV 26.8 (-6.3). 5지선다 무작위 20%, EgoSchema 문항 수는 500(공개 부분)과 5,031(전체) 중 어느 쪽인지 논문이 적지 않음",
    "NExT-QA 7B": "SI 61.6 -> OV 79.4 (+17.8). NExT-QA 학습 분할이 OneVision 데이터(표 17, 9.5K)에 있어 영상 분포 안 평가",
}

# 시각 인코더 대 LLM: PerceptionTest 0.5B->7B +7.9 인데 본문은 '0.5점'이라고 쓴다
R["text_claims"] = {
    "perceptiontest_0.5B_to_7B_text": "본문 6.3절: PerceptionTest에서 0.5B -> 7B 향상은 0.5점",
    "table5_values": {"0.5B": 49.2, "7B": 57.1, "diff": 57.1 - 49.2},
    "table5_SI": "SI 단계의 0.5B -> 7B는 48.6 -> 54.9 = +6.3. 표 5의 어느 열도 0.5B -> 7B가 0.5점이 아니다(OV 기준 최소는 ActivityNetQA +6.1, VideoChatGPT +0.39(5점 척도))",
    "versions": "같은 문장이 v1(2024-08-06)부터 v3까지 그대로 있다",
}

# ---- 3. 72B가 GPT-4V와 GPT-4o 사이라는 주장 (표 2) ----------------------------------------------
# [72B OV, GPT-4V, GPT-4o]  (둘 다 있는 칸만)
BETWEEN = {
    "AI2D": [85.6, 78.2, 94.2], "ChartQA": [83.7, 78.5, 85.7], "DocVQA test": [91.3, 88.4, 92.8], "MathVerse (vision-mini)": [39.1, 32.8, 50.2],
    "MathVista testmini": [67.5, 49.9, 63.8], "MMMU val": [56.8, 56.8, 69.1], "MMVet": [63.7, 49.9, 76.2], "SeedBench image": [78.0, 49.9, 76.2],
    "Vibe-Eval": [50.7, 57.9, 63.1], "LLaVA-Wilder small": [72.0, 81.0, 85.9], "LongVideoBench": [63.2, 60.7, 66.7], "MLVU": [68.0, 49.2, 64.6],
    "VideoMME wo-sub": [66.2, 59.9, 71.9],
}
cats = {"between": [], "above_both": [], "below_both": [], "tie_with_gpt4v": []}
for b, (o, v, g) in BETWEEN.items():
    if o == v:
        cats["tie_with_gpt4v"].append(b)
    elif min(v, g) < o < max(v, g):
        cats["between"].append(b)
    elif o > max(v, g):
        cats["above_both"].append(b)
    else:
        cats["below_both"].append(b)
R["between_gpt4v_gpt4o"] = {"n_cells": len(BETWEEN), **{k: v for k, v in cats.items()}, "counts": {k: len(v) for k, v in cats.items()},
                            "note": "GPT-4V와 GPT-4o 값은 대부분 다른 보고서에서 가져온 값(본문 6절: 'primarily report results from original papers')이라 평가 설정이 같다는 보장이 없다"}

# ---- 4. 이상 징후 -------------------------------------------------------------------------------
R["anomalies"] = {
    "seedbench_gpt4_copy": {
        "table2_table3": {"MMVet": {"GPT-4V": 49.9, "GPT-4o": 76.2}, "SeedBench image": {"GPT-4V": 49.9, "GPT-4o": 76.2}},
        "note": "SeedBench(image)의 GPT-4V와 GPT-4o 칸이 MMVet 칸과 소수 첫째 자리까지 같다(49.9, 76.2). 같은 7B OV는 75.4. 복사 오류로 보인다. 영상 SeedBench의 GPT-4V 60.5와 비교해도 49.9는 낮다"},
    "scienceqa_inversion": {"7B_OV": 96.0, "72B_OV": 90.3, "7B_SI": 96.6, "72B_SI": 91.3, "n": 2017,
                            "z_72B_vs_7B_OV_indep": round((90.3 - 96.0) / se_indep(0.903, 0.960, 2017), 2),
                            "note": "ScienceQA 학습 분할이 데이터에 있고(5K, 표 2 † 표시) 72B가 7B보다 5.7점 낮다."},
    "mathvista_7B_jump": {"0.5B": 0.2, "7B": 7.1, "72B": 1.0, "n": 1000,
                          "note": "OV 단계 효과가 7B에서만 +7.1이다. 같은 단계 추가가 0.5B에서 +0.2, 72B에서 +1.0이므로 단계 효과라기보다 실행 간 변동이나 평가 설정(GPT 추출) 의존일 가능성"},
}
R["contamination_flags"] = {"daggered_in_table2": ["AI2D", "ChartQA", "DocVQA (test)", "InfoVQA (test)", "ScienceQA", "Text-rich VQA"],
                            "note": "표 2의 † 칸은 학습 분할이 데이터 혼합에 들어 있다. 벤치마크 시험 분할과의 중복 제거(decontamination)에 대한 언급은 논문에 없다 (본문과 부록에서 'decontam', 'contamin' 검색 0건)"}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R["table2_vs_detail"], ensure_ascii=False, indent=1))
print(json.dumps(R["si_vs_ov_image_summary_acc_only"], ensure_ascii=False, indent=1))
print(json.dumps(R["si_vs_ov_video_summary"], ensure_ascii=False))
print(json.dumps(R["between_gpt4v_gpt4o"]["counts"]), R["between_gpt4v_gpt4o"]["between"])
print(R["anomalies"]["scienceqa_inversion"])
for r in R["si_vs_ov_image"]:
    print(r["benchmark"], r["delta"], r.get("z_indep"), r.get("hetero_7B_minus_72B"))
