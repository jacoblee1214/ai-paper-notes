"""Qwen3-VL 보고서의 표 재계산과 표본 오차 점검 (표준 라이브러리 + numpy + scipy, 수 초).

입력: analysis/tables_parsed.json (parse_tables.py가 paper.txt에서 만든 표 2–12),
      Qwen2.5-VL 보고서(arXiv:2502.13923) 표 3·5·8·9의 수치(아래 Q25, 손으로 옮김).
문항 수(N_ASSUMED)는 공개 벤치마크의 일반적으로 알려진 크기를 기억에 의존해 적은 가정이다(이 분석에서 데이터셋을 받아 확인하지 않음).
검정은 짝이 없는 두 비율 비교(문항 응답이 없어서 짝지음을 못 씀)이므로, 두 모델이 같은 문항에서 상관된 오류를 내면 실제 표준오차는 더 작다.
그래서 z는 "표본 오차만으로 설명될 수 있나"를 보수적으로 보는 값이고, 학습 시드 분산은 포함하지 않는다.

실행: python3 analysis/bench_stats.py   (결과: analysis/bench_results.json)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "tables_parsed.json").read_text())
OUT = HERE / "bench_results.json"
R = {}

# 문항 수 가정 (기억 기반, 확인하지 않음)
N_ASSUMED = {
    "AI2D": 3088, "OCRBench": 1000, "TextVQA": 5000, "InfoVQA": 2801, "ChartQA": 2500, "DocVQA": 5349,
    "MMMU": 900, "MMStar": 1500, "RealWorldQA": 765, "MMBench": 4300,
    "ImageNet-1K": 50000, "ImageNet-V2": 10000, "ImageNet-A": 7500, "ImageNet-R": 30000, "ImageNet-S": 50889, "ObjectNet": 50000,
    "MathVista": 1000, "MathVision": 3040, "MathVerse": 3940, "LogicVista": 448, "VisuLogic": 1000,
    "HallusionBench": 951, "MMLongBenchDoc": 1091, "MuirBench": 2600, "CountBench": 491, "VideoMME": 2700, "MIA-Bench": 400,
    "V*": 191, "HRBench": 800, "ZeroBench": 100, "OSWorld": 369, "AndroidWorld": 116,
}


def se_diff(p1, p2, n):
    p1, p2 = p1 / 100, p2 / 100
    return 100 * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)


# ----------------------------------------------------------------------------
# 1. 표 12 DeepStack 절제, 표 11 ViT 절제
# ----------------------------------------------------------------------------
def table12():
    cols = ["AI2D", "OCRBench", "TextVQA", "InfoVQA", "ChartQA", "DocVQA", "MMMU", "MMStar", "RealWorldQA", "MMBench-EN", "MMBench-CN"]
    nkey = ["AI2D", "OCRBench", "TextVQA", "InfoVQA", "ChartQA", "DocVQA", "MMMU", "MMStar", "RealWorldQA", "MMBench", "MMBench"]
    b = T["table12"]["Baseline"]
    d = T["table12"]["DeepStack"]
    avg_b, avg_d = b[0], d[0]
    vb, vd = b[1:], d[1:]
    rec_b, rec_d = float(np.mean(vb)), float(np.mean(vd))
    rows = []
    ses = []
    for c, k, x, y in zip(cols, nkey, vb, vd):
        n = N_ASSUMED[k]
        s = se_diff(x, y, n)
        ses.append(s)
        rows.append({"bench": c, "baseline": x, "deepstack": y, "delta": round(y - x, 2), "n_assumed": n, "se_diff_unpaired": round(s, 2),
                     "z_unpaired": round((y - x) / s, 2), "z_if_rho_0.5": round((y - x) / (s * math.sqrt(0.5)), 2)})
    deltas = np.array([y - x for x, y in zip(vb, vd)])
    se_mean = math.sqrt(sum(s * s for s in ses)) / len(ses)
    up = int((deltas > 0).sum())
    return {
        "rows": rows,
        "avg_reported": [avg_b, avg_d], "avg_recomputed": [round(rec_b, 3), round(rec_d, 3)],
        "mean_delta": round(float(deltas.mean()), 3), "se_mean_delta_independent_items": round(se_mean, 3),
        "z_mean_delta": round(float(deltas.mean()) / se_mean, 2),
        "benchmarks_up": f"{up}/{len(deltas)}", "sign_test_p_one_sided": float(stats.binomtest(up, len(deltas), 0.5, alternative="greater").pvalue),
        "benchmarks_with_z_gt_2": sum(1 for r in rows if r["z_unpaired"] > 2),
        "note": "단일 실행, 15B-A2B 내부 LLM, 200B 토큰, 사후학습 없음. 시드 분산 없음.",
    }


def table11():
    clip = ["ImageNet-1K", "ImageNet-V2", "ImageNet-A", "ImageNet-R", "ImageNet-S", "ObjectNet", "Omni(in-house)"]
    vlm = ["OCRBench", "AI2D", "RealWorldQA", "InfoVQA", "Omni(in-house)"]
    names = clip + vlm
    nk = ["ImageNet-1K", "ImageNet-V2", "ImageNet-A", "ImageNet-R", "ImageNet-S", "ObjectNet", None, "OCRBench", "AI2D", "RealWorldQA", "InfoVQA", None]
    a = T["table11"]["SigLIP-2"]
    b = T["table11"]["Qwen3-ViT"]
    rows = []
    for nm, k, x, y in zip(names, nk, a, b):
        r = {"bench": nm, "siglip2": x, "qwen3_vit": y, "delta": round(y - x, 2)}
        if k:
            n = N_ASSUMED[k]
            s = se_diff(x, y, n)
            r.update({"n_assumed": n, "se_diff_unpaired": round(s, 2), "z_unpaired": round((y - x) / s, 2)})
        rows.append(r)
    return {"rows": rows, "clip_up": sum(1 for r in rows[:7] if r["delta"] > 0), "vlm_up": sum(1 for r in rows[7:] if r["delta"] > 0),
            "omni_delta_clip": rows[6]["delta"], "omni_delta_vlm": rows[11]["delta"]}


# ----------------------------------------------------------------------------
# 2. 텍스트 능력 유지 (표 5–10)
# ----------------------------------------------------------------------------
def text_retention():
    out = {}
    specs = {
        # 표: (VL 열, 비교 열 이름 -> 열 번호)
        "table5": (0, {"Qwen3-235B-Instruct-2507": 1}),
        "table6": (0, {"Qwen3-235B-Thinking-2507": 1}),
        "table7_32B": ("t7", {"Qwen3-32B": 1}),
        "table7_30B": ("t7b", {"Qwen3-30B-A3B": 3, "Qwen3-30B-A3B-2507": 4}),
    }
    def count(vl, base, rows):
        w = l = t = 0
        lose = []
        for name, v in rows.items():
            a, c = v[vl], v[base]
            if a is None or c is None:
                continue
            if a > c:
                w += 1
            elif a < c:
                l += 1
                lose.append(name)
            else:
                t += 1
        return {"wins": w, "losses": l, "ties": t, "n": w + l + t, "lost_on": lose}

    out["235B_instruct_vs_Qwen3-235B-2507"] = count(0, 1, T["table5"])
    out["235B_thinking_vs_Qwen3-235B-2507"] = count(0, 1, T["table6"])
    # 표 7/8: 열 [VL32, Q32, VL30, Q30, Q30_2507]
    for tab, mode in (("table7", "instruct"), ("table8", "thinking")):
        out[f"32B_{mode}_vs_Qwen3-32B"] = count(0, 1, T[tab])
        out[f"30B-A3B_{mode}_vs_Qwen3-30B-A3B"] = count(2, 3, T[tab])
        out[f"30B-A3B_{mode}_vs_Qwen3-30B-A3B-2507"] = count(2, 4, T[tab])
        out[f"32B_{mode}_vs_Qwen3-30B-A3B-2507_ref"] = count(0, 4, T[tab])
    # 표 9/10: 열 [VL2B, VL4B, VL8B, Q1.7B, Q4B, Q8B, Q4B_2507]
    for tab, mode in (("table9", "instruct"), ("table10", "thinking")):
        out[f"2B_{mode}_vs_Qwen3-1.7B"] = count(0, 3, T[tab])
        out[f"4B_{mode}_vs_Qwen3-4B"] = count(1, 4, T[tab])
        out[f"4B_{mode}_vs_Qwen3-4B-2507"] = count(1, 6, T[tab])
        out[f"8B_{mode}_vs_Qwen3-8B"] = count(2, 5, T[tab])
    return out


# ----------------------------------------------------------------------------
# 3. 본문 문장과 표의 일치
# ----------------------------------------------------------------------------
def col(table, bench, i):
    return T[table][bench]["v"][i]


def claims_vs_tables():
    rows = []

    def add(where, claim, text_val, table_val, ok_fn=None):
        ok = (abs(text_val - table_val) < 1e-9) if ok_fn is None else ok_fn(text_val, table_val)
        rows.append({"where": where, "claim": claim, "text": text_val, "table": round(table_val, 3), "match": bool(ok)})

    add("5.1, 표 3", "32B-Thinking MMBench-EN", 89.5, col("table3", "MMBench-EN", 2))
    add("5.1, 표 3", "32B-Thinking MMBench-CN (본문 89.5)", 89.5, col("table3", "MMBench-CN", 2))
    add("5.1, 표 3", "32B-Thinking RealWorldQA (본문 79.4)", 79.4, col("table3", "RealWorldQA", 2))
    add("5.1, 표 3", "32B-Instruct RealWorldQA 79.0", 79.0, col("table3", "RealWorldQA", 3))
    add("5.1, 표 2", "235B-Thinking MMStar 78.7", 78.7, col("table2", "MMStar", 0))
    add("5.1, 표 2", "235B-Instruct MMBench-EN 89.3", 89.3, col("table2", "MMBench-EN", 1))
    add("5.1, 표 2", "235B-Instruct MMBench-CN 88.9", 88.9, col("table2", "MMBench-CN", 1))
    add("5.1, 표 2", "235B-Instruct RealWorldQA 79.2", 79.2, col("table2", "RealWorldQA", 1))
    add("5.1, 표 4", "2B-Thinking MMBench-EN 79.9", 79.9, col("table4", "MMBench-EN", 0))
    add("5.1, 표 4", "8B-Thinking MMBench-EN 85.3", 85.3, col("table4", "MMBench-EN", 4))
    add("5.1, 표 4", "2B-Thinking MMStar 68.1", 68.1, col("table4", "MMStar", 0))
    add("5.1, 표 4", "8B-Thinking MMStar 75.3", 75.3, col("table4", "MMStar", 4))
    h = col("table2", "HallusionBench", 0)
    add("5.3, 표 2", "HallusionBench: Gemini보다 +3.0", 3.0, h - col("table2", "HallusionBench", 2), lambda a, b: abs(a - b) < 0.051)
    add("5.3, 표 2", "HallusionBench: GPT-5(high)보다 +1.0", 1.0, h - col("table2", "HallusionBench", 4), lambda a, b: abs(a - b) < 0.051)
    add("5.3, 표 2", "HallusionBench: Claude Opus 4.1(thinking)보다 +6.3", 6.3, h - col("table2", "HallusionBench", 6), lambda a, b: abs(a - b) < 0.051)
    add("5.4, 표 2", "MMLongBench-Doc Instruct 57.0", 57.0, col("table2", "MMLongBenchDoc", 1))
    add("5.4, 표 2", "MMLongBench-Doc Thinking 56.2", 56.2, col("table2", "MMLongBenchDoc", 0))
    add("5.5, 표 2", "ODinW-13 48.6", 48.6, col("table2", "ODinW-13", 1))
    add("5.5, 표 2", "SUN RGB-D: Gemini보다 +5.2", 5.2, col("table2", "SUNRGBD", 0) - col("table2", "SUNRGBD", 2), lambda a, b: abs(a - b) < 0.051)
    add("5.6, 표 2", "V* (도구) 93.7", 93.7, col("table2", "V∗", 1))
    add("5.6, 표 2", "HRBench-4k (도구) 본문 85.3", 85.3, col("table2", "HRBench4K", 1))
    add("5.6, 표 2", "HRBench-8k (도구) 본문 82.3", 82.3, col("table2", "HRBench8K", 1))
    add("5.7, 표 2", "MuirBench Thinking 80.1", 80.1, col("table2", "MUIRBENCH", 0))
    add("5.8, 표 2", "EmbSpatialBench 84.3", 84.3, col("table2", "EmbSpatialBench", 0))
    add("5.8, 표 2", "RefSpatialBench 69.9", 69.9, col("table2", "RefSpatialBench", 0))
    add("5.8, 표 2", "RoboSpatialHome 73.9", 73.9, col("table2", "RoboSpatialHome", 0))
    add("5.8, 표 2", "ERQA 52.5", 52.5, col("table2", "ERQA", 0))
    add("5.8, 표 2", "VSI-Bench 60.0", 60.0, col("table2", "VSI-Bench", 0))
    add("5.10, 표 3", "32B OSWorld 41", 41.0, col("table3", "OSWorld", 2))
    add("5.10, 표 3", "32B AndroidWorld 63.7", 63.7, col("table3", "AndroidWorld", 2))
    return rows


# ----------------------------------------------------------------------------
# 4. 도구 이득 (5.6)
# ----------------------------------------------------------------------------
def tool_gain():
    # 표 2·3·4의 열: thinking(도구 없음)과 instruct+(도구)만 있다. 도구 없는 instruct 값은 표에 없다.
    spec = {"235B-A22B": ("table2", 0, 1), "32B": ("table3", 2, 3), "30B-A3B": ("table3", 0, 1),
            "8B": ("table4", 4, 5), "4B": ("table4", 2, 3), "2B": ("table4", 0, 1)}
    out = {}
    for m, (tab, ith, iin) in spec.items():
        r = {}
        for b in ("V∗", "HRBench4K", "HRBench8K"):
            th = col(tab, b, ith)
            ins = col(tab, b, iin)
            r[b] = {"thinking_no_tool": th, "instruct_with_tool": ins, "diff": round(ins - th, 1)}
        out[m] = r
    v = [out[m]["V∗"]["diff"] for m in out]
    out["V*_diff_range"] = [min(v), max(v)]
    out["V*_diff_mean"] = round(float(np.mean(v)), 2)
    out["note"] = "도구 이득을 재려면 같은 모델·같은 모드의 도구 없음/있음 쌍이 필요한데 표에는 thinking(도구 없음)과 instruct(도구 있음)만 있어 모드와 도구가 섞여 있다."
    return out


# ----------------------------------------------------------------------------
# 5. 1위 주장의 여유 (표 2, 235B Thinking 또는 Instruct 대 최고 기준선)
# ----------------------------------------------------------------------------
def sota_margins():
    items = [
        # (표시 이름, n 키, Qwen 값, 기준선 이름, 기준선 값, 모드)
        ("MathVista_mini", "MathVista", col("table2", "MathVistamini", 0), "Gemini-2.5-Pro thinking(∗)", col("table2", "MathVistamini", 2)),
        ("MathVision", "MathVision", col("table2", "MathVision", 0), "Gemini-2.5-Pro thinking(∗)", col("table2", "MathVision", 2)),
        ("MathVerse_mini", "MathVerse", col("table2", "MathVersemini", 0), "GPT-5 high", col("table2", "MathVersemini", 4)),
        ("LogicVista", "LogicVista", col("table2", "LogicVista", 0), "Gemini-2.5-Pro thinking", col("table2", "LogicVista", 2)),
        ("VisuLogic", "VisuLogic", col("table2", "VisuLogic", 0), "Gemini-2.5-Pro thinking", col("table2", "VisuLogic", 2)),
        ("MMStar", "MMStar", col("table2", "MMStar", 0), "Gemini-2.5-Pro thinking(∗)", col("table2", "MMStar", 2)),
        ("HallusionBench", "HallusionBench", col("table2", "HallusionBench", 0), "GPT-5 high", col("table2", "HallusionBench", 4)),
        ("MMLongBench-Doc (Instruct)", "MMLongBenchDoc", col("table2", "MMLongBenchDoc", 1), "Gemini-2.5-Pro thinking", col("table2", "MMLongBenchDoc", 2)),
        ("MuirBench", "MuirBench", col("table2", "MUIRBENCH", 0), "GPT-5 high", col("table2", "MUIRBENCH", 4)),
        ("CountBench", "CountBench", col("table2", "CountBench", 0), "Claude Opus 4.1 thinking", col("table2", "CountBench", 6)),
        ("RealWorldQA (Instruct)", "RealWorldQA", col("table2", "RealWorldQA", 1), "GPT-5 minimal", col("table2", "RealWorldQA", 5)),
        ("OCRBench (Instruct)", "OCRBench", col("table2", "OCRBench", 1) / 10, "Gemini-2.5-Pro thinking", col("table2", "OCRBench", 2) / 10),
        ("Video-MME (Instruct)", "VideoMME", col("table2", "Video-MMEw/o sub.", 1), "GPT-5 minimal", col("table2", "Video-MMEw/o sub.", 5)),
    ]
    rows = []
    for name, nk, q, bn, b in items:
        n = N_ASSUMED[nk]
        s = se_diff(q, b, n)
        rows.append({"bench": name, "qwen": round(q, 1), "baseline": bn, "base_val": round(b, 1), "margin": round(q - b, 1), "n_assumed": n,
                     "se_diff_unpaired": round(s, 2), "z_unpaired": round((q - b) / s, 2)})
    # ZeroBench: 100문항, 정수 점수. Fisher 정확 검정(235B-Thinking 4 대 Gemini thinking 3)
    q, b, n = 4, 3, 100
    p = stats.fisher_exact([[q, n - q], [b, n - b]])[1]
    rows.append({"bench": "ZeroBench(100문항, 정수 점수)", "qwen": 4, "baseline": "Gemini-2.5-Pro thinking", "base_val": 3, "margin": 1,
                 "n_assumed": 100, "fisher_p_two_sided": round(float(p), 3)})
    rows.append({"bench": "MIA-Bench", "qwen": col("table2", "MIA-Bench", 0), "baseline": "GPT-5 minimal", "base_val": col("table2", "MIA-Bench", 5),
                 "margin": round(col("table2", "MIA-Bench", 0) - col("table2", "MIA-Bench", 5), 1), "n_assumed": 400,
                 "note": "항목당 점수 분산을 알 수 없어 z를 계산하지 않음. 400문항에서 0.1–0.4점 차이."})
    return {"rows": rows, "within_2se": sum(1 for r in rows if "z_unpaired" in r and abs(r["z_unpaired"]) < 2)}


# ----------------------------------------------------------------------------
# 6. Qwen2.5-VL 보고서와의 교차 비교 (보고서가 다르고 평가 설정이 다르다)
# ----------------------------------------------------------------------------
Q25_72B = {  # Qwen2.5-VL 보고서 표 3, 5, 8, 9 (72B Instruct)
    "MMMU": 70.2, "MMMU-Pro": 51.1, "MathVista_mini": 74.8, "MathVision": 38.1, "MathVerse_mini": 57.6,
    "MMStar": 70.8, "MuirBench": 70.7, "BLINK": 64.4, "HallusionBench": 55.2, "RealWorldQA": 75.7, "MM-MT-Bench": 7.6,
    "CC-OCR": 79.8, "AI2D": 88.7, "DocVQA": 96.4, "InfoVQA": 87.3, "ChartQA": 89.5, "OCRBench": 885,
    "Video-MME": 73.3, "VideoMMMU": 60.2, "MMVU": 62.9, "MVBench": 70.4, "LVBench": 47.3, "MLVU": 74.6, "Charades-STA": 50.9,
    "ScreenSpot-Pro": 43.6, "AndroidWorld": 35.0, "OSWorld": 8.83, "CountBench": 93.6, "ODinW": 43.1,
}


def cross_report():
    m = {  # Qwen3-VL 보고서 표의 같은 벤치마크 (표, 행 이름)
        "MMMU": ("MMMU",), "MMMU-Pro": ("MMMU-Pro",), "MathVista_mini": ("MathVistamini",), "MathVision": ("MathVision",),
        "MathVerse_mini": ("MathVersemini",), "MMStar": ("MMStar",), "MuirBench": ("MUIRBENCH",), "BLINK": ("BLINK",),
        "HallusionBench": ("HallusionBench",), "RealWorldQA": ("RealWorldQA",), "MM-MT-Bench": ("MM-MT-Bench",),
        "CC-OCR": ("CC-OCR",), "AI2D": ("AI2Dw. M.",), "DocVQA": ("DocVQAtest",), "InfoVQA": ("InfoVQAtest",), "ChartQA": ("ChartQAtest",),
        "OCRBench": ("OCRBench",), "Video-MME": ("Video-MMEw/o sub.",), "VideoMMMU": ("VideoMMMU",), "MMVU": ("MMVU",),
        "MVBench": ("MVBench",), "LVBench": ("LVBench",), "MLVU": ("MLVUM-Avg",), "Charades-STA": ("Charades-STAmIoU",),
        "ScreenSpot-Pro": ("ScreenSpot Pro",), "AndroidWorld": ("AndroidWorld",), "OSWorld": ("OSWorld",), "CountBench": ("CountBench",),
        "ODinW": ("ODinW-13",),
    }
    out = {"rows": []}
    for k, (rowname,) in m.items():
        r = {"bench": k, "q25_72b": Q25_72B[k]}
        # Table 3: 32B thinking(2), instruct(3); Table 4: 8B thinking(4), instruct(5)
        for lab, tab, i in (("q3_32b_thinking", "table3", 2), ("q3_32b_instruct", "table3", 3), ("q3_8b_thinking", "table4", 4), ("q3_8b_instruct", "table4", 5)):
            r[lab] = T[tab][rowname]["v"][i] if rowname in T[tab] else None
        out["rows"].append(r)
    reasoning = ["MMMU", "MMMU-Pro", "MathVista_mini", "MathVision", "MathVerse_mini"]
    video = ["Video-MME", "VideoMMMU", "MMVU", "MVBench", "LVBench", "MLVU", "Charades-STA"]
    byname = {r["bench"]: r for r in out["rows"]}
    out["reasoning_32b_instruct_gt_q25_72b"] = sum(1 for b in reasoning if byname[b]["q3_32b_instruct"] > byname[b]["q25_72b"])
    out["reasoning_n"] = len(reasoning)
    for mode in ("instruct", "thinking"):
        up = [b for b in video if byname[b][f"q3_8b_{mode}"] > byname[b]["q25_72b"]]
        out[f"video_8b_{mode}_gt_q25_72b"] = up
        out[f"video_8b_{mode}_lt_q25_72b"] = [b for b in video if byname[b][f"q3_8b_{mode}"] < byname[b]["q25_72b"]]
    out["note"] = ("두 보고서의 평가 설정이 다르다. 영상: Qwen2.5-VL은 프레임 768 상한·비디오 토큰 24,576 이하, Qwen3-VL은 프레임 2,048 상한·224K 이하(토큰 9.1배). "
                   "VideoMMMU는 Qwen3-VL이 모델 판정자를 썼다. Qwen2.5-VL 값은 72B Instruct 하나, Qwen3-VL 값은 Instruct와 Thinking 둘.")
    return out


# ----------------------------------------------------------------------------
# 7. Thinking 대 Instruct, 기준선 출처 표시
# ----------------------------------------------------------------------------
def thinking_vs_instruct():
    stem = ["MMMU", "MMMU-Pro", "MathVistamini", "MathVision", "MathVisionWP", "We-Math", "MathVersemini", "DynaMath", "Math-VR", "ZeroBench",
            "VlmsAreBlind", "LogicVista", "VisuLogic", "VisualPuzzles"]
    out = {}
    for tab, pairs in (("table2", {"235B": (0, 1)}), ("table3", {"30B-A3B": (0, 1), "32B": (2, 3)}), ("table4", {"2B": (0, 1), "4B": (2, 3), "8B": (4, 5)})):
        for m, (a, b) in pairs.items():
            rows = [(n, T[tab][n]["v"][a], T[tab][n]["v"][b]) for n in stem if n in T[tab]]
            up = sum(1 for _, x, y in rows if x > y)
            mean = float(np.mean([x - y for _, x, y in rows]))
            rest = [(n, v["v"][a], v["v"][b]) for n, v in T[tab].items() if n not in stem and v["v"][a] is not None and v["v"][b] is not None]
            out[m] = {"stem_thinking_gt_instruct": f"{up}/{len(rows)}", "stem_mean_diff": round(mean, 2), "other_thinking_gt_instruct": f"{sum(1 for _, x, y in rest if x > y)}/{len(rest)}"}
    # 표 2의 기준선 출처: ∗ = 기술 보고서 인용
    t2 = T["table2"]
    n_cells = sum(1 for v in t2.values() for x in v["v"][2:] if x is not None)
    n_star = sum(1 for v in t2.values() for x, s in zip(v["v"][2:], v["star"][2:]) if x is not None and s)
    out["table2_baseline_cells"] = {"numeric": n_cells, "quoted_from_reports": n_star, "self_evaluated_share": round(1 - n_star / n_cells, 3)}
    return out


def zero_bench_note():
    return {"zerobench_row_table2": T["table2"]["ZeroBench"]["v"], "zerobench_row_table3": T["table3"]["ZeroBench"]["v"], "zerobench_row_table4": T["table4"]["ZeroBench"]["v"]}


if __name__ == "__main__":
    R["table12"] = table12()
    R["table11"] = table11()
    R["text_retention"] = text_retention()
    R["claims_vs_tables"] = claims_vs_tables()
    R["tool_gain"] = tool_gain()
    R["sota_margins"] = sota_margins()
    R["cross_report"] = cross_report()
    R["thinking_vs_instruct"] = thinking_vs_instruct()
    R["zerobench"] = zero_bench_note()
    R["multilingual_fig2"] = {"languages_claimed": 39, "bars_in_figure": 32, "claimed_above_70": 32, "hidden_languages": 7,
                              "note": "그림 2에는 70% 이상인 32개 언어만 그려져 있고 나머지 7개 언어의 점수와 이름은 없다. 시험 문항 수도 없다."}
    OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    t12 = R["table12"]
    print("table12 avg", t12["avg_reported"], t12["avg_recomputed"], "mean delta", t12["mean_delta"], "se", t12["se_mean_delta_independent_items"], "z", t12["z_mean_delta"], t12["benchmarks_up"], "z>2:", t12["benchmarks_with_z_gt_2"], "sign p", round(t12["sign_test_p_one_sided"], 4))
    for r in t12["rows"]:
        print(" ", r["bench"], r["delta"], r["z_unpaired"], r["z_if_rho_0.5"])
    print("table11", [(r["bench"], r["delta"], r.get("z_unpaired")) for r in R["table11"]["rows"]])
    for k, v in R["text_retention"].items():
        print(k, v["wins"], "/", v["n"], v["lost_on"][:6])
    print([c for c in R["claims_vs_tables"] if not c["match"]])
    print(R["tool_gain"]["V*_diff_range"], R["tool_gain"]["V*_diff_mean"])
    for r in R["sota_margins"]["rows"]:
        print(r)
    print(R["cross_report"]["reasoning_32b_instruct_gt_q25_72b"], R["cross_report"]["video_8b_instruct_gt_q25_72b"], R["cross_report"]["video_8b_instruct_lt_q25_72b"], R["cross_report"]["video_8b_thinking_gt_q25_72b"], R["cross_report"]["video_8b_thinking_lt_q25_72b"])
    print(R["thinking_vs_instruct"])
