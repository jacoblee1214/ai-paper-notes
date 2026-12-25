"""Perception Encoder(arXiv:2504.13181 v2) 표와 층 선택 주장의 산술 재계산.

논문 PDF(v2)에 인쇄된 값만 쓴다. 모델 추론, 학습, 몬테카를로 시뮬레이션, API 호출은 하지 않는다.
결정적 계산(평균 재계산, 이항 표준오차, 정규 순서통계량의 수치 적분, 파라미터·FLOPs 산술)만 한다.

실행: python3 -I analysis/recompute.py   (표준 라이브러리만, 1초 이내)
결과: analysis/recompute_results.json

그림 8·9의 값은 그림에 적힌 레이블을 손으로 옮긴 것이고, 표 값은 paper/paper.txt에서 읽는다(표 10).
논문은 벤치마크 문항 수를 적지 않는다. N_ASSUMED는 공개 표준 분할 크기이고 기억 기준이라 확인이 필요하다.
"""
import json
import math
import re
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
OUT = HERE / "recompute_results.json"
PAPER = HERE.parent / "paper" / "paper.txt"
ND = NormalDist()
res = {}


def mean(xs):
    return sum(xs) / len(xs)


# ------------------------------------------------------------------ A. 표 26: 강건성 평균과 §2.1 증분 문장
T26 = {  # 단계: [Avg, ImageNet val, v2, ObjectNet(IN 클래스), Adversarial, Renditions, Sketch]
    "1 Baseline": [75.3, 78.9, 71.9, 73.7, 68.3, 91.1, 67.8],
    "2 Progressive Resolution": [75.1, 78.9, 71.8, 72.4, 69.9, 90.5, 67.0],
    "3 High Batch Size": [76.2, 79.5, 72.8, 74.1, 71.8, 91.0, 68.1],
    "4 LAMB and High LR": [76.9, 79.9, 73.3, 74.3, 73.5, 91.5, 68.6],
    "5 High Resolution 336": [78.3, 80.4, 73.8, 75.6, 79.2, 92.0, 68.8],
    "6 2D RoPE": [79.2, 80.7, 74.1, 77.4, 80.9, 92.7, 69.4],
    "7 Attention Pooling": [80.1, 81.0, 74.8, 78.4, 82.9, 93.4, 69.9],
    "8 Data Augmentation": [80.8, 81.1, 75.2, 80.8, 83.1, 93.5, 71.2],
    "9 Mask Regularization": [80.9, 81.3, 75.3, 80.9, 82.8, 93.8, 71.2],
}
# 표 머리글의 "ObjectNet IN Classes"는 한 열이므로 행당 숫자는 7개이고, Avg는 나머지 6열의 평균이어야 한다.
t26 = {}
prev = None
for k, v in T26.items():
    avg, six = v[0], v[1:]
    re_avg = mean(six)
    row = {"printed_avg": avg, "recomputed_avg_of_6": round(re_avg, 2), "diff": round(re_avg - avg, 2)}
    if prev:
        row["delta_val"] = round(six[0] - prev[1], 1)
        row["delta_avg_printed"] = round(avg - prev[0], 1)
        row["delta_objectnet"] = round(six[2] - prev[3], 1)
    prev = v
    t26[k] = row
res["table26_robust_recipe"] = t26
# 본문 §2.1이 적은 증분: 배치 +0.6/+1.1, LAMB +0.4/+0.7, 해상도 +0.5/+1.4, RoPE +0.3/+0.9, AttnPool +0.3/+0.9,
# 증강 robustness +0.7, ObjectNet +2.4.
claims = {
    "3 High Batch Size": (0.6, 1.1),
    "4 LAMB and High LR": (0.4, 0.7),
    "5 High Resolution 336": (0.5, 1.4),
    "6 2D RoPE": (0.3, 0.9),
    "7 Attention Pooling": (0.3, 0.9),
    "8 Data Augmentation": (None, 0.7),
}
res["table26_text_claims"] = {
    k: {"claim_val_delta": c[0], "table_val_delta": t26[k]["delta_val"],
        "claim_robust_delta": c[1], "table_robust_delta": t26[k]["delta_avg_printed"]}
    for k, c in claims.items()
}
# ImageNet val 50,000장의 이항 표준오차(비짝지음, 보수적)와 0.1~0.2%p 증분
p = 0.81
se_pair = math.sqrt(2 * p * (1 - p) / 50000) * 100
res["imagenet_val_unpaired_se_diff_pt"] = round(se_pair, 3)

# ------------------------------------------------------------------ B. 그림 9: ViT-L/14 누적 절제의 COCO 박스 AP
F9 = {  # 단계: (마지막 층 AP, 최적 층 AP, 최적 층 번호/24)
    "1 Baseline": (26.0, 28.6, 14),
    "2 Prog. Res": (32.3, 34.4, 16),
    "3 Batch Sz": (30.7, 34.2, 16),
    "4 LAMB": (30.0, 33.2, 16),
    "5 High Res": (32.3, 35.7, 16),
    "6 RoPE": (33.2, 37.0, 16),
    "7 Attn Pool": (31.7, 37.1, 18),
    "8 Data Aug": (31.9, 38.0, 18),
    "9 Mask Reg": (32.7, 38.2, 18),
}
f9 = {}
for k, (last, best, idx) in F9.items():
    f9[k] = {"last": last, "best": best, "best_minus_last": round(best - last, 1), "argmax_layer_of_24": idx,
             "relative_depth": round(idx / 24, 3)}
res["fig9_coco_L14_ablation"] = f9
res["fig9_summary"] = {
    "best_layer_gain_step1_to_9": round(F9["9 Mask Reg"][1] - F9["1 Baseline"][1], 1),
    "last_layer_gain_step1_to_9": round(F9["9 Mask Reg"][0] - F9["1 Baseline"][0], 1),
    "last_layer_gain_step2_to_9": round(F9["9 Mask Reg"][0] - F9["2 Prog. Res"][0], 1),
    "best_layer_gain_step2_to_9": round(F9["9 Mask Reg"][1] - F9["2 Prog. Res"][1], 1),
    "note": "각 단계는 한 번의 학습·한 번의 탐침이고 시드·구간이 없다. 0.5 AP 안쪽 차이(3·4단계의 하락, 7단계 최적 층 +0.1)는 구분되지 않는다.",
}

# ------------------------------------------------------------------ C. 표 9: 20M 부분집합 언어 정렬 절제
T9 = [  # (이름, avg, OCR, Cap CIDEr, VQA, Video)
    ("1B MLP L47", 76.5, 60.7, 115.1, 76.0, 54.0),
    ("3B MLP L47", 78.1, 65.9, 115.7, 76.6, 54.1),
    ("3B unfrozen MLP L47", 78.4, 65.8, 117.6, 76.3, 53.7),
    ("3B Linear L47", 77.2, 64.5, 114.1, 76.5, 53.7),
    ("3B MLP L50", 75.9, 56.6, 116.7, 76.5, 53.7),
    ("3B MLP L41", 76.9, 65.5, 112.8, 75.4, 53.9),
    ("3B MLP L47 + reg", 79.9, 69.0, 117.5, 77.4, 55.6),
    ("3B unfrozen MLP L47 + reg", 80.1, 68.7, 118.3, 77.0, 56.3),
]
t9 = []
for name, avg, ocr, cap, vqa, vid in T9:
    t9.append({"row": name, "printed_avg": avg, "recomputed_mean_of_4": round(mean([ocr, cap, vqa, vid]), 2)})
res["table9_avg_recompute"] = t9
# 층 선택 비교: 같은 설정에서 L41, L47, L50
L = {n: (o, c, v, w) for n, _, o, c, v, w in T9 if n in ("3B MLP L41", "3B MLP L47", "3B MLP L50")}
res["table9_layer_choice"] = {
    "L47_minus_L41": [round(a - b, 1) for a, b in zip(L["3B MLP L47"], L["3B MLP L41"])],
    "L47_minus_L50": [round(a - b, 1) for a, b in zip(L["3B MLP L47"], L["3B MLP L50"])],
    "columns": ["OCR", "Cap(CIDEr)", "VQA", "Video"],
    "note": "후보 3개(41, 47, 50)만 시험했고 선택 기준은 Tab. 10에 다시 쓰이는 같은 벤치마크들이다. 평균(Avg)은 정확도 3개와 CIDEr(0~150대) 1개를 그대로 평균해 CIDEr이 가중이 크다.",
}
# CIDEr 가중: 평균에서 각 범주의 표준 편차 기여를 본다(행 간 표준편차)
cols = list(zip(*[(r[2], r[3], r[4], r[5]) for r in T9]))
res["table9_column_sd_across_rows"] = {
    n: round((sum((x - mean(c)) ** 2 for x in c) / (len(c) - 1)) ** 0.5, 2)
    for n, c in zip(["OCR", "Cap", "VQA", "Video"], cols)
}

# ------------------------------------------------------------------ D. 표 10: 평균 열 재계산과 비교
text = PAPER.read_text()
lines = text.splitlines()
start = next(i for i, l in enumerate(lines) if l.strip().startswith("256 Tokens per Image"))
end = next(i for i, l in enumerate(lines) if l.startswith("Table 10 MLLM Results"))
rows = []
group = None
for l in lines[start:end]:
    s = l.strip()
    m = re.match(r"(\d+) Tokens per Image", s)
    if m:
        group = int(m.group(1))
        continue
    m = re.match(r"(.+?)\s+(\d\.\d+B)∗?\s+(\d+)/(\d+)\s+(.*)$", s)
    if not m:
        continue
    name = m.group(1).replace("†", "").strip()
    nums = [float(x) for x in re.findall(r"\d+\.\d+", m.group(5))]
    rows.append({"group": group, "name": name, "res": m.group(3), "patch": m.group(4), "nums": nums})
parsed, failed = [], []
for r in rows:
    n = r["nums"]
    if len(n) != 22:
        failed.append({"name": r["name"], "group": r["group"], "n_numbers": len(n)})
        continue
    ocr, chart, doc, info, ai2d = n[0], n[1], n[2], n[3], n[4]
    vqa, tv, ok, pope, v2 = n[5], n[6], n[7], n[8], n[9]
    cap, fl, co, nc = n[10], n[11], n[12], n[13]
    gnd = n[14]
    vid, vm, star, tgif, ego, mvb, pt = n[15], n[16], n[17], n[18], n[19], n[20], n[21]
    r2 = {
        "name": r["name"], "group": r["group"], "res": r["res"],
        "OCR": (ocr, round(mean([chart, doc, info, ai2d]), 2)),
        "VQA": (vqa, round(mean([tv, ok, pope, v2]), 2)),
        "Cap": (cap, round(mean([fl, co, nc]), 2)),
        "Video": (vid, round(mean([vm, star, tgif, ego, mvb, pt]), 2)),
    }
    r2["max_abs_diff"] = round(max(abs(a - b) for a, b in [r2["OCR"], r2["VQA"], r2["Cap"], r2["Video"]]), 2)
    r2["bench"] = dict(zip(["ChartQA", "DocVQA", "InfoVQA", "AI2D", "TextVQA", "OKVQA", "POPE", "VQAv2",
                            "Flickr", "COCO", "NoCap", "VideoMME", "STAR", "TGIF", "EgoSchema", "MVBench", "PerceptionTest"],
                           [chart, doc, info, ai2d, tv, ok, pope, v2, fl, co, nc, vm, star, tgif, ego, mvb, pt]))
    parsed.append(r2)
res["table10_avg_recompute"] = {
    "rows_parsed": len(parsed), "rows_failed_to_parse": failed,
    "max_abs_diff_over_rows": max(r["max_abs_diff"] for r in parsed),
    "rows_with_diff_over_0.15": [(r["name"], r["group"], r["max_abs_diff"]) for r in parsed if r["max_abs_diff"] > 0.15],
}

# 비교 대상 쌍(같은 토큰 수 묶음). 문항 수는 논문 미기재이고 표준 분할 크기를 가정한다(기억 기준, 확인 필요).
N_ASSUMED = {"ChartQA": 2500, "DocVQA": 5349, "InfoVQA": 2801, "AI2D": 3088, "TextVQA": 5000, "OKVQA": 5046,
             "POPE": 9000, "VQAv2": 214354, "VideoMME": 2700, "MVBench": 4000}
N_NOTE = "STAR, TGIF-QA, EgoSchema, PerceptionTest와 CIDEr 항목은 문항 수가 확실하지 않거나 이항 모형이 아니라서 제외."


def z_two(p1, p2, n):
    p1, p2 = p1 / 100, p2 / 100
    pp = (p1 + p2) / 2
    se = math.sqrt(2 * pp * (1 - pp) / n)
    return (p1 - p2) / se, se * 100


def compare(a_name, a_group, b_name, b_group):
    A = next(r for r in parsed if r["name"].startswith(a_name) and r["group"] == a_group)
    B = next(r for r in parsed if r["name"].startswith(b_name) and r["group"] == b_group)
    out = {}
    for k, n in N_ASSUMED.items():
        d = A["bench"][k] - B["bench"][k]
        z, se = z_two(A["bench"][k], B["bench"][k], n)
        out[k] = {"diff": round(d, 1), "unpaired_se_pt": round(se, 2), "z": round(z, 1),
                  "beyond_1.96se": abs(z) > 1.96}
    return {"a": a_name, "b": b_name, "group_tokens": [a_group, b_group], "per_benchmark": out,
            "n_beyond": sum(1 for v in out.values() if v["beyond_1.96se"]),
            "n_total": len(out)}


res["table10_pairs"] = [
    compare("PElang G", 1024, "SigLIP2-so", 1024),
    compare("PElang G", 1024, "AIMv2 3B", 1024),
    compare("PElang G", 1024, "PEcore G", 1024),
    compare("PElang G", 576, "SigLIP2-so", 576),
]
res["table10_pairs_note"] = N_NOTE + " 비짝지음 z는 같은 문항을 쓰는 짝지음 검정보다 보수적이다(차이를 과소평가해 '구분 안 됨'이 많게 나온다)."
# 기대 질문: 어떤 쌍에서도 VQA 계열(TextVQA, OKVQA, POPE, VQAv2)에서 PElang G가 구분되는 우위인가?
# 선택 편향: 기준선은 12개 후보 층(Appendix B.2), PElang은 층 1개(마지막).
res["baseline_layer_search_candidates"] = 12

# ------------------------------------------------------------------ E. 그림 8 최적 층 레이블과 최대값 선택 편향의 크기
def emax(K, grid=40001, lim=8.0):
    """표준 정규 K개의 최대값의 기대값, E = ∫ x K φ(x) Φ(x)^(K-1) dx (사다리꼴 수치 적분)."""
    h = 2 * lim / (grid - 1)
    tot = 0.0
    prev = None
    for i in range(grid):
        x = -lim + i * h
        f = x * K * ND.pdf(x) * ND.cdf(x) ** (K - 1)
        tot += f * (0.5 if i in (0, grid - 1) else 1.0)
    return tot * h


EM = {K: round(emax(K), 3) for K in (1, 12, 24, 27, 40, 50)}
res["expected_max_of_K_iid_normals_in_se_units"] = EM
# 그림 8에 적힌 최적 층 값(그림 8 레이블을 손으로 옮김; 'AIMv2-3B(24층)', 'DINOv2-g(40층)', 'PEcore G(50층)')
F8 = {
    # 과제: (AIMv2 값, AIMv2 층, DINOv2 값, DINOv2 층, PE 값, PE 층, 높을수록 좋은가)
    "ImageNet attn probe": (89.5, 24, 86.9, 38, 89.8, 50, True),
    "OCR Q&A avg4": (61.4, 20, 38.9, 23, 62.1, 38, True),
    "Visual Q&A avg4": (77.5, 24, 63.7, 27, 75.3, 47, True),
    "Grounding RefCOCO/g/+": (67.9, None, 70.6, 31, 68.7, 38, True),
    "COCO box AP": (39.1, 17, 42.9, 34, 43.2, 39, True),
    "NYU depth RMSE": (0.31, 16, 0.28, 27, 0.25, 39, False),
    "DAVIS J&F": (54.7, 13, 58.5, 40, 56.8, 32, True),
}
LAYERS = {"AIMv2": 24, "DINOv2": 40, "PE": 50}
f8 = {}
for t, (a, ai, d, di, p_, pi, hi) in F8.items():
    sgn = 1 if hi else -1
    f8[t] = {
        "PE_minus_AIMv2": round(sgn * (p_ - a), 3), "PE_minus_DINOv2": round(sgn * (p_ - d), 3),
        "PE_best_relative_depth": round(pi / 50, 2),
        "AIMv2_best_relative_depth": round(ai / 24, 2) if ai else None,
        "DINOv2_best_relative_depth": round(di / 40, 2),
        # 두 모델의 차이가 5% 유의수준에서 구분되려면 개별 탐침 점수의 표준오차 s가 이 값보다 작아야 한다(비짝지음).
        "max_se_for_PE_vs_DINOv2_significant": round(abs(p_ - d) / (1.96 * math.sqrt(2)), 3),
        "max_se_for_PE_vs_AIMv2_significant": round(abs(p_ - a) / (1.96 * math.sqrt(2)), 3),
    }
res["fig8_best_layer_labels"] = f8
res["fig8_selection_optimism_bound_se_units"] = {
    "PE(50층) 대 DINOv2(40층)": round(EM[50] - EM[40], 3),
    "PE(50층) 대 AIMv2(24층)": round(EM[50] - EM[24], 3),
    "note": "층을 전부 훑어 최댓값을 고르면 탐침 점수 오차 s의 몇 배만큼 부풀 수 있다(독립 가정의 상한, 인접 층은 상관이 높아 실제는 더 작다). "
            "층 수가 많은 PE가 같은 과제에서 약간 더 부푼다. 논문은 s를 보고하지 않는다.",
}
res["fig8_note"] = ("그림 8은 과제별 최소-최대로 정규화한 곡선이고 층별 수치표가 없다. 최적 층 레이블만 읽힌다. "
                    "표 13(밀집 3과제)은 같은 최적·마지막 층 수치를 표로 준다.")

# ------------------------------------------------------------------ F. 표 13, 14, 24: 밀집 예측
T13 = {  # 모델: (DAVIS best, last, idx/L, ADE best, last, idx/L, NYU best, last, idx/L)
    "OAI CLIP-L": (39.4, 37.1, 17 / 24, 39.4, 38.3, 19 / 24, .366, .397, 19 / 24),
    "AIMv2-3B": (54.7, 29.3, 13 / 24, 41.6, 31.9, 20 / 24, .311, .326, 16 / 24),
    "SigLIP-so": (48.7, 36.3, 16 / 27, 40.1, 38.3, 22 / 27, .339, .369, 21 / 27),
    "SigLIP2-so": (51.4, 45.3, 15 / 27, 44.0, 42.9, 24 / 27, .306, .329, 25 / 27),
    "SigLIP2-g-opt": (43.5, 38.8, 32 / 40, 42.1, 41.3, 34 / 40, .302, .324, 34 / 40),
    "DINOv2-L": (58.7, 58.2, 23 / 24, 47.3, 47.3, 24 / 24, .297, .308, 23 / 24),
    "DINOv2-g": (58.5, 58.5, 40 / 40, 48.7, 48.4, 37 / 40, .279, .290, 27 / 40),
    "PEcore G": (56.8, 42.8, 32 / 50, 41.5, 38.6, 44 / 50, .249, .309, 39 / 50),
    "PEspatial G": (61.5, 61.5, 50 / 50, 49.3, 48.9, 49 / 50, .262, .275, 46 / 50),
}
t13 = {}
for k, v in T13.items():
    t13[k] = {
        "DAVIS_best_minus_last": round(v[0] - v[1], 1), "ADE_best_minus_last": round(v[3] - v[4], 1),
        "NYU_last_minus_best": round(v[7] - v[6], 3),
        "relative_depth_best": [round(v[2], 2), round(v[5], 2), round(v[8], 2)],
    }
res["table13_best_vs_last"] = t13
res["table13_pe_spatial_vs_dinov2_g"] = {
    "DAVIS(last)": round(61.5 - 58.5, 1), "ADE(last)": round(48.9 - 48.4, 1),
    "NYU RMSE(last, 낮을수록 좋음)": round(0.275 - 0.290, 3),
    "NYU best: PEspatial G 0.262는 PEcore G 최적 0.249보다 나쁘다": True,
    "note": "마지막 층 기준으로 PEspatial G가 DINOv2-g를 DAVIS +3.0, ADE +0.5, NYU -0.015(RMSE)로 앞선다. 모두 단일 실행, 오차 미보고. "
            "ADE20k 검증 2,000장 mIoU의 +0.5와 NYU 654장 RMSE의 0.015는 구간이 없어 판단 불가.",
}
# 표 14와 표 24: 모델별로 에폭·학습률·drop path·층 수가 다르다.
T14 = {  # 모델: (LVIS box, mask, COCO box, mask)
    "OAI CLIP-L": (45.0, 41.9, 54.0, 47.5), "MetaCLIP-G": (45.1, 41.9, 53.2, 46.7), "SigLIP-so": (45.0, 41.9, 54.4, 47.6),
    "MAE-L": (46.1, 43.9, 55.6, 49.3), "EVA02-L": (49.3, 45.2, 54.9, 48.2), "SigLIP2-so": (49.3, 45.6, 56.0, 49.4),
    "SigLIP2-g-opt": (52.9, 48.5, 57.1, 50.2), "DINOv2-L": (46.7, 43.5, 55.7, 49.0), "DINOv2-g": (51.5, 47.3, 57.2, 50.0),
    "PEcore G": (51.9, 47.9, 57.0, 49.8), "PEspatial G": (54.2, 49.3, 57.8, 50.3),
}
T24_EPOCHS = {"PEcore G": 75, "PEspatial G": 36, "DINOv2-g": 36, "SigLIP2-g-opt": 75, "MetaCLIP-G": 75, "DINOv2-L": 100}
res["table14"] = {
    "PEspatial_minus_PEcore_G": {"LVIS_box": round(54.2 - 51.9, 1), "COCO_box": round(57.8 - 57.0, 1)},
    "PEspatial_minus_DINOv2_g": {"LVIS_box": round(54.2 - 51.5, 1), "COCO_box": round(57.8 - 57.2, 1)},
    "PEspatial_minus_SigLIP2_g": {"LVIS_box": round(54.2 - 52.9, 1), "COCO_box": round(57.8 - 57.1, 1)},
    "epochs_table24": T24_EPOCHS,
    "note": "PEcore G는 75 에폭, PEspatial G는 36 에폭으로 학습률이 같고(5e-5) 에폭만 다르다. 모델별 하이퍼파라미터를 따로 조정했고 "
            "각 칸은 한 번 실행이다. COCO box +0.6~0.8은 시드 분산 없이는 구분되지 않는다.",
}

# ------------------------------------------------------------------ G. 파라미터 수와 FLOPs 산술
d, mlp, nl = 1536, 8960, 50
attn_p = 4 * d * d + 4 * d  # qkv(3 d^2) + out(d^2) + 편향
mlp_p = 2 * d * mlp + mlp + d
ln_p = 2 * (2 * d)
ls_p = 0  # layerscale은 core에서 선택
layer_p = attn_p + mlp_p + ln_p
pos_p = 1024 * d  # 학습되는 절대 위치 임베딩 32x32
conv_p = 14 * 14 * 3 * d
pool_p = (3 * d * d + 3 * d) + (d * d + d) + (2 * d * mlp + mlp + d) + 2 * (2 * d) + d * 1280  # 어텐션 풀링 블록(대략) + 투영
tot50 = nl * layer_p + pos_p + conv_p + pool_p
tot47 = 47 * layer_p + pos_p + conv_p
res["params_vision_G"] = {
    "per_layer_M": round(layer_p / 1e6, 2), "total_50_layers_with_pool_B": round(tot50 / 1e9, 3),
    "paper_table17_B": 1.88, "PElang_47_layers_B": round(tot47 / 1e9, 3), "paper_PElang_B": 1.7,
    "dropped_3_layers_share_of_layer_compute": round(3 / 50, 3),
}
tok = {r: (r // 14) ** 2 for r in (224, 336, 448)}
res["tokens_per_image"] = tok
res["video_tokens_8_frames_448"] = 8 * tok[448]


def vit_flops_per_sample(tokens, layers=50):
    """순전파 FLOPs: 행렬곱 2*params + 어텐션 4*N*d(토큰당)."""
    per_tok = 2 * layer_p + 4 * tokens * d
    return layers * per_tok * tokens


text_p = 0.47e9
pre_low = (vit_flops_per_sample(7 * 7) + 2 * text_p * 72) * 3  # 98px 해상도 하한, 학습=순전파x3
pre_high = (vit_flops_per_sample(1024) + 2 * text_p * 72) * 3
pre_samples = 86e9
llm_p = 3.2e9  # Llama 3.2 3B(근사)
lang_samples = 70e6
tok_text = 256  # 가정: 샘플당 텍스트 토큰
lang_per = (vit_flops_per_sample(1024, 47) + 2 * llm_p * (1024 + tok_text)) * 3
res["flops_pretrain_vs_lang_align"] = {
    "pretrain_G_total_ZFLOP_if_all_98px": round(pre_low * pre_samples / 1e21, 2),
    "pretrain_G_total_ZFLOP_if_all_448px": round(pre_high * pre_samples / 1e21, 2),
    "lang_align_70M_ZFLOP": round(lang_per * lang_samples / 1e21, 3),
    "ratio_lang_over_pretrain_range": [round(lang_per * lang_samples / (pre_high * pre_samples), 4),
                                        round(lang_per * lang_samples / (pre_low * pre_samples), 4)],
    "assumptions": "학습 FLOPs=순전파 x 3, 텍스트 타워 0.47B x 72토큰, 정렬 때 이미지 1장 1,024토큰·텍스트 256토큰·LLM 3.2B 가정, 영상·타일 제외. "
                   "프리트레이닝의 해상도 일정(98~448 각 단계 비율)은 G에 대해 미공개라 상하한만 낸다.",
}
res["spatial_align_samples_over_pretrain"] = round(300e6 / 86e9, 4)

# ------------------------------------------------------------------ H. 표 5: 제로샷 분류 평균(코어 결과 일부)
T5 = {  # 모델: (Avg, val, v2, ObjectNet, Adversarial, Renditions, Sketch) -- 표 5의 6개 열 순서(IN Classes 열은 ObjectNet)
    "SigLIP-B/16": (69.9, 76.2, 69.5, 70.7, 45.1, 90.2, 67.9),
    "SigLIP2-B/16": (73.1, 78.2, 71.4, 73.6, 55.0, 91.7, 68.9),
    "PEcore B": (73.2, 78.4, 71.7, 71.9, 62.4, 88.7, 66.1),
    "SigLIP2-L/16": (83.3, 83.1, 77.4, 84.4, 84.3, 95.7, 75.5),
    "PEcore L": (83.9, 83.5, 77.9, 84.7, 89.0, 95.2, 73.4),
    "SigLIP2-g-opt": (86.2, 85.0, 79.8, 88.0, 90.5, 96.6, 77.4),
    "PEcore G image only": (86.0, 85.2, 80.2, 87.1, 91.2, 96.1, 76.1),
    "PEcore G": (86.6, 85.4, 80.2, 88.2, 92.6, 96.5, 76.5),
}
res["table5_avg_recompute"] = {k: {"printed": v[0], "recomputed": round(mean(v[1:]), 2)} for k, v in T5.items()}
res["table5_margins_vs_siglip2"] = {
    "B": round(T5["PEcore B"][0] - T5["SigLIP2-B/16"][0], 1),
    "L(336 대 384 px)": round(T5["PEcore L"][0] - T5["SigLIP2-L/16"][0], 1),
    "G": round(T5["PEcore G"][0] - T5["SigLIP2-g-opt"][0], 1),
    "G_imagenet_val": round(T5["PEcore G"][1] - T5["SigLIP2-g-opt"][1], 1),
    "unpaired_se_imagenet_val_pt": round(math.sqrt(2 * 0.85 * 0.15 / 50000) * 100, 2),
    "note": "평균 격차 +0.1(B), +0.6(L), +0.4(G). ImageNet val +0.4는 비짝지음 SE 0.23%p의 약 1.7배.",
}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("wrote", OUT)
print(json.dumps({k: res[k] for k in ("table10_avg_recompute", "table9_avg_recompute", "fig9_summary", "params_vision_G",
                                       "flops_pretrain_vs_lang_align", "expected_max_of_K_iid_normals_in_se_units")},
                 ensure_ascii=False, indent=1))
