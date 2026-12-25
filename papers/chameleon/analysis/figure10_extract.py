"""논문 그림 10(p.13, 절대 평가의 질문별 평가자 일치)과 그림 9a(p.12, 과제 충족률 막대)의 막대를 PDF 벡터에서 읽는다.

그림 10: 질문별 일치 비율.

세 막대(All, Two, None)의 길이 합은 모든 질문에서 같다(245.98pt). 그래서 비율로 환산하면 눈금 보정이 필요 없다.
(합이 3144 = 1048 프롬프트 × 3 모델이라는 해석은 눈금 글자가 회전돼 있어 가정이다. 비율에는 영향 없음.)
실행: python3 -I figure10_extract.py     필요: paper/paper.pdf, PyMuPDF
"""
import json
from pathlib import Path

import fitz

fitz.TOOLS.mupdf_display_errors(False)
HERE = Path(__file__).resolve().parent
p = fitz.open(HERE.parent / "paper" / "paper.pdf")[12]
QUESTIONS = ["Containing images", "Image quality", "Image relevance", "Language quality", "Objectionable content", "Relevance", "Task fulfillment", "Accuracy"]
COL = {(0.09, 0.43, 0.61): "all", (0.76, 0.53, 0.13): "two", (0.08, 0.54, 0.42): "none"}
bars = []
for d in p.get_drawings():
    r, f = d["rect"], d.get("fill")
    if f and 375 < r.y0 < 570 and r.height > 5 and r.x0 > 200 and r.x0 < 221:
        c = tuple(round(v, 2) for v in f)
        if c in COL:
            bars.append((r.y0, COL[c], r.x1 - r.x0))
out = {}
for i, q in enumerate(QUESTIONS):
    y0 = 383.0 + 24 * i
    g = {"all": 0.0, "two": 0.0, "none": 0.0}
    for y, k, w in bars:
        if y0 - 1 <= y <= y0 + 14:
            g[k] = w
    tot = sum(g.values())
    out[q] = {"len_pt": {k: round(v, 2) for k, v in g.items()}, "total_pt": round(tot, 2), "share_%": {k: round(100 * v / tot, 1) for k, v in g.items()}}
    print(q, out[q]["total_pt"], out[q]["share_%"])

# 그림 9a: y 눈금(0, 10, ..., 70%)의 글자 높이로 보정한 막대 높이
p9 = fitz.open(HERE.parent / "paper" / "paper.pdf")[11]
tick = {}
for w in p9.get_text("words"):
    if w[4] in ("0", "10", "20", "30", "40", "50", "60", "70") and w[0] < 250 and 60 < w[1] < 260:
        tick[int(w[4])] = (w[1] + w[3]) / 2
pt_per_pct = (tick[0] - tick[70]) / 70
MODELS = ["Chameleon", "Gemini+", "GPT-4V+", "Gemini", "GPT-4V"]
COL9 = {(0.09, 0.43, 0.61): 0, (0.76, 0.53, 0.13): 1, (0.08, 0.54, 0.42): 2, (0.73, 0.38, 0.1): 3, (0.76, 0.51, 0.71): 4}
f9 = {"Fulfills": {}, "Partially fulfills": {}, "Does not fulfill": {}}
for d in p9.get_drawings():
    r, f = d["rect"], d.get("fill")
    if f and 5 < r.width < 30 and r.height > 1 and 50 < r.y1 < 250 and r.x0 < 260 and abs(r.y1 - tick[0]) < 0.1:
        c = tuple(round(v, 2) for v in f)
        if c in COL9:
            grp = "Fulfills" if r.x0 < 160 else ("Partially fulfills" if r.x0 < 225 else "Does not fulfill")
            f9[grp][MODELS[COL9[c]]] = round((tick[0] - r.y0) / pt_per_pct, 2)
out["_fig9a_bar_heights_%"] = f9
print("fig9a", f9)
(HERE / "figure10_results.json").write_text(json.dumps(out, indent=1))
