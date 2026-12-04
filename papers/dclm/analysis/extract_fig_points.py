"""논문 PDF의 벡터 그림에서 그림 3(규모 간 상관)과 그림 9(사람 판단 AUC 대 점수)의 점을 읽는다.

실행: python3 -I extract_fig_points.py ../paper/paper.pdf fig_points.json
읽는 방법: PyMuPDF get_drawings()로 마커 도형을 모으고, 축 눈금 글자 위치(단어 상자의 중심)로 선형 보정한다.
그림 3은 모든 점의 위치가 공개 평가 DB의 CORE와 소수 둘째 자리까지 같아(03 §6) 읽기 방법이 맞음을 확인했다.
"""
import json
import sys

import pymupdf

pdf, out = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
R = {}

# ---- 그림 3 (쪽 5, 0-기반 4)
pg = doc[4]
fr = pymupdf.Rect(336.059, 292.083, 497.225, 392.774)   # 축 안쪽 흰 사각형: x 10..40, y 30..44
X = lambda x: 10 + (x - fr.x0) / (fr.x1 - fr.x0) * 30
Y = lambda y: 30 + (fr.y1 - y) / (fr.y1 - fr.y0) * 14
pts = []
for d in pg.get_drawings():
    r = d["rect"]
    if fr.contains(r) and r.width < 12 and r.height < 12:
        col = d.get("fill") or d.get("color")
        pts.append(dict(color=tuple(round(c, 2) for c in col), shape="diamond_open" if d["items"][0][0] == "qu" else ("square" if d["items"][0][0] == "re" else "other"),
                        x=round(X((r.x0 + r.x1) / 2), 2), y7b=round(Y((r.y0 + r.y1) / 2), 2)))
scale_of = {(0.12, 0.47, 0.71): "400M-1x", (1.0, 0.5, 0.05): "1B-1x", (0.17, 0.63, 0.17): "3B-1x"}
R["fig3"] = [dict(scale=scale_of[p["color"]], shape=p["shape"], x=p["x"], y7b=p["y7b"]) for p in pts]

# ---- 그림 9 (쪽 66, 0-기반 65): 패널 6개
pg = doc[65]
panels = {"a": (130.4, 95.9, 233.1, 179.5), "b": (263.9, 95.9, 366.6, 179.5), "c": (397.4, 95.9, 500.0, 179.5),
          "d": (130.4, 212.9, 233.1, 296.4), "e": (263.9, 212.9, 366.6, 296.4), "f": (397.4, 212.9, 500.0, 296.4)}
words = pg.get_text("words")
draws = pg.get_drawings()
kind = {(0.87, 0.52, 0.32): "FastText", (0.3, 0.45, 0.69): "AskLLM", (0.33, 0.66, 0.41): "Top-k", (0.77, 0.31, 0.32): "Perplexity"}
R["fig9"] = {}
for name, (x0, y0, x1, y1) in panels.items():
    fr9 = pymupdf.Rect(x0, y0, x1, y1)
    xt = [((w[0] + w[2]) / 2, float(w[4])) for w in words if y1 - 1 < w[1] < y1 + 14 and x0 - 8 < (w[0] + w[2]) / 2 < x1 + 8 and w[4].replace(".", "").isdigit()]
    yt = [((w[1] + w[3]) / 2, float(w[4])) for w in words if x0 - 26 < w[2] < x0 + 1 and y0 - 6 < (w[1] + w[3]) / 2 < y1 + 6 and w[4].replace(".", "").isdigit()]
    xt.sort(); yt.sort()
    (xa, va), (xb, vb) = xt[0], xt[-1]
    (ya, wa), (yb, wb) = yt[0], yt[-1]
    fx = lambda x: va + (x - xa) / (xb - xa) * (vb - va)
    fy = lambda y: wa + (y - ya) / (yb - ya) * (wb - wa)
    ms = []
    for d in draws:
        r = d["rect"]
        col = d.get("fill") or d.get("color")
        if col is None: continue
        c = tuple(round(v, 2) for v in col)
        if c in kind and fr9.contains(r) and r.width < 6:
            ms.append(dict(kind=kind[c], x=round(fx((r.x0 + r.x1) / 2), 4), y=round(fy((r.y0 + r.y1) / 2), 3)))
    R["fig9"][name] = dict(x_ticks=xt, y_ticks=yt, points=ms)
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print("fig3 points", len(R["fig3"]), "fig9 panels", {k: len(v["points"]) for k, v in R["fig9"].items()})
