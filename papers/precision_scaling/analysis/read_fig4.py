"""논문 그림 4(원문 7쪽, 벡터)의 점과 적합 곡선을 PDF 도형에서 읽어 analysis/fig4_reads.json으로 저장한다.
세 패널(D = 3.3B, 13.1B, 26.2B 토큰)에 Pw = 3..8비트의 최종 검증 손실 점(모델 크기별 색)과 논문이 "식 3의 단일 매개변수 적합의 예측"이라고 한 곡선(100점 폴리라인)이 있다.
x축은 눈금 위치(Pw = 3..8), y축은 가로 눈금(3.2..4.2, 0.2 간격)으로 보정한다.
실행(논문 폴더에서): PYTHONDONTWRITEBYTECODE=1 python3 analysis/read_fig4.py   (pymupdf)
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
page = doc[6]
dr = page.get_drawings()

panels = sorted([x["rect"] for x in dr if abs(x["rect"].width - 128.6) < 0.3 and abs(x["rect"].height - 60.4) < 0.3], key=lambda r: r.x0)
assert len(panels) == 3
# y 보정: 가로 눈금 y 위치(첫 패널 왼쪽 눈금 6개) 값 4.2, 4.0, ..., 3.2
yt = sorted(round(x["rect"].y0, 2) for x in dr if abs(x["rect"].width - 0.6) < 0.05 and x["rect"].height < 0.01 and 91 < x["rect"].x0 < 92 and 290 < x["rect"].y0 < 346)
assert len(yt) == 6, yt
Y0, V0, Y1, V1 = yt[0], 4.2, yt[-1], 3.2
# x 보정: 패널별 세로 눈금(Pw = 3 .. 8)
xt = {}
for i, r in enumerate(panels):
    xs = sorted(round(x["rect"].x0, 2) for x in dr if abs(x["rect"].height - 0.6) < 0.05 and x["rect"].width < 0.01
                and 346 < x["rect"].y0 < 347 and r.x0 - 1 < x["rect"].x0 < r.x1 + 1)
    assert len(xs) == 6, (i, xs)
    xt[i] = xs
SERIES = {(0.72, 0.83, 0.92): "30M", (0.38, 0.65, 0.82): "60M", (0.11, 0.42, 0.7): "110M", (0.03, 0.19, 0.42): "220M"}
TOK = ["3.3B", "13.1B", "26.2B"]


def val_y(y): return V0 + (y - Y0) * (V1 - V0) / (Y1 - Y0)
def val_x(i, x): return 3 + (x - xt[i][0]) / (xt[i][-1] - xt[i][0]) * 5


def panel_of(x, y):
    for i, r in enumerate(panels):
        if r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1:
            return i
    return None


out = {t: {} for t in TOK}
for x in dr:
    r = x["rect"]
    col = x.get("color")
    key = tuple(round(c, 2) for c in (x.get("fill") or col or ()))
    if key not in SERIES:
        continue
    if abs(r.width - 1.2) < 0.1 and abs(r.height - 1.2) < 0.1 and x.get("fill") is not None:
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        i = panel_of(cx, cy)
        if i is None:
            continue  # 범례 점
        out[TOK[i]].setdefault(SERIES[key], {"points": [], "curve": []})["points"].append((round(val_x(i, cx), 3), round(val_y(cy), 4)))
    elif x.get("fill") is None and len(x["items"]) == 99:
        pts = [x["items"][0][1]] + [it[2] for it in x["items"]]
        i = panel_of((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        out[TOK[i]].setdefault(SERIES[key], {"points": [], "curve": []})["curve"] = [(round(val_x(i, p.x), 3), round(val_y(p.y), 4)) for p in pts]
for t in out:
    for s in out[t]:
        out[t][s]["points"].sort()
(ROOT / "analysis" / "fig4_reads.json").write_text(json.dumps(out, indent=1))
for t, v in out.items():
    print(t, {s: (len(d["points"]), len(d["curve"])) for s, d in v.items()})
