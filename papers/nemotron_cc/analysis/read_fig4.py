"""Anthology PDF 14쪽(0-based 13) 그림 4의 벡터 선에서 버킷별 평균 정확도를 읽어 analysis/fig4_reads.json에 쓴다(그림에서 읽은 값).

y축 눈금 글자(47.8–48.8)의 세로 중심으로 눈금을 보간하고, 선의 꼭짓점 좌표를 값으로 바꾼다. 오차는 약 ±0.02.
실행: python3 analysis/read_fig4.py   (pymupdf)
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
page = pymupdf.open(ROOT / "paper" / "anthology.pdf")[13]
box = pymupdf.Rect(60, 320, 270, 480)

ticks = []  # (값, 세로 중심)
for w in page.get_text("words"):
    r = pymupdf.Rect(w[:4])
    if box.intersects(r) and r.x1 < 108:
        try:
            ticks.append((float(w[4]), (r.y0 + r.y1) / 2))
        except ValueError:
            pass
ticks.sort()
(v0, y0), (v1, y1) = ticks[0], ticks[-1]
slope = (v1 - v0) / (y1 - y0)

pts = []
for dr in page.get_drawings():
    if dr.get("fill") is None and dr["rect"].intersects(box):
        xs = []
        for it in dr["items"]:
            if it[0] == "l":
                xs += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
        if len(xs) >= 10:
            pts = sorted(set((round(x, 2), round(y, 2)) for x, y in xs))
vals = {str(12 + i): round(v0 + (y - y0) * slope, 2) for i, (x, y) in enumerate(pts)}
out = {"source": "Anthology PDF 14쪽(2472쪽) 그림 4의 벡터 선(analysis/read_fig4.py). y축 눈금 글자 중심에서 보간한 값(그림에서 읽은 값, 오차 약 ±0.02)",
       "bucket_avg_acc": vals}
(ROOT / "analysis" / "fig4_reads.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(out)
