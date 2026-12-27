"""논문 그림 2(원문 5쪽, 벡터)의 점을 PDF 도형에서 읽어 analysis/fig2_reads.json으로 저장한다.

x축은 세로 격자선(10, 100, 1000의 위치)으로, y축은 가로 격자선으로 보정한다. 모든 패널에서 로그 1 간격이 같은지 확인한다.
위 줄: 손실(선형 눈금 3.25-4.25), 아래 줄: 열화 δ_PTQ(로그 눈금 1e-3..1e-1). 점의 색으로 계열(INT3-6, No PTQ)을 구분한다.
실행(논문 폴더에서): PYTHONDONTWRITEBYTECODE=1 python3 analysis/read_fig2.py   (pymupdf)
"""
import collections
import json
import math
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
page = doc[4]
dr = page.get_drawings()

panels = sorted(
    [x["rect"] for x in dr if abs(x["rect"].width - 98.1) < 0.3 and abs(x["rect"].height - 90.9) < 0.3 and x.get("fill") is not None],
    key=lambda r: (round(r.y0), r.x0),
)
top, bot = panels[:4], panels[4:]
# y 보정(격자선): 위 줄 3.25..4.25는 y 171.81..96.68, 아래 줄 1e-3..1e-1는 y 263.25..212.78
Y_TOP = (171.81, 3.25, 96.68, 4.25)
Y_BOT = (263.25, -3.0, 212.78, -1.0)
# x 보정: 큰 세로 격자선(높이 90.9) 위치와 값(log10 D/N)
GRID = {0: [(141.62, 2.0), (200.86, 3.0)], 1: [(284.4, 2.0)], 2: [(340.26, 1.0), (399.5, 2.0)], 3: [(486.53, 1.0)]}
DECADE = 399.5 - 340.26
assert abs((200.86 - 141.62) - DECADE) < 0.1
NOMINAL_N = [30e6, 60e6, 110e6, 220e6]

dots = []
for x in dr:
    r = x["rect"]
    if abs(r.width - 3.3) < 0.2 and abs(r.height - 3.3) < 0.2 and x.get("fill") is not None:
        dots.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, tuple(round(c, 2) for c in x["fill"])))

colors = collections.Counter(d[2] for d in dots)
print("marker colors:", colors)

# 계열 색: 범례(오른쪽 위 패널의 점)를 뺀 데이터 점의 색. 가장 밝은 파랑이 INT6, 가장 어두운 파랑이 INT3, 회색이 No PTQ
series_by_color = {(0.72, 0.83, 0.92): "INT6", (0.38, 0.65, 0.82): "INT5", (0.11, 0.42, 0.7): "INT4", (0.03, 0.19, 0.42): "INT3", (0.5, 0.5, 0.5): "NoPTQ"}
dots = [d for d in dots if not (d[0] > 500 and 84 < d[1] < 142) and not (abs(d[0] - 492.0) < 1.5 and 84 < d[1] < 142)]
print("data dots:", collections.Counter(series_by_color.get(d[2]) for d in dots))


def locate(x, y):
    for row, plist in (("top", top), ("bot", bot)):
        for i, r in enumerate(plist):
            if r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1:
                return row, i
    return None, None


out = {}
for x, y, col in dots:
    row, i = locate(x, y)
    if row is None or col not in series_by_color:
        continue
    gx, gv = GRID[i][0]
    logdn = gv + (x - gx) / DECADE
    if row == "top":
        y0, v0, y1, v1 = Y_TOP
        val = v0 + (y - y0) * (v1 - v0) / (y1 - y0)
    else:
        y0, v0, y1, v1 = Y_BOT
        val = 10 ** (v0 + (y - y0) * (v1 - v0) / (y1 - y0))
    out.setdefault(f"N={int(NOMINAL_N[i]/1e6)}M", {}).setdefault(series_by_color[col], {}).setdefault(row, []).append((round(10 ** logdn, 3), float(f"{val:.5g}")))

for n in out:
    for s in out[n]:
        for row in out[n][s]:
            out[n][s][row].sort()
(ROOT / "analysis" / "fig2_reads.json").write_text(json.dumps(out, indent=1))
for n, v in out.items():
    print(n, {s: (len(r.get("top", [])), len(r.get("bot", []))) for s, r in v.items()})
    first = v["INT3"]["top"] if "INT3" in v else None
    print("  D/N:", [t[0] for t in (v.get("NoPTQ", {}).get("top") or first)])
