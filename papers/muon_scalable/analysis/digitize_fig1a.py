"""그림 1(a)의 별 표시 10개를 원문 PDF의 벡터 도형에서 읽어 (FLOPs, 손실)로 바꾸고,
표 3 적합식과 비교한다. 의존: pymupdf, numpy. 실행: python3 analysis/digitize_fig1a.py
x축은 로그(격자선 10^-1=95.21pt, 10^0=185.24pt), y축도 로그라서 눈금 글자 9개의 중심으로 선형 적합한다.
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
p = doc[0]

# y 눈금: 글자 중심과 값(로그 눈금이라 ln L에 선형)
ticks = {}
for w in p.get_text("words"):
    x0, y0, x1, y1, t = w[:5]
    if 60 <= x0 <= 100 and 440 <= y0 <= 600 and t in {"2.2", "2.3", "2.4", "2.5", "2.6", "2.7", "2.8", "2.9", "3.0"}:
        ticks[float(t)] = (y0 + y1) / 2
vals = np.array(sorted(ticks))
ys = np.array([ticks[v] for v in vals])
B, A = np.polyfit(np.log(vals), ys, 1)
resid = ys - (A + B * np.log(vals))
print("y 눈금 적합 잔차(pt):", np.round(resid, 2), "  1pt =", round(1 / abs(B) * 1, 5), "(ln L)")

def y_to_loss(y):
    return float(np.exp((y - A) / B))

X10m1, X1 = 95.21, 185.24
def x_to_flops(x):
    return float(10 ** (-1 + (x - X10m1) / (X1 - X10m1)))

pts = {"Muon": [], "AdamW": []}
for d in p.get_drawings():
    r = d["rect"]
    if d["type"] == "fs" and 60 <= r.x0 <= 260 and 440 <= r.y0 <= 600 and len(d["items"]) == 10:
        col = d["fill"]
        name = "Muon" if col[2] > col[0] else "AdamW"
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        pts[name].append((x_to_flops(cx), y_to_loss(cy)))
for k in pts:
    pts[k].sort()
    print(k, [(round(c, 3), round(l, 3)) for c, l in pts[k]])
(ROOT / "analysis" / "fig1a_points.json").write_text(json.dumps(pts, indent=1))
