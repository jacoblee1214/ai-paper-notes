"""원문 그림 4(벡터, 7쪽)에서 AdamW·SGD 희소성 점을 읽어 fig4_points.json으로 저장한다.
의존: pymupdf, numpy. 실행: python analysis/digitize_fig4.py (rlvr_sgd/ 안에서). 패널 둘: Qwen3-8B(왼쪽), Qwen3-1.7B(오른쪽), 수학 GRPO.
y 눈금 88..100(눈금 글자 위치로 선형 맞춤), x 눈금 50..250.
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
p = doc[6]
words = p.get_text("words")
ds = p.get_drawings()
out = {}
for name, xmin, xmax in (("qwen3_8b", 60, 175), ("qwen3_1.7b", 176, 300)):
    yl = sorted((float(w[4]), (w[1] + w[3]) / 2) for w in words if w[4] in {"88", "90", "92", "94", "96", "98", "100"} and xmin <= w[0] < xmax and w[1] < 200)
    xl = sorted((float(w[4]), (w[0] + w[2]) / 2) for w in words if w[4] in {"50", "100", "150", "200", "250"} and xmin <= w[0] < xmax and w[1] > 180 and w[1] < 190)
    # y는 눈금 글자 중심이 눈금선과 어긋나므로 수평 격자선(회색)으로 맞춘다: 위에서 아래로 100, 98, ..., 88
    hl = sorted(
        {round(d["items"][0][1].y, 2) for d in ds if d["type"] == "s" and tuple(round(v, 2) for v in (d["color"] or ())) == (0.69, 0.69, 0.69)
         and abs(d["items"][0][1].y - d["items"][0][2].y) < 0.01 and xmin <= d["items"][0][1].x < xmax and abs(d["items"][0][2].x - d["items"][0][1].x) > 20})
    assert len(hl) == 7, hl
    ay = np.polyfit(hl, [100, 98, 96, 94, 92, 90, 88], 1)
    ax = np.polyfit([c for v, c in xl], [v for v, c in xl], 1)
    for key, col in (("adamw", (0.1, 0.23, 0.36)), ("sgd", (0.53, 0.81, 0.92))):
        pts = []
        for d in ds:
            c = tuple(round(v, 2) for v in (d["color"] or ()))
            if d["type"] == "fs" and c == col and len(d["items"]) == 8:
                r = d["rect"]
                cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                if xmin <= cx < xmax and abs(np.polyval(ax, cx) - 50 * round(np.polyval(ax, cx) / 50)) < 0.6:
                    pts.append([round(float(np.polyval(ax, cx)), 0), round(float(np.polyval(ay, cy)), 2)])
        out[f"{name}_{key}"] = sorted(pts)
json.dump(out, open(ROOT / "analysis" / "fig4_points.json", "w"), ensure_ascii=False)
for k, v in out.items():
    print(k, v)
