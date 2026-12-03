"""그림 1(위: 학습률-손실 곡선 8개 크기 x 2조건, 아래: LR sensitivity)을 원문 PDF의 벡터 도형에서 읽는다.
의존: pymupdf, numpy. 실행: python3 -I analysis/digitize_fig1.py
눈금선(회색 선)의 위치로 축을 보정한다. 점 위치의 읽기 오차는 1pt 미만(손실 0.01 이하, 로그 LR 0.03 decade 이하).
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
p = pymupdf.open(ROOT / "paper" / "paper.pdf")[0]

# 위 패널 보정: x = log10 LR (1e-4 -> 349.23, 1e0 -> 527.99), y = 손실 (2.50 -> 459.35, 4.25 -> 264.58)
def top_x(x): return -4 + (x - 349.23) / (527.99 - 349.23) * 4
def top_y(y): return 2.50 + (459.35 - y) / (459.35 - 264.58) * 1.75
# 아래 패널: x = log10 N (1e7 -> 351.51, 1e9 -> 521.27), y = log10 LR sensitivity (1e-2 -> 534.87, 1e0 -> 492.82)
def bot_x(x): return 7 + (x - 351.51) / (521.27 - 351.51) * 2
def bot_y(y): return -2 + (534.87 - y) / (534.87 - 492.82) * 2

BLUE = (0.12, 0.47, 0.71)
def is_blue(c): return c is not None and abs(c[0] - 0.1216) < 0.01 and abs(c[2] - 0.71) < 0.01
def is_orange(c): return c is not None and abs(c[0] - 1.0) < 0.01 and abs(c[1] - 0.498) < 0.01

curves = {"qk_true": [], "qk_false": []}
for d in p.get_drawings():
    c = d["color"]
    r = d["rect"]
    if d["type"] != "s" or abs((d.get("width") or 0) - 0.6407) > 0.01 or not (is_blue(c) or is_orange(c)):
        continue
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            if not pts:
                pts.append(it[1])
            pts.append(it[2])
    if r.y0 < 440 and r.x0 > 340:  # 위 패널
        key = "qk_true" if is_blue(c) else "qk_false"
        curves[key].append([(top_x(q.x), top_y(q.y)) for q in pts])

out = {"top": {}, "bottom_markers": {"qk_true": [], "qk_false": []}}
for k, v in curves.items():
    out["top"][k] = [[(round(x, 3), round(y, 3)) for x, y in cv] for cv in v]
    print(k, "곡선 수", len(v), "점 수", [len(cv) for cv in v])

# 아래 패널 표식(채운 도형)과 선
for d in p.get_drawings():
    c = d["color"]; r = d["rect"]
    if r.y0 > 470 and r.x0 > 340 and r.y1 < 540 and (is_blue(c) or is_orange(c)) and d["type"] in ("fs", "s"):
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if d["type"] == "fs" and r.width < 8:
            key = "qk_true" if is_blue(c) else "qk_false"
            out["bottom_markers"][key].append((round(bot_x(cx), 3), round(bot_y(cy), 3)))
for k in out["bottom_markers"]:
    out["bottom_markers"][k].sort()
    print("아래 패널", k, len(out["bottom_markers"][k]), [(round(10 ** a / 1e6, 1), round(10 ** b, 4)) for a, b in out["bottom_markers"][k]])
(ROOT / "analysis" / "fig1_points.json").write_text(json.dumps(out, indent=1))
