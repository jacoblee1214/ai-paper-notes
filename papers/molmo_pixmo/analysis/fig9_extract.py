"""논문 그림 9(cap F1 대 11-avg 산점도)의 점 22개를 PDF 벡터 도형에서 읽어 상관을 다시 계산한다.

실행: OMP_NUM_THREADS=1 python3 -I analysis/fig9_extract.py  -> analysis/fig9_points.json
필요: pymupdf, numpy, scipy. paper/paper.pdf(원문 v2)가 있어야 한다.
눈금 글자(46…54, 62…78)의 위치로 좌표를 보정하고, 파란 원(반지름 약 1.45pt) 22개를 점으로 읽는다. 검은 점 하나는 평균 표시.
"""
import json
import math
import os
import re

import numpy as np
import pymupdf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
doc = pymupdf.open(os.path.join(HERE, "..", "paper", "paper.pdf"))
page = next(p for p in doc if "Figure 9. Relationship between cap" in p.get_text() or "Figure 9." in p.get_text() and "Pearson" in p.get_text())

words = page.get_text("words")
xt, yt = [], []
for w in words:
    if re.fullmatch(r"\d\d", w[4]):
        v = int(w[4])
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if 46 <= v <= 54 and 330 < cy < 345 and v % 2 == 0:
            xt.append((v, cx))
        if 62 <= v <= 78 and cx < 70 and 230 < cy < 340 and v % 2 == 0:
            yt.append((v, cy))
xt.sort(); yt.sort()
ax, bx = np.polyfit([a for a, _ in xt], [b for _, b in xt], 1)
ay, by = np.polyfit([a for a, _ in yt], [b for _, b in yt], 1)

pts = []
mean_marker = None
for d in page.get_drawings():
    r = d["rect"]
    if d.get("fill") is None or not (1.5 < r.width < 8 and r.height < 8):
        continue
    cx, cy = r.x0 + r.width / 2, r.y0 + r.height / 2
    x = (cx - bx) / ax
    y = (cy - by) / ay
    if d["fill"] == (0.0, 0.0, 0.0):
        mean_marker = (round(x, 2), round(y, 2))
    elif d["fill"][2] > 0.6 and d["fill"][0] < 0.3:
        pts.append((round(x, 2), round(y, 2)))
a = np.array(pts)
r, p = stats.pearsonr(a[:, 0], a[:, 1])
res = {"calibration": {"x_px_per_unit": round(ax, 3), "y_px_per_unit": round(ay, 3)},
       "n_points": len(pts), "points_capF1_11avg": pts, "black_marker": mean_marker,
       "pearson": round(float(r), 3), "p": float(p),
       "spearman": round(float(stats.spearmanr(a[:, 0], a[:, 1])[0]), 3),
       "fisher_ci95": [round(math.tanh(np.arctanh(r) - 1.96 / math.sqrt(len(pts) - 3)), 3),
                       round(math.tanh(np.arctanh(r) + 1.96 / math.sqrt(len(pts) - 3)), 3)]}
# 가장 낮은 점(단일 crop) 영향
order = np.argsort(a[:, 1])
res["lowest_points"] = [pts[i] for i in order[:3]]
b = np.delete(a, order[0], axis=0)
r2, _ = stats.pearsonr(b[:, 0], b[:, 1])
res["pearson_without_lowest"] = round(float(r2), 3)
res["spearman_without_lowest"] = round(float(stats.spearmanr(b[:, 0], b[:, 1])[0]), 3)
res["fisher_ci95_without_lowest"] = [round(math.tanh(np.arctanh(r2) - 1.96 / math.sqrt(len(b) - 3)), 3),
                                     round(math.tanh(np.arctanh(r2) + 1.96 / math.sqrt(len(b) - 3)), 3)]
c = np.delete(a, order[:3], axis=0)
r3, _ = stats.pearsonr(c[:, 0], c[:, 1])
res["pearson_without_lowest3"] = round(float(r3), 3)
rng = np.random.default_rng(0)
bs = []
for _ in range(5000):
    s = a[rng.integers(0, len(a), len(a))]
    if np.std(s[:, 0]) and np.std(s[:, 1]):
        bs.append(np.corrcoef(s.T)[0, 1])
res["bootstrap_ci95"] = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
loo = [np.corrcoef(np.delete(a, i, axis=0).T)[0, 1] for i in range(len(a))]
res["leave_one_out_range"] = [round(float(min(loo)), 3), round(float(max(loo)), 3)]
sl, ic = np.polyfit(a[:, 0], a[:, 1], 1)
res["fit"] = {"slope": round(float(sl), 3), "intercept": round(float(ic), 2)}
res["fit_without_lowest"] = {"slope": round(float(np.polyfit(b[:, 0], b[:, 1], 1)[0]), 3)}
with open(os.path.join(HERE, "fig9_points.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "points_capF1_11avg"}, ensure_ascii=False, indent=1))
print(sorted(pts))
