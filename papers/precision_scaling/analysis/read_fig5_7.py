"""논문 그림 5(원문 8쪽)와 그림 7 왼쪽(원문 11쪽)의 (실제, 예측) 산점도를 PDF 벡터 점에서 읽어, 제목의 MSE·R^2와 점 수를 다시 계산한다.
그림 5: 세 패널(Pw 한계 스윕, 결합 적합, 한계 적합의 곱), 선형 눈금. 그림 7 왼쪽: 로그-로그, 열화 delta_PTQ.
(실제, 예측)만 있고 (N, D, P)는 없어서 식을 다시 적합할 수 없다. 점 수와 제목 통계의 일치만 시험한다.
실행(논문 폴더에서): OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 analysis/read_fig5_7.py   (pymupdf, numpy)
결과: analysis/fig5_7_reads.json
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
OUT = {}


def dots(page, fill=(0.12, 0.47, 0.71)):
    res = []
    for x in page.get_drawings():
        r = x["rect"]
        if x.get("fill") is not None and 1.0 < r.width < 1.6 and abs(r.width - r.height) < 0.05 and tuple(round(c, 2) for c in x["fill"]) == fill:
            res.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return res


def tick_pos(page, horizontal, wlen, lo, hi, xlo, xhi, tol=0.05):
    out = []
    for x in page.get_drawings():
        r = x["rect"]
        if horizontal and abs(r.width - wlen) < tol and r.height < 0.01 and lo < r.y0 < hi and xlo < r.x0 < xhi:
            out.append(round(r.y0, 2))
        if not horizontal and abs(r.height - wlen) < tol and r.width < 0.01 and lo < r.y0 < hi and xlo < r.x0 < xhi:
            out.append(round(r.x0, 2))
    return sorted(out)


def lin(p0, v0, p1, v1): return lambda p: v0 + (p - p0) * (v1 - v0) / (p1 - p0)


# ---- 그림 5 (page index 7)
pg = doc[7]
D = dots(pg)
PX = [(90.4, 235.7), (241.8, 387.1), (393.2, 538.5)]
XT = {0: [95.66, 220.66, 3.2, 4.4], 1: [247.15, 381.84, 3.2, 4.6], 2: [398.54, 533.22, 3.2, 4.6]}
fy = lin(157.48, 3.0, 92.07, 5.0)
TITLE = [(0.0028, 0.9655), (0.0086, 0.9006), (0.0089, 0.8973)]
names = ["Pw marginal sweep", "joint fit", "combined marginals"]
for i, (x0, x1) in enumerate(PX):
    fx = lin(XT[i][0], XT[i][2], XT[i][1], XT[i][3])
    pts = np.array([(fx(x), fy(y)) for x, y in D if x0 <= x <= x1 and 89 <= y <= 167])
    act, pred = pts[:, 0], pts[:, 1]
    res = pred - act
    OUT[f"fig5_{names[i]}"] = {
        "points": len(pts), "MSE": float((res ** 2).mean()), "R2_1-SSE/SST_actual": float(1 - (res ** 2).sum() / ((act - act.mean()) ** 2).sum()),
        "R2_1-SSE/SST_pred": float(1 - (res ** 2).sum() / ((pred - pred.mean()) ** 2).sum()), "title": {"MSE": TITLE[i][0], "R2": TITLE[i][1]},
        "outliers_abs_err>0.3": int((np.abs(res) > 0.3).sum()), "MSE_without_outliers": float((res[np.abs(res) <= 0.3] ** 2).mean()),
        "actual_range": [float(act.min()), float(act.max())], "scatter": [[round(a, 4), round(b, 4)] for a, b in pts]}

# ---- 그림 7 왼쪽 (page index 10), 로그-로그
pg = doc[10]
D7 = [(x, y) for x, y in dots(pg) if 95.9 <= x <= 227.3 and 96.8 <= y <= 209.8]
yt = tick_pos(pg, True, 0.63, 100, 210, 94, 96, 0.05)   # 8개 주 눈금 1e0..1e-7
xt = tick_pos(pg, False, 0.63, 209, 211, 95, 230, 0.05)
OUT["fig7_ticks"] = {"y": yt, "x": xt}
assert len(yt) == 8, yt
fyl = lin(yt[0], 0.0, yt[-1], -7.0)
fxl = lin(xt[0], -6.0, xt[-1], 0.0)
pts = np.array([(10 ** fxl(x), 10 ** fyl(y)) for x, y in D7])
act, pred = pts[:, 0], pts[:, 1]
res = pred - act
la, lp = np.log(act), np.log(pred)
OUT["fig7_left_delta_PTQ"] = {
    "points": len(pts), "title": {"MSE": 0.0506, "R2": 0.9041},
    "MSE_linear": float((res ** 2).mean()), "R2_linear_1-SSE/SST_actual": float(1 - (res ** 2).sum() / ((act - act.mean()) ** 2).sum()),
    "MSE_log": float(((lp - la) ** 2).mean()), "R2_log": float(1 - ((lp - la) ** 2).sum() / ((la - la.mean()) ** 2).sum()),
    "actual_range": [float(act.min()), float(act.max())], "text_claims_points": "over 1000 data points (465 runs)"}
(ROOT / "analysis" / "fig5_7_reads.json").write_text(json.dumps(OUT, indent=1))
for k, v in OUT.items():
    if k.startswith("fig5") or k.startswith("fig7_left"):
        print(k, {kk: vv for kk, vv in v.items() if kk != "scatter"})
