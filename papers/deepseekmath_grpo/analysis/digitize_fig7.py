"""원문 PDF(arXiv v3) 쪽 21 그림 7의 벡터 곡선에서 Maj@K와 Pass@K의 점(K = 1, 4, 8, 16, 32, 64)을 읽는다.

축 보정: 눈금 글자(GSM8K 82-98, MATH 45-85)의 위치로 y를 직선 적합하고, 가로 눈금(1, 4, 8, 16, 32, 64)으로 각 점이 어느 K인지 확인한다.
가로축은 K의 로그 눈금이 아니라 **등간격 범주축**이다(눈금 글자의 중심이 124.4, 156.4, ... 로 같은 간격). 그래서 점 6개를 왼쪽부터 K = 1, 4, 8, 16, 32, 64로 부여한다.
곡선 색은 범례로 정했다: 보라 Maj@K-Instruct, 주황 Maj@K-RL, 초록 Pass@K-Instruct, 파랑 Pass@K-RL.
자체 점검: K = 1에서 Maj와 Pass는 같은 값이어야 한다(한 표본의 다수결은 그 표본).
결과는 digitize_fig7_results.json. 실행: python digitize_fig7.py (pymupdf, numpy 필요)
"""
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
page = doc[20]
words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]
COLORS = {(0.502, 0.0, 0.502): "Maj@K-Instruct", (1.0, 0.647, 0.0): "Maj@K-RL", (0.0, 0.502, 0.0): "Pass@K-Instruct", (0.0, 0.0, 1.0): "Pass@K-RL"}
PANELS = {"GSM8K": dict(x0=110, x1=300, ticks=[82, 84, 86, 88, 90, 92, 94, 96, 98]), "MATH": dict(x0=326, x1=516, ticks=[45, 50, 55, 60, 65, 70, 75, 80, 85])}
KS = [1, 4, 8, 16, 32, 64]


def fit_y(x0, x1, ticks):
    pts = []
    for w in words:
        c = (w[0] + w[2]) / 2
        if x0 - 20 < c < x0 + 5 and 100 < (w[1] + w[3]) / 2 < 270 and re.fullmatch(r"\d+", w[4]) and int(w[4]) in ticks:
            pts.append((float(w[4]), (w[1] + w[3]) / 2))
    v, y = zip(*pts)
    a, b = np.polyfit(v, y, 1)
    resid = max(abs(a * np.array(v) + b - np.array(y)))
    return a, b, len(pts), float(resid)


curves = []
for d in page.get_drawings():
    col = tuple(round(x, 3) for x in d["color"]) if d.get("color") else None
    if d["fill"] is None and col in COLORS and len(d["items"]) == 5 and d["rect"].y0 > 110:
        pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
        curves.append((COLORS[col], (d["rect"].x0 + d["rect"].x1) / 2, np.array([p.x for p in pts]), np.array([p.y for p in pts])))

res = {}
for name, cfg in PANELS.items():
    ay, by, ny, resid = fit_y(cfg["x0"], cfg["x1"], cfg["ticks"])
    nx = len(KS)
    panel = {"_calibration": {"y_ticks_used": ny, "y_fit_max_residual_pt": round(resid, 3), "points_per_curve": nx}}
    for label, cx, X, Y in curves:
        if not (cfg["x0"] < cx < cfg["x1"]):
            continue
        vals = (Y - by) / ay
        assert len(vals) == len(KS)
        panel[label] = {"K": KS, "acc": [round(float(v), 2) for v in vals]}
    res[name] = panel
    # 자체 점검: K = 1에서 Maj = Pass
    for m in ("Instruct", "RL"):
        d = panel[f"Maj@K-{m}"]["acc"][0] - panel[f"Pass@K-{m}"]["acc"][0]
        panel["_calibration"][f"K1_maj_minus_pass_{m}"] = round(d, 3)
    for m in ("Instruct", "RL"):
        a, b = panel[f"Maj@K-{m}"]["acc"], panel[f"Pass@K-{m}"]["acc"]
        panel.setdefault("_summary", {})[m] = {"maj_gain_vs_K1": [round(x - a[0], 2) for x in a], "pass_gain_vs_K1": [round(x - b[0], 2) for x in b]}
    panel["_summary"]["RL_minus_Instruct"] = {
        "Maj@K": [round(x - y, 2) for x, y in zip(panel["Maj@K-RL"]["acc"], panel["Maj@K-Instruct"]["acc"])],
        "Pass@K": [round(x - y, 2) for x, y in zip(panel["Pass@K-RL"]["acc"], panel["Pass@K-Instruct"]["acc"])],
    }
json.dump(res, open(HERE / "digitize_fig7_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
