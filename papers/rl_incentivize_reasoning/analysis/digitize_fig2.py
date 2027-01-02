"""원문 PDF(arXiv v5)의 벡터 그림에서 pass@k 곡선 점을 읽는다.

읽는 그림: 쪽 4 그림 2(수학 4개 벤치마크 x 4개 모델, 청록 = Base, 분홍 = RL).
축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다. x축은 log2(k)의 직선, y축은 값의 직선이다.
결과는 digitize_fig2_results.json. 실행: python -I analysis/digitize_fig2.py (pymupdf, numpy)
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
page = doc[3]
TEAL = (0.0, 0.5019607543945312, 0.5019607543945312)  # Base (범례 위치로 확인)
PINK = (1.0, 0.41960784792900085, 0.41960784792900085)  # RL
MODELS = ["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "LLaMA-3.1-8B"]
BENCH = ["AIME24", "MATH500", "Minerva", "Olympiad"]
COL_X = [104.4, 208.6, 312.9, 417.2]  # y축 눈금 글자 열의 x 중심(0.8 라벨)

words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]


def numeric(w):
    return re.fullmatch(r"[\d.]+", w[4]) is not None


def ytick_fit(col, ymin, ymax):
    pts = []
    for w in words:
        if numeric(w) and abs((w[0] + w[2]) / 2 - COL_X[col] - (3 if w[4] in ("0", "1") else 0)) < 3.5 and ymin < (w[1] + w[3]) / 2 < ymax:
            pts.append((float(w[4]), (w[1] + w[3]) / 2))
    v, y = zip(*pts)
    a, b = np.polyfit(v, y, 1)
    return a, b, len(pts)


def xtick_fit(x0, x1, ymin, ymax):
    pts = []
    for w in words:
        c = (w[0] + w[2]) / 2
        if numeric(w) and ymin < (w[1] + w[3]) / 2 < ymax and x0 < c < x1 and w[4] not in ("0", "0.2", "0.4", "0.6", "0.8"):
            pts.append((np.log2(float(w[4])), c))
    lk, x = zip(*pts)
    a, b = np.polyfit(lk, x, 1)
    return a, b, len(pts)


# 곡선 모으기
curves = []
for d in page.get_drawings():
    if d.get("color") in (TEAL, PINK) and d["fill"] is None and len(d["items"]) >= 23:
        pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
        curves.append(("base" if d["color"] == TEAL else "rl", np.array([p.x for p in pts]), np.array([p.y for p in pts])))

# 행별 y 범위(눈금 글자 기준)와 x눈금 행의 y 중심
ROW_Y = [(75, 172, 168), (176, 271, 269), (278, 372, 371), (379, 474, 472)]
out = {}
for r, bench in enumerate(BENCH):
    y0, y1, yx = ROW_Y[r]
    for c, model in enumerate(MODELS):
        ay, by, ny = ytick_fit(c, y0, y1 - 3 if r < 3 else y1)
        xl, xr = COL_X[c] - 5, COL_X[c] + 110
        ax, bx, nx = xtick_fit(xl, xr, yx - 5, yx + 5)
        panel = {}
        for who, X, Y in curves:
            if not (xl < X.min() < xr and y0 - 10 < Y.mean() < y1):
                continue
            k = 2 ** ((X - bx) / ax)
            val = (Y - by) / ay
            panel[who] = (k, val)
        if set(panel) != {"base", "rl"}:
            raise RuntimeError((bench, model, list(panel)))
        kb, vb = panel["base"]
        kr, vr = panel["rl"]
        # 같은 k 격자라고 가정하고 점별 비교(x 좌표가 같은지 확인)
        assert np.allclose(kb, kr, rtol=1e-3), (bench, model)
        ks = np.round(kb, 3)
        # 첫 점은 중복점(k=1)이다
        ks, vb, vr = ks[1:], vb[1:], vr[1:]
        out[f"{bench}|{model}"] = {
            "bench": bench, "model": model, "n_ytick": ny, "n_xtick": nx,
            "k": [float(round(x, 2)) for x in ks],
            "base": [round(float(x), 4) for x in vb],
            "rl": [round(float(x), 4) for x in vr],
        }
json.dump(out, open(HERE / "digitize_fig2_results.json", "w"), ensure_ascii=False, indent=1)
for key, v in out.items():
    print(key, "n_ytick", v["n_ytick"], "n_xtick", v["n_xtick"], "k_last", v["k"][-1], "k1 base/rl", v["base"][0], v["rl"][0], "last base/rl", v["base"][-1], v["rl"][-1])
