"""원문 PDF(arXiv v5)의 나머지 pass@k 그림에서 곡선 점을 읽는다.

읽는 그림: 그림 3(쪽 7, LiveCodeBench, DeepCoder), 그림 4(쪽 7, HumanEval+, MBPP+, MathVista, MathVision),
그림 7(쪽 9, Minerva의 Base, RL, Instruct, Distill), 그림 9(쪽 11, Magistral-Medium), 그림 10(쪽 20, AMC23과 GSM8K 각 4개 모델),
그림 11(쪽 20, Oat-Zero-7B와 DAPO-32B의 AIME24).
색: 청록 = Base, 분홍 = RL, 보라 = Instruct, 검정 = Distill (그림 7만). 축은 눈금 글자의 중심 좌표에 직선을 맞추되,
다른 패널의 글자가 섞이지 않도록 가장 많은 점이 한 직선 위에 놓이는 쌍을 고른다.
결과는 digitize_extra_results.json. 실행: python -I analysis/digitize_extra.py (pymupdf, numpy)
"""
import itertools
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
ROLE = {(0.0, 0.502, 0.502): "base", (1.0, 0.42, 0.42): "rl", (0.416, 0.353, 0.804): "instruct", (0.0, 0.0, 0.0): "distill"}


def rc(c):
    return tuple(round(x, 3) for x in c)


def numwords(page):
    out = []
    for w in page.get_text("words"):
        if re.fullmatch(r"\d*\.?\d+", w[4]):
            out.append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, float(w[4])))
    return out


def ransac_line(pairs, tol):
    """pairs = [(u, v)]; v = a*u + b. 가장 많은 점을 tol 안에 두는 직선을 찾고 inlier로 다시 맞춘다."""
    best = None
    for (u1, v1), (u2, v2) in itertools.combinations(pairs, 2):
        if abs(u2 - u1) < 1e-9:
            continue
        a = (v2 - v1) / (u2 - u1)
        b = v1 - a * u1
        inl = [(u, v) for u, v in pairs if abs(a * u + b - v) < tol]
        if best is None or len(inl) > len(best):
            best = inl
    u, v = zip(*best)
    a, b = np.polyfit(u, v, 1)
    return a, b, len(best)


def curves_on(page, x0, x1, y0, y1):
    res = {}
    for d in page.get_drawings():
        if d["fill"] is None and d.get("color") and rc(d["color"]) in ROLE and len(d["items"]) >= 8 and d["items"][0][0] == "l":
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            X = np.array([p.x for p in pts])
            Y = np.array([p.y for p in pts])
            if x0 < X.min() < x1 and y0 < Y.mean() < y1:
                res[ROLE[rc(d["color"])]] = (X, Y)
    return res


def panel(pno, name, xbox, ybox, xtick_y, dxy=(-40, -2)):
    """xbox=(x0,x1): 곡선 시작 x의 범위, ybox=(y0,y1): 곡선 y 범위와 y눈금 글자 범위, xtick_y=(y0,y1): x눈금 글자 행."""
    page = doc[pno - 1]
    cs = curves_on(page, *xbox, *ybox)
    X0 = min(X.min() for X, _ in cs.values())
    ws = numwords(page)
    yt = [(v, yc) for xc, yc, v in ws if X0 + dxy[0] < xc < X0 + dxy[1] and ybox[0] < yc < ybox[1] and v <= 1.0]
    ay, by, ny = ransac_line(yt, 0.8)
    xt = [(np.log2(v), xc) for xc, yc, v in ws if xtick_y[0] < yc < xtick_y[1] and X0 - 6 < xc < X0 + 140 and v >= 1 and float(v).is_integer()]
    ax, bx, nx = ransac_line(xt, 0.8)
    out = {"name": name, "n_ytick": ny, "n_xtick": nx}
    for role, (X, Y) in cs.items():
        k = 2 ** ((X - bx) / ax)
        v = (Y - by) / ay
        out[role] = {"k": [round(float(x), 2) for x in k[1:]], "v": [round(float(x), 4) for x in v[1:]]}
    return out


SPECS = [
    (7, "Fig3 LiveCodeBench DeepCoder-14B", (420, 430), (280, 365), (366, 380), (-40, -2)),
    (7, "Fig4 HumanEval+", (85, 90), (80, 160), (160, 185), (-40, -2)),
    (7, "Fig4 MBPP+", (200, 205), (90, 160), (160, 185), (-40, -2)),
    (7, "Fig4 MathVista", (325, 330), (85, 160), (160, 185), (-40, -2)),
    (7, "Fig4 MathVision", (442, 447), (80, 160), (160, 185), (-40, -2)),
    (9, "Fig7 Minerva Qwen2.5-Math-7B", (448, 453), (185, 295), (318, 326), (-40, -2)),
    (11, "Fig9 Magistral AIME24", (290, 296), (195, 300), (300, 335), (-40, -2)),
    (11, "Fig9 Magistral AIME25", (428, 433), (195, 300), (300, 335), (-40, -2)),
    (20, "Fig10 AMC23 Qwen2.5-7B", (100, 108), (225, 332), (322, 334), (-40, -2)),
    (20, "Fig10 AMC23 Qwen2.5-14B", (211, 219), (225, 332), (322, 334), (-40, -2)),
    (20, "Fig10 AMC23 Qwen2.5-32B", (322, 330), (225, 332), (322, 334), (-40, -2)),
    (20, "Fig10 AMC23 LLaMA-3.1-8B", (433, 441), (225, 332), (322, 334), (-40, -2)),
    (20, "Fig10 GSM8K Qwen2.5-7B", (100, 108), (340, 442), (438, 454), (-40, -2)),
    (20, "Fig10 GSM8K Qwen2.5-14B", (211, 219), (340, 442), (438, 454), (-40, -2)),
    (20, "Fig10 GSM8K Qwen2.5-32B", (322, 330), (340, 442), (438, 454), (-40, -2)),
    (20, "Fig10 GSM8K LLaMA-3.1-8B", (433, 441), (340, 442), (438, 454), (-40, -2)),
    (20, "Fig11 Oat-Zero-7B AIME24", (190, 195), (570, 670), (672, 682), (-40, -2)),
    (20, "Fig11 DAPO-32B AIME24", (320, 326), (570, 670), (672, 682), (-40, -2)),
]
res = {}
for s in SPECS:
    try:
        res[s[1]] = panel(*s)
        r = res[s[1]]
        print(s[1], r["n_ytick"], r["n_xtick"], {k: (v["v"][0], v["v"][-1], v["k"][-1]) for k, v in r.items() if isinstance(v, dict)})
    except Exception as e:
        print("FAIL", s[1], repr(e))
json.dump(res, open(HERE / "digitize_extra_results.json", "w"), ensure_ascii=False, indent=1)
