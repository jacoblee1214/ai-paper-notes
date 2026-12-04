"""OLMo 논문(arXiv v4) PDF의 벡터 그림 1, 2, 4에서 점을 읽는다.

실행: python3 -I extract_fig_points.py ../paper/paper.pdf fig_points.json
읽는 방법: PyMuPDF get_drawings()로 곡선(꺾은선)과 마커 도형을 모으고, 축 눈금 글자 상자의 중심으로 선형(그림 1, 4)
또는 로그(그림 2의 y와 x) 보정한다. 눈금 글자 위치와 실제 눈금선 사이에 0.3 px 안팎의 오프셋이 있을 수 있어
읽은 값의 오차는 그림 1은 약 ±0.3점, 그림 2는 약 ±0.01 bpb로 본다(표 3과 맞추어 확인, 03 §5).
"""
import json
import math
import sys

import numpy as np
import pymupdf

pdf, out = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
R = {}


def fit(pairs):
    """(위치, 값) 쌍들로 값 = a * 위치 + b 를 최소제곱으로 맞춘다."""
    p = np.array([a for a, _ in pairs])
    v = np.array([b for _, b in pairs])
    a, b = np.polyfit(p, v, 1)
    return lambda q: a * q + b


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def curve_points(d):
    pts = [(it[1].x, it[1].y) for it in d["items"]]
    pts.append((d["items"][-1][2].x, d["items"][-1][2].y))
    return pts


# ---- 그림 1 (쪽 7, 0-기반 6) 과 그림 4 (쪽 19, 0-기반 18): 과제별 정확도 곡선
def acc_panels(pg, names, col_left, row_ylo_yhi, xlabel_rows, ylabel_dx=(-14, -2)):
    words = [(w[0], w[1], w[2], w[3], w[4]) for w in pg.get_text("words")]
    draws = [d for d in pg.get_drawings() if d.get("color") and any(d["color"]) and len(d["items"]) >= 7 and d["color"] != (0.3, 0.3, 0.3)
             and d["color"] != (0.8, 0.8, 0.8)]
    res = {}
    # 색 -> 패널: 각 색은 한 곡선, 곡선의 첫 점 x가 열, y 범위가 행
    for d in draws:
        pts = curve_points(d)
        x0 = min(p[0] for p in pts)
        ymid = np.mean([p[1] for p in pts])
        col = int(np.argmin([abs(x0 - c) for c in col_left]))
        row = int(np.argmin([abs(ymid - (lo + hi) / 2) for lo, hi in row_ylo_yhi]))
        name = names[row][col]
        lo, hi = row_ylo_yhi[row]
        xl = [((w[0] + w[2]) / 2, num(w[4])) for w in words if abs(w[1] - xlabel_rows[row]) < 3 and col_left[col] - 6 < (w[0] + w[2]) / 2 < col_left[col] + 80 and num(w[4]) is not None]
        yl = [((w[1] + w[3]) / 2, num(w[4])) for w in words if col_left[col] + ylabel_dx[0] < w[2] < col_left[col] + ylabel_dx[1] + 12 and lo - 6 < (w[1] + w[3]) / 2 < hi + 1 and num(w[4]) is not None and w[0] < col_left[col]]
        fx, fy = fit(xl), fit(yl)
        res[name] = dict(x_ticks=xl, y_ticks=yl, points=[(round(fx(p[0]), 1), round(fy(p[1]), 2)) for p in pts])
    return res


pg1 = doc[6]
names1 = [["arc_c", "arc_e", "boolq", "hellaswag"], ["obqa", "piqa", "sciq", "winogrande"]]
R["fig1"] = acc_panels(pg1, names1, [136.3, 225.6, 315.0, 404.3], [(85, 165), (190, 272)], [166, 273])

pg4 = doc[18]
names4 = [["headqa_en", "logiqa", "mrpc"], ["qnli", "wic", "wnli"]]
R["fig4"] = acc_panels(pg4, names4, [98, 247, 395], [(375, 470), (505, 603)], [471, 605])

# ---- 그림 2 (쪽 8, 0-기반 7): 11개 출처와 종합의 bits per byte, 최종 모델 마커 7개 + 곡선 3개
pg2 = doc[7]
words2 = pg2.get_text("words")
MODEL = {(0.91, 0.16, 0.54): "Falcon-7B", (0.9, 0.67, 0.01): "LLaMA2-7B", (0.4, 0.4, 0.4): "MPT-7B", (0.4, 0.65, 0.12): "LLaMA-7B",
         (0.85, 0.37, 0.01): "Pythia-6.9B", (0.46, 0.44, 0.7): "RPJ-INCITE-7B", (0.11, 0.62, 0.47): "OLMo-7B"}
TITLES = [["Sources Combined", "C4", "mC4", "WikiText-103"], ["PTB", "RedPajama", "Falcon RefinedWeb", "Dolma V1.5"],
          ["M2D2 S2ORC", "M2D2 Wikipedia", "C4 100 Domains", "100 Subreddits"]]
COLX = [134, 216, 298, 380]          # y 눈금 글자의 x0
ROWS = [(83, 148), (166, 232), (250, 316)]   # 패널 세로 범위(글자 중심 기준)
XROW = [146, 230, 313]               # x 눈금 글자의 y0
R["fig2"] = {}
for r in range(3):
    for c in range(4):
        lo, hi = ROWS[r]
        yl = [((w[1] + w[3]) / 2, math.log(float(w[4]))) for w in words2 if abs(w[0] - COLX[c]) < 2 and lo < (w[1] + w[3]) / 2 < hi and num(w[4]) is not None and "." in w[4]]
        # 눈금 로그값은 0.1 단위로 맞춘다(글자의 반올림 보정)
        yl = [(y, round(v * 10) / 10) for y, v in yl]
        xl = [((w[0] + w[2]) / 2, math.log10(float(w[4]))) for w in words2 if abs(w[1] - XROW[r]) < 3 and COLX[c] + 5 < (w[0] + w[2]) / 2 < COLX[c] + 90 and num(w[4]) is not None and "." not in w[4]]
        fy, fx = fit(yl), fit(xl)
        x_lo, x_hi = COLX[c] - 2, COLX[c] + 84
        mk = {}
        for d in pg2.get_drawings():
            rc = d["rect"]
            col = d.get("fill")
            if col is None or rc.width > 8 or rc.height > 8 or not d.get("color"):
                continue
            key = tuple(round(v, 2) for v in col)
            if key in MODEL and x_lo < (rc.x0 + rc.x1) / 2 < x_hi and lo - 6 < (rc.y0 + rc.y1) / 2 < hi + 1:
                mk[MODEL[key]] = dict(tokens_B=round(10 ** fx((rc.x0 + rc.x1) / 2), 0), bpb=round(math.exp(fy((rc.y0 + rc.y1) / 2)), 4))
        # OLMo 곡선(청록 선)의 마지막 점
        curve = None
        for d in pg2.get_drawings():
            if d.get("color") and tuple(round(v, 2) for v in d["color"]) == (0.11, 0.62, 0.47) and len(d["items"]) >= 5 and not d.get("fill"):
                pts = curve_points(d)
                if x_lo < np.mean([p[0] for p in pts]) < x_hi and lo - 6 < np.mean([p[1] for p in pts]) < hi + 1:
                    curve = [(round(10 ** fx(p[0]), 0), round(math.exp(fy(p[1])), 4)) for p in pts]
        R["fig2"][TITLES[r][c]] = dict(y_ticks=[(round(a, 1), round(math.exp(b), 3)) for a, b in yl], markers=mk, olmo_curve=curve)

json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print({k: len(v) for k, v in R.items()})
