"""논문 PDF(arXiv v2)의 벡터 그림 3(쪽 5)에서 곡선의 꼭짓점을 읽는다.

실행: python3 -I extract_fig_points.py ../paper/paper.pdf fig_points.json
읽는 방법: PyMuPDF get_drawings()로 곡선(선분 3개 = 점 4개)을 모으고, 패널 안쪽의 회색 격자선으로
x(로그 눈금 10^9, 10^10, 10^11)와 y(정확도 0..1 또는 토큰 편집 거리 눈금)를 선형 보정한다.
색은 목표 길이 L=1..5, 점선 여부는 온도(실선 0.0, 점선 1.0)다. 그림 4(오른쪽 두 패널)는 래스터라 읽지 않는다.
"""
import json
import sys

import pymupdf

pdf, out = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
pg = doc[4]  # 쪽 5
COL = {(0.93, 0.82, 0.80): 1, (0.83, 0.6, 0.65): 2, (0.67, 0.41, 0.56): 3, (0.43, 0.25, 0.44): 4, (0.18, 0.12, 0.24): 5}
PANELS = {  # 안쪽 사각형 (x0, y0, x1, y1), 종류, y 눈금 값(위에서 아래로)
    "math_acc": ((135, 75, 216, 158), "acc"), "mult_acc": ((234, 74, 318, 161), "acc"), "add_acc": ((373, 74, 456, 161), "acc"),
    "math_ted": ((134, 179, 216, 261), "ted"), "mult_ted": ((234, 179, 318, 264), "ted"), "add_ted": ((373, 179, 456, 264), "ted"),
}
draws = pg.get_drawings()
R = {}
for name, ((x0, y0, x1, y1), kind) in PANELS.items():
    V, H = [], []
    for d in draws:
        if d["type"] == "s" and d["color"] and abs(d["color"][0] - 0.8) < 0.01 and len(d["items"]) == 1 and 0.30 < d["width"] < 0.375:
            r = d["rect"]
            if r.x0 >= x0 - 2 and r.x1 <= x1 + 2 and r.y0 >= y0 - 2 and r.y1 <= y1 + 2:
                if r.width < 0.5:
                    V.append((r.x0 + r.x1) / 2)
                elif r.height < 0.5:
                    H.append((r.y0 + r.y1) / 2)
    V, H = sorted(set(round(v, 2) for v in V)), sorted(set(round(h, 2) for h in H))
    assert len(V) == 3, (name, V)
    dx = (V[2] - V[0]) / 2
    X = lambda x: 9 + (x - V[0]) / dx
    if kind == "acc":
        assert len(H) == 6, (name, H)
        Y = lambda y: (H[-1] - y) / (H[-1] - H[0])           # 아래 0.0, 위 1.0
    else:
        n = len(H) - 1
        Y = lambda y: (y - H[0]) / (H[-1] - H[0]) * n        # 위 0, 아래 n (눈금 글자: 위에서 아래로 0..n)
    curves = []
    for d in draws:
        if d["type"] == "s" and d["color"] and len(d["items"]) == 3 and d["width"] > 0.4:
            col = tuple(round(c, 2) for c in d["color"])
            if col not in COL:
                continue
            r = d["rect"]
            if not (r.x0 >= x0 - 2 and r.x1 <= x1 + 2 and r.y0 >= y0 - 2 and r.y1 <= y1 + 2):
                continue
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            dashed = bool(d["dashes"].strip("[] 0").strip()) if isinstance(d["dashes"], str) else False
            curves.append(dict(L=COL[col], temp=1.0 if dashed else 0.0,
                               log10N=[round(X(p.x), 3) for p in pts], y=[round(Y(p.y), 4) for p in pts]))
    R[name] = dict(grid_x=V, grid_y=H, curves=sorted(curves, key=lambda c: (c["temp"], c["L"])))
json.dump(R, open(out, "w"), indent=1)
for k, v in R.items():
    print(k, len(v["curves"]), "curves")
