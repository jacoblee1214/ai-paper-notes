"""Kaplan 외(2020, arXiv:2001.08361)의 그림에서 PDF 벡터로 점과 곡선을 읽어 analysis/kaplan_points.csv로 저장한다.

논문 그림의 점과 선은 벡터 도형(원 8개 곡선 마커, 선분)이라 축 눈금선 두 개 이상으로 보정하면 픽셀 없이 값을 복원할 수 있다.
각 그림의 눈금 위치(pt)와 눈금 값은 아래 CAL에 사람이 그림을 보고 적은 것이다(눈금 숫자는 글자가 외곽선으로 되어 있어 자동으로 못 읽는다).

사용: python3 -I analysis/extract_figure_points.py paper/paper.pdf analysis/kaplan_points.csv
의존: pymupdf
"""
import csv
import math
import sys

import pymupdf


def axis(p0, v0, p1, v1, log):
    """두 눈금 (pt, 값)으로 pt -> 값 함수를 만든다. log이면 값의 로그가 pt에 선형."""
    if log:
        a = (math.log10(v1) - math.log10(v0)) / (p1 - p0)
        return lambda p: 10 ** (math.log10(v0) + (p - p0) * a)
    a = (v1 - v0) / (p1 - p0)
    return lambda p: v0 + (p - p0) * a


# 그림별 보정: (x 눈금 둘, y 눈금 둘, 그림 영역(x0,y0,x1,y1) pt, 쪽 번호)
# x: (pt0, 값0, pt1, 값1, log), y 동일. 값은 그림의 눈금 라벨을 읽은 것.
CAL = {
    "fig1_D": dict(page=3, box=(260, 76, 383, 169), x=(308.0, 1e8, 368.8, 1e9, True), y=(167.2, 2.7, 77.4, 4.2, True)),
    "fig1_N": dict(page=3, box=(400, 75, 523, 169), x=(430.8, 1e5, 511.3, 1e9, True), y=(153.3, 2.4, 83.5, 5.6, True)),
    "fig1_C": dict(page=3, box=(111, 75, 238, 169), x=(111.2, 1e-9, 238.0, 1e1, True), y=(168.3, 2.0, 75.1, 7.0, True)),
    "fig9_L": dict(page=11, box=(115, 83, 263, 167), x=(141.4, 1e6, 255.7, 1e9, True), y=(157.4, 2.5, 105.3, 4.0, True)),
    "fig10": dict(page=12, box=(213, 88, 432, 211), x=(236.4, 10.0, 397.7, 3.0, True), y=(211.0, 1e3, 107.6, 1e6, True)),
    "fig13": dict(page=15, box=(218, 285, 410, 397), x=(218.3, 1e-8, 388.9, 1e0, True), y=(396.6, 2.0, 290.6, 7.0, True)),
    "fig4_R": dict(page=5, box=(331, 83, 479, 167), x=(381.4, 1e4, 453.4, 1e5, True), y=(163.0, 2.4, 88.7, 4.4, True)),
    "fig14L": dict(page=16, box=(120, 76, 297, 184), x=(150.7, 1e-7, 281.4, 1e-1, True), y=(166.0, 1e3, 105.0, 1e7, True)),
    "fig14R": dict(page=16, box=(352, 76, 519, 184), x=(377.1, 1e-7, 504.8, 1e-1, True), y=(153.8, 5000.0, 95.1, 15000.0, False)),
}


def calib(name):
    c = CAL[name]
    return c, axis(*c["x"]), axis(*c["y"])


def drawings(doc, page, box, tol=1):
    x0, y0, x1, y1 = box
    for d in doc[page - 1].get_drawings():
        r = d["rect"]
        if r.x0 >= x0 - tol and r.x1 <= x1 + tol and r.y0 >= y0 - tol and r.y1 <= y1 + tol:
            yield d


def close(c1, c2, tol=0.02):
    return c1 is not None and c2 is not None and all(abs(a - b) < tol for a, b in zip(c1, c2))


def circles(doc, name, color, exclude=None):
    c, fx, fy = calib(name)
    out = []
    for d in drawings(doc, c["page"], c["box"]):
        if d["type"] == "fs" and len(d["items"]) == 8 and all(i[0] == "c" for i in d["items"]) and close(d.get("fill"), color):
            r = d["rect"]
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            if exclude and exclude(cx, cy):
                continue
            out.append((cx, cy, fx(cx), fy(cy)))
    return out


def polylines(doc, name, color, width=None, min_items=2, tol=5):
    c, fx, fy = calib(name)
    out = []
    for d in drawings(doc, c["page"], c["box"], tol):
        if d["type"] == "s" and d["items"] and all(i[0] == "l" for i in d["items"]) and len(d["items"]) >= min_items and close(d.get("color"), color):
            if width and abs(d["width"] - width) > 0.05:
                continue
            pts = []
            for it in d["items"]:
                for p in (it[1], it[2]):
                    if not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6:
                        pts.append((p.x, p.y))
            out.append([(px, py, fx(px), fy(py)) for px, py in pts])
    return out


BLUE, ORANGE, BLACK, GREEN = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.0, 0.0, 0.0), (0.0, 0.5, 0.0)
ORANGE_FIG1 = (1.0, 0.647, 0.0)


def main(pdf, out_csv):
    doc = pymupdf.open(pdf)
    rows = []

    def add(src, series, pts, note=""):
        for _, _, x, y in pts:
            rows.append((src, series, f"{x:.6g}", f"{y:.6g}", note))

    # 그림 1: L(D), L(N) 점, L(C) 곡선
    add("fig1", "L(D) points", circles(doc, "fig1_D", BLUE))
    add("fig1", "L(N) points", circles(doc, "fig1_N", BLUE))
    black = [pl for pl in polylines(doc, "fig1_C", BLACK, width=0.667) if len(pl) > 100]
    add("fig1", "L(Cmin) frontier (Fig 1, footnote 2: predicted compute at small batch)", max(black, key=len))
    # 그림 1의 적합선(저자가 그린 식 그대로의 직선): 양 끝점
    for name, label in (("fig1_D", "fit line L(D)"), ("fig1_N", "fit line L(N)")):
        for pl in polylines(doc, name, BLACK, width=0.65):
            if len(pl) > 30:
                add("fig1", label, [pl[0], pl[-1]])
    for pl in polylines(doc, "fig1_C", ORANGE_FIG1):
        add("fig1", "fit line L(Cmin) dashed", [pl[0], pl[-1]])

    # 그림 9 왼쪽: L(N, D). 범례 원(상자 오른쪽)에서 D 순서를 정한다.
    c9, fx9, fy9 = calib("fig9_L")
    legend = []
    for d in doc[10].get_drawings():
        r = d["rect"]
        if d["type"] == "fs" and len(d["items"]) == 8 and 265 < r.x0 < 300 and 80 < r.y0 < 170:
            legend.append(((r.y0 + r.y1) / 2, d["fill"]))
    legend.sort()
    sizes = [22.0e9 / 2 ** j for j in (10, 9, 8, 7, 6, 5, 4)] + [22.0e9]
    assert len(legend) == len(sizes), legend
    for (_, col), D in zip(legend, sizes):
        pts = circles(doc, "fig9_L", col)
        for _, _, n, l in sorted(pts, key=lambda t: t[2]):
            rows.append(("fig9_left", f"L(N,D) D={D:.4g}", f"{n:.6g}", f"{l:.6g}", f"D={D:.6g}"))

    # 그림 10: B_crit(L). 범례 상자 안의 원은 제외
    leg = lambda cx, cy: cx > 315 and cy > 164
    for color, label in ((GREEN, "noise scale"),):
        for _, _, l, b in circles(doc, "fig10", color, exclude=leg):
            rows.append(("fig10", "Bcrit noise-scale measurement", f"{l:.6g}", f"{b:.6g}", "x=loss, y=Bcrit tokens"))
    for color, label in ((BLUE, "N=3M"), (ORANGE, "N=85M")):
        for _, _, l, b in circles(doc, "fig10", color, exclude=leg):
            rows.append(("fig10", f"Bcrit empirical {label}", f"{l:.6g}", f"{b:.6g}", "x=loss, y=Bcrit tokens"))

    # 그림 13: L(Cmin)과 L(C) 검은 곡선, 점선 적합
    pls = [pl for pl in polylines(doc, "fig13", BLACK, width=None, min_items=20)]
    pls.sort(key=lambda pl: min(p[0] for p in pl))  # 더 작은 계산량까지 뻗는 쪽이 Cmin (같은 손실에 필요한 계산량이 작다)
    add("fig13", "L(Cmin) frontier", pls[0])
    add("fig13", "L(C) frontier", pls[1])
    for color, label in ((BLUE, "fit line L(Cmin) dashed"), (ORANGE, "fit line L(C) dashed")):
        for pl in polylines(doc, "fig13", color, min_items=10, tol=40):
            add("fig13", label, [pl[0], pl[-1]])

    # 그림 14: 최적 모델 크기와 단계 수
    legL = lambda cx, cy: cx < 150 and cy < 112
    for color, label in ((BLUE, "N(Cmin)"), (ORANGE, "N(C) fixed batch")):
        add("fig14_left", label, circles(doc, "fig14L", color, exclude=legL))
    legR = lambda cx, cy: cx < 380 and cy < 112
    for color, label in ((BLUE, "Smin adjusted"), (ORANGE, "S fixed batch")):
        add("fig14_right", label, circles(doc, "fig14R", color, exclude=legR))

    # 그림 4 오른쪽: L(N, Smin) 학습 곡선 15개. 곡선 색(viridis)을 색상 막대(눈금 1e6 -> 154.7pt, 1e7 -> 129.6pt, 1e8 -> 104.6pt)로 N에 되돌린다.
    import numpy as np
    from matplotlib import colormaps
    vir = colormaps["viridis"](np.linspace(0, 1, 2001))[:, :3]
    bar_bottom, bar_top = 166.7, 83.3

    def n_from_color(col):
        t = int(np.argmin(((vir - np.array(col)) ** 2).sum(1))) / 2000.0
        y = bar_bottom - t * (bar_bottom - bar_top)
        return 10 ** (6 + (154.7 - y) / 25.05)

    c4, fx4, fy4 = calib("fig4_R")
    x0, y0, x1, y1 = c4["box"]
    for d in doc[4].get_drawings():
        r = d["rect"]
        if d["type"] == "s" and len(d["items"]) > 300 and r.x1 < 475 and r.y0 > 60 and not d.get("dashes", "").strip("[] 0"):
            n = n_from_color(d["color"])
            pts = []
            for it in d["items"]:
                for p in (it[1], it[2]):
                    if x0 <= p.x <= x1 and y0 <= p.y <= y1 and (not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6):
                        pts.append((p.x, p.y))
            for px, py in pts:
                rows.append(("fig4_right", f"L(N,Smin) curve N={n:.3g}", f"{fx4(px):.6g}", f"{fy4(py):.6g}", f"N={n:.6g}"))

    # 같은 그림의 점선(저자가 그린 식 (1.6) 적합 곡선, 축 안쪽만)
    for d in doc[4].get_drawings():
        r = d["rect"]
        if d["type"] == "s" and 30 < len(d["items"]) < 100 and r.x1 < 475 and r.y0 > 60 and r.x0 > 300 and d.get("dashes", "").strip("[] 0"):
            n = n_from_color(d["color"])
            for it in d["items"]:
                for p in (it[1], it[2]):
                    if x0 <= p.x <= x1 and y0 <= p.y <= y1:
                        rows.append(("fig4_right_fit", f"paper dashed fit N={n:.3g}", f"{fx4(p.x):.6g}", f"{fy4(p.y):.6g}", f"N={n:.6g}"))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "series", "x", "y", "note"])
        w.writerows(rows)
    import collections
    cnt = collections.Counter((r[0], r[1]) for r in rows)
    for k, v in cnt.items():
        print(v, k)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
