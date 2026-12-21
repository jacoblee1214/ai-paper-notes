"""논문 PDF의 벡터 선그림(그림 3, 4, 5, 7, 8, 9, 11)에서 곡선 값을 읽는다.
래스터 판독이 아니라 PDF 안의 선분 좌표를 축 눈금 글자 위치로 보정한다.
실행: python3 -I analysis/digitize_figures.py   -> analysis/figure_curves.json
논문 PDF는 paper/paper.pdf. 없으면 README의 curl 명령으로 받는다.
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(os.path.dirname(HERE), "paper", "paper.pdf")


def num(s):
    s = s.replace("−", "-")
    try:
        return float(s)
    except ValueError:
        return None


def panels(page):
    """축 영역(흰 사각형 중 크기가 큰 것)을 위에서 아래, 왼쪽에서 오른쪽으로."""
    out = []
    for d in page.get_drawings():
        if d["type"] == "f" and len(d["items"]) == 1 and d["items"][0][0] == "re":
            r = d["items"][0][1]
            if 120 < r.width < 260 and 60 < r.height < 200 and d.get("fill") == (1.0, 1.0, 1.0):
                out.append(r)
    out.sort(key=lambda r: (round(r.y0 / 30), r.x0))
    # 바깥 큰 사각형(그림 전체 배경)과 안쪽 축 사각형이 겹쳐 있으므로 안쪽(더 작은 것)만 남긴다
    keep = []
    for r in out:
        if not any(o is not r and o.x0 >= r.x0 - 0.5 and o.y0 >= r.y0 - 0.5 and o.x1 <= r.x1 + 0.5 and o.y1 <= r.y1 + 0.5 and
                   (o.width < r.width or o.height < r.height) for o in out):
            keep.append(r)
    return keep


def calibrate(page, rect, drs):
    words = page.get_text("words")
    xs, ys = [], []
    for d in drs:
        if d["type"] == "s" and len(d["items"]) == 1 and d["items"][0][0] == "l":
            c = d.get("color")
            if c and abs(c[0] - 0.8) < 0.01 and abs(c[1] - 0.8) < 0.01:
                p, q = d["items"][0][1], d["items"][0][2]
                if abs(p.x - q.x) < 0.01 and rect.x0 - 1 <= p.x <= rect.x1 + 1:
                    xs.append(p.x)
                if abs(p.y - q.y) < 0.01 and rect.y0 - 1 <= p.y <= rect.y1 + 1:
                    ys.append(p.y)
    xs, ys = sorted(set(round(x, 2) for x in xs)), sorted(set(round(y, 2) for y in ys))
    # 눈금 글자: x는 축 아래, y는 축 왼쪽
    xl = [(num(w[4]), (w[0] + w[2]) / 2) for w in words if num(w[4]) is not None and rect.y1 < (w[1] + w[3]) / 2 < rect.y1 + 14
          and rect.x0 - 8 < (w[0] + w[2]) / 2 < rect.x1 + 8]
    yl = [(num(w[4]), (w[1] + w[3]) / 2) for w in words if num(w[4]) is not None and rect.x0 - 28 < (w[0] + w[2]) / 2 < rect.x0 - 1
          and rect.y0 - 6 < (w[1] + w[3]) / 2 < rect.y1 + 6]
    def fit(labels, grid):
        pts = []
        for v, pos in labels:
            g = min(grid, key=lambda t: abs(t - pos))
            if abs(g - pos) < 4:
                pts.append((g, v))
        pts = sorted(set(pts))
        if len(pts) < 2:
            return None
        a = np.array([p[0] for p in pts]); b = np.array([p[1] for p in pts])
        k, c = np.polyfit(a, b, 1)
        return k, c, len(pts), float(np.max(np.abs(k * a + c - b)))
    return fit(xl, xs), fit(yl, ys)


def curves(page, rect, drs, calx, caly):
    res = []
    for d in drs:
        if d["type"] != "s" or not d.get("color"):
            continue
        r = d["rect"]
        if not (r.x0 >= rect.x0 - 1 and r.x1 <= rect.x1 + 2 and r.y0 >= rect.y0 - 1 and r.y1 <= rect.y1 + 1):
            continue
        its = [it for it in d["items"] if it[0] == "l"]
        if len(its) < 20:
            continue
        pts = [its[0][1]] + [it[2] for it in its]
        col = tuple(round(x, 2) for x in d["color"])
        dashed = bool(d.get("dashes")) and d["dashes"].strip() not in ("[] 0", "")
        res.append({"color": col, "dashed": dashed, "w": round(d.get("width") or 0, 2),
                    "x": [round(calx[0] * p.x + calx[1], 2) for p in pts],
                    "y": [round(caly[0] * p.y + caly[1], 4) for p in pts]})
    return res


def legend(page, rect, drs):
    """범례: 패널 안쪽 위의 짧은 선분(2개 항목)과 그 오른쪽 글자."""
    words = page.get_text("words")
    items = []
    for d in drs:
        if d["type"] == "s" and len(d["items"]) <= 2 and d.get("color") and d["rect"].width < 14 and d["rect"].width > 6 \
                and rect.x0 - 2 <= d["rect"].x0 and d["rect"].x1 <= rect.x1 and rect.y0 - 2 <= d["rect"].y0 <= rect.y1 \
                and abs(d["rect"].height) < 0.5:
            c = tuple(round(x, 2) for x in d["color"])
            y = d["rect"].y0
            txt = " ".join(w[4] for w in sorted(words, key=lambda w: w[0]) if abs((w[1] + w[3]) / 2 - y) < 3 and w[0] > d["rect"].x1)
            items.append((y, c, txt))
    return sorted(items)


def main():
    doc = pymupdf.open(PDF)
    out = {}
    for pn in (3, 4, 7, 11, 12):
        page = doc[pn]
        drs = page.get_drawings()
        prev = None
        for i, rect in enumerate(panels(page)):
            try:
                calx, caly = calibrate(page, rect, drs)
            except Exception:  # 막대그래프 패널(그림 6, 10, 12)은 인쇄된 막대 라벨을 쓴다
                print(pn + 1, i, "skip(not line chart)")
                continue
            if calx is None:
                print(pn + 1, i, "skip(not line chart)")
                continue
            if caly is None:  # 같은 행의 둘째 이후 패널은 y 눈금 글자가 없다(축 공유)
                caly = prev
            prev = caly
            cs = curves(page, rect, drs, calx, caly)
            lg = legend(page, rect, drs)
            out[f"p{pn+1}_panel{i}"] = {"rect": [round(v, 1) for v in rect], "calx": calx, "caly": caly, "legend": lg, "curves": cs}
            print(pn + 1, i, [round(v) for v in rect], "calib", [round(v, 4) for v in calx[:2]], calx[2], round(calx[3], 3), [round(v, 4) for v in caly[:2]], caly[2], round(caly[3], 4), "ncurves", len(cs))
    json.dump(out, open(os.path.join(HERE, "figure_curves_raw.json"), "w"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    main()
