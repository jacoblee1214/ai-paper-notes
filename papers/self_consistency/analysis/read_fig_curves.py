"""논문 그림 2·7·8(표본 수 m에 따른 정확도, PDF 벡터)에서 자기일관성 곡선과 탐욕 디코딩 값을 읽는다.
사용: python3 -I analysis/read_fig_curves.py   (paper/paper.pdf 필요) -> analysis/fig_curves.json
패널마다 격자선과 눈금 글자로 y축을 보정하고, 파란 사각 표식(평균)과 오차막대(10회 실행의 표준편차)를 읽는다.
"""
import json
import numpy as np
import pymupdf

BLUE = (0.298, 0.447, 0.69)
ORANGE = (0.867, 0.518, 0.322)
GREY = (0.8, 0.8, 0.8)
M_VALUES = [1, 5, 10, 20, 40]


def near(c, k, tol=0.02):
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, k))


def panels_of(page):
    dr = page.get_drawings()
    grid = {}
    for d in dr:
        r = d["rect"]
        if near(d.get("color"), GREY) and abs(r.y1 - r.y0) < 0.01 and r.x1 - r.x0 > 40:
            grid.setdefault((round(r.x0, 0), round(r.x1, 0)), []).append(r.y0)
    out = []
    for (x0, x1), ys in grid.items():
        ys = sorted(set(round(y, 2) for y in ys))
        groups, cur = [], [ys[0]]
        for y in ys[1:]:
            if y - cur[-1] > 25:
                groups.append(cur); cur = []
            cur.append(y)
        groups.append(cur)
        for g in groups:
            out.append({"x0": x0, "x1": x1, "ys": g})
    return dr, out


def calibrate(words, pan):
    ys, pairs = pan["ys"], []
    for w in words:
        t = w[4].replace(",", "")
        try:
            v = float(t)
        except ValueError:
            continue
        cy = (w[1] + w[3]) / 2
        if pan["x0"] - 22 < w[2] <= pan["x0"] + 1 and ys[0] - 2 <= cy <= ys[-1] + 2:
            g = min(ys, key=lambda y: abs(y - cy))
            if abs(g - cy) < 2.0:
                pairs.append((g, v))
    if len(pairs) < 2:
        return None
    a, b = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    resid = max(abs(a * g + b - v) for g, v in pairs)
    return a, b, resid, len(pairs)


def read_page(pdf, pno, names):
    page = pymupdf.open(pdf)[pno - 1]
    words = page.get_text("words")
    dr, pans = panels_of(page)
    pans = [p for p in pans if len(p["ys"]) >= 4]
    pans.sort(key=lambda p: (round(min(p["ys"]) / 60), p["x0"]))
    res = {}
    for pan, name in zip(pans, names):
        cal = calibrate(words, pan)
        if cal is None:
            res[name] = {"error": "no calibration"}; continue
        a, b, resid, npair = cal
        yv = lambda y: a * y + b
        lo, hi = min(pan["ys"]) - 3, max(pan["ys"]) + 3
        marks, bars, greedy = [], [], None
        for d in dr:
            r = d["rect"]
            if not (pan["x0"] - 5 < r.x0 and r.x1 < pan["x1"] + 5 and lo < r.y0 and r.y1 < hi):
                continue
            items = "".join(i[0] for i in d["items"])
            if items == "re" and near(d.get("fill"), BLUE) and 1.0 < r.x1 - r.x0 < 2.0:
                marks.append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
            elif items == "l" and near(d.get("color"), BLUE) and r.x1 - r.x0 < 0.01 and r.y1 - r.y0 > 0.05:
                bars.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
            elif items == "llll" and near(d.get("color"), ORANGE) and r.y1 - r.y0 < 0.01 and r.x1 - r.x0 > 40:
                greedy = (r.y0 + r.y1) / 2
        xs = [((w[0] + w[2]) / 2, float(w[4])) for w in words
              if w[4].isdigit() and pan["x0"] - 8 < (w[0] + w[2]) / 2 < pan["x1"] + 8 and max(pan["ys"]) < (w[1] + w[3]) / 2 < max(pan["ys"]) + 12]
        xa, xb = np.polyfit([p[0] for p in xs], [p[1] for p in xs], 1)
        # 범례 안의 표식을 빼고, x가 표본 수 1, 5, 10, 20, 40에 놓인 표식만 남긴다
        sel = {}
        for x, y in sorted(marks):
            m = xa * x + xb
            for mv in M_VALUES:
                if abs(m - mv) < 0.5:
                    sel[mv] = (x, y)
        marks = [sel[mv] for mv in M_VALUES if mv in sel]
        if len(marks) != 5:
            res[name] = {"error": f"markers={len(marks)}"}; continue
        mean = [yv(y) for _, y in marks]
        sd = []
        for x, _ in marks:
            bb = [bar for bar in bars if abs(bar[0] - x) < 0.3]
            sd.append(abs(yv(bb[0][1]) - yv(bb[0][2])) / 2 if bb else None)
        res[name] = {"m": M_VALUES, "mean": [round(v, 2) for v in mean],
                     "sd_from_errorbar": [None if s is None else round(s, 2) for s in sd],
                     "greedy": None if greedy is None else round(yv(greedy), 2),
                     "calib_pairs": npair, "calib_max_resid": round(resid, 3)}
    return res


if __name__ == "__main__":
    pdf = "paper/paper.pdf"
    OUT = {
        "fig8_palm540b": read_page(pdf, 17, ["AddSub", "ASDiv", "AQuA", "MultiArith", "SVAMP", "GSM8K",
                                             "CSQA", "StrategyQA", "ARC-e", "ARC-c"][:10]),
        "fig2_lamda137b": read_page(pdf, 6, ["MultiArith", "SVAMP", "CSQA", "ARC-c"]),
    }
    json.dump(OUT, open("analysis/fig_curves.json", "w"), ensure_ascii=False, indent=1)
    for k, v in OUT.items():
        print(k)
        for n, r in v.items():
            print(" ", n, r)
