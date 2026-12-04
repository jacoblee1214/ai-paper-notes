"""논문 PDF의 벡터 그림(그림 2, 5, 6, 7, 8)에서 선과 점을 읽어 값으로 바꾼다.
사용: python3 -I analysis/digitize_figures.py [dump]  (paper/paper.pdf 필요) -> analysis/digitize_results.json
패널의 틀(긴 검은 선)과 눈금(짧은 검은 선)을 찾고, 눈금 글자와 짝지어 축을 보정한다.
y축은 선형. x축은 눈금 값이 등비면 로그, 아니면 선형으로 고른다.
"""
import json
import sys
import numpy as np
import pymupdf

PDF = "paper/paper.pdf"


def rgb(c):
    return None if c is None else tuple(round(x, 2) for x in c)


def panels(page):
    """틀 사각형별로 눈금과 계열을 모은다."""
    dr = page.get_drawings()
    segs = []
    for d in dr:
        if len(d["items"]) == 1 and d["items"][0][0] == "l" and (rgb(d.get("color")) == (0.0, 0.0, 0.0) or rgb(d.get("fill")) == (0.0, 0.0, 0.0)) and d.get("width") and d["width"] < 0.3:
            p, q = d["items"][0][1], d["items"][0][2]
            segs.append((p.x, p.y, q.x, q.y))
    # 틀: 길이 100 이상인 수직선 두 개와 수평선 두 개
    vert = [s for s in segs if abs(s[0] - s[2]) < 0.05 and abs(s[1] - s[3]) > 80]
    horiz = [s for s in segs if abs(s[1] - s[3]) < 0.05 and abs(s[0] - s[2]) > 80]
    frames = []
    for v in vert:
        for w in vert:
            if w[0] > v[0] + 80 and abs(w[1] - v[1]) < 1 and abs(w[3] - v[3]) < 1:
                if not any(abs(f["x0"] - v[0]) < 1 and abs(f["y0"] - min(v[1], v[3])) < 1 for f in frames):
                    frames.append({"x0": v[0], "x1": w[0], "y0": min(v[1], v[3]), "y1": max(v[1], v[3])})
    out = []
    for f in frames:
        xt = sorted(s[0] for s in segs if abs(s[0] - s[2]) < 0.05 and abs(s[3] - s[1]) < 2 and abs(min(s[1], s[3]) - f["y1"]) < 0.3 and f["x0"] - 0.5 <= s[0] <= f["x1"] + 0.5)
        yt = sorted((s[1] for s in segs if abs(s[1] - s[3]) < 0.05 and abs(s[2] - s[0]) < 2 and abs(s[2] - f["x0"]) < 1.2 and f["y0"] - 0.5 <= s[1] <= f["y1"] + 0.5))
        f["xt"], f["yt"] = sorted(set(round(x, 2) for x in xt)), sorted(set(round(y, 2) for y in yt))
        out.append(f)
    return dr, sorted(out, key=lambda f: (round(f["y0"] / 50), f["x0"]))


def label_axis(words, ticks, axis, f):
    """눈금 위치마다 가장 가까운 숫자 글자를 짝짓는다(글자 하나는 눈금 하나에만)."""
    cand = []
    for w in words:
        try:
            v = float(w[4].replace(",", ""))
        except ValueError:
            continue
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if axis == "y" and f["x0"] - 30 < w[2] < f["x0"] + 1:
            cand.append((cy, v))
        elif axis == "x" and f["y1"] < cy < f["y1"] + 14:
            cand.append((cx, v))
    if axis == "x":  # 글자 중심이 눈금 위에 놓이므로 글자 중심을 쓴다
        return [(c, v) for c, v in sorted(set(cand)) if f["x0"] - 3 < c < f["x1"] + 3]
    pairs, used = [], set()
    for t in ticks:
        j = min((k for k in range(len(cand)) if k not in used), key=lambda k: abs(cand[k][0] - t), default=None)
        if j is not None and abs(cand[j][0] - t) < (2.5 if axis == "y" else 6):
            used.add(j)
            pairs.append((t, cand[j][1]))
    return pairs


def calib(pairs, log=False):
    xs = np.array([p[0] for p in pairs]); vs = np.array([p[1] for p in pairs])
    if log:
        vs = np.log(vs)
    a, b = np.polyfit(xs, vs, 1)
    resid = float(np.max(np.abs(a * xs + b - vs)))
    return (lambda x: float(np.exp(a * x + b))) if log else (lambda x: float(a * x + b)), resid


def series(dr, f):
    """틀 안의 색 선(꺾은선)과 색 점(원)."""
    lines, marks = {}, {}
    for d in dr:
        r = d["rect"]
        if not (f["x0"] - 2 < r.x0 and r.x1 < f["x1"] + 2 and f["y0"] - 2 < r.y0 and r.y1 < f["y1"] + 2):
            continue
        k = "".join(i[0] for i in d["items"])
        c = rgb(d.get("color")); fl = rgb(d.get("fill"))
        if k.startswith("c") and fl and fl not in ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)) and r.width < 3:
            marks.setdefault(fl, []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif k.startswith("l") and set(k) == {"l"} and len(k) >= 2 and c and c not in ((0.0, 0.0, 0.0),) and (d.get("width") or 0) > 0.3 and fl is None:
            pts = [(d["items"][0][1].x, d["items"][0][1].y)] + [(i[2].x, i[2].y) for i in d["items"]]
            lines.setdefault(c, []).append(pts)
        elif k.startswith("l") and set(k) <= {"l", "c"} and c and c != (0.0, 0.0, 0.0) and (d.get("width") or 0) > 0.3 and fl is None and len(k) >= 2:
            pts = [(d["items"][0][1].x, d["items"][0][1].y)] + [(i[-1].x, i[-1].y) for i in d["items"]]
            lines.setdefault(c, []).append(pts)
    return lines, marks


def run(dump=False):
    doc = pymupdf.open(PDF)
    res = {}
    for pno in (5, 6, 8, 9, 10, 11):
        page = doc[pno - 1]
        words = page.get_text("words")
        dr, pans = panels(page)
        for i, f in enumerate(pans):
            yp = label_axis(words, f["yt"], "y", f)
            xp = label_axis(words, f["xt"], "x", f)
            if len(yp) < 3 or len(xp) < 2 or len(xp) > 12:
                print("p", pno, "panel", i, "calibration failed", len(yp), len(xp), f["x0"], f["y0"])
                continue
            fy, ry = calib(yp)
            vals = [v for _, v in xp]
            fl, rl = calib(xp, log=True) if min(vals) > 0 else (None, 1e9)
            fn, rn = calib(xp)
            # 눈금이 위치에 대해 선형이면 선형, 로그 값에 대해 선형이면 로그(잔차가 더 작은 쪽, 로그 잔차는 로그 단위)
            fx, rx = (fl, rl) if (min(vals) > 0 and rl < 0.02) else (fn, rn)
            lines, marks = series(dr, f)
            key = f"p{pno}_panel{i}"
            res[key] = {"y_ticks": yp, "x_ticks": xp, "y_resid": ry, "x_resid": rx,
                        "lines": {str(c): [[(round(fx(x), 3), round(fy(y), 3)) for x, y in pts] for pts in L] for c, L in lines.items()},
                        "marks": {str(c): [(round(fx(x), 3), round(fy(y), 3)) for x, y in M] for c, M in marks.items()}}
            print(key, "yticks", [v for _, v in yp], "xticks", vals, "resid", round(ry, 3), round(rx, 3), "lines", {k: len(v) for k, v in lines.items()}, "marks", {k: len(v) for k, v in marks.items()})
    json.dump(res, open("analysis/digitize_results.json", "w"), ensure_ascii=False)
    return res


if __name__ == "__main__":
    run()
