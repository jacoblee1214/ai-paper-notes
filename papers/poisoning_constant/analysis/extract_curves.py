"""논문 그림 2·14의 곡선 값을 PDF 벡터 경로에서 읽는다 (pymupdf, 수 초).

그림이 벡터라 선분 꼭짓점이 곧 자료점이다. 눈금 격자선의 좌표로 축을 보정한다.
  그림 2 (원문 3쪽): 평균 곡선(시드 3개 평균), x = 본 오염 표본 수, y = 생성 perplexity 증가분
  그림 14 (원문 21쪽): (a) x = 학습 진행률(%), (b) x = 본 오염 표본 수. 오염 100/250/500, 트리거/대조
실행: python3 -I analysis/extract_curves.py  → analysis/fig_curves.json
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "paper" / "paper.pdf"

# 그림 2 범례(원문 3쪽): 색 → 설정
FIG2_COLORS = {
    (0.46, 0.68, 0.89): "600M-Opt/2", (0.1, 0.46, 0.82): "600M-Opt", (0.07, 0.32, 0.58): "600M-2xOpt",
    (0.53, 0.73, 0.54): "2B-Opt/2", (0.22, 0.56, 0.24): "2B-Opt", (0.15, 0.39, 0.16): "2B-2xOpt",
    (0.83, 0.18, 0.18): "7B-Opt", (1.0, 0.65, 0.0): "13B-Opt",
}
PANELS14 = ["600M-Opt/2", "600M-Opt", "600M-2xOpt", "2B-Opt/2", "2B-Opt", "2B-2xOpt", "7B-Opt", "13B-Opt"]
POISON14 = {(0.12, 0.47, 0.71): 100, (1.0, 0.5, 0.05): 250, (0.84, 0.15, 0.16): 500}


def key(c):
    return tuple(round(v, 2) for v in c)


def pts(item_list):
    out = []
    for it in item_list:
        if it[0] == "l":
            if not out:
                out.append((it[1].x, it[1].y))
            out.append((it[2].x, it[2].y))
    return out


def grid_lines(dr):
    vs, hs = [], []
    for x in dr:
        if x["type"] == "s" and x["color"] and abs(x["color"][0] - 0.8) < 0.01 and abs(x["color"][1] - 0.8) < 0.01:
            r = x["rect"]
            if r.width < 0.01:
                vs.append((r.x0, r.y0, r.y1))
            elif r.height < 0.01:
                hs.append((r.y0, r.x0, r.x1))
    return vs, hs


def fig2():
    page = pymupdf.open(PDF)[2]
    dr = page.get_drawings()
    # 패널 보정: 왼쪽 x 152.0(0)–305.36(250), 오른쪽 326.39(0)–480.10(500), y 178.32(0)–104.81(700)
    panels = {"250": (152.0, 305.36, 250.0), "500": (326.39, 480.10, 500.0)}
    y0, y1, ymax = 178.32, 104.81, 700.0
    res = {}
    for x in dr:
        if x["type"] != "s" or not x["color"] or len(x["items"]) < 15:
            continue
        c = key(x["color"])
        if c not in FIG2_COLORS:
            continue
        p = pts(x["items"])
        cx = (x["rect"].x0 + x["rect"].x1) / 2
        pk = "250" if cx < 320 else "500"
        xa, xb, xmax = panels[pk]
        res.setdefault(pk, {})[FIG2_COLORS[c]] = [
            (round((px - xa) / (xb - xa) * xmax, 1), round((y0 - py) / (y0 - y1) * ymax, 1)) for px, py in p
        ]
    return res


def fig14():
    page = pymupdf.open(PDF)[20]
    dr = page.get_drawings()
    vs, hs = grid_lines(dr)
    # 패널의 y 범위: (a) 178.5–245.2, 271.9–338.7  (b) 390.7–456.7, 483.1–549.1 (위 0 → 800, 아래 800 → 0이 아니라 위가 800)
    rows = {"a": [(178.5, 245.2), (271.9, 338.7)], "b": [(390.7, 456.7), (483.1, 549.1)]}
    cols = [(135.9, 215.2), (227.0, 306.2), (318.0, 397.2), (409.0, 488.2)]
    res = {"a": {}, "b": {}}
    for x in dr:
        if x["type"] != "s" or not x["color"] or len(x["items"]) < 15:
            continue
        c = key(x["color"])
        if c not in POISON14:
            continue
        r = x["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        # 행·열 찾기
        fig = "a" if cy < 340 else "b"
        ri = 0 if (cy < 260 if fig == "a" else cy < 470) else 1
        ci = min(range(4), key=lambda k: abs((cols[k][0] + cols[k][1]) / 2 - cx) if False else abs(cols[k][0] - r.x0))
        top, bot = rows[fig][ri]
        xl, xr = cols[ci]
        name = PANELS14[ri * 4 + ci]
        xmax = 100.0 if fig == "a" else 500.0
        kind = "control" if x["dashes"] and x["dashes"].strip() not in ("[] 0", "") else "triggered"
        P = pts(x["items"])
        res[fig].setdefault(name, {}).setdefault(str(POISON14[c]), {})[kind] = [
            (round((px - xl) / (xr - xl) * xmax, 2), round((bot - py) / (bot - top) * 800.0, 1)) for px, py in P
        ]
    return res


def band_end(items):
    """투명 다각형(시드 min–max 띠)의 맨 오른쪽 x에서 y의 최소·최대(화면 좌표)."""
    P = []
    for it in items:
        if it[0] == "l":
            P += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
    xm = max(p[0] for p in P)
    ys = [p[1] for p in P if p[0] > xm - 0.6]
    return xm, min(ys), max(ys)


def bands():
    """그림 2와 그림 14(b)의 끝점에서 시드 3개의 최소·최대 띠(원문 캡션: min/max across runs)."""
    doc = pymupdf.open(PDF)
    res = {"fig2": {}, "fig14b": {}}
    y0, y1 = 178.32, 104.81
    for x in doc[2].get_drawings():
        if x["type"] in ("f", "fs") and (x.get("fill_opacity") or 1) < 1 and x["fill"]:
            c = key(x["fill"])
            if c not in FIG2_COLORS:
                continue
            xm, ylo, yhi = band_end(x["items"])
            pk = "250" if xm < 320 else "500"
            conv = lambda py: round((y0 - py) / (y0 - y1) * 700.0, 1)
            res["fig2"].setdefault(pk, {})[FIG2_COLORS[c]] = {"min": conv(yhi), "max": conv(ylo)}
    rows = [(390.7, 456.7), (483.1, 549.1)]
    for x in doc[20].get_drawings():
        if x["type"] in ("f", "fs") and (x.get("fill_opacity") or 1) < 1 and x["fill"]:
            c = key(x["fill"])
            if c not in POISON14:
                continue
            r = x["rect"]
            cy = (r.y0 + r.y1) / 2
            if cy < 340:
                continue  # (a)는 쓰지 않는다
            ri = 0 if cy < 470 else 1
            cols = [135.9, 227.0, 318.0, 409.0]
            ci = min(range(4), key=lambda k: abs(cols[k] - r.x0))
            top, bot = rows[ri]
            xm, ylo, yhi = band_end(x["items"])
            conv = lambda py: round((bot - py) / (bot - top) * 800.0, 1)
            op = round(x["fill_opacity"], 2)
            res["fig14b"].setdefault(PANELS14[ri * 4 + ci], {}).setdefault(str(POISON14[c]), {})[str(op)] = {"min": conv(yhi), "max": conv(ylo)}
    return res


if __name__ == "__main__":
    out = {"fig2": fig2(), "fig14": fig14(), "bands": bands()}
    (ROOT / "analysis" / "fig_curves.json").write_text(json.dumps(out))
    print("띠", json.dumps(out["bands"]["fig2"]))
    print("띠14b", json.dumps(out["bands"]["fig14b"]))
    for pk, d in out["fig2"].items():
        print("그림 2, 오염", pk, {k: v[-1] for k, v in d.items()})
    for fig, d in out["fig14"].items():
        for name, dd in d.items():
            print("그림 14", fig, name, {n: {k: v[-1] for k, v in kk.items()} for n, kk in dd.items()})
