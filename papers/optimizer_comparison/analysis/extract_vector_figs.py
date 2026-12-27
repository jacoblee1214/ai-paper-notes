"""원문 PDF의 벡터 그림(그림 8–14, 17–19)에서 곡선 좌표를 읽어 (학습률, 최종 검증 손실) 점으로 바꾼다.
그림 1·2·3·4·5·6은 래스터 이미지라 digitize_fig1.py가 읽는다.
의존: pymupdf, numpy. 실행: python analysis/extract_vector_figs.py -> analysis/vector_figs.json
축 맞춤: 세로 격자선 4개가 10배 간격 눈금이고(그림 8·10–14는 10^-1..10^2 배수, 그림 9·17–19는 학습률 10^-4..10^-1),
가로 격자선은 눈금 글자 위치로 맞춘다. 곡선은 같은 색 선분 열이다. 축 밖으로 나가 잘린 점은 in_axes=false.
"""
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
# 쪽: (그림 이름 목록은 패널을 x 위치 순서, 위에서 아래 순서로 붙인다)
PAGES = {9: "fig8", 10: "fig9", 16: "fig10", 17: "fig11_12", 18: "fig13_14", 20: "fig17_18", 21: "fig19"}
MULT_PAGES = {9, 16, 17, 18}  # x가 "Multiple of optimal LR" (10^-1..10^2)
G = (0.8, 0.8, 0.8)


def groups(vals, gap):
    vals = sorted(vals)
    out, cur = [], [vals[0]]
    for v in vals[1:]:
        if v - cur[-1] > gap:
            out.append(cur)
            cur = [v]
        else:
            cur.append(v)
    out.append(cur)
    return out


def tick_lines(xs):
    """프레임선을 빼고 10배 간격 눈금선만 남긴다(이웃 간격이 최빈 간격과 맞는 선)."""
    gaps = np.diff(xs)
    med = np.median(gaps[gaps > 25]) if (gaps > 25).any() else np.median(gaps)
    keep = []
    for i, x in enumerate(xs):
        nb = []
        if i > 0:
            nb.append(xs[i] - xs[i - 1])
        if i < len(xs) - 1:
            nb.append(xs[i + 1] - xs[i])
        if any(abs(g - med) < 1.5 for g in nb):
            keep.append(x)
    return keep


out = {}
for pg, name in PAGES.items():
    p = doc[pg - 1]
    words = p.get_text("words")
    vg, hg, curves, legend = [], [], [], []
    for d in p.get_drawings():
        col = tuple(round(v, 2) for v in (d["color"] or ()))
        if d["type"] == "s" and col == G and len(d["items"]) == 1:
            a, b = d["items"][0][1], d["items"][0][2]
            if abs(a.x - b.x) < 0.01:
                vg.append((a.x, min(a.y, b.y), max(a.y, b.y)))
            elif abs(a.y - b.y) < 0.01:
                hg.append((a.y, min(a.x, b.x), max(a.x, b.x)))
        elif d["type"] == "s" and col not in (G, (0.0, 0.0, 0.0)) and d["items"] and all(it[0] == "l" for it in d["items"]):
            pts = [(it[1].x, it[1].y) for it in d["items"]] + [(d["items"][-1][2].x, d["items"][-1][2].y)]
            if len(pts) == 3 and len({round(q[1], 1) for q in pts}) == 1:
                legend.append((col, pts[0][0], pts[0][1]))
            else:
                curves.append((col, pts))
    # 패널: 가로 격자선의 x 범위(프레임 폭)와 y 묶음으로 나눈다
    exts = sorted({(round(h[1], 1), round(h[2], 1)) for h in hg if h[2] - h[1] > 100})
    panels = []
    for (fl0, fr0) in exts:
        hys = sorted(h[0] for h in hg if abs(h[1] - fl0) < 0.2 and abs(h[2] - fr0) < 0.2)
        for yg in groups(hys, 40):
            y0, ybot = min(yg), max(yg)
            xg = sorted({round(v[0], 1) for v in vg if fl0 - 0.5 <= v[0] <= fr0 + 0.5 and v[1] < ybot and v[2] > y0})
            if len(xg) < 4:
                continue
            ticks = tick_lines(xg)
            if len(ticks) != 4:
                continue
            frame_l, frame_r = min(xg), max(xg)
            hs = sorted({round(h[0], 1) for h in hg if frame_l - 3 <= h[1] and h[2] <= frame_r + 3 and y0 - 3 <= h[0] <= ybot + 3})
            yt = []
            for h in hs:
                c = [w for w in words if abs((w[1] + w[3]) / 2 - h) < 2.2 and w[2] <= frame_l + 1 and w[0] > frame_l - 45]
                try:
                    yt.append((h, float(c[-1][4].replace("−", "-"))))
                except (IndexError, ValueError):
                    pass
            if len(yt) < 3:
                continue
            A = np.polyfit([a for a, _ in yt], [b for _, b in yt], 1)
            resid = max(abs(np.polyval(A, a) - b) for a, b in yt)
            title = " ".join(w[4] for w in words if frame_l <= w[0] <= frame_r and y0 - 14 <= w[1] <= y0 + 1)
            panels.append(dict(frame=(frame_l, frame_r, y0, ybot), ticks=ticks, A=A, resid=resid, title=title))
    panels.sort(key=lambda q: (round(q["frame"][2] / 50), q["frame"][0]))
    res = []
    for k, pn in enumerate(panels):
        fl, fr, yt_, yb = pn["frame"]
        t = pn["ticks"]
        dec = (t[-1] - t[0]) / 3.0
        e0 = -1 if pg in MULT_PAGES else -4
        conv_x = lambda x: e0 + (x - t[0]) / dec
        conv_y = lambda y: float(np.polyval(pn["A"], y))
        lg = [(c, x, y) for c, x, y in legend if fl - 15 <= x <= fr and y > yb - 2]
        lg.sort(key=lambda q: (round(q[2]), q[1]))
        labels = {}
        for c, x, y in lg:
            nxt = [q[1] for q in lg if abs(q[2] - y) < 2 and q[1] > x + 5]
            xmax = min(nxt) - 3 if nxt else x + 200
            ws = sorted([w for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and x + 8 < w[0] < xmax], key=lambda w: w[0])
            labels[c] = " ".join(w[4] for w in ws)
        cs = []
        for col, pts in curves:
            xs = [q[0] for q in pts]
            if not (fl - 60 <= np.mean(xs) <= fr + 10) or not (yt_ - 12 <= np.mean([q[1] for q in pts]) <= yb + 5) and not any(yt_ - 12 <= q[1] <= yb + 5 for q in pts):
                continue
            if not (fl - 60 <= min(xs) and max(xs) <= fr + 8):
                continue
            cs.append(dict(color=list(col), label=labels.get(col, "?"),
                           pts=[dict(log10x=round(conv_x(x), 3), loss=round(conv_y(y), 4), in_axes=bool(fl - 0.3 <= x and y >= yt_ - 0.3)) for x, y in pts]))
        res.append(dict(panel=k, title=pn["title"], tick_resid_loss=round(pn["resid"], 5), curves=cs))
    out[name] = dict(page=pg, panels=res)
(ROOT / "analysis" / "vector_figs.json").write_text(json.dumps(out, indent=1))
for n, v in out.items():
    print(n, "page", v["page"])
    for pn in v["panels"]:
        print("  panel", pn["panel"], repr(pn["title"]), "resid", pn["tick_resid_loss"])
        for c in pn["curves"]:
            print("    ", c["label"][:55], [(q["log10x"], q["loss"]) for q in c["pts"]][:12])
