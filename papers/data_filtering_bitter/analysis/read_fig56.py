"""그림 5 아래(교차점: 풀 크기 대 N*)와 그림 6(계산 목표 대 풀 크기)의 마커를 PDF 벡터에서 읽는다.
입력: paper/paper.pdf (arXiv v1). 출력: analysis/fig56_reads.json
눈금 보정: 축 눈금선(큰 눈금) 좌표. 검산: 그림 5의 에폭 글자(N*/풀 크기)와 그림 6의 별 표시 값(3.6e30, 9.0e29).
"""
import json, math, os
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "paper", "paper.pdf")
page = pymupdf.open(PDF)[6]
draws = page.get_drawings()
words = page.get_text("words")


def center(r):
    return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


# ---------- 그림 6 ----------
# x: 1e9 눈금 x=380.8, 1e15 눈금 x=496.95 (큰 눈금 7개)  / y: 1e17 y=613.34, 1e31 y=526.76
fx0, fx1 = 380.8, 496.95
fy0, fy1 = 613.34, 526.76
def f6x(px): return 9 + (px - fx0) / (fx1 - fx0) * 6
def f6y(py): return 17 + (fy0 - py) / (fy0 - fy1) * 14

orange6, blue6, lines6, stars6 = [], [], {}, []
for d in draws:
    r = d["rect"]
    if not (340 < r.x0 < 510 and 505 < r.y0 < 625):
        continue
    fill = tuple(round(v, 2) for v in (d.get("fill") or ()))
    col = tuple(round(v, 2) for v in (d.get("color") or ()))
    if d["type"] == "fs" and fill == (0.84, 0.37, 0.0) and r.width < 3.5 and len(d["items"]) == 8:
        orange6.append(center(r))
    elif d["type"] == "fs" and fill == (0.0, 0.45, 0.7) and len(d["items"]) == 1 and r.width < 3.5:
        blue6.append(center(r))
    elif d["type"] == "s" and len(d["items"]) == 99 and col in [(0.84, 0.37, 0.0), (0.0, 0.45, 0.7)]:
        lines6["orange" if col[0] > 0.5 else "blue"] = [(it[1].x, it[1].y) for it in d["items"]] + [(d["items"][-1][2].x, d["items"][-1][2].y)]
    elif d["type"] == "fs" and fill in [(0.84, 0.37, 0.0), (0.0, 0.45, 0.7)] and len(d["items"]) == 10:
        stars6.append((("orange" if fill[0] > 0.5 else "blue"),) + center(r))

out = {"fig6": {}}
for name, pts in [("orange_600tok_per_param", orange6), ("blue_4epoch", blue6)]:
    out["fig6"][name] = [dict(pool=10 ** f6x(x), compute=10 ** f6y(y)) for x, y in sorted(pts)]
out["fig6"]["stars"] = [dict(color=c, pool=10 ** f6x(x), compute=10 ** f6y(y)) for c, x, y in stars6]
out["fig6"]["lines"] = {k: [dict(logpool=f6x(x), logcompute=f6y(y)) for x, y in v[::98]] for k, v in lines6.items()}

# ---------- 그림 5 아래 ----------
panel_label_center = {"80M": (157.0 + 166.5) / 2, "330M": (242.6 + 252.1) / 2, "1B": (328.2 + 337.8) / 2, "7B": (413.9 + 423.4) / 2}
x_dec = 13.02
y8, y_dec = 282.5, 10.97
def f5x(px, p): return 8 + (px - (panel_label_center[p] + 0.21)) / x_dec
def f5y(py): return 8 + (y8 - py) / y_dec
panel_of = lambda px: "80M" if px < 200 else "330M" if px < 290 else "1B" if px < 380 else "7B"
fig5 = {p: [] for p in panel_label_center}
for d in draws:
    r = d["rect"]
    if not (200 < r.y0 < 285 and 1.5 < r.width < 8 and r.height < 8):
        continue
    fill = tuple(round(v, 2) for v in (d.get("fill") or ()))
    if d["type"] == "fs" and len(d["items"]) in (8, 10):
        x, y = center(r)
        p = panel_of(x)
        kind = "projected" if fill == (1.0, 1.0, 1.0) else ("star" if len(d["items"]) == 10 else "empirical")
        fig5[p].append(dict(kind=kind, pool=10 ** f5x(x, p), N_star=10 ** f5y(y)))
for p in fig5:
    fig5[p].sort(key=lambda t: t["pool"])
    for t in fig5[p]:
        t["epochs"] = t["N_star"] / t["pool"]
out["fig5_bottom"] = fig5
with open(os.path.join(HERE, "fig56_reads.json"), "w") as fh:
    json.dump(out, fh, indent=1)

print("fig6 orange (600 tok/param):")
for t in out["fig6"]["orange_600tok_per_param"]:
    print("  pool %.3g  compute %.3g" % (t["pool"], t["compute"]))
print("fig6 blue (4 epoch):")
for t in out["fig6"]["blue_4epoch"]:
    print("  pool %.3g  compute %.3g" % (t["pool"], t["compute"]))
print("stars:", [(s["color"], "%.3g" % s["pool"], "%.3g" % s["compute"]) for s in out["fig6"]["stars"]])
for p, v in fig5.items():
    print("fig5", p)
    for t in v:
        print("  %-9s pool %.3g  N* %.3g  epochs %.2f" % (t["kind"], t["pool"], t["N_star"], t["epochs"]))
