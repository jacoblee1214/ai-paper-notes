"""ACL Anthology 판(paper/anthology.pdf)의 그림 1, 5, 6, 7 벡터 그래픽에서 막대와 곡선 값을 읽어
arXiv v2 판에서 읽은 값(analysis/fig_reads.json)과 대조한다 (analysis/fig_reads_anthology.json).

Anthology 판의 그림 번호: 그림 5 = 커널 시간(arXiv 그림 6), 그림 6 = 27B 손실(arXiv 그림 4), 그림 7 = 3B 손실(arXiv 그림 7).
눈금은 격자선(막대)과 눈금 글자 중심(곡선)으로 환산한다. 읽기 오차는 막대 약 0.1 pt(1–2 ms 안), 곡선 약 0.01 손실.
Anthology PDF: curl -L -o paper/anthology.pdf https://aclanthology.org/2025.acl-long.1126.pdf
실행: python3 analysis/read_figures_anthology.py   (pymupdf, numpy)
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "anthology.pdf")
arx = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())
rnd = lambda c: tuple(round(x, 2) for x in c)
BLUE, ORANGE, GREEN, RED = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16)
out = {}

# ---- 그림 5 (8쪽): 쌓은 막대. 왼쪽 패널 순전파 격자선 y=192.70(0)과 93.86(1000 ms), 오른쪽 패널 역전파 192.70(0)과 96.61(2500 ms)
p = doc[7]
bars = {"blue": [], "orange": [], "green": []}
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and 5 < r.width < 14 and 175 < r.y1 <= 192.8 and r.height > 0.05:
        c = rnd(f)
        key = {BLUE: "blue", ORANGE: "orange", GREEN: "green"}.get(c)
        if key:
            bars[key].append(r)
for k in bars:
    bars[k].sort(key=lambda r: r.x0)
lens = ["8k", "16k", "32k", "64k"]
fig5 = {"forward_ms": {}, "backward_ms": {}}
for panel, per_pt, xlo, xhi in (("forward_ms", 1000 / (192.70 - 93.86), 95, 190), ("backward_ms", 2500 / (192.70 - 96.61), 205, 300)):
    bl = [r for r in bars["blue"] if xlo < r.x0 < xhi]
    og = [r for r in bars["orange"] if xlo < r.x0 < xhi]
    gr = [r for r in bars["green"] if xlo < r.x0 < xhi]
    for i, L in enumerate(lens):
        fa2 = bl[i].height * per_pt
        sp = og[i].height * per_pt
        # 8k 앞쪽 패널의 초록 막대는 높이가 0.05 pt 미만이라 없을 수 있다
        gx = [r for r in gr if abs(r.x0 - og[i].x0) < 1.0]
        cw = gx[0].height * per_pt if gx else 0.0
        fig5[panel][L] = {"FA2": round(fa2, 1), "NSA_cmp_win": round(cw, 1), "NSA_sparse": round(sp, 1), "NSA_total": round(cw + sp, 1),
                          "speedup": round(fa2 / (cw + sp), 2) if cw + sp else None}
out["fig5_kernel"] = fig5

# ---- 그림 1 (1쪽): 왼쪽 점수 막대는 0.0 = 339.59, 눈금 글자로 단위를 환산. 오른쪽은 1.0x 막대 높이가 기준
p = doc[0]
tick = {w[4]: (w[1] + w[3]) / 2 for w in p.get_text("words") if 300 < w[0] < 335 and 240 < w[1] < 345}
LIGHT, SALMON = (1.0, 0.75, 0.48), (0.98, 0.5, 0.44)
lb = sorted((r.x0, rnd(f), r.height) for dr in p.get_drawings() for f, r in [(dr.get("fill"), dr["rect"])]
            if f and 334 < r.x0 < 405 and 9 < r.width < 10.5 and abs(r.y1 - 339.59) < 0.1)
# 눈금 글자 "0.0".."0.6"로 pt/단위를 구한다
tv = sorted((float(k), v) for k, v in tick.items() if k.replace(".", "").isdigit())
per_unit = (tv[0][1] - tv[-1][1]) / (tv[-1][0] - tv[0][0]) if len(tv) >= 2 else None
fig1 = {"axis_ticks_read": [t for t, _ in tv]}
if per_unit:
    names = ["General", "LongBench", "Reasoning"]
    full = [h / per_unit for x, c, h in lb if c == LIGHT]
    nsa = [h / per_unit for x, c, h in lb if c == SALMON]
    fig1["scores"] = {n: {"Full": round(full[i], 3), "NSA": round(nsa[i], 3)} for i, n in enumerate(names)}
rb = sorted((r.x0, rnd(f), r.height) for dr in p.get_drawings() for f, r in [(dr.get("fill"), dr["rect"])]
            if f and 440 < r.x0 < 530 and 9 < r.width < 10.5 and abs(r.y1 - 339.59) < 0.1)
base = [h for x, c, h in rb if c == LIGHT]
nsa_h = [h for x, c, h in rb if c == SALMON]
fig1["speedup"] = {n: round(h / base[i], 2) for i, (n, h) in enumerate(zip(["Decode", "Forward", "Backward"], nsa_h))}
out["fig1"] = fig1


def polyline(dr):
    pts = []
    for it in dr["items"]:
        if it[0] == "l":
            pts += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
    return pts


def curve_at(pts, x_of_step, steps):
    xs = np.array([q[0] for q in pts]); ys = np.array([q[1] for q in pts])
    res = []
    for s in steps:
        m = np.abs(xs - x_of_step(s)) < 1.0
        res.append(ys[m].mean() if m.any() else np.nan)
    return np.array(res)


def words_at(p, xr, yr):
    return {w[4]: ((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in p.get_text("words") if xr[0] < w[0] < xr[1] and yr[0] < w[1] < yr[1]}


# ---- 그림 6 (13쪽, 27B 손실): y 눈금 글자 2.0과 4.0, x 눈금 글자 0과 60000
p = doc[12]
wy = words_at(p, (150, 160), (60, 260)); wx = words_at(p, (150, 460), (285, 295))
y20, y40 = wy["2.0"][1], wy["4.0"][1]
yc = lambda y: 2.0 + (y20 - y) / (y20 - y40) * 2.0
x0, x60 = wx["0"][0], wx["60000"][0]
xof = lambda s: x0 + (x60 - x0) * s / 60000
drs = [dr for dr in p.get_drawings() if len(dr["items"]) > 1000]
cm = {rnd(dr["color"]): polyline(dr) for dr in drs}
steps = arx["fig4_loss_27B"]["steps"]
f_l = [round(float(yc(v)), 3) for v in curve_at(cm[BLUE], xof, steps)]
n_l = [round(float(yc(v)), 3) for v in curve_at(cm[ORANGE], xof, steps)]
out["fig6_loss_27B"] = {"steps": steps, "full": f_l, "nsa": n_l, "diff_nsa_minus_full": [round(a - b, 3) for a, b in zip(n_l, f_l)]}

# ---- 그림 7 (14쪽, 3B 손실): y 눈금 글자 2.2와 3.2, x 눈금 글자 0과 30000
p = doc[13]
wy = words_at(p, (320, 328), (80, 222)); wx = words_at(p, (325, 525), (218, 228))
y22, y32 = wy["2.2"][1], wy["3.2"][1]
yc7 = lambda y: 2.2 + (y22 - y) / (y22 - y32)
x0, x30 = wx["0"][0], wx["30000"][0]
xof7 = lambda s: x0 + (x30 - x0) * s / 30000
drs = [dr for dr in p.get_drawings() if len(dr["items"]) > 1000]
cm = {rnd(dr["color"]): polyline(dr) for dr in drs}
steps7 = arx["fig7_loss_3B"]["steps"]
names7 = {BLUE: "full", ORANGE: "aux_loss_learnable", GREEN: "heuristic_parameter_free", RED: "nsa"}
out["fig7_loss_3B"] = {"steps": steps7, **{nm: [round(float(yc7(v)), 3) for v in curve_at(cm[c], xof7, steps7)] for c, nm in names7.items()}}

# ---- arXiv 판 값과 대조
cmp = {}
for panel in ("forward_ms", "backward_ms"):
    cmp[f"fig_kernel_{panel}_max_abs_diff_ms"] = max(
        abs(out["fig5_kernel"][panel][L][k] - arx["fig6"][panel][L][k]) for L in lens for k in ("FA2", "NSA_total"))
    cmp[f"fig_kernel_{panel}_speedup_anthology"] = {L: out["fig5_kernel"][panel][L]["speedup"] for L in lens}
    cmp[f"fig_kernel_{panel}_speedup_arxiv"] = {L: arx["fig6"][panel][L]["speedup"] for L in lens}
cmp["loss_27B_max_abs_diff"] = round(max(abs(a - b) for a, b in zip(f_l + n_l, arx["fig4_loss_27B"]["full"] + arx["fig4_loss_27B"]["nsa"])), 3)
cmp["loss_3B_max_abs_diff"] = round(max(abs(a - b) for k in ("full", "aux_loss_learnable", "heuristic_parameter_free", "nsa")
                                       for a, b in zip(out["fig7_loss_3B"][k], arx["fig7_loss_3B"][k])), 3)
if "scores" in out["fig1"]:
    cmp["fig1_scores_max_abs_diff"] = round(max(abs(out["fig1"]["scores"][n][k] - arx["fig1"]["scores"][n][k]) for n in out["fig1"]["scores"] for k in ("Full", "NSA")), 3)
cmp["fig1_speedup_anthology"] = out["fig1"]["speedup"]; cmp["fig1_speedup_arxiv"] = arx["fig1"]["speedup"]
out["compare_with_arxiv"] = cmp
(ROOT / "analysis" / "fig_reads_anthology.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
