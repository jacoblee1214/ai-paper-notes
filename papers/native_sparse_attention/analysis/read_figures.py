"""논문 그림 1, 4, 6, 7의 벡터 그래픽에서 막대 높이와 곡선 점을 읽어 숫자로 바꾼다 (analysis/fig_reads.json).

논문 PDF(paper/paper.pdf, arXiv v2)가 필요하다: curl -L -o paper/paper.pdf https://arxiv.org/pdf/2502.11089v2
눈금(축 격자선, 눈금 글자 중심) 좌표로 쪽 좌표(pt)를 값으로 환산한다.
막대 읽기 오차는 약 0.2 pt(그림 6 앞쪽 패널 약 1.5 ms, 뒤쪽 패널 약 4 ms), 곡선은 눈금 글자 중심 기준이라 절대값 오차 약 0.03(두 곡선의 차이는 같은 보정이라 상쇄된다).
그림 5(바늘 찾기)는 래스터 이미지라 읽지 않는다.

실행: python3 -I analysis/read_figures.py   (pymupdf, numpy)
"""
import json
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
out = {}


def rnd(c):
    return tuple(round(x, 2) for x in c)


# ---- 그림 6 (13쪽): 쌓은 막대. 앞쪽 패널(순전파)은 격자선 y=345.1(0 ms)과 216.6(1000 ms), 뒤쪽 패널(역전파)은 y=345.1(0)과 220.2(2500)
p = doc[12]
BLUE, ORANGE, GREEN = (0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17)
bars = {"blue": [], "orange": [], "green": []}
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and 3 < r.y0 < 346 and 150 < r.y0 and r.width > 8 and r.width < 12 and r.y1 <= 345.2:
        c = rnd(f)
        if c == BLUE:
            bars["blue"].append(r)
        elif c == ORANGE:
            bars["orange"].append(r)
        elif c == GREEN:
            bars["green"].append(r)
for k in bars:
    bars[k].sort(key=lambda r: r.x0)
lens = ["8k", "16k", "32k", "64k"]
fig6 = {"forward_ms": {}, "backward_ms": {}}
per_pt_f = 1000 / (345.1 - 216.6)
per_pt_b = 2500 / (345.1 - 220.2)
for panel, per_pt, xlo, xhi in (("forward_ms", per_pt_f, 180, 300), ("backward_ms", per_pt_b, 330, 446)):
    bl = [r for r in bars["blue"] if xlo < r.x0 < xhi]
    og = [r for r in bars["orange"] if xlo < r.x0 < xhi]
    gr = [r for r in bars["green"] if xlo < r.x0 < xhi]
    for i, L in enumerate(lens):
        fa2 = bl[i].height * per_pt
        sp = og[i].height * per_pt  # 주황 = 희소 선택 attention 커널(범례 확인)
        cw = gr[i].height * per_pt  # 초록 = 압축 + 윈도 attention(범례 확인)
        fig6[panel][L] = {"FA2": round(fa2, 1), "NSA_cmp_win": round(cw, 1), "NSA_sparse": round(sp, 1), "NSA_total": round(cw + sp, 1), "speedup": round(fa2 / (cw + sp), 2)}
out["fig6"] = fig6

# ---- 그림 1 (2쪽): 왼쪽 막대(점수)는 0.0=252.6, 눈금 글자 중심으로 0.1당 22.4 pt. 오른쪽(속도)은 1.0× 막대 높이 10.4 pt가 기준
p = doc[1]
per_unit = (252.6 - (134.9 + 146.7) / 2) / 0.5  # 0.5 눈금 글자 중심
LIGHT, SALMON = (1.0, 0.75, 0.48), (0.98, 0.5, 0.44)
lb = []
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and 140 < r.x0 < 290 and r.width > 10 and r.width < 16 and r.y1 > 252:
        lb.append((r.x0, rnd(f), (252.6 - r.y0) / per_unit))
lb.sort()
names = ["General", "LongBench", "Reasoning"]
fig1 = {"scores": {}}
for i, n in enumerate(names):
    full = [v for x, c, v in lb if c == LIGHT][i]
    nsa = [v for x, c, v in lb if c == SALMON][i]
    fig1["scores"][n] = {"Full": round(full, 3), "NSA": round(nsa, 3)}
rb = []
for dr in p.get_drawings():
    f, r = dr.get("fill"), dr["rect"]
    if f and 330 < r.x0 < 450 and r.width > 10 and r.width < 16 and abs(r.y1 - 252.6) < 0.5:
        rb.append((r.x0, rnd(f), r.height))
rb.sort()
base = [h for x, c, h in rb if c == LIGHT]
nsa_h = [h for x, c, h in rb if c == SALMON]
fig1["speedup"] = {n: round(h / base[i], 2) for i, (n, h) in enumerate(zip(["Decode", "Forward", "Backward"], nsa_h))}
out["fig1"] = fig1


# ---- 그림 4 (10쪽, 27B 손실 곡선)과 그림 7 (15쪽, 3B 손실 곡선): 꺾은선 점
def polyline(dr):
    pts = []
    for it in dr["items"]:
        if it[0] == "l":
            pts += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
    return pts


def curve_at(pts, x_of_step, steps):
    xs = np.array([q[0] for q in pts])
    ys = np.array([q[1] for q in pts])
    res = []
    for s in steps:
        x = x_of_step(s)
        m = np.abs(xs - x) < 1.0  # 1 pt 안의 점들(약 190 스텝 폭)의 평균
        res.append(ys[m].mean() if m.any() else np.nan)
    return np.array(res)


p = doc[9]
yc = lambda y: 1.5 + (329.8 - y) / ((329.8 - 96.2) / 2.5)
xs0, xs60 = 144.35, 465.35
xof = lambda s: xs0 + (xs60 - xs0) * s / 60000
drs = [dr for dr in p.get_drawings() if len(dr["items"]) > 1000]
full4 = next(polyline(dr) for dr in drs if rnd(dr["color"]) == BLUE)
nsa4 = next(polyline(dr) for dr in drs if rnd(dr["color"]) == ORANGE)
steps = [5000, 10000, 20000, 30000, 40000, 50000, 58000]
f_l = [round(float(yc(v)), 3) for v in curve_at(full4, xof, steps)]
n_l = [round(float(yc(v)), 3) for v in curve_at(nsa4, xof, steps)]
out["fig4_loss_27B"] = {"steps": steps, "full": f_l, "nsa": n_l, "diff_nsa_minus_full": [round(a - b, 3) for a, b in zip(n_l, f_l)]}

p = doc[14]
# 그림 7 눈금: 3.2(위)와 2.2(아래) 글자 위치를 쓴다
words = {w[4]: (w[1] + w[3]) / 2 for w in p.get_text("words") if 80 < w[0] < 95 and 90 < w[1] < 245}
y32, y22 = words["3.2"], words["2.2"]
yc7 = lambda y: 2.2 + (y22 - y) / (y22 - y32)
xw = {w[4]: (w[0] + w[2]) / 2 for w in p.get_text("words") if 90 < w[0] < 310 and 239 < w[1] < 241}
x0_, x30_ = xw["0"], xw["30000"]
xof7 = lambda s: x0_ + (x30_ - x0_) * s / 30000
drs = [dr for dr in p.get_drawings() if len(dr["items"]) > 1000]
cmap = {rnd(dr["color"]): polyline(dr) for dr in drs}
steps7 = [5000, 10000, 15000, 20000, 25000, 29000]
names7 = {BLUE: "full", ORANGE: "aux_loss_learnable", GREEN: "heuristic_parameter_free", (0.84, 0.15, 0.16): "nsa"}
res7 = {}
for c, nm in names7.items():
    res7[nm] = [round(float(yc7(v)), 3) for v in curve_at(cmap[c], xof7, steps7)]
out["fig7_loss_3B"] = {"steps": steps7, **res7}

(ROOT / "analysis" / "fig_reads.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
