"""논문 그림의 값을 PDF 벡터 도형에서 읽어 analysis/fig_reads.json 으로 저장한다 (pymupdf, numpy).

읽는 그림: 그림 2(효율 이득 점 5개 x 6칸), 그림 1 오른쪽·그림 7 오른쪽(전처리 주기 대 최종 손실),
그림 7 왼쪽(주기 대 오버헤드), 그림 4 왼쪽(배치 크기 대 목표 손실까지 단계 수), 그림 5(긴 학습), 그림 1·3의 짧은 일정 곡선 끝.
축 눈금 글자의 가운데 좌표와 값을 직선(로그축은 로그 변환 뒤)으로 맞춰 좌표를 값으로 바꾼다. 읽기 오차는 0.0005 손실 단위 안팎이다.
필요: paper/paper.pdf (arXiv:2409.11321 v2). 실행: python3 analysis/read_figs.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
COL = {(0.21568627655506134, 0.4941176474094391, 0.7215686440467834): "blue",
       (0.3019607961177826, 0.686274528503418, 0.29019609093666077): "green",
       (1.0, 0.49803921580314636, 0.0): "orange"}


def shapes(pn):
    out = []
    for d in doc[pn - 1].get_drawings():
        c = d.get("color") or d.get("fill")
        if c is None or tuple(c) not in COL:
            continue
        out.append((COL[tuple(c)], d["type"], len(d["items"]), d["rect"], d))
    return out


def words(pn):
    return [(((w[0] + w[2]) / 2), ((w[1] + w[3]) / 2), w[4]) for w in doc[pn - 1].get_text("words")]


def fit(pairs, log=False):
    """(좌표, 값) 쌍들에서 값 = a*좌표 + b (log면 log2 값)."""
    p = np.array([c for c, _ in pairs], float)
    v = np.array([np.log2(x) if log else x for _, x in pairs], float)
    a, b = np.polyfit(p, v, 1)
    r = float(np.max(np.abs(a * p + b - v)))
    return (lambda c: (2 ** (a * c + b)) if log else (a * c + b)), r


def ylab(pn, x0, x1, y0, y1):
    pairs = []
    for cx, cy, t in words(pn):
        if x0 <= cx <= x1 and y0 <= cy <= y1 and re.fullmatch(r"\d+(\.\d+)?", t):
            pairs.append((cy, float(t)))
    return pairs


def ctr(rect):
    return ((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)


out = {}

# ---------------- 그림 2 (8쪽) ----------------
sh = shapes(8)
panels = []
for row, (ya, yb) in enumerate([(70, 255), (270, 450)]):
    for col, (xa, xb) in enumerate([(80, 103), (232, 254), (385, 406)]):
        panels.append((row, col, xa, xb, ya, yb))
# 그림 안의 panel 순서: 위 줄 3칸(단계), 아래 줄 3칸(벽시계)
mk = [s for s in sh if s[1] == "fs" and s[2] == 3 and s[0] == "orange"]
bl = [s for s in sh if s[0] == "blue" and s[1] == "s" and s[2] == 1]
gr = [s for s in sh if s[0] == "green" and s[1] == "s" and s[2] == 1]
bm = [s for s in sh if s[0] == "blue" and s[1] == "fs" and s[2] == 8]
gm = [s for s in sh if s[0] == "green" and s[1] == "fs" and s[2] == 8]
names = ["360m_2m", "660m_2m", "360m_256k"]
fig2 = {}
for (row, col, xa, xb, ya, yb) in panels:
    xlo, xhi = [(100, 232), (252, 384), (404, 536)][col]
    ylo, yhi = [(86, 242), (288, 444)][row]
    # 이 칸의 y 눈금 글자: 위 줄은 y<260, 아래 줄은 y>270. 아래 줄 2.92, 2.94 같은 위쪽 눈금도 포함
    pairs = ylab(8, xa, xb, 70 if row == 0 else 270, 255 if row == 0 else 450)
    yval, resid = fit(pairs)
    inside = lambda r: xlo - 1 <= r.x0 and r.x1 <= xhi + 8 and ylo - 4 <= r.y0 and r.y1 <= yhi + 60
    pts = sorted([ctr(s[3]) for s in mk if xlo - 6 <= ctr(s[3])[0] <= xhi + 6 and ylo <= ctr(s[3])[1] <= yhi + 8])
    pts = [p for p in pts if len(pts) == 5 or True][:5]
    assert len(pts) == 5, (row, col, pts)
    yin = lambda r: ylo - 3 <= r.y0 <= yhi + 3
    hb = [s for s in bl if xlo - 2 <= s[3].x0 <= xhi and s[3].width > 1 and s[3].height < 0.01 and yin(s[3])]
    hg = [s for s in gr if xlo - 2 <= s[3].x0 <= xhi and s[3].width > 1 and s[3].height < 0.01 and yin(s[3])]
    vb = [s for s in bl if xlo - 2 <= s[3].x0 <= xhi and s[3].width < 0.01 and yin(s[3])]
    vg = [s for s in gr if xlo - 2 <= s[3].x0 <= xhi and s[3].width < 0.01 and yin(s[3])]
    adamw_y = hb[0][3].y0
    shamp_y = hg[0][3].y0
    # x 보정
    if row == 0:
        xval, _ = fit([(pts[0][0], 0.5), (pts[4][0], 1.0)])
    else:
        am = [ctr(s[3]) for s in bm if xlo - 2 <= ctr(s[3])[0] <= xhi + 6 and ylo <= ctr(s[3])[1] <= yhi + 60][0]
        # 벽시계 칸: AdamW 점이 1.0, 눈금 글자(첫 값)가 SOAP가 AdamW 손실에 닿는 위치의 세로선
        first = min(s[3].x0 for s in vb)
        wl = [(cx, cy, t) for cx, cy, t in words(8) if 440 < cy < 456 and xlo - 5 < cx < xhi + 5]
        lab = sorted([(cx, float(t)) for cx, cy, t in wl if re.fullmatch(r"\d\.\d+", t)])
        xval, _ = fit([(lab[0][0], lab[0][1]), (am[0], 1.0)])
    soap = [{"x": float(xval(p[0])), "loss": float(yval(p[1]))} for p in pts]
    vlines_b = sorted(float(xval(s[3].x0)) for s in vb)
    vlines_g = sorted(float(xval(s[3].x0)) for s in vg)
    fig2[f"{names[col]}_{'steps' if row == 0 else 'wall'}"] = {
        "soap_points": soap, "adamw_loss": float(yval(adamw_y)), "shampoo_loss": float(yval(shamp_y)),
        "vline_blue_x(SOAP가 AdamW 손실에 닿는 위치)": vlines_b, "vline_green_x(Shampoo 손실에 닿는 위치 및 Shampoo 점)": vlines_g,
        "y_fit_resid": resid}
out["fig2"] = fig2

# ---------------- 그림 1 오른쪽(3쪽)·그림 7 오른쪽(13쪽): 주기 대 최종 손실 ----------------
def freq_panel(pn, xa, xb, ylo, yhi):
    s = shapes(pn)
    yv, r = fit(ylab(pn, xa, xb, ylo, yhi))
    freqs = [1, 3, 10, 32, 100]
    res = {"y_fit_resid": r}
    for color in ("orange", "green"):
        pts = sorted([ctr(x[3]) for x in s if x[0] == color and x[1] == "fs" and x[2] == 3 and ctr(x[3])[0] > xb and ctr(x[3])[1] < 245])
        pts = pts[:5]
        res[color] = [{"freq": f, "loss": float(yv(p[1]))} for f, p in zip(freqs, pts)]
    hb = [x for x in s if x[0] == "blue" and x[1] == "s" and x[2] == 1 and x[3].x0 > xb and x[3].width > 50 and x[3].height < 0.01]
    res["adamw_loss"] = float(yv(hb[0][3].y0))
    return res


out["fig1_right_360m_freq(orange=SOAP, green=Shampoo)"] = freq_panel(3, 392, 407, 90, 232)
out["fig7_right_360m_freq(orange=SOAP QR, green=Shampoo; eigh=분홍은 읽지 않음)"] = freq_panel(13, 317, 330, 85, 212)

# ---------------- 그림 7 왼쪽(13쪽): 오버헤드 % (로그 축) ----------------
s13 = shapes(13)
yl = [(cy, float(t)) for cx, cy, t in words(13) if 100 < cx < 112 and 70 < cy < 230 and re.fullmatch(r"\d+", t)]
yv, r = fit(yl, log=True)
xl = [(cx, np.log10(float(t))) for cx, cy, t in words(13) if 215 < cy < 230 and 100 < cx < 300 and t in ("100", "101", "102")]
pts = sorted([ctr(x[3]) for x in s13 if x[0] == "orange" and x[1] == "fs" and x[2] == 8 and ctr(x[3])[1] < 220])
# 가로축 값: 눈금 글자 "100","101","102"는 10^0, 10^1, 10^2 의 지수 표기가 한 줄로 합쳐진 것. 점 5개는 주기 1,3,10,32,100.
out["fig7_left_overhead_pct_over_adamw"] = {"y_fit_resid_log2": r, "points": [{"freq": f, "overhead_pct": float(yv(p[1]))} for f, p in zip([1, 3, 10, 32, 100], pts)]}

# ---------------- 그림 4 왼쪽(10쪽): 목표 손실 2.842까지 단계 수 ----------------
s10 = shapes(10)
yl = [(cy, float(t)) for cx, cy, t in words(10) if cx < 108 and 90 < cy < 250 and t in ("3125", "6250", "12500", "25000")]
yv, r = fit(yl, log=True)
batches = [256, 512, 1024, 2048]
res = {"y_fit_resid_log2": r}
for color in ("blue", "orange"):
    pts = sorted([ctr(x[3]) for x in s10 if x[0] == color and x[1] == "fs" and x[2] == 3 and ctr(x[3])[0] < 300])
    res[{"blue": "adamw", "orange": "soap"}[color]] = [{"batch_k": b, "steps_to_2.842": float(yv(p[1]))} for b, p in zip(batches, pts)]
out["fig4_left_steps_to_loss_2.842"] = res

# ---------------- 그림 5(11쪽): 긴 학습(100x) 최종 손실 대 단계 비율 ----------------
s11 = shapes(11)
yv, r = fit([(cy, float(t)) for cx, cy, t in words(11) if cx < 108 and 100 < cy < 300 and re.fullmatch(r"2\.\d+", t)])
res = {"y_fit_resid": r}
hb = [x for x in s11 if x[0] == "blue" and x[1] == "s" and x[2] == 1 and x[3].width > 50][0]
res["adamw_final_loss_left_panel"] = float(yv(hb[3].y0))
pts = sorted([ctr(x[3]) for x in s11 if x[0] == "orange" and x[1] == "fs" and x[2] == 3 and ctr(x[3])[0] < 310])
res["soap_points_left_panel(steps fraction 0.5,0.75,1.0)"] = [{"frac": f, "loss": float(yv(p[1]))} for f, p in zip([0.5, 0.75, 1.0], pts)]
out["fig5_long_run_100x"] = res

# ---------------- 그림 1(3쪽)·그림 3(9쪽): 짧은 일정 곡선의 끝 단계 수 ----------------
def curve_ends(pn, xlabels, ycal_words, label):
    xv, r = fit(xlabels)
    yv, ry = fit(ycal_words)
    res = {}
    for color, typ, n, rect, d in shapes(pn):
        if n > 500 and typ == "s":
            pts = [it[2] for it in d["items"] if it[0] == "l"]
            res.setdefault(color, []).append({"end_x_steps": float(xv(pts[-1].x)), "end_loss_(smoothed curve)": float(yv(pts[-1].y)), "n_items": n})
    return {"x_fit_resid": r, "y_fit_resid": ry, "curves": res}


# 3쪽(그림 1) 왼쪽 칸: 660m, 단계 수 1600..6400
xl = [(cx, float(t)) for cx, cy, t in words(3) if 235 < cy < 246 and 110 < cx < 232 and t in ("1600", "3200", "4800", "6400")]
yl = [(cy, float(t)) for cx, cy, t in words(3) if 80 < cx < 96 and 85 < cy < 235 and re.fullmatch(r"\d\.\d", t)]
c = curve_ends(3, xl, yl, "fig1_left")
# 왼쪽 칸 곡선만(x<230)
for k in c["curves"]:
    c["curves"][k] = [q for q in c["curves"][k]]
out["fig1_left_660m_curve_ends(단계)"] = c
xl = [(cx, float(t)) for cx, cy, t in words(9) if 236 < cy < 250 and 140 < cx < 312 and t in ("800", "1600", "2400", "3200")]
yl = [(cy, float(t)) for cx, cy, t in words(9) if 80 < cx < 96 and 85 < cy < 245 and re.fullmatch(r"\d\.\d", t)]
out["fig3_left_360m_curve_ends(단계)"] = curve_ends(9, xl, yl, "fig3_left")

(ROOT / "analysis" / "fig_reads.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False)[:9000])
