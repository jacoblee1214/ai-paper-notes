"""원문 PDF의 벡터 그림에서 옵티마이저별 최종 검증 손실을 읽어 analysis/fig_points.json으로 저장한다.
대상: 그림 1(720M), 5(124M 소·대 배치), 6(124M 배치 512, 33.6B), 13(210M), 19(MoE 막대).
방법: 점 그림은 채워진 마커 경로의 경계 상자 중심(matplotlib 마커는 자료점 기준 대칭), 막대 그림은 막대 윗변.
세로축은 회색 가로 격자선과 눈금 글자(글자 중심이 격자선에서 2.3 pt 아래)로 선형 맞춤한다.
색 -> 옵티마이저 대응은 그림 5(b)·13·19의 범례 순서(마커 세로 위치)로 정하고 그림 1은 자체 범례로 정한다.
의존: pymupdf, numpy. 실행: python3 analysis/digitize_figs.py
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
doc = pymupdf.open(ROOT / "paper" / "paper.pdf")
GRAY = (0.8, 0.8, 0.8)


def rc(c):
    return tuple(round(v, 2) for v in (c or ()))


# 색 -> 옵티마이저 (그림 5(b) 범례 순서와 y 위치로 확정, 그림 1·13·19와 교차 확인)
COLOR = {
    (0.44, 0.45, 0.45): "Sophia", (0.19, 0.84, 0.78): "Signum", (1.0, 0.3, 0.0): "SF-AdamW",
    (1.0, 0.8, 0.0): "Lion", (0.59, 0.29, 0.0): "MARS", (0.6, 0.0, 0.6): "Prodigy",
    (0.91, 0.48, 0.62): "ADOPT", (0.12, 0.56, 1.0): "AdamW", (0.0, 0.0, 0.0): "D-Muon",
    (0.0, 0.39, 0.0): "SOAP", (1.0, 0.0, 0.0): "AdEMAMix",
}


def hgrid(page, x0, x1):
    out = []
    for d in page.get_drawings():
        if d["type"] == "s" and rc(d["color"]) == GRAY and len(d["items"]) == 1:
            a, b = d["items"][0][1], d["items"][0][2]
            if abs(a.y - b.y) < 0.01 and abs(min(a.x, b.x) - x0) < 12 and abs(max(a.x, b.x) - x1) < 12:
                out.append(a.y)
    return sorted(set(round(v, 1) for v in out))


def calib(page, x0, x1, ymin, ymax):
    """가로 격자선(x 범위 x0..x1)과 왼쪽 눈금 글자로 y(pt) -> 손실 선형 맞춤."""
    words = page.get_text("words")
    pairs = []
    for gy in hgrid(page, x0, x1):
        if not (ymin <= gy <= ymax):
            continue
        for w in words:
            if w[2] <= x0 + 2 and w[0] > x0 - 40 and abs((w[1] + w[3]) / 2 - 2.3 - gy) < 1.6:
                try:
                    pairs.append((gy, float(w[4].replace(":", ".").replace("−", "-"))))
                except ValueError:
                    pass
    pairs = sorted(set(pairs))
    A = np.polyfit([p[0] for p in pairs], [p[1] for p in pairs], 1)
    resid = max(abs(np.polyval(A, p[0]) - p[1]) for p in pairs)
    return A, resid, pairs


def markers(page):
    mk = defaultdict(list)
    for d in page.get_drawings():
        r = d["rect"]
        fl = rc(d["fill"])
        if d["type"] in ("f", "fs") and fl in COLOR and 1 < r.width < 7 and 1 < r.height < 7:
            mk[fl].append((r.x0 + r.width / 2, r.y0 + r.height / 2))
    return mk


def bars(page, ymin, ymax):
    out = []
    for d in page.get_drawings():
        r = d["rect"]
        if d["type"] in ("fs", "f") and r.y1 > 1000 and 6 < r.width < 14 and ymin <= r.y0 <= ymax:
            out.append((rc(d["fill"]), r.x0 + r.width / 2, r.y0))
        elif d["type"] == "s" and not d["fill"] and r.y1 > 1000 and 6 < r.width < 14 and ymin <= r.y0 <= ymax:
            out.append(((), r.x0 + r.width / 2, r.y0))  # 빗금 막대(Muon)의 윤곽
    return out


res = {}

# ---- 그림 5 (쪽 6): 124M 최종 손실, 토큰 1, 2.1, 4.2, 6.3, 8.4, 16.8 B
p = doc[5]
mk = markers(p)
TOK = [1, 2.1, 4.2, 6.3, 8.4, 16.8]
for name, (x0, x1, xr) in {"fig5a_bs32": (137.6, 275.8, (130, 300)), "fig5b_bs256": (321.6, 459.7, (320, 462))}.items():
    A, resid, pairs = calib(p, x0, x1, 255, 345)
    panel = {}
    for col, pts in mk.items():
        pts = sorted([q for q in pts if xr[0] <= q[0] <= xr[1]])
        if len(pts) >= 3:
            panel[COLOR[col]] = {"x_pt": [round(q[0], 1) for q in pts], "loss": [round(float(np.polyval(A, q[1])), 4) for q in pts]}
    res[name] = {"tokens_B": TOK, "calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "series": panel}

# ---- 그림 13 (쪽 11): 210M, 배치 256 x 512
p = doc[10]
mk = markers(p)
A, resid, pairs = calib(p, 333.3, 472.0, 170, 265)
panel = {}
for col, pts in mk.items():
    pts = sorted([q for q in pts if 330 <= q[0] <= 470])
    panel[COLOR[col]] = {"x_pt": [round(q[0], 1) for q in pts], "loss": [round(float(np.polyval(A, q[1])), 4) for q in pts]}
res["fig13_210m"] = {"tokens_B": TOK, "calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "series": panel}

# ---- 그림 1 (쪽 2): 720M, 8, 16, 48B. 왼쪽 패널 y 눈금 3.1..2.8, 오른쪽 3.0..2.8 (눈금 글자는 그림 래스터 안이라 격자선 + 눈금 값을 직접 준다)
p = doc[1]
mk = markers(p)
left = [(67.0, 3.1), (89.7, 3.0), (112.5, 2.9), (135.2, 2.8)]
right = [(59.3, 3.0), (93.4, 2.9), (127.4, 2.8)]
for nm, pr, xr in (("fig1_left", left, (130, 290)), ("fig1_right", right, (315, 465))):
    A = np.polyfit([a for a, _ in pr], [b for _, b in pr], 1)
    panel = {}
    for col, pts in mk.items():
        pts = sorted([q for q in pts if xr[0] <= q[0] <= xr[1]])
        if len(pts) == 3:
            panel[COLOR[col]] = {"x_pt": [round(q[0], 1) for q in pts], "loss": [round(float(np.polyval(A, q[1])), 4) for q in pts]}
    res[nm] = {"tokens_B": [8, 16, 48], "loss_per_pt": round(abs(A[0]), 5), "series": panel}

# ---- 막대 그림: 그림 19 (쪽 14), 그림 6 (쪽 7)
ORDER_BARS = {}


def bar_panel(page, x0, x1, ymin, ymax, bx0, bx1, y0b, y1b):
    A, resid, pairs = calib(page, x0, x1, y0b, y1b)
    bs = [b for b in bars(page, 0, 800) if bx0 <= b[1] <= bx1]
    ser = {}
    for fl, x, ytop in sorted(bs, key=lambda b: b[1]):
        name = COLOR.get(fl, "Muon(hatched)" if fl == () else str(fl))
        ser[name] = round(float(np.polyval(A, ytop)), 4)
    return {"calib_resid": round(float(resid), 5), "loss_per_pt": round(abs(A[0]), 5), "bars_left_to_right": ser}


p = doc[13]
res["fig19_moe_5.5B"] = bar_panel(p, 139.4, 275.3, 0, 0, 140, 275, 320, 410)
res["fig19_moe_44B"] = bar_panel(p, 316.0, 451.9, 0, 0, 316, 452, 300, 410)
p = doc[6]
res["fig6_bs512_16.8B"] = bar_panel(p, 143.8, 295.2, 0, 0, 144, 296, 250, 360)
res["fig6_bs256_33.6B"] = bar_panel(p, 348.1, 499.5, 0, 0, 348, 500, 260, 370)

# ---- 그림 15 (쪽 12): 최종 학습률 막대(210M AdamW). 세로 격자선 y(pt) -> 손실은 눈금 글자로 확인한 값
p = doc[11]
FIG15 = {  # 패널: (막대 x 범위, [(격자 y, 손실)...], 막대 x 눈금 이름)
    "cosine": ((125, 235), [(139.1, 3.04), (127.0, 3.05), (115.0, 3.06), (103.0, 3.07), (91.0, 3.08)], ["1e-4", "1e-5", "1e-6", "1e-7", "1e-8", "1e-9"]),
    "linear": ((258, 368), [(139.1, 3.04), (128.6, 3.05), (118.2, 3.06), (107.8, 3.07), (97.4, 3.08), (87.0, 3.09)], ["1e-4", "1e-5", "1e-6", "1e-7", "1e-8", "1e-9"]),
    "wsd": ((392, 498), [(128.2, 3.06), (112.3, 3.07), (96.4, 3.08)], ["5e-5", "5e-6", "5e-7", "5e-8", "5e-9", "5e-10"]),
}
res["fig15_final_lr_210m_adamw"] = {}
for nm, (xr, pr, labs) in FIG15.items():
    A = np.polyfit([a for a, _ in pr], [b for _, b in pr], 1)
    bs = sorted([b for b in bars(p, 0, 160) if xr[0] <= b[1] <= xr[1]], key=lambda b: b[1])
    res["fig15_final_lr_210m_adamw"][nm] = {l: round(float(np.polyval(A, b[2])), 4) for l, b in zip(labs, bs)}

(ROOT / "analysis" / "fig_points.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
for k, v in res.items():
    print(k, {kk: vv for kk, vv in v.items() if kk != "series"} if "series" in v else v)
    if "series" in v:
        for o, s in v["series"].items():
            print("  ", o, s["loss"])
