"""원문 PDF(arXiv v2)의 남은 곡선 그림을 벡터에서 읽는다(05 R1).

읽는 그림: 그림 12(쪽 22, Qwen2.5-Math 7B·1.5B의 AIME24·AIME25 avg@8), 그림 13(쪽 23, 다른 모델 8개의 AIME24·AIME25 avg@8),
그림 15(쪽 29 위, TTRL과 1-shot RL의 MATH-500·AMC avg@8, 모델 10개), 그림 16(쪽 29 아래, 복합 보상 "코드 없음" 대 원 보상, 모델 3개).
그림 12·13의 곡선은 보상 5가지(색), 평활(창 10, 불투명도 1)과 원곡선(불투명도 0.2)이다. 그림 15·16은 모델별 색이고 평활·원곡선 쌍(그림 15) 또는 실선 = 복합·파선 = 원 보상(그림 16)이다.
축 보정은 눈금 글자의 중심 좌표에 직선을 맞춘다(x는 학습 단계, y는 값). 결과는 digitize_appx_figs_results.json. 실행: python -I analysis/digitize_appx_figs.py (pymupdf, numpy)
"""
import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")


def rc(c):
    return tuple(round(x, 3) for x in c)


RW = {(0.369, 0.584, 0.306): "ground_truth", (0.275, 0.506, 0.737): "majority_vote", (0.867, 0.635, 0.345): "format", (0.827, 0.384, 0.325): "incorrect", (0.576, 0.439, 0.737): "random"}
MODEL15 = {(0.384, 0.243, 0.475): "Qwen2.5-Math-7B", (0.525, 0.459, 0.671): "Qwen2.5-Math-1.5B", (0.325, 0.38, 0.212): "Qwen2.5-7B", (0.561, 0.639, 0.392): "Qwen2.5-1.5B",
           (0.647, 0.369, 0.541): "OLMo2-7B-SFT", (0.784, 0.42, 0.565): "OLMo2-7B", (0.475, 0.416, 0.275): "Llama3.1-8B", (0.765, 0.651, 0.361): "Llama3.2-3B",
           (0.294, 0.392, 0.51): "Llama3.1-8B-Instruct", (0.42, 0.557, 0.725): "Llama3.2-3B-Instruct"}  # 범례 스와치 순서(쪽 29 위)로 확인
MODEL16 = {(0.384, 0.243, 0.475): "Qwen-Math-7B", (0.325, 0.38, 0.212): "Qwen-7B", (0.647, 0.369, 0.541): "OLMo2-7B-SFT"}


def fit(pts):
    v, c = zip(*pts)
    a, b = np.polyfit(v, c, 1)
    res = float(np.max(np.abs(a * np.array(v) + b - np.array(c))))
    return a, b, res


def read_page(pno, xvals, span, top, colormap, kind, min_items=50):
    page = doc[pno - 1]
    words = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[4]) for w in page.get_text("words")]
    vmax = str(max(xvals))
    curves = []
    for d in page.get_drawings():
        if d["fill"] is None and d.get("color") and rc(d["color"]) in colormap and len(d["items"]) >= min_items and d["items"][0][0] == "l":
            pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
            curves.append((rc(d["color"]), d.get("stroke_opacity"), bool(d["dashes"] and "[]" not in d["dashes"]), np.array([p.x for p in pts]), np.array([p.y for p in pts]), d["rect"]))
    panels = []
    for xm, ym, t in words:
        if t != vmax:
            continue
        xt = [(float(tt), x) for x, y, tt in words if abs(y - ym) < 1.6 and xm - span < x < xm + 1 and tt in [str(v) for v in xvals]]
        if len(xt) < 3:
            continue
        xl = min(x for _, x in xt)
        yt = [(float(tt), y) for x, y, tt in words if xl - 16 < x < xl - 1.5 and ym - top < y < ym - 2 and re.fullmatch(r"\d*\.\d+|0", tt)]
        if len(yt) < 3:
            continue
        ax, bx, rx = fit(xt)
        ay, by, ry = fit(yt)
        panels.append({"xm": xm, "ym": ym, "x_left": xl, "ax": ax, "bx": bx, "ay": ay, "by": by, "n_x": len(xt), "n_y": len(yt), "res": (round(rx, 3), round(ry, 3))})
    panels.sort(key=lambda p: (round(p["ym"]), p["xm"]))
    out = []
    for p in panels:
        sel = [c for c in curves if p["x_left"] - 4 < c[5].x0 and c[5].x1 < p["xm"] + 6 and p["ym"] - top - 4 < c[5].y0 and c[5].y1 < p["ym"] + 2]
        series = {}
        for col, op, dashed, X, Y, r in sel:
            name = colormap[col]
            steps = (X - p["bx"]) / p["ax"]
            vals = (Y - p["by"]) / p["ay"]
            tag = ("smooth" if op is not None and op > 0.5 else "raw") if kind in ("aime", "fig15") else ("original" if dashed else "compound")
            series.setdefault(name, {})[tag] = (steps, vals)
        out.append((p, series))
    return out


def summarize(series, thin=5):
    res = {}
    for name, dd in series.items():
        rec = {}
        s = dd.get("smooth") or dd.get("compound") or dd.get("original")
        for tag, (x, y) in dd.items():
            rec[tag] = {"start": round(float(y[0]), 4), "end": round(float(y[-1]), 4), "mean_first10": round(float(np.mean(y[: max(2, len(y) // 30)])), 4), "mean_last20pct": round(float(np.mean(y[-max(2, len(y) // 5):])), 4),
                        "max": round(float(y.max()), 4), "min": round(float(y.min()), 4), "n": len(x), "last_step": round(float(x[-1]), 1),
                        "every": [round(float(np.interp(k, x, y)), 4) for k in np.arange(0, x[-1] + 1e-9, thin * (1 if x[-1] > 150 else (0.2 if x[-1] > 80 else 0.04)) if False else thin)]}
        if "smooth" in dd and "raw" in dd:
            xs, ys = dd["smooth"]
            xr, yr = dd["raw"]
            rec["raw_minus_smooth_std"] = round(float(np.std(yr - np.interp(xr, xs, ys))), 4)
        res[name] = rec
    return res


res = {}
# 그림 12 (쪽 22)
pan = read_page(22, [0, 50, 100, 150, 200, 250, 300], 100, 75, RW, "aime")
labs = ["Qwen2.5-Math-7B AIME24@8", "Qwen2.5-Math-7B AIME25@8", "Qwen2.5-Math-1.5B AIME24@8", "Qwen2.5-Math-1.5B AIME25@8"]
assert len(pan) == 4, len(pan)
for lab, (p, s) in zip(labs, pan):
    res["Fig12 " + lab] = {"axis": {k: p[k] for k in ("n_x", "n_y", "res")}, "series": summarize(s)}
# 그림 13 (쪽 23): 줄마다 AIME24, AIME25. 줄 순서: (Qwen2.5-1.5B, Qwen2.5-7B, OLMo2-7B, OLMo2-7B-SFT) AIME24, 같은 네 모델 AIME25, (Llama3.2-3B, Llama3.1-8B, 3B-Instruct, 8B-Instruct) AIME24, 같은 네 모델 AIME25
pan = read_page(23, [0, 50, 100, 150, 200, 250, 300], 100, 75, RW, "aime")
assert len(pan) == 16, len(pan)
m1 = ["Qwen2.5-1.5B", "Qwen2.5-7B", "OLMo2-7B", "OLMo2-7B-SFT"]
m2 = ["Llama3.2-3B", "Llama3.1-8B", "Llama3.2-3B-Instruct", "Llama3.1-8B-Instruct"]
order = [(m, "AIME24") for m in m1] + [(m, "AIME25") for m in m1] + [(m, "AIME24") for m in m2] + [(m, "AIME25") for m in m2]
for (m, b), (p, s) in zip(order, pan):
    res[f"Fig13 {m} {b}@8"] = {"axis": {k: p[k] for k in ("n_x", "n_y", "res")}, "series": summarize(s)}
# 그림 15 (쪽 29 위): TTRL MATH, TTRL AMC, 1-shot MATH, 1-shot AMC
pan = [x for x in read_page(29, [0, 20, 40, 60, 80, 100], 100, 80, MODEL15, "fig15", 90) if x[0]["ym"] < 300]
assert len(pan) == 4, len(pan)
for lab, (p, s) in zip(["TTRL MATH-500", "TTRL AMC@8", "1-shot MATH-500", "1-shot AMC@8"], pan):
    res["Fig15 " + lab] = {"axis": {k: p[k] for k in ("n_x", "n_y", "res")}, "series": summarize(s)}
# 그림 16 (쪽 29 아래): 줄 1 = MATH-500(형식, 틀린 라벨, 정답 "코드 없음"), 줄 2 = AMC@8
pan = [x for x in read_page(29, [0, 10, 20, 30, 40, 50, 60], 135, 75, MODEL16, "fig16", 55) if x[0]["ym"] > 400]
assert len(pan) == 6, len(pan)
for lab, (p, s) in zip([f"{r} {b}" for b in ("MATH-500", "AMC@8") for r in ("Format w/o Python", "Incorrect w/o Python", "GT w/o Python")], pan):
    res["Fig16 " + lab] = {"axis": {k: p[k] for k in ("n_x", "n_y", "res")}, "series": summarize(s)}
json.dump(res, open(HERE / "digitize_appx_figs_results.json", "w"), ensure_ascii=False, indent=1)
for k, v in res.items():
    print(k, v["axis"], {n: (d.get("smooth") or d.get("compound"))["start"] if (d.get("smooth") or d.get("compound")) else None for n, d in list(v["series"].items())[:0]})
    for n, d in v["series"].items():
        t = d.get("smooth") or d.get("compound")
        o = d.get("original")
        print("   ", n, "start/end", t["start"], t["end"], "last20", t["mean_last20pct"], "n", t["n"], "noise", d.get("raw_minus_smooth_std"), "orig end" if o else "", o["end"] if o else "")
