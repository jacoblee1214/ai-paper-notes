"""원문 PDF(arXiv v2)의 벡터 그림에서 값을 읽는다.

읽는 그림: 쪽 2 그림 1(막대, 인쇄된 증분과 막대 높이 대조), 쪽 3 그림 2(Qwen2.5-Math 곡선 4패널),
쪽 5 그림 3(다른 모델 곡선 8패널). 축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다.
색과 보상의 대응은 그림 1 막대(인쇄된 증분)와 그림 2·3의 끝값을 맞춰 확인한다.
결과는 digitize_figs_results.json. 실행: python -I analysis/digitize_figs.py (pymupdf, numpy)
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

# ---------- 그림 1: 막대 ----------
p1 = doc[1]
COLORS_BAR = {  # 범례 위치(쪽 2, x 446 부근, y 순서)로 확인
    "base": (0.572, 0.572, 0.572), "ground_truth": (0.291, 0.591, 0.266), "majority_vote": (0.0, 0.462, 0.729),
    "one_shot": (0.039, 0.614, 0.520), "format": (0.908, 0.623, 0.280), "incorrect": (0.850, 0.126, 0.056),
    "random": (0.602, 0.432, 0.757),
}
MODELS = ["Qwen2.5-Math-7B", "Qwen2.5-7B", "Llama3.1-8B-Instruct", "OLMo2-7B"]
REWARDS = ["ground_truth", "majority_vote", "one_shot", "format", "incorrect", "random"]


def close(c, t, tol=0.01):
    return c is not None and all(abs(a - b) < tol for a, b in zip(c, t))


bars = []
for d in p1.get_drawings():
    r = d["rect"]
    if d["fill"] is None or r.width < 9 or r.width > 13 or r.y1 < 240 or r.y1 > 245 or r.x0 > 520:
        continue
    for name, col in COLORS_BAR.items():
        if close(d["fill"], col):
            bars.append((name, r.x0, r.y0, r.y1))
            break
words = p1.get_text("words")
printed = []
for w in words:
    if w[1] < 330 and w[0] < 520 and re.fullmatch(r"[+\-−]?\d+\.\d", w[4]):
        printed.append(((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, float(w[4].replace("−", "-"))))
# y 눈금: 막대 하나의 높이/값으로 스케일을 구한다(기반 49.4 막대)
base_bar = [b for b in bars if b[0] == "base"]
base_bar.sort(key=lambda b: b[1])
scale = (base_bar[0][3] - base_bar[0][2]) / 49.4  # pt per point
fig1 = {}
model_x = [95, 200, 308, 420]  # 기반 막대 x0 (대략)
for i, m in enumerate(MODELS):
    bb = min(base_bar, key=lambda b: abs(b[1] - model_x[i]))
    base_val = round((bb[3] - bb[2]) / scale, 1)
    group = sorted([b for b in bars if b[0] != "base" and bb[1] < b[1] < bb[1] + 100], key=lambda b: b[1])
    # 같은 색 막대가 (막대, 위에 덮는 노란 막대)로 겹칠 수 있어 가장 높은 것(y0 최소)을 쓴다
    entry = {"base": base_val}
    for r_name in REWARDS:
        cand = [b for b in group if b[0] == r_name and abs(b[1] - (bb[1] + 13.8 * (REWARDS.index(r_name) + 1))) < 9]
        if not cand:
            cand = [b for b in group if b[0] == r_name]
        if cand:
            b = min(cand, key=lambda b: b[2])
            entry[r_name + "_final_from_bar"] = round((b[3] - b[2]) / scale, 1)
            # 인쇄된 증분: 막대 윗면 위 가장 가까운 글자
            near = min(printed, key=lambda t: abs(t[0] - (b[1] + 6)) + abs(t[1] - (b[2] - 6)) * 0.2)
            entry[r_name + "_printed_delta"] = near[2]
            entry[r_name + "_delta_from_bar"] = round((b[3] - b[2]) / scale - base_val, 1)
    fig1[m] = entry

# ---------- 그림 2, 3: 곡선 ----------
RW = {  # (색) -> 보상. 그림 2 범례(쪽 3 위쪽)의 순서와 그림 1 끝값 대조로 확인
    (0.369, 0.584, 0.306): "ground_truth", (0.275, 0.506, 0.737): "majority_vote", (0.867, 0.635, 0.345): "format",
    (0.827, 0.384, 0.325): "incorrect", (0.576, 0.439, 0.737): "random",
}


def fit(pts):
    v, c = zip(*pts)
    a, b = np.polyfit(v, c, 1)
    return a, b


def panel_read(page, xr, ytick_x, yrange, xtick_y, label):
    nums = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, w[4]) for w in page.get_text("words") if re.fullmatch(r"[\d.]+", w[4])]
    xt = [(float(t), x) for x, y, t in nums if abs(y - xtick_y) < 1.5 and xr[0] - 12 < x < xr[1] + 12 and t in ("0", "50", "100", "150", "200", "250", "300")]
    yt = [(float(t), y) for x, y, t in nums if abs(x - ytick_x) < 2 and yrange[0] < y < yrange[1] and "." in t]
    ax, bx = fit(xt)
    ay, by = fit(yt)
    out = {}
    for d in page.get_drawings():
        if d["fill"] is not None or len(d["items"]) < 8 or d["color"] is None:
            continue
        key = tuple(round(c, 3) for c in d["color"])
        if key not in RW:
            continue
        r = d["rect"]
        if not (xr[0] - 3 < r.x0 and r.x1 < xr[1] + 3 and yrange[0] - 3 < r.y0 and r.y1 < yrange[1] + 3):
            continue
        pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
        xs = np.array([(p.x - bx) / ax for p in pts])
        ys = np.array([(p.y - by) / ay for p in pts])
        kind = "smooth" if d.get("stroke_opacity") == 1.0 else "raw"
        out.setdefault(RW[key], {})[kind] = (xs, ys)
    res = {}
    for rw, dd in out.items():
        s = dd.get("smooth")
        e = {"n_yticks": len(yt), "n_xticks": len(xt)}
        if s is not None:
            xs, ys = s
            e.update(start=round(float(ys[0]), 4), end=round(float(ys[-1]), 4), last_step=round(float(xs[-1]), 1), n_pts=len(xs))
            gain = ys[-1] - ys[0]
            if gain > 0.02:
                idx = int(np.argmax(ys >= ys[0] + 0.5 * gain))
                e["step_half_gain"] = round(float(xs[idx]), 1)
                idx = int(np.argmax(ys >= ys[0] + 0.9 * gain))
                e["step_90pct_gain"] = round(float(xs[idx]), 1)
            e["smooth_every5"] = [round(float(np.interp(k, xs, ys)), 4) for k in range(0, 301, 5)]
            e["max"] = round(float(ys.max()), 4)
            e["min"] = round(float(ys.min()), 4)
        rr = dd.get("raw")
        if rr is not None and s is not None:
            xr_, yr_ = rr
            ys_i = np.interp(xr_, s[0], s[1])
            e["raw_minus_smooth_std"] = round(float(np.std(yr_ - ys_i)), 4)
            e["raw_range"] = [round(float(yr_.min()), 4), round(float(yr_.max()), 4)]
            e["raw_at_steps"] = {str(k): round(float(np.interp(k, xr_, yr_)), 4) for k in (0, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100, 200, 300)}
        res[rw] = e
    return {label: res}


pg3, pg5 = doc[2], doc[4]
fig2 = {}
fig2.update(panel_read(pg3, (75, 170), 69.6, (84, 152), 160.7, "Qwen2.5-Math-7B MATH-500"))
fig2.update(panel_read(pg3, (197, 289), 190.4, (84, 158), 160.8, "Qwen2.5-Math-7B AMC avg@8"))
fig2.update(panel_read(pg3, (318, 413), 312.7, (84, 152), 160.7, "Qwen2.5-Math-1.5B MATH-500"))
fig2.update(panel_read(pg3, (441, 532), 433.5, (84, 158), 160.8, "Qwen2.5-Math-1.5B AMC avg@8"))

names_top = ["Qwen2.5-1.5B", "Qwen2.5-7B", "OLMo2-7B", "OLMo2-7B-SFT"]
names_bot = ["Llama3.2-3B", "Llama3.1-8B", "Llama3.2-3B-Instruct", "Llama3.1-8B-Instruct"]
xranges = [(72, 168), (195, 291), (318, 414), (441, 537)]
ycols = [66.3, 189.2, 312.0, 434.9]
fig3 = {}
for i in range(4):
    fig3.update(panel_read(pg5, xranges[i], ycols[i], (84, 160), 162.4, names_top[i] + " MATH-500"))
    fig3.update(panel_read(pg5, xranges[i], ycols[i], (195, 271), 273.8, names_bot[i] + " MATH-500"))

# 그림 1 끝값(base + 증분)과 그림 2 끝값 대조
cross = {}
for m, label in [("Qwen2.5-Math-7B", "Qwen2.5-Math-7B MATH-500"), ("Qwen2.5-7B", "Qwen2.5-7B MATH-500"),
                 ("Llama3.1-8B-Instruct", "Llama3.1-8B-Instruct MATH-500"), ("OLMo2-7B", "OLMo2-7B MATH-500")]:
    src = fig2 if label in fig2 else fig3
    row = {}
    for rw in ["ground_truth", "majority_vote", "format", "incorrect", "random"]:
        f1 = fig1[m].get(rw + "_printed_delta")
        c = src.get(label, {}).get(rw)
        if f1 is not None and c is not None:
            row[rw] = {"fig1_final": round(fig1[m]["base"] + f1, 1), "curve_end": round(100 * c["end"], 1), "curve_start": round(100 * c["start"], 1)}
    cross[m] = row

(HERE / "digitize_figs_results.json").write_text(json.dumps({"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig1_vs_curve_end": cross}, ensure_ascii=False, indent=1))
print(json.dumps(fig1, ensure_ascii=False, indent=0)[:3000])
print(json.dumps(cross, ensure_ascii=False))
