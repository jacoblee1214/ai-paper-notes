"""원문 PDF(arXiv v2)의 벡터 그림에서 학습 곡선 점을 읽어 표 1과 본문 주장을 점검한다. 결과는 digitize_results.json.

읽는 그림(쪽은 1부터): 쪽 1 그림 1(avg@32, pass@32, cons@32), 쪽 3 그림 2a(Clip-Higher 유무 AIME),
쪽 5 그림 3b(정답률 1 프롬프트 비율), 쪽 7 그림 5a(Overlong Filtering 유무 AIME), 쪽 8 그림 6(Dynamic Sampling 유무 AIME).
축 보정은 눈금 글자(pdf 텍스트)의 중심 좌표로 한다. 색: 보라 = (0.371, 0.086, 0.656), 청록 = (0.387, 0.789, 0.824), 파랑 = (0.301, 0.547, 0.844).
범례 색은 각 그림의 범례 선분 위치로 확인했다(쪽 3: 보라 = w/ Clip-Higher, 쪽 7: 보라 = w/o filtering, 쪽 8: 보라 = w/ Dynamic Sampling).

실행: python3 -I analysis/digitize_figures.py   (pymupdf, numpy, 약 20 MB)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
PURPLE = (0.37109375, 0.0859375, 0.65625)
CYAN = (0.38671875, 0.7890625, 0.82421875)
BLUE = (0.30078125, 0.546875, 0.84375)
OUT = {}


def ticks(page, y0, y1, x0, x1):
    out = []
    for w in doc[page - 1].get_text("words"):
        t = w[4].replace(",", "")
        try:
            v = float(t)
        except ValueError:
            continue
        if y0 < w[1] < y1 and x0 < w[0] < x1:
            out.append((v, (w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
    return out


def calib(page, xbox, ybox):
    xt = ticks(page, *xbox)
    yt = ticks(page, *ybox)
    ax, bx = np.polyfit([v for v, _, _ in xt], [c for _, c, _ in xt], 1)
    ay, by = np.polyfit([v for v, _, _ in yt], [c for _, _, c in yt], 1)
    return (lambda px: (px - bx) / ax), (lambda py: (py - by) / ay), len(xt), len(yt)


def curve(page, color, n_items):
    for d in doc[page - 1].get_drawings():
        if d["color"] == color and len(d["items"]) == n_items:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            return np.array([p.x for p in pts]), np.array([p.y for p in pts])
    raise KeyError((page, color, n_items))


def summarize(step, val, name, scale=1.0):
    v = val * scale
    return {
        "name": name,
        "n_points": int(len(v)),
        "step_first": int(round(step[0])),
        "step_last": int(round(step[-1])),
        "median_step_gap": int(round(float(np.median(np.diff(step))))),
        "max": round(float(v.max()), 2),
        "step_at_max": int(round(step[int(v.argmax())])),
        "last": round(float(v[-1]), 2),
        "mean_last5": round(float(v[-5:].mean()), 2),
        "mean_last10": round(float(v[-10:].mean()), 2),
        "sd_last10": round(float(v[-10:].std(ddof=1)), 2),
        "mean_abs_diff_adjacent": round(float(np.abs(np.diff(v)).mean()), 2),
        "points": [[int(round(a)), round(float(b), 2)] for a, b in zip(step, v)],
    }


# 그림 1 (쪽 1)
sx, sy, nx, ny = calib(1, (665, 676, 100, 520), (515, 665, 100, 112))
res = {}
for col, n, name in [(PURPLE, 67, "avg@32"), (CYAN, 67, "pass@32"), (BLUE, 67, "cons@32")]:
    X, Y = curve(1, col, n)
    res[name] = summarize(sx(X), sy(Y), name)
    if name == "avg@32":
        res["avg@32_points"] = [(int(round(a)), round(float(b), 1)) for a, b in zip(sx(X), sy(Y))]
        step1, v1 = sx(X), sy(Y)
        # 마지막 점이 인접 점들보다 높은가: 마지막 점 대 직전 10점 평균과 표준편차
        res["avg@32_last_minus_prev10_mean"] = round(float(v1[-1] - v1[-11:-1].mean()), 2)
        res["avg@32_prev10_sd"] = round(float(v1[-11:-1].std(ddof=1)), 2)
        # 마지막 10점의 선형 추세
        res["avg@32_slope_per_1000_steps_last10"] = round(float(np.polyfit(step1[-10:], v1[-10:], 1)[0] * 1000), 2)
res["calib_ticks"] = [nx, ny]
OUT["fig1"] = res

# 그림 2a (쪽 3 왼쪽): 보라 = w/ Clip-Higher, 청록 = w/o
sx, sy, nx, ny = calib(3, (230, 240, 95, 300), (105, 230, 85, 100))
f2 = {"calib_ticks": [nx, ny]}
for col, n, name in [(PURPLE, 36, "w/ Clip-Higher"), (CYAN, 28, "w/o Clip-Higher")]:
    X, Y = curve(3, col, n)
    f2[name] = summarize(sx(X), sy(Y), name, 100)
OUT["fig2a"] = f2

# 그림 3b (쪽 5 오른쪽): 정답률 1 프롬프트 비율
sx, sy, nx, ny = calib(5, (230, 240, 335, 520), (110, 230, 325, 335))
X, Y = curve(5, BLUE, 549)
st, v = sx(X), sy(Y)
f3 = {"calib_ticks": [nx, ny], "step_last": int(round(st[-1]))}
for lo, hi in [(0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 9000)]:
    m = (st >= lo) & (st < hi)
    f3[f"mean_{lo}_{hi}"] = round(float(v[m].mean()), 3)
OUT["fig3b"] = f3

# 그림 5a (쪽 7 왼쪽): 보라 = w/o Overlong Filtering, 청록 = w/ Overlong Filtering
sx, sy, nx, ny = calib(7, (230, 240, 95, 300), (105, 230, 85, 100))
f5 = {"calib_ticks": [nx, ny]}
for col, n, name in [(PURPLE, 65, "w/o Overlong Filtering"), (CYAN, 53, "w/ Overlong Filtering")]:
    X, Y = curve(7, col, n)
    f5[name] = summarize(sx(X), sy(Y), name, 100)
OUT["fig5a"] = f5

# 그림 6 (쪽 8): 보라 = w/ Dynamic Sampling, 청록 = w/o
sx, sy, nx, ny = calib(8, (244, 262, 185, 420), (130, 245, 160, 180))
f6 = {"calib_ticks": [nx, ny]}
for col, n, name in [(PURPLE, 35, "w/ Dynamic Sampling"), (CYAN, 112, "w/o Dynamic Sampling")]:
    X, Y = curve(8, col, n)
    f6[name] = summarize(sx(X), sy(Y), name, 100)
    if name.startswith("w/ D"):
        sw, vw = sx(X), sy(Y) * 100
    else:
        so, vo = sx(X), sy(Y) * 100
# w/o DS의 최고값(42.07) 근처(최고값 -0.5)에 두 곡선이 처음 도달하는 단계
thr = vo.max() - 0.5
f6["threshold"] = round(float(thr), 2)
f6["first_step_w_ds_reaches"] = int(round(sw[np.argmax(vw >= thr)])) if (vw >= thr).any() else None
f6["first_step_wo_ds_reaches"] = int(round(so[np.argmax(vo >= thr)])) if (vo >= thr).any() else None
f6["w_ds_max"] = round(float(vw.max()), 2)
f6["wo_ds_max"] = round(float(vo.max()), 2)
OUT["fig6"] = f6

(HERE / "digitize_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1))
print("saved digitize_results.json")
