"""원문 PDF(arXiv v5) 쪽 10 그림 8의 벡터 곡선에서 k=1과 k=256의 값을 읽고 표 3·4의 인쇄값과 맞춘다(축 보정의 오차 확인).

위 줄(알고리즘 비교)의 곡선 색과 알고리즘의 대응은 범례 글자를 읽지 않고 표 3의 k=1 값과 맞춰 정했다:
청록 Qwen2.5-7B, 분홍 GRPO, 보라 Reinforce++, 검정 DAPO, 진홍 PPO, 주황 ReMax, 회색 RLOO(세 패널에서 모두 표 3과 0.3점 안에서 맞는다).
아래 줄(학습 단계): 청록 Qwen2.5-7B, 분홍 GRPO-step150, 보라 step300, 검정 step450.
패널: 왼쪽부터 Omni-MATH-Train, Omni-MATH-Test(in-domain), MATH500(out-of-domain).
결과는 digitize_fig8_results.json. 실행: python -I analysis/digitize_fig8.py (pymupdf, numpy)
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
page = doc[9]
COLORS = {
    (0.0, 0.502, 0.502): 0, (1.0, 0.42, 0.42): 1, (0.416, 0.353, 0.804): 2, (0.0, 0.0, 0.0): 3,
    (0.863, 0.078, 0.235): 4, (1.0, 0.647, 0.0): 5, (0.6, 0.6, 0.6): 6,
}
TOP = ["Qwen2.5-7B", "GRPO", "Reinforce++", "DAPO", "PPO", "ReMax", "RLOO"]
BOT = ["Qwen2.5-7B", "GRPO-step150", "GRPO-step300", "GRPO-step450"]
PANELS = ["Omni-MATH-Train", "Omni-MATH-Test", "MATH500"]
YCOL = [82.4, 211.5, 340.5]
words = [(w[0], w[1], w[2], w[3], w[4]) for w in page.get_text("words")]


def fit_y(col, y0, y1, dx):
    pts = []
    for w in words:
        if re.fullmatch(r"[\d.]+", w[4]) and abs((w[0] + w[2]) / 2 - YCOL[col] - dx) < 3 and y0 < (w[1] + w[3]) / 2 < y1 and float(w[4]) <= 1.0:
            pts.append((float(w[4]), (w[1] + w[3]) / 2))
    v, y = zip(*pts)
    a, b = np.polyfit(v, y, 1)
    return a, b, len(pts)


def fit_x(x0, x1, yc):
    pts = []
    for w in words:
        c = (w[0] + w[2]) / 2
        if w[4] in ("1", "2", "4", "8", "16", "32", "64") and abs((w[1] + w[3]) / 2 - yc) < 4 and x0 < c < x1:
            pts.append((np.log2(float(w[4])), c))
    lk, x = zip(*pts)
    a, b = np.polyfit(lk, x, 1)
    return a, b, len(pts)


def round_color(c):
    return tuple(round(x, 3) for x in c)


curves = []
for d in page.get_drawings():
    if d["fill"] is None and d.get("color") and len(d["items"]) == 27 and round_color(d["color"]) in COLORS:
        pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
        curves.append((COLORS[round_color(d["color"])], np.array([p.x for p in pts]), np.array([p.y for p in pts])))

res = {}
for row, (y0, y1, yx, names) in enumerate([(70, 172, 176, TOP), (200, 300, 305, BOT)]):
    for c in range(3):
        dx = 0
        ay, by, ny = fit_y(c, y0, y1, dx)
        ax, bx, nx = fit_x(YCOL[c] + 5, YCOL[c] + 125, yx)
        for ci, X, Y in curves:
            if not (YCOL[c] + 5 < X.min() < YCOL[c] + 40 and y0 - 10 < Y.mean() < y1 + 5):
                continue
            if ci >= len(names):
                continue
            k = 2 ** ((X - X.min()) / (X.max() - X.min()) * 8)  # 곡선 양 끝 = k 1과 256
            v = (Y - by) / ay
            key = f"{'top' if row == 0 else 'bottom'}|{PANELS[c]}|{names[ci]}"
            res[key] = {"k1": round(float(v[1]), 4), "kmax": round(float(k[-1]), 1), "pass_kmax": round(float(v[-1]), 4), "n_y": ny, "n_x": nx}
# 표 3·4(본문 인쇄값, 단위 %)와 비교: (패널, 모델) -> (pass@1, pass@256)
T = {
    "Omni-MATH-Train": {"Qwen2.5-7B": (9.9, 67.2), "GRPO": (26.1, 66.3), "PPO": (27.2, 65.8), "ReMax": (24.4, 65.5), "RLOO": (28.6, 66.4), "Reinforce++": (28.2, 67.7), "DAPO": (31.4, 66.1), "GRPO-step150": (26.1, 66.3), "GRPO-step300": (33.6, 65.3), "GRPO-step450": (42.5, 64.3)},
    "Omni-MATH-Test": {"Qwen2.5-7B": (10.2, 69.1), "GRPO": (25.1, 68.3), "PPO": (26.8, 69.2), "ReMax": (23.8, 67.5), "RLOO": (28.1, 69.2), "Reinforce++": (28.0, 69.7), "DAPO": (26.5, 67.0), "GRPO-step150": (25.1, 68.3), "GRPO-step300": (27.1, 66.6), "GRPO-step450": (28.3, 63.9)},
    "MATH500": {"Qwen2.5-7B": (34.5, 96.2), "GRPO": (74.4, 97.2), "PPO": (75.2, 97.2), "ReMax": (73.5, 96.6), "RLOO": (75.0, 97.4), "Reinforce++": (75.4, 96.8), "DAPO": (75.6, 96.4), "GRPO-step150": (74.4, 97.2), "GRPO-step300": (75.4, 96.0), "GRPO-step450": (76.3, 95.4)},
}
errs = []
for key, v in res.items():
    _, panel, model = key.split("|")
    t1, t256 = T[panel][model]
    v["table_pass1"], v["table_pass256"] = t1, t256
    v["err1"] = round(v["k1"] * 100 - t1, 2)
    v["err256"] = round(v["pass_kmax"] * 100 - t256, 2)
    errs += [abs(v["err1"]), abs(v["err256"])]
res["_calibration"] = {"n_compared": len(errs), "max_abs_err_points": round(max(errs), 2), "mean_abs_err_points": round(float(np.mean(errs)), 3)}
json.dump(res, open(HERE / "digitize_fig8_results.json", "w"), indent=1)
for k, v in res.items():
    print(k, v)
