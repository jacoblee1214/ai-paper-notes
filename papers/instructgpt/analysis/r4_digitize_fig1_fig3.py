"""R4: 원문 PDF의 그림 1(쪽 2)과 그림 3(쪽 11)의 벡터 도형에서 승률(175B SFT 대비)과 95% 오차 막대를 읽는다.

그림 1(PDF 쪽 인덱스 1): 점 = 색이 채워진 원(곡선 3개 점), 오차 막대 = 같은 색의 세로선. y 눈금은 검은 짧은 가로 눈금(0.2, 0.4, 0.6)으로 직선 보정한다.
그림 3(쪽 인덱스 10): 2x2 패널(GPT 분포·Instruct 분포 x 보류 라벨러·훈련 라벨러). 눈금 0.25, 0.50, 0.75를 행마다 보정한다.
03의 옛 값은 화면을 눈으로 읽은 것이므로, 새 값과의 차이를 함께 적는다. 학습·모델 호출 없음.
결과: r4_digitize_fig1_fig3_results.json. 실행: python r4_digitize_fig1_fig3.py (pymupdf, numpy 필요)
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
COL = {(0.44, 0.76, 0.82): "GPT", (0.6, 0.8, 1.0): "GPT (prompted)", (0.49, 0.73, 0.53): "SFT", (0.95, 0.7, 0.35): "PPO", (0.78, 0.33, 0.24): "PPO-ptx"}
SIZES = ["1.3B", "6B", "175B"]


def rc(t):
    return tuple(round(x, 2) for x in t) if t else None


def shapes(page, ymax, xmax=1e9):
    """색별 (마커 중심 x, y, 오차 막대 위 y, 아래 y)를 모은다. 범례(y >= ymax)는 제외한다."""
    marks, bars = [], []
    for d in page.get_drawings():
        col = rc(d.get("color")) or rc(d.get("fill"))
        if col not in COL:
            continue
        r = d["rect"]
        if r.y0 >= ymax or r.x0 >= xmax:
            continue
        if d.get("fill") is not None and len(d["items"]) == 8:
            marks.append((COL[col], (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d.get("fill") is None and len(d["items"]) == 1 and abs(r.x1 - r.x0) < 1e-6 and r.y1 - r.y0 > 1:
            bars.append((COL[col], r.x0, r.y0, r.y1))
    return marks, bars


def fit_ticks(page, label_re, xmax, ylo, yhi):
    """검은 짧은 가로 눈금의 y와 눈금 글자(값)를 위에서부터 짝지어 직선 적합한다."""
    ticks = sorted({round(d["rect"].y0, 2) for d in page.get_drawings() if rc(d.get("color")) == (0, 0, 0) and abs(d["rect"].y1 - d["rect"].y0) < 1e-6 and 1 < d["rect"].x1 - d["rect"].x0 < 3.5 and d["rect"].x1 < xmax and ylo < d["rect"].y0 < yhi})
    words = [(w[4], (w[1] + w[3]) / 2) for w in page.get_text("words") if re.fullmatch(r"0\.\d+", w[4]) and w[0] < xmax and ylo < (w[1] + w[3]) / 2 < yhi + 10]
    return ticks, sorted(words, key=lambda w: w[1])


def line_fit(ys, vals):
    a, b = np.polyfit(ys, vals, 1)
    res = float(np.max(np.abs(a * np.array(ys) + b - np.array(vals))))
    return a, b, res


out = {}

# ---- 그림 1 ----
p = doc[1]
marks, bars = shapes(p, ymax=240, xmax=380)
ticks, words = fit_ticks(p, None, 178, 60, 230)
vals = [0.6, 0.4, 0.2]                       # 위에서부터
assert len(ticks) == 3, ticks
a, b, res = line_fit(ticks, vals)
xs = sorted({round(m[1], 1) for m in marks})
assert len(xs) == 3, xs
fig1 = {"_calibration": {"y_ticks_pt": ticks, "fit_max_resid_win_rate": res, "x_pt": xs}, "win_rate": {}, "ci_half_width": {}}
for name in ["PPO-ptx", "PPO", "SFT", "GPT (prompted)", "GPT"]:
    pts = sorted([m for m in marks if m[0] == name], key=lambda m: m[1])
    assert len(pts) == 3, (name, len(pts))
    fig1["win_rate"][name] = [round(float(a * m[2] + b), 4) for m in pts]
    hw = []
    for m in pts:
        bb = [x for x in bars if x[0] == name and abs(x[1] - m[1]) < 0.5]
        if bb:
            hw.append(round(float(abs(a) * (bb[0][3] - bb[0][2]) / 2), 4))
        else:
            hw.append(None)
    fig1["ci_half_width"][name] = hw
fig1["sizes"] = SIZES
out["fig1"] = fig1

# ---- 그림 3 ----
p = doc[10]
marks, bars = shapes(p, ymax=320)
ticks, words = fit_ticks(p, None, 178, 90, 290)
tt = sorted(ticks)
assert len(tt) == 6, tt
top, bot = sorted(tt[:3]), sorted(tt[3:])     # 위 패널 3개, 아래 패널 3개 (y 오름차순)
cut = (top[-1] + bot[0]) / 2
fits = {"top": line_fit(top, [0.75, 0.5, 0.25]), "bottom": line_fit(bot, [0.75, 0.5, 0.25])}
def clusters(vals, gap=8.0):
    vals = sorted(vals)
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] < gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


left_c = clusters([m[1] for m in marks if m[1] < 318])
right_c = clusters([m[1] for m in marks if m[1] >= 318])
assert len(left_c) == 3 and len(right_c) == 3, (left_c, right_c)
panels = {"GPT distribution": left_c, "Instruct distribution": right_c}
fig3 = {"_calibration": {"top_ticks_pt": top, "bottom_ticks_pt": bot, "fit_max_resid_win_rate": {k: v[2] for k, v in fits.items()}, "x_left": left_c, "x_right": right_c}, "win_rate": {}, "ci_half_width": {}}
for dist, px in panels.items():
    for row, rowname in (("top", "Heldout workers"), ("bottom", "Training workers")):
        a, b, _ = fits[row]
        key = f"{dist} / {rowname}"
        fig3["win_rate"][key] = {}
        fig3["ci_half_width"][key] = {}
        for name in ["PPO-ptx", "PPO", "SFT", "GPT (prompted)", "GPT"]:
            pts = sorted([m for m in marks if m[0] == name and (m[2] < cut) == (row == "top") and min(abs(m[1] - x) for x in px) < 4.0], key=lambda m: m[1])
            if not pts:
                continue
            assert len(pts) == 3, (key, name, len(pts))
            fig3["win_rate"][key][name] = [round(float(a * m[2] + b), 4) for m in pts]
            hw = []
            for m in pts:
                bb = [x for x in bars if x[0] == name and abs(x[1] - m[1]) < 0.5]
                bb = [x for x in bb if abs((x[2] + x[3]) / 2 - m[2]) < 6]
                hw.append(round(float(abs(a) * (bb[0][3] - bb[0][2]) / 2), 4) if bb else None)
            fig3["ci_half_width"][key][name] = hw
fig3["sizes"] = SIZES
out["fig3"] = fig3

# ---- 03 §5.3의 눈으로 읽은 값과 비교 ----
eye = {"PPO-ptx": [0.525, 0.555, 0.66], "PPO": [0.525, 0.575, 0.627], "SFT": [0.348, 0.403, 0.50], "GPT (prompted)": [0.227, 0.265, 0.41], "GPT": [0.14, 0.192, 0.24]}
out["fig1_vs_eye_reading"] = {k: {"eye": eye[k], "vector": fig1["win_rate"][k], "diff": [round(v - e, 4) for v, e in zip(fig1["win_rate"][k], eye[k])]} for k in eye}
out["fig1_max_abs_diff_vs_eye"] = max(abs(x) for k in out["fig1_vs_eye_reading"].values() for x in k["diff"])

# ---- BT 직접 승률과 논문 직접 값 ----
def logit(p):
    return float(np.log(p / (1 - p)))


def sig(x):
    return float(1 / (1 + np.exp(-x)))


W = fig1["win_rate"]


def bt(a, b):                                   # a 대 b (둘 다 175B SFT 대비 승률)
    return round(sig(logit(a) - logit(b)), 4)


out["bt_direct"] = {
    "175B PPO-ptx vs 175B GPT (paper 0.85 +- 0.03)": bt(W["PPO-ptx"][2], W["GPT"][2]),
    "175B PPO-ptx vs few-shot 175B GPT (paper 0.71 +- 0.04)": bt(W["PPO-ptx"][2], W["GPT (prompted)"][2]),
    "1.3B PPO-ptx vs 175B GPT (not in paper)": bt(W["PPO-ptx"][0], W["GPT"][2]),
    "1.3B PPO vs 175B GPT (not in paper)": bt(W["PPO"][0], W["GPT"][2]),
    "6B PPO-ptx vs 175B GPT (not in paper)": bt(W["PPO-ptx"][1], W["GPT"][2]),
}
# 1.3B 대 175B GPT의 BT 승률의 오차: 두 승률의 95% 반폭을 logit에서 델타 법으로 합성(독립 가정, 근사)
def delta_ci(p1, h1, p2, h2):
    s1 = h1 / (p1 * (1 - p1)); s2 = h2 / (p2 * (1 - p2))
    z = logit(p1) - logit(p2)
    h = float(np.hypot(s1, s2))
    return [round(sig(z - h), 4), round(sig(z + h), 4)]


h1 = fig1["ci_half_width"]["PPO-ptx"][0]; h2 = fig1["ci_half_width"]["GPT"][2]
out["bt_1p3B_ptx_vs_175B_GPT_delta_ci95"] = delta_ci(W["PPO-ptx"][0], h1, W["GPT"][2], h2)

# ---- 그림 3에서 확인할 것: 어떤 패널이 서론의 73.4(대 SFT)와 맞는가 ----
out["fig3_175B_ppo_ptx_panels"] = {k: v["PPO-ptx"][2] for k, v in fig3["win_rate"].items()}
out["fig3_175B_ppo_panels"] = {k: v["PPO"][2] for k, v in fig3["win_rate"].items()}
out["fig3_max_175B_sft_diff_from_half"] = max(abs(v["SFT"][2] - 0.5) for v in fig3["win_rate"].values())

# FLAN, T0는 SFT 대비 승률 0.298, 0.268(서론, 본문 그대로)을 쓴다. 그림 1 값과 그림 3 보류 라벨러 패널 값으로 각각 계산한다.
held = fig3["win_rate"]["Instruct distribution / Heldout workers"]["PPO-ptx"][2]
out["bt_flan_t0"] = {
    "paper_direct": {"FLAN": 0.78, "T0": 0.79},
    "with_fig1_0.6598": {"FLAN": bt(W["PPO-ptx"][2], 0.298), "T0": bt(W["PPO-ptx"][2], 0.268)},
    "with_fig3_heldout_instruct_panel": {"FLAN": bt(held, 0.298), "T0": bt(held, 0.268)},
    "with_intro_0.734": {"FLAN": bt(0.734, 0.298), "T0": bt(0.734, 0.268)},
}
# 그림 1은 그림 3의 오른쪽 아래 패널(Instruct 분포, 훈련 라벨러)과 같은 값인가
a1 = fig1["win_rate"]; a3 = fig3["win_rate"]["Instruct distribution / Training workers"]
out["fig1_equals_fig3_bottom_right_max_abs_diff"] = max(abs(x - y) for k in a1 for x, y in zip(a1[k], a3[k]))
out["fig3_all_175B_ppo_ptx_max"] = max(v["PPO-ptx"][2] for v in fig3["win_rate"].values())
out["fig3_min_ci_half_width"] = min(x for v in fig3["ci_half_width"].values() for k in v.values() for x in k if x is not None)

(HERE / "r4_digitize_fig1_fig3_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("fig1_vs_eye_reading", "fig1_max_abs_diff_vs_eye", "bt_direct", "bt_1p3B_ptx_vs_175B_GPT_delta_ci95", "fig3_175B_ppo_ptx_panels", "fig3_175B_ppo_panels", "fig3_max_175B_sft_diff_from_half", "bt_flan_t0", "fig1_equals_fig3_bottom_right_max_abs_diff", "fig3_all_175B_ppo_ptx_max", "fig3_min_ci_half_width")}, ensure_ascii=False, indent=1))
