"""R1: 원문 PDF(arXiv v3) 쪽 19(그림 5)와 쪽 20(그림 6)의 벡터 꺾은선에서 곡선 점을 읽고 스텝별 격차와 표본 오차를 계산한다.

축 보정: 검은 눈금 표시(짧은 선)를 눈금 글자의 값에 직선 적합한다(잔차를 결과에 적음).
그림 5(1.3B): RFT 보라, Online RFT 초록, GRPO+OS 주황, GRPO+PS 파랑, 점 45개(스텝 0–8800, 200 간격).
그림 6(7B 반복 RL): Iteration-0 보라, Iteration-1 주황, Iteration-2 초록.
표본 오차: GSM8K 1,319문항, MATH 5,000문항(03 §7.1과 같은 가정)으로 이항 표준오차와 문항 수로 환산한다. 두 곡선이 같은 평가 집합이라 짝 검정의 최악 구성(불일치 최대)도 낸다.
학습·표본 추출 없음. 결과: r1_digitize_fig5_fig6_results.json. 실행: python r1_digitize_fig5_fig6.py (pymupdf, numpy 필요)
"""
import json
import math
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pymupdf

from minimal_impl import paired_worst_case_p, two_prop_z_p

HERE = Path(__file__).parent
doc = pymupdf.open(HERE.parent / "paper" / "paper.pdf")
N = {"GSM8K": 1319, "MATH": 5000}


def rc(t):
    return tuple(round(x, 3) for x in t) if t else None


def calib(page, panel_x0, panel_x1, ylab_x, ytick_xmax):
    """패널의 y 눈금(왼쪽 밖의 짧은 가로 표시)과 x 눈금(아래 짧은 세로 표시)을 눈금 글자의 값에 직선 적합."""
    words = page.get_text("words")
    yt = sorted({round(d["rect"].y0, 2) for d in page.get_drawings() if rc(d.get("color")) == (0, 0, 0) and d.get("fill") and abs(d["rect"].y1 - d["rect"].y0) < 1e-6 and d["rect"].x1 <= ytick_xmax + 0.3 and d["rect"].x0 >= ytick_xmax - 3.5})
    ylabs = sorted([(float(w[4]), (w[1] + w[3]) / 2) for w in words if re.fullmatch(r"\d+", w[4]) and abs((w[0] + w[2]) / 2 - ylab_x) < 6 and 100 < (w[1] + w[3]) / 2 < 430], key=lambda t: -t[1])
    assert len(yt) == len(ylabs), (yt, ylabs)
    vals = [v for v, _ in sorted(ylabs, key=lambda t: t[1])]      # y(아래로 커짐) 오름차순 = 값 내림차순
    ay, by = np.polyfit(yt, vals, 1)
    ry = float(np.max(np.abs(ay * np.array(yt) + by - np.array(vals))))
    xt = sorted({round(d["rect"].x0, 2) for d in page.get_drawings() if rc(d.get("color")) == (0, 0, 0) and d.get("fill") and abs(d["rect"].x1 - d["rect"].x0) < 1e-6 and panel_x0 < d["rect"].x0 < panel_x1 + 1 and d["rect"].y0 > 400 * 0 + 120})
    xlabs = sorted([(float(w[4]), (w[0] + w[2]) / 2) for w in words if re.fullmatch(r"\d+", w[4]) and panel_x0 - 5 < (w[0] + w[2]) / 2 < panel_x1 + 5 and (w[1] + w[3]) / 2 > 255 and float(w[4]) in (0, 1300, 2000, 2300, 3300, 4000, 4300, 5300, 6000, 8000)], key=lambda t: t[1])
    assert len(xt) == len(xlabs), (xt, xlabs)
    ax, bx = np.polyfit(xt, [v for v, _ in xlabs], 1)
    rx = float(np.max(np.abs(ax * np.array(xt) + bx - np.array([v for v, _ in xlabs]))))
    return (ax, bx, ay, by), {"y_fit_max_resid": ry, "x_fit_max_resid": rx, "n_yticks": len(yt), "n_xticks": len(xt)}


def polylines(page, colors, x0, x1):
    res = {}
    for d in page.get_drawings():
        col = rc(d.get("color"))
        if col in colors and d.get("fill") is None and len(d["items"]) >= 20 and x0 < d["rect"].x0 < x1 and d["rect"].y0 > 100:
            P = [d["items"][0][1]] + [it[2] for it in d["items"]]
            res[colors[col]] = P
    return res


out = {}

# ---------------- 그림 5 (쪽 인덱스 18) ----------------
p5 = doc[18]
C5 = {(0.502, 0.0, 0.502): "RFT", (0.0, 0.502, 0.0): "Online RFT", (1.0, 0.647, 0.0): "GRPO+OS", (0.0, 0.0, 1.0): "GRPO+PS"}
panels5 = {"GSM8K": dict(x0=133, x1=286, ylab_x=116.6, ytick_xmax=126.0), "MATH": dict(x0=337, x1=490, ylab_x=320.7, ytick_xmax=330.1)}
fig5 = {}
for name, cfg in panels5.items():
    (ax, bx, ay, by), info = calib(p5, cfg["x0"], cfg["x1"], cfg["ylab_x"], cfg["ytick_xmax"])
    lines = polylines(p5, C5, cfg["x0"] - 1, cfg["x1"] + 1)
    assert set(lines) == set(C5.values())
    series = {}
    for k, P in lines.items():
        steps = [float(ax * q.x + bx) for q in P]
        acc = [float(ay * q.y + by) for q in P]
        series[k] = {"step": [round(s) for s in steps], "acc": [round(a, 3) for a in acc]}
    fig5[name] = {"_calibration": info, "series": series}
out["fig5"] = fig5

# ---------------- 그림 6 (쪽 인덱스 19) ----------------
p6 = doc[19]
C6 = {(0.502, 0.0, 0.502): "Iteration-0", (1.0, 0.647, 0.0): "Iteration-1", (0.0, 0.502, 0.0): "Iteration-2"}
panels6 = {"GSM8K": dict(x0=133, x1=286, ylab_x=116.6, ytick_xmax=126.0), "MATH": dict(x0=337, x1=490, ylab_x=320.7, ytick_xmax=330.1)}
fig6 = {}
for name, cfg in panels6.items():
    (ax, bx, ay, by), info = calib(p6, cfg["x0"], cfg["x1"], cfg["ylab_x"], cfg["ytick_xmax"])
    lines = polylines(p6, C6, cfg["x0"] - 1, cfg["x1"] + 1)
    series = {}
    for k, P in lines.items():
        series[k] = {"step": [round(float(ax * q.x + bx)) for q in P], "acc": [round(float(ay * q.y + by), 3) for q in P]}
    fig6[name] = {"_calibration": info, "series": series}
out["fig6"] = fig6

# ---------------- 파생: 그림 5 ----------------
def binom_se(p_pct, n):
    p = p_pct / 100
    return 100 * math.sqrt(p * (1 - p) / n)


der5 = {}
for name in ("GSM8K", "MATH"):
    s = fig5[name]["series"]
    n = N[name]
    steps = s["RFT"]["step"]
    assert all(s[k]["step"] == steps for k in s)
    A = {k: np.array(v["acc"]) for k, v in s.items()}
    idx_last = [i for i, st in enumerate(steps) if st >= 6800]               # 마지막 체크포인트 11개(스텝 6800-8800)
    idx_mid = [i for i, st in enumerate(steps) if 2000 <= st <= 4000]
    d = {"n_points": len(steps), "steps_first_last": [steps[0], steps[-1]], "start_acc": {k: round(float(A[k][0]), 2) for k in A},
         "last_mean_steps_ge_6800": {k: round(float(A[k][idx_last].mean()), 2) for k in A}, "last_std_steps_ge_6800": {k: round(float(A[k][idx_last].std(ddof=1)), 2) for k in A},
         "peak": {k: [round(float(A[k].max()), 2), steps[int(A[k].argmax())]] for k in A}, "final_point": {k: round(float(A[k][-1]), 2) for k in A}}
    # 체크포인트 사이 변동과 이항 표준오차(단일 평가) 비교: 스텝 >= 4000에서 1차 차분의 표준편차 / sqrt(2)
    late = [i for i, st in enumerate(steps) if st >= 4000]
    d["step_to_step_noise_sd_(diff_sd_over_sqrt2)_steps_ge_4000"] = {k: round(float(np.diff(A[k][late]).std(ddof=1) / math.sqrt(2)), 2) for k in A}
    d["binomial_se_single_eval_at_last_mean"] = {k: round(binom_se(float(A[k][idx_last].mean()), n), 2) for k in A}
    pairs = [("GRPO+PS", "GRPO+OS"), ("GRPO+OS", "Online RFT"), ("Online RFT", "RFT"), ("GRPO+PS", "Online RFT"), ("GRPO+PS", "RFT"), ("GRPO+OS", "RFT")]
    gaps = {}
    for hi, lo in pairs:
        g_last = float((A[hi][idx_last] - A[lo][idx_last]).mean())
        g_sd = float((A[hi][idx_last] - A[lo][idx_last]).std(ddof=1))
        frac = float(np.mean(A[hi][late] > A[lo][late]))
        k_hi = round(float(A[hi][idx_last].mean()) * n / 100)
        k_lo = round(float(A[lo][idx_last].mean()) * n / 100)
        z, pz = two_prop_z_p(k_lo, n, k_hi, n)
        pw, b, c = paired_worst_case_p(k_lo, k_hi, n)
        gaps[f"{hi} - {lo}"] = {"last_mean_gap_pt": round(g_last, 2), "gap_sd_over_last_11_points": round(g_sd, 2), "gap_items": round(g_last * n / 100), "fraction_of_steps_ge_4000_hi_above_lo": round(frac, 3),
                                "unpaired_z": round(z, 2), "unpaired_p": pz, "paired_worst_case_p": pw, "paired_worst_case_b_c": [b, c]}
        # 스텝별 격차의 요약(2000, 4000, 6000, 8000 근처)
    d["gaps_last_mean"] = gaps
    chk = [s_ for s_ in (1000, 2000, 4000, 6000, 8000) if s_ in steps]
    d["gap_by_step"] = {f"{hi} - {lo}": {str(st): round(float(A[hi][steps.index(st)] - A[lo][steps.index(st)]), 2) for st in chk} for hi, lo in pairs}
    # 표본 오차 문턱: 독립 두 비율의 z > 1.96이 되는 격차(pt) at p = 마지막 평균 GRPO+PS
    pm = float(A["GRPO+PS"][idx_last].mean())
    d["gap_threshold_pt_for_unpaired_z_1.96_at_p_of_GRPO+PS"] = round(1.96 * math.sqrt(2) * binom_se(pm, n), 2)
    der5[name] = d
out["fig5_derived"] = der5

# ---------------- 파생: 그림 6 ----------------
der6 = {}
for name in ("GSM8K", "MATH"):
    s = fig6[name]["series"]
    n = N[name]
    d = {}
    for k, v in s.items():
        a = np.array(v["acc"])
        d[k] = {"n_points": len(a), "step_first_last": [v["step"][0], v["step"][-1]], "start": round(float(a[0]), 2), "final": round(float(a[-1]), 2), "peak": [round(float(a.max()), 2), v["step"][int(a.argmax())]],
                "last5_mean": round(float(a[-5:].mean()), 2)}
    g = {}
    for hi, lo in (("Iteration-1", "Iteration-0"), ("Iteration-2", "Iteration-1")):
        hm, lm = np.array(s[hi]["acc"][-5:]).mean(), np.array(s[lo]["acc"][-5:]).mean()
        hp, lp = np.array(s[hi]["acc"]).max(), np.array(s[lo]["acc"]).max()
        k_hi, k_lo = round(hp * n / 100), round(lp * n / 100)
        z, pz = two_prop_z_p(k_lo, n, k_hi, n)
        pw, b, c = paired_worst_case_p(k_lo, k_hi, n)
        g[f"{hi} - {lo}"] = {"last5_mean_gap_pt": round(float(hm - lm), 2), "peak_gap_pt": round(float(hp - lp), 2), "peak_gap_items": round(float((hp - lp) * n / 100)), "unpaired_z_on_peaks": round(z, 2), "paired_worst_case_p_on_peaks": pw}
    d["gaps"] = g
    d["binomial_se_single_eval_at_peak_of_Iteration-2"] = round(binom_se(float(np.array(s["Iteration-2"]["acc"]).max()), n), 2)
    der6[name] = d
out["fig6_derived"] = der6

# 그림 6의 시작점과 표 5(탐욕 디코딩)의 값 대조: Instruct 7B 82.9 / 46.8, RL 7B 88.2 / 51.7
t5 = {"GSM8K": {"Instruct": 82.9, "RL": 88.2}, "MATH": {"Instruct": 46.8, "RL": 51.7}}
cmp6 = {}
for name in ("GSM8K", "MATH"):
    s6 = fig6[name]["series"]
    row = {"iteration0_start_vs_table5_instruct": [s6["Iteration-0"]["acc"][0], t5[name]["Instruct"]]}
    near = {}
    for k, v in s6.items():
        a = np.array(v["acc"])
        j = int(np.abs(a - t5[name]["RL"]).argmin())
        near[k] = {"nearest_point": [round(float(a[j]), 2), v["step"][j]], "abs_diff": round(float(abs(a[j] - t5[name]["RL"])), 3), "curve_max": round(float(a.max()), 2), "rank_of_nearest_among_points_desc": int((a > a[j] + 1e-9).sum()) + 1}
    row["table5_RL_vs_nearest_curve_point"] = near
    cmp6[name] = row
out["fig6_vs_table5"] = cmp6

# 반복 k의 시작점이 이전 반복 곡선의 어느 위치와 같은 값인가(같은 스텝에서 이전 곡선의 값, 이전 곡선의 최대 위치)
start_link = {}
for name in ("GSM8K", "MATH"):
    s6 = fig6[name]["series"]
    row = {}
    for cur, prev in (("Iteration-1", "Iteration-0"), ("Iteration-2", "Iteration-1")):
        st0, a0 = s6[cur]["step"][0], s6[cur]["acc"][0]
        ps, pa = np.array(s6[prev]["step"]), np.array(s6[prev]["acc"])
        j = int(np.abs(ps - st0).argmin())
        row[f"{cur}_start"] = {"step": st0, "acc": a0, f"{prev}_acc_at_same_step": [int(ps[j]), round(float(pa[j]), 2)], f"{prev}_peak": [int(ps[int(pa.argmax())]), round(float(pa.max()), 2)]}
    start_link[name] = row
out["fig6_iteration_start_vs_previous_curve"] = start_link
(HERE / "r1_digitize_fig5_fig6_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"calib5": {k: v["_calibration"] for k, v in fig5.items()}, "calib6": {k: v["_calibration"] for k, v in fig6.items()}}, indent=0))
for name in ("GSM8K", "MATH"):
    x = der5[name]
    print(name, {k: x[k] for k in ("start_acc", "last_mean_steps_ge_6800", "last_std_steps_ge_6800", "peak", "step_to_step_noise_sd_(diff_sd_over_sqrt2)_steps_ge_4000", "binomial_se_single_eval_at_last_mean", "gap_threshold_pt_for_unpaired_z_1.96_at_p_of_GRPO+PS")})
    for k, v in x["gaps_last_mean"].items():
        print("  ", k, v)
    print("  by step", x["gap_by_step"])
    print(name, json.dumps(der6[name]))
