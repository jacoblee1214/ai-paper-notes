"""LR sensitivity(논문 2.2절 정의)를 그림 1 위 패널의 점에서 다시 계산해 아래 패널의 값과 비교한다.
정의: S = E_eta[min(l(eta), l0) - l*], l* = min_eta l(eta), eta in {3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1}.
그림 위 패널에서 발산한 점은 y축 위로 잘려 있어(4.356 이상) 값을 알 수 없으므로,
l0를 미지수로 두고 아래 패널의 S에서 역산해 크기마다 일관된지 본다.
의존: numpy. 입력: analysis/fig1_points.json (digitize_fig1.py가 만듦). 실행: python3 -I analysis/lr_sensitivity_recompute.py
"""
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "analysis" / "fig1_points.json").read_text())
SIZES = [2.4e6, 9.4e6, 1.9e7, 4.2e7, 8.5e7, 1.5e8, 3.0e8, 1.2e9]
GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
RANGE = GRID[1:8]            # 3e-4 ... 3e-1 (7개)
CLIP = 4.356                 # 위 패널 위쪽 경계: 이 값으로 잘린 점은 발산(손실 >= 4.356)

def observed(curve):
    """각 격자 LR에 대해 읽은 손실 또는 None(발산, 위로 잘림)."""
    out = {}
    for lx, y in curve:
        lr = 10 ** lx
        g = min(GRID, key=lambda v: abs(math.log10(v) - lx))
        if abs(math.log10(g) - lx) < 0.02 and y < CLIP - 1e-3:
            out[g] = y
    return {g: out.get(g) for g in GRID}

res = {}
for key in ("qk_true", "qk_false"):
    mk_list = [(10 ** x, 10 ** y) for x, y in d["bottom_markers"][key]]  # (N, S)
    rows = []
    for N, cv in zip(SIZES, d["top"][key]):
        ob = observed(cv)
        vals = [ob[g] for g in RANGE]
        good = [v for v in vals if v is not None]
        lstar = min(good)
        k_div = sum(v is None for v in vals)
        dev = sum(v - lstar for v in good)
        S_floor = dev / 7  # 발산 점의 기여를 (l0 - l*) = 0 으로 둔 하한
        near = min(mk_list, key=lambda t: abs(math.log10(t[0] / N)))
        S_fig = near[1] if abs(math.log10(near[0] / N)) < 0.03 else None  # 2.4M은 아래 패널 범위 밖
        if S_fig is not None and k_div > 0:
            l0_impl = lstar + (7 * S_fig - dev) / k_div
        else:
            l0_impl = None
        rows.append({"N": N, "l_star": round(lstar, 3), "k_div_in_range": k_div, "S_from_points_no_div": round(S_floor, 4),
                     "S_figure_bottom": None if S_fig is None else round(S_fig, 4),
                     "implied_l0_or_div_loss": None if l0_impl is None else round(l0_impl, 2),
                     "best_lr": max((g for g in RANGE if ob[g] == lstar), default=None)})
    res[key] = rows
    print(key)
    for r in rows: print("  ", r)

# 각 곡선에서 손실이 l*+0.1 넘게 나빠지거나 발산하는 가장 낮은 LR (qk-layernorm 유무)
first_bad = {}
for key in ("qk_true", "qk_false"):
    out_ = []
    for N, cv in zip(SIZES, d["top"][key]):
        ob = observed(cv); ls = min(v for v in ob.values() if v is not None)
        bad = [g for g in GRID if g > 3e-3 and (ob[g] is None or ob[g] > ls + 0.1)]
        out_.append((N, min(bad) if bad else None))
    first_bad[key] = out_
    print("처음으로 l*+0.1 초과 또는 발산하는 LR", key, out_)
res["_first_bad_lr"] = first_bad
# 검산: 발산이 없는 크기(qk_true)에서 l0 가정과 무관하게 S가 맞아야 한다
ok = []
for r in res["qk_true"]:
    if r["k_div_in_range"] == 0 and r["S_figure_bottom"] is not None:
        ok.append((r["N"], r["S_from_points_no_div"], r["S_figure_bottom"], round(r["S_from_points_no_div"] / r["S_figure_bottom"] - 1, 3)))
print("발산 없는 크기의 재계산 vs 그림:", ok)
# 남은 이름: 발산이 없는 qk_true 전체(8개)에서 N에 대한 로그-로그 기울기(그림 값 7개 기준)
pts = [(r["N"], r["S_figure_bottom"]) for r in res["qk_true"] if r["S_figure_bottom"]]
sl = np.polyfit([math.log10(a) for a, _ in pts], [math.log10(b) for _, b in pts], 1)[0]
print("qk_true: S ~ N^%.2f (그림 값 %d개)" % (sl, len(pts)))
pts_f = [(r["N"], r["S_figure_bottom"]) for r in res["qk_false"] if r["S_figure_bottom"]]
slf = np.polyfit([math.log10(a) for a, _ in pts_f], [math.log10(b) for _, b in pts_f], 1)[0]
print("qk_false: S ~ N^%.2f" % slf)
# 곡선의 매끄러움: qk_true의 3e-3..3e-1 다섯 점에 로그 LR 2차식을 맞춘 잔차 (자유도 2). 시드 잡음의 상한 추정
resid = []
for cv in d["top"]["qk_true"]:
    xs = [x for x, y in cv if 0.0029 < 10 ** x < 0.31 and abs(10 ** x - 0.30269) > 1e-3 and abs(10 ** x - 0.3013) > 1e-3 and 10 ** x < 0.3001][:5]
    ys = [y for x, y in cv if x in xs]
    c = np.polyfit(xs, ys, 2)
    r = np.array(ys) - np.polyval(c, xs)
    resid.append(float(np.sqrt((r ** 2).sum() / (len(xs) - 3))))
print("qk_true 2차 적합 잔차 표준편차(자유도 보정)", [round(v, 4) for v in resid])
# 시드 잡음 sigma가 있을 때 평평한 곡선의 S 하한: E[mean - min] of 7개 iid N(0, sigma^2) = sigma * E[max of 7 N(0,1)]
from math import erf, sqrt, pi, exp
xs_ = np.linspace(-8, 8, 160001)
Phi = np.array([0.5 * (1 + erf(v / sqrt(2))) for v in xs_[::100]])
pdf = np.exp(-xs_[::100] ** 2 / 2) / sqrt(2 * pi)
emax7 = float(np.trapz(xs_[::100] * 7 * Phi ** 6 * pdf, xs_[::100]))
print("E[max of 7 N(0,1)] =", round(emax7, 4), "-> 평평한 곡선의 기대 S = %.3f * sigma" % emax7)
res["_meta"] = {"slope_qk_true": float(sl), "slope_qk_false": float(slf), "plateau_resid_std": resid, "emax7": emax7}
(ROOT / "analysis" / "lr_sensitivity_recompute_results.json").write_text(json.dumps(res, indent=1))
print("ln(32101) =", round(math.log(32101), 3), "(l0가 균일 분포 손실이라면)")
(ROOT / "analysis" / "lr_sensitivity_recompute_results.json").write_text(json.dumps(res, indent=1))
