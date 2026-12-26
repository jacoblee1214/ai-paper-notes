"""VAR(arXiv:2404.02905) 검증: 그림 5·6의 스케일링 점을 PDF 벡터에서 읽어 다시 적합하고, 파라미터·토큰·계산량·표 산술을 검산한다.

입력: paper/paper.pdf (그림 5: 8쪽, 그림 6: 9쪽의 벡터 도형)와 스크립트에 옮겨 적은 논문 표(표 1, 3).
출력: analysis/var_recompute_results.json, analysis/var_points.csv(그림에서 읽은 점)
모델 학습·추론·표본 추출·몬테카를로는 하지 않는다. 부트스트랩은 읽은 12점(그림 5)을 다시 뽑는 작은 통계 검정이다(시드 고정).

실행: python3 -I analysis/var_recompute.py   (pymupdf, numpy, scipy)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import pymupdf
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
OUT = {}

# ----------------------------------------------------------------------------------------------
# 1. 그림 5, 6에서 점 읽기
# ----------------------------------------------------------------------------------------------
doc = pymupdf.open(PDF)

# 그림 5 (8쪽): 패널 (a) L_last, (b) L_avg(all scale), (c) Err_last, (d) Err_avg(all scale). 눈금 라벨은 그림에서 읽어 옮겨 적음.
FIG5 = {
    "L_last": dict(x0=129.6, grid_y=[190.9, 208.7, 226.4, 244.2, 261.9], ticks=[2.16, 1.66, 1.27, 0.97, 0.74]),
    "L_all": dict(x0=228.3, grid_y=[190.9, 208.7, 226.4, 244.2, 261.9], ticks=[1.81, 1.44, 1.14, 0.91, 0.72]),
    "Err_last": dict(x0=326.9, grid_y=[190.9, 208.7, 226.4, 244.2, 261.9], ticks=[96.8, 94.9, 93.1, 91.3, 89.6]),
    "Err_all": dict(x0=425.6, grid_y=[190.9, 208.7, 226.4, 244.2, 261.9], ticks=[97.6, 96.5, 95.4, 94.3, 93.2]),
}
FIG5_PRINTED = {  # 본문 식 11, 12 (N은 10억 단위)
    "L_last": (2.0, -0.23), "L_all": (2.5, -0.20), "Err_last": (4.9e2, -0.016), "Err_all": (6.5e2, -0.010),
}
DEPTHS = np.array([6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30], dtype=float)  # 점 x 위치가 이 깊이 집합과 잔차 0.1–0.2 pt로 맞음(아래 x_check)


def loglin(px, vals):
    """눈금선 위치(pt)와 눈금 값으로 ln(값) = a*pt + b 를 최소제곱으로 구한다. 잔차(상대 %)도 돌려준다."""
    A = np.vstack([px, np.ones(len(px))]).T
    sol, *_ = np.linalg.lstsq(A, np.log(vals), rcond=None)
    resid = np.exp(A @ sol) / np.array(vals) - 1
    return sol, resid


page5 = doc[7]
circ = sorted(
    ((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2)
    for d in page5.get_drawings()
    if d["type"] == "fs" and len(d["items"]) == 8 and d["fill"] == (0.0, 0.0, 0.0)
)
assert len(circ) == 48
points5 = {}
calib5 = {}
x_pts = {}
for i, (name, c) in enumerate(FIG5.items()):
    sol, resid = loglin(np.array(c["grid_y"]), c["ticks"])
    calib5[name] = dict(slope_ln_per_pt=sol[0], max_tick_rel_resid_pct=float(np.abs(resid).max() * 100))
    pts = circ[i * 12:(i + 1) * 12]
    ys = np.array([math.exp(sol[0] * y + sol[1]) for _, y in pts])
    if name.startswith("Err"):
        ys = ys / 100.0
    points5[name] = ys
    x_pts[name] = np.array([x for x, _ in pts])
OUT["fig5_axis_calibration"] = calib5

# x 보정: 점 12개가 N(d) = 73728 d^3 + c (c = 임베딩 등) 의 깊이 집합에 놓였는지 확인
xs = x_pts["L_last"] - 129.6
xcheck = {}
for c in (0.0, 2.57e6):
    lg = np.log10(73728 * DEPTHS ** 3 + c)
    A = np.vstack([lg, np.ones(12)]).T
    sol, *_ = np.linalg.lstsq(A, xs, rcond=None)
    r = xs - A @ sol
    xcheck[f"c={c:g}"] = dict(pt_per_decade=float(sol[0]), max_resid_pt=float(np.abs(r).max()))
OUT["fig5_x_check"] = xcheck
# 눈금 라벨 "10^-1", "10^0"의 중심(155.4, 182.7 pt)에서 본 십진 단위 길이: 27.3 pt. 위 적합의 26.8-27.2 pt와 일치.


def param_count(d, shared=False, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), V=4096, Cvae=32, classes=1000):
    """공개 코드(models/var.py, basic_var.py, build_vae_var)의 VAR 트랜스포머 파라미터를 직접 센다(VQVAE 제외)."""
    w = 64 * d
    L = sum(p * p for p in patch_nums)
    qkv, proj = 3 * w * w, w * w + w
    fc1, fc2 = w * 4 * w + 4 * w, 4 * w * w + w
    qvb = 2 * w  # q_bias, v_bias
    if shared:
        block = qkv + proj + fc1 + fc2 + qvb + 6 * w   # ada_gss
        shared_lin = 6 * w * w + 6 * w
    else:
        block = qkv + proj + fc1 + fc2 + qvb + 6 * w * w + 6 * w  # ada_lin (cond_dim = w)
        shared_lin = 0
    head_nm = w * 2 * w + 2 * w
    head = w * V + V
    word = Cvae * w + w
    cls = (classes + 1) * w
    pos_start = 1 * w
    pos = L * w
    lvl = len(patch_nums) * w
    total = d * block + shared_lin + head_nm + head + word + cls + pos_start + pos + lvl
    return total, w * w * (12 if shared else 18) * d


N_param = {int(d): param_count(int(d))[0] for d in DEPTHS}
N_eq8 = {int(d): 73728 * int(d) ** 3 for d in DEPTHS}
OUT["params"] = {
    "code_count": N_param,
    "eq8_73728d3": N_eq8,
    "paper_claims": {"6": 18.5e6, "16": 310e6, "20": 600e6, "24": 1.0e9, "30": 2.0e9},
    "d36_s_code_count": param_count(36, shared=True, patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32))[0],
    "d36_s_eq_footnote3_49152d3": 49152 * 36 ** 3,
    "quant_phi_params_each": 32 * 32 * 9 + 32,
}
OUT["params"]["phi_4_shared"] = 4 * OUT["params"]["quant_phi_params_each"]
OUT["params"]["phi_10_distinct"] = 10 * OUT["params"]["quant_phi_params_each"]

# 모델 크기 N: 코드 센 값(임베딩 포함)을 기본으로, Eq. 8(73728 d^3)을 대안으로 쓴다
N_code = np.array([N_param[int(d)] for d in DEPTHS]) / 1e9
N_eq8_b = np.array([N_eq8[int(d)] for d in DEPTHS]) / 1e9

rows = []
for i, d in enumerate(DEPTHS):
    rows.append(dict(panel="fig5", depth=int(d), N_B_code=N_code[i], N_B_eq8=N_eq8_b[i],
                     L_last=points5["L_last"][i], L_all=points5["L_all"][i], Err_last=points5["Err_last"][i], Err_all=points5["Err_all"][i]))


def ols(x, y):
    lx, ly = np.log(x), np.log(y)
    res = stats.linregress(lx, ly)
    alpha = res.slope
    beta = math.exp(res.intercept / alpha)  # y = (beta * x)^alpha
    return dict(alpha=alpha, beta=beta, r=res.rvalue, alpha_se=res.stderr, intercept=res.intercept)


def boot_alpha(x, y, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(set(idx)) < 3:
            continue
        out.append(ols(x[idx], y[idx])["alpha"])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


fit5 = {}
for name in FIG5:
    y = points5[name]
    f_code = ols(N_code, y)
    f_eq8 = ols(N_eq8_b, y)
    lo, hi = boot_alpha(N_code, y)
    pb, pa = FIG5_PRINTED[name]
    fit5[name] = dict(
        refit_code_N=f_code, refit_eq8_N=f_eq8, alpha_boot95=[lo, hi], printed=dict(beta=pb, alpha=pa),
        printed_pred_at_ends=[float((pb * N_code[0]) ** pa), float((pb * N_code[-1]) ** pa)],
        read_at_ends=[float(y[0]), float(y[-1])],
        max_rel_dev_printed_vs_points_pct=float(np.max(np.abs((pb * N_code) ** pa / y - 1)) * 100),
        max_rel_dev_refit_vs_points_pct=float(np.max(np.abs(np.exp(f_code["intercept"]) * N_code ** f_code["alpha"] / y - 1)) * 100),
    )
OUT["fig5_refit"] = fit5

# 그림 5의 파란 점선(적합선)이 인쇄된 식과 맞는지: 선의 양끝에서 기울기
blue = []
for d in page5.get_drawings():
    if d["type"] == "s" and d.get("color") and tuple(round(v, 2) for v in d["color"]) == (0.27, 0.51, 0.71) and len(d["items"]) == 2:
        blue.append(d)
OUT["fig5_blue_segments"] = len(blue)

# 곡률, 대안 형태, 외삽 점검 (L_last, L_all)
extra5 = {}
for name in ("L_last", "L_all", "Err_last", "Err_all"):
    y = points5[name]
    lx, ly = np.log(N_code), np.log(y)
    p2 = np.polyfit(lx, ly, 2)
    lin = np.polyfit(lx, ly, 1)
    rss1 = float(((ly - np.polyval(lin, lx)) ** 2).sum())
    rss2 = float(((ly - np.polyval(p2, lx)) ** 2).sum())
    F = ((rss1 - rss2) / 1) / (rss2 / (12 - 3))
    pF = float(1 - stats.f.cdf(F, 1, 9))
    # 대안: y = a + b ln N (같은 모수 2개). 같은 척도(로그 y)에서 잔차를 비교하려고 y 자체의 상대 잔차 RMS로 비교
    ab = np.polyfit(lx, y, 1)
    rel_lin = float(np.sqrt((((np.polyval(ab, lx) / y) - 1) ** 2).mean()))
    rel_pow = float(np.sqrt((((np.exp(np.polyval(lin, lx)) / y) - 1) ** 2).mean()))
    # 외삽: 작은 6점(d<=16)으로 적합해 큰 6점(d>=18)을 예측
    tr = slice(0, 6)
    te = slice(6, 12)
    ltr = np.polyfit(lx[tr], ly[tr], 1)
    pred = np.exp(np.polyval(ltr, lx[te]))
    ext_err = (pred / y[te] - 1) * 100
    # 마지막 4점(d=22,24,26,30)만의 국소 기울기
    loc = np.polyfit(lx[-4:], ly[-4:], 1)[0]
    first4 = np.polyfit(lx[:4], ly[:4], 1)[0]
    extra5[name] = dict(
        quad_coeff=float(p2[0]), F_quad=float(F), p_quad=pF, rss_lin=rss1, rss_quad=rss2,
        rel_rms_powerlaw=rel_pow, rel_rms_loglinear_in_N=rel_lin,
        extrapolation_from_d6_16_to_d18_30_pct=[float(v) for v in ext_err], slope_first4=float(first4), slope_last4=float(loc),
        pearson_r_loglog=float(stats.pearsonr(lx, ly)[0]),
    )
# L_inf를 둔 3모수 적합: L = Linf + (N0/N)^a  (L_last, L_all)
inf_fit = {}
for name in ("L_last", "L_all"):
    y = points5[name]

    def f(N, Linf, lnN0, a):
        return Linf + np.exp(a * (lnN0 - np.log(N)))

    best = None
    for Linf0 in (0.0, 0.3, 0.5):
        try:
            popt, pcov = optimize.curve_fit(f, N_code, y, p0=[Linf0, -3.0, 0.4], maxfev=20000)
            sse = float(((f(N_code, *popt) - y) ** 2).sum())
            if best is None or sse < best[1]:
                best = (popt, sse, pcov)
        except Exception as e:  # noqa
            pass
    # 순수 거듭제곱(Linf=0)의 SSE
    p0 = np.polyfit(np.log(N_code), np.log(y), 1)
    sse0 = float(((np.exp(np.polyval(p0, np.log(N_code))) - y) ** 2).sum())
    popt, sse1, pcov = best
    F = ((sse0 - sse1) / 1) / (sse1 / (12 - 3))
    inf_fit[name] = dict(Linf=float(popt[0]), alpha=float(popt[2]), N0_B=float(math.exp(popt[1])),
                         sse_pure=sse0, sse_with_Linf=sse1, F=float(F), p=float(1 - stats.f.cdf(F, 1, 9)),
                         Linf_se=float(math.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else None)
OUT["fig5_extra"] = extra5
OUT["fig5_Linf_fit"] = inf_fit

# 외삽: 인쇄된 식과 재적합식이 7B, 20B에서 내는 L_last
ext_pred = {}
for N in (7.0, 20.0):
    pb, pa = FIG5_PRINTED["L_last"]
    f_ = fit5["L_last"]["refit_code_N"]
    ext_pred[str(N)] = dict(printed=float((pb * N) ** pa), refit=float(math.exp(f_["intercept"]) * N ** f_["alpha"]))
OUT["fig5_extrapolation_L_last"] = ext_pred

# 그림 5의 L 점과 표 1의 FID (d=16,20,24,30): 손실 스케일링이 FID를 얼마나 설명하나(점 4개)
FID_T1 = {16: 3.30, 20: 2.57, 24: 2.09, 30: 1.92}
idx = [int(np.where(DEPTHS == d)[0][0]) for d in FID_T1]
Ls = points5["L_last"][idx]
fids = np.array(list(FID_T1.values()))
res = stats.linregress(np.log(Ls), np.log(fids))
OUT["fid_vs_loss"] = dict(depths=list(FID_T1), L_last=[float(v) for v in Ls], fid=[float(v) for v in fids],
                          slope_lnFID_lnL=float(res.slope), r=float(res.rvalue),
                          fid_ratio_d16_d30=float(fids[0] / fids[-1]), L_ratio_d16_d30=float(Ls[0] / Ls[-1]),
                          step_ratios_fid=[float(fids[i + 1] / fids[i]) for i in range(3)],
                          step_ratios_L=[float(Ls[i + 1] / Ls[i]) for i in range(3)])

# 그림 6 (9쪽): 파레토 프런티어(검은 선)와 적합선(빨간 점선)
page6 = doc[8]
LEFT_X = {2: 156.7, 5: 265.0}
RIGHT_X = {2: 359.1, 5: 467.4}
PANELS6 = {
    "L_all": dict(side="L", gy=[75.1, 93.7, 112.4, 131.0, 149.7], ticks=[3.07, 2.14, 1.49, 1.04, 0.72], printed=(2.2e-5, -0.13)),
    "L_last": dict(side="R", gy=[75.1, 93.7, 112.4, 131.0, 149.7], ticks=[3.85, 2.55, 1.69, 1.12, 0.74], printed=(1.5e-5, -0.16)),
    "Err_all": dict(side="L", gy=[174.5, 193.2, 211.8, 230.5, 249.2], ticks=[99.8, 98.1, 96.5, 94.9, 93.2], printed=(8.1e-2, -0.0067)),
    "Err_last": dict(side="R", gy=[174.5, 193.2, 211.8, 230.5, 249.2], ticks=[99.9, 97.2, 94.6, 92.1, 89.6], printed=(4.4e-2, -0.011)),
}
fig6 = {}
curve_rows = []


def polyline_pts(d):
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            for p in (it[1], it[2]):
                if not pts or abs(pts[-1][0] - p.x) + abs(pts[-1][1] - p.y) > 1e-6:
                    pts.append((p.x, p.y))
    return np.array(pts)


black = [d for d in page6.get_drawings() if d["type"] == "s" and d.get("color") == (0.0, 0.0, 0.0) and len(d["items"]) >= 100]
red = [d for d in page6.get_drawings() if d["type"] == "s" and d.get("color") and tuple(round(v, 2) for v in d["color"]) == (1.0, 0.39, 0.28) and len(d["items"]) >= 90]
assert len(black) == 4 and len(red) == 4
for name, c in PANELS6.items():
    sol, resid = loglin(np.array(c["gy"]), c["ticks"])
    xe = LEFT_X if c["side"] == "L" else RIGHT_X
    pt_per_dec = (xe[5] - xe[2]) / 3
    def xval(px):
        return 10 ** (2 + (px - xe[2]) / pt_per_dec)
    def yval(py):
        v = math.exp(sol[0] * py + sol[1])
        return v / 100 if name.startswith("Err") else v
    top = c["gy"][0] < 160
    def in_panel(d):
        r = d["rect"]
        inx = (r.x0 > 300) if c["side"] == "R" else (r.x1 < 300)
        iny = (r.y0 < 160) if top else (r.y0 > 160)
        return inx and iny
    bl = [d for d in black if in_panel(d)]
    rd = [d for d in red if in_panel(d)]
    assert len(bl) == 1 and len(rd) == 1, (name, len(bl), len(rd))
    P = polyline_pts(bl[0])
    C = np.array([xval(p[0]) for p in P])
    Y = np.array([yval(p[1]) for p in P])
    order = np.argsort(C)
    C, Y = C[order], Y[order]
    # 로그 C에서 균등한 100점으로 재표집(점 밀도 편중 제거)
    g = np.linspace(math.log(C[0]), math.log(C[-1]), 100)
    Yg = np.interp(g, np.log(C), np.log(Y))
    f_all = ols(C, Y)
    f_grid = stats.linregress(g, Yg)
    # 빨간 점선의 양끝으로 본 기울기(인쇄된 지수와 비교)
    R = polyline_pts(rd[0])
    Rc = np.array([xval(p[0]) for p in R]); Ry = np.array([yval(p[1]) for p in R])
    o = np.argsort(Rc); Rc, Ry = Rc[o], Ry[o]
    red_slope = float((math.log(Ry[-1]) - math.log(Ry[0])) / (math.log(Rc[-1]) - math.log(Rc[0])))
    pb, pa = c["printed"]
    printed_line = (pb * C) ** pa
    # 곡률과 잔차 패턴 (그리드 위에서)
    q = np.polyfit(g - g.mean(), Yg, 2)
    lin = np.polyfit(g - g.mean(), Yg, 1)
    resid_lin = Yg - np.polyval(lin, g - g.mean())
    # 인쇄된 식과 프런티어의 상대 차이(점 위치별)
    dev = printed_line / Y - 1
    # 앞 20%를 뺀 적합
    keep = g > g[0] + 0.2 * (g[-1] - g[0])
    f_cut = stats.linregress(g[keep], Yg[keep])
    fig6[name] = dict(
        n_vertices=int(len(P)), C_min=float(C[0]), C_max=float(C[-1]), decades=float(math.log10(C[-1] / C[0])),
        y_first=float(Y[0]), y_last=float(Y[-1]),
        printed=dict(beta=pb, alpha=pa),
        refit_all_vertices=dict(alpha=f_all["alpha"], beta=f_all["beta"], r=f_all["r"]),
        refit_log_grid=dict(alpha=float(f_grid.slope), r=float(f_grid.rvalue)),
        refit_drop_first20pct=dict(alpha=float(f_cut.slope), r=float(f_cut.rvalue)),
        red_dashed_line_slope=red_slope, red_line_C_range=[float(Rc[0]), float(Rc[-1])],
        quad_coeff_loglog=float(q[0]),
        resid_sign_pattern_first_mid_last=[float(resid_lin[:20].mean()), float(resid_lin[40:60].mean()), float(resid_lin[-20:].mean())],
        printed_vs_frontier_max_abs_dev_pct=float(np.abs(dev).max() * 100),
        printed_vs_frontier_mean_dev_pct=float(dev.mean() * 100),
        axis_tick_max_rel_resid_pct=float(np.abs(resid).max() * 100),
    )
    for cc, yy in zip(C[::4], Y[::4]):
        curve_rows.append(dict(panel="fig6_" + name, C_PFlops=cc, value=yy))
OUT["fig6_refit"] = fig6

# 그림 5·6 끝점 일관성: 그림 6의 프런티어 끝(d30 학습 종료)은 그림 5의 d=30 점과 같아야 한다
OUT["fig5_vs_fig6_endpoints"] = {
    k: dict(fig5_d30=float(points5[k][-1]), fig6_end=fig6[k]["y_last"]) for k in ("L_last", "L_all", "Err_last", "Err_all")
}

# 인쇄 식 라벨(11-16)과 그림 범례의 대응 점검
OUT["eq_label_check"] = {
    "text_eq13_14": {"L_last": (2.2e-5, -0.13), "L_avg": (1.5e-5, -0.16)},
    "figure6_legend": {"all_scale": (2.2e-5, -0.13), "last_scale": (1.5e-5, -0.16)},
    "text_eq15_16": {"Err_last": (8.1e-2, -0.0067), "Err_avg": (4.4e-2, -0.011)},
    "figure6_legend_err": {"all_scale": (8.1e-2, -0.0067), "last_scale": (4.4e-2, -0.011)},
    "data_y_end_last_vs_all": {"L_last": fig6["L_last"]["y_last"], "L_all": fig6["L_all"]["y_last"], "Err_last": fig6["Err_last"]["y_last"], "Err_all": fig6["Err_all"]["y_last"]},
    "fig5_legend_vs_text_err": {"fig5_legend": [(5e2, -0.02), (6e2, -0.01)], "text": [(4.9e2, -0.016), (6.5e2, -0.010)]},
    "pearson_caption_vs_panels": {"abstract_caption": -0.998, "fig5_panels": [-0.9993, -0.9995, -0.9978, -0.9989], "fig6_panels": [-0.998, -0.996, -0.997, -0.995]},
}

# ----------------------------------------------------------------------------------------------
# 2. 토큰 수, 복잡도, 계산량
# ----------------------------------------------------------------------------------------------
PN256 = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
PN512 = (1, 2, 3, 4, 6, 9, 13, 18, 24, 32)
PN1024 = (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64)
tok = {}
for nm, pn in (("256", PN256), ("512", PN512), ("1024", PN1024)):
    L = sum(p * p for p in pn)
    n = pn[-1]
    cum = np.cumsum([p * p for p in pn])
    nk = np.array([p * p for p in pn])
    no_cache_var = float((cum.astype(float) ** 2).sum())          # 식 19의 정의: 단계 k의 비용 = (접두 토큰 수)^2
    kv_var = float((nk * cum).sum())                              # KV 캐시: 새 토큰 n_k^2개가 접두 전체를 봄
    ar_no_cache = n ** 2 * (n ** 2 + 1) * (2 * n ** 2 + 1) / 6    # 식 17
    ar_kv = n ** 2 * (n ** 2 + 1) / 2                             # 캐시를 쓰는 AR: 토큰 i가 i개를 봄
    tok[nm] = dict(steps=len(pn), tokens_var=L, tokens_raster=n * n, token_ratio=L / (n * n),
                   attn_pairs_var_nocache=no_cache_var, attn_pairs_ar_nocache=ar_no_cache, ratio_nocache=ar_no_cache / no_cache_var,
                   attn_pairs_var_kv=kv_var, attn_pairs_ar_kv=ar_kv, ratio_kv=ar_kv / kv_var, seq_steps_ratio=n * n / len(pn))
OUT["tokens"] = tok
OUT["tokens"]["fig4_example_L"] = 1 ** 2 + 2 ** 2 + 3 ** 2
OUT["tokens"]["tokens_per_epoch_imagenet_M"] = 1.28e6 * 680 / 1e6
OUT["tokens"]["tokens_350ep_B"] = 1.28e6 * 680 * 350 / 1e9
OUT["tokens"]["paper_text"] = "870B tokens per epoch; max 305B tokens"


# 식 21 (닫힌 형태)이 식 20과 같은지
def eq20(a, n):
    K = round(math.log(n, a)) + 1
    return sum(((a ** (2 * k) - 1) / (a * a - 1)) ** 2 for k in range(1, K + 1))


def eq21(a, n):
    num = (a ** 4 - 1) * math.log(n) + (a ** 8 * n ** 4 - 2 * a ** 6 * n ** 2 - 2 * a ** 4 * (n ** 2 - 1) + 2 * a ** 2 - 1) * math.log(a)
    return num / ((a ** 2 - 1) ** 3 * (a ** 2 + 1) * math.log(a))


OUT["eq21_check"] = {f"a={a},n={n}": dict(eq20=eq20(a, n), eq21=eq21(a, n)) for a, n in ((2, 16), (2, 64), (4, 16), (math.sqrt(2), 16))}
# 식 18-21의 전제(n_k = a^(k-1))와 실제 일정(1,2,3,4,5,6,8,10,13,16)의 비교
ratios = [PN256[i + 1] / PN256[i] for i in range(len(PN256) - 1)]
OUT["schedule_ratios"] = ratios
OUT["geometric_a_if_K10"] = 16 ** (1 / 9)

# 순전파 MAC 수(곱셈-덧셈 1회 = 1 MAC, DiT 관례의 "FLOPs"와 같은 단위)
def var_macs(d, pn=PN256, V=4096, Cvae=32):
    w = 64 * d
    nk = np.array([p * p for p in pn]); cum = np.cumsum(nk)
    L = int(nk.sum())
    linear = 12 * d * w * w * L              # qkv 3w^2 + proj w^2 + mlp 8w^2, 토큰마다
    attn = 2 * d * w * float((nk * cum).sum())   # QK^T와 AV, KV 캐시 사용
    head = w * V * L + Cvae * w * (L - nk[0])
    return dict(linear=linear, attn=attn, head=head, total=linear + attn + head)


def dit_macs(D=1152, depth=28, tokens=256, patch_in=4 * 2 * 2, out_ch=8):
    per_layer = tokens * 12 * D * D + 2 * tokens * tokens * D
    extra = tokens * patch_in * D + tokens * D * (2 * 2 * out_ch)
    return depth * per_layer + extra


dm = dit_macs()
OUT["macs"] = {
    "dit_xl2_per_forward_G": dm / 1e9,
    "dit_xl2_250steps_T": 250 * dm / 1e12,
}
for d in (16, 20, 24, 30):
    m = var_macs(d)
    OUT["macs"][f"var_d{d}_G"] = {k: v / 1e9 for k, v in m.items()}
    OUT["macs"][f"var_d{d}_ratio_dit250_over_var"] = float(250 * dm / m["total"])
# 같은 N의 캐시 AR(256 토큰)과의 선형 계산량 비
OUT["macs"]["var_over_cachedAR_linear_ratio"] = 680 / 256
OUT["macs"]["var_d30_over_d16_macs"] = var_macs(30)["total"] / var_macs(16)["total"]
OUT["macs"]["time_ratio_d30_over_d16_table1"] = 1 / 0.4
# DiT-L/2: D=1024, depth 24
OUT["macs"]["dit_L2_over_XL2_macs"] = dit_macs(1024, 24) / dm
OUT["macs"]["time_L2_over_XL2_table1"] = 31 / 45

# 학습 계산량 6NT와 그림 6의 끝점
N30 = N_param[30]
T = 1.28e6 * 680 * 350
OUT["train_compute"] = dict(six_N_T_flop=6 * N30 * T, six_N_T_PFlop=6 * N30 * T / 1e15, fig6_end_PFlop=fig6["L_last"]["C_max"],
                            ratio=6 * N30 * T / 1e15 / fig6["L_last"]["C_max"], two_N_T_over_fig6=2 * N30 * T / 1e15 / fig6["L_last"]["C_max"])


# 512x512: 표 2의 시간(DiT-XL/2 81, VAR-d36-s 1)과 MAC
m512 = var_macs(36, PN512)
dm512 = dit_macs(tokens=1024)
OUT["macs"]["var_d36s_512_G"] = {k: v / 1e9 for k, v in m512.items()}
OUT["macs"]["dit_xl2_512_per_forward_G"] = dm512 / 1e9
OUT["macs"]["dit_xl2_512_over_var_d36s"] = 250 * dm512 / m512["total"]
OUT["macs"]["time_ratio_table2"] = 81

# 학습 계산량(곱셈-덧셈, 순전파x3): DiT-XL/2 1400에폭(논문 본문) 대 VAR 에폭(공개 README 명령). 토크나이저·VAE 인코딩 제외
def var_train_macs_per_sample(d, pn=PN256, V=4096):
    w = 64 * d
    L = sum(p * p for p in pn)
    return 3 * (12 * d * w * w * L + 2 * d * w * L * L + w * V * L)


train = {}
dit_samples = 1400 * 1.28e6
train["dit_xl2_1400ep_MAC"] = 3 * dm * dit_samples
for d, ep in ((16, 200), (20, 250), (24, 350), (30, 350)):
    train[f"var_d{d}_{ep}ep_MAC"] = var_train_macs_per_sample(d) * ep * 1.28e6
train["var_d30_over_dit_xl2"] = train["var_d30_350ep_MAC"] / train["dit_xl2_1400ep_MAC"]
train["var_d24_over_dit_xl2"] = train["var_d24_350ep_MAC"] / train["dit_xl2_1400ep_MAC"]
OUT["train_macs"] = train

# 손실 가중: 코드는 토큰마다 1/L (스케일마다가 아님)
nk = [p * p for p in PN256]
OUT["loss_weight_share_by_scale"] = [n / sum(nk) for n in nk]
OUT["loss_weight_last_scale"] = nk[-1] / sum(nk)
OUT["loss_weight_last3"] = sum(nk[-3:]) / sum(nk)

# README의 FID(공개 체크포인트, cfg 1.5, top_k 900, top_p 0.96)와 논문 표 1
readme = {"d16": 3.55, "d20": 2.95, "d24": 2.33, "d30": 1.97, "d30-re": 1.80}
paper = {"d16": 3.30, "d20": 2.57, "d24": 2.09, "d30": 1.92, "d30-re": 1.73}
OUT["readme_vs_paper_fid"] = {k: dict(readme=readme[k], paper=paper[k], diff=round(readme[k] - paper[k], 2), rel_pct=(readme[k] / paper[k] - 1) * 100) for k in readme}

# ----------------------------------------------------------------------------------------------
# 3. 표 점검
# ----------------------------------------------------------------------------------------------
T3 = [("AR baseline", 227, 1, 18.65), ("AR to VAR", 207, 0.013, 5.22), ("AdaLN", 310, 0.016, 4.95), ("Top-k", 310, 0.016, 4.64),
      ("CFG", 310, 0.022, 3.60), ("Attn. Norm.", 310, 0.022, 3.30), ("Scale up", 2000, 0.052, 1.73)]
T3_DELTA_PRINTED = [0.00, -13.43, -13.70, -14.01, -15.05, -15.35, -16.85]
t3 = []
for (nm, p, c, f), dp in zip(T3, T3_DELTA_PRINTED):
    t3.append(dict(row=nm, params_M=p, cost=c, fid=f, speedup=1 / c, delta_printed=dp, delta_recomputed=round(f - 18.65, 2)))
OUT["table3"] = t3
OUT["table3_adaln_param_check"] = dict(row2_params_M=207, plus_adaln_6w2_per_block_M=6 * 1024 ** 2 * 16 / 1e6, sum_M=207 + 6 * 1024 ** 2 * 16 / 1e6, row3_printed_M=310,
                                       code_count_d16_M=N_param[16] / 1e6)

# 표 1의 FID 비교: 평가 시드 변동계수 가정(1%, 2%) 아래 구별 가능성
T1 = {"VAR-d16": 3.30, "VAR-d20": 2.57, "VAR-d24": 2.09, "VAR-d30": 1.92, "VAR-d30-re": 1.73, "DiT-XL/2": 2.27, "L-DiT-3B": 2.10, "L-DiT-7B": 2.28,
      "StyleGAN-XL": 2.30, "MaskGIT": 6.18, "RCG": 3.49, "validation": 1.78}
pairs = [("VAR-d30", "DiT-XL/2"), ("VAR-d30", "L-DiT-3B"), ("VAR-d30", "L-DiT-7B"), ("VAR-d24", "DiT-XL/2"), ("VAR-d24", "L-DiT-3B"), ("VAR-d20", "DiT-XL/2"),
         ("VAR-d30-re", "VAR-d30"), ("VAR-d30", "VAR-d24"), ("VAR-d30-re", "L-DiT-3B"), ("VAR-d30-re", "validation"), ("VAR-d30", "StyleGAN-XL"), ("DiT-XL/2", "L-DiT-7B")]
cmp1 = []
for a, b in pairs:
    fa, fb = T1[a], T1[b]
    row = dict(a=a, b=b, fid_a=fa, fid_b=fb, rel_diff_pct=(fb - fa) / fb * 100)
    for cov in (0.01, 0.02):
        sd = cov * math.sqrt(fa ** 2 + fb ** 2)
        z = (fb - fa) / sd
        row[f"z_cov{int(cov*100)}"] = z
        row[f"p_cov{int(cov*100)}"] = float(2 * (1 - stats.norm.cdf(abs(z))))
    # 5% 수준에서 구별되려면 필요한 CoV 상한
    row["breakeven_cov_pct"] = abs(fb - fa) / (1.96 * math.sqrt(fa ** 2 + fb ** 2)) * 100
    cmp1.append(row)
OUT["table1_compare"] = cmp1

# CFG 일정: 코드는 단계 si마다 t = cfg * si/9, logits = (1+t) cond - t uncond
sched = {}
for cfg in (1.5, 2.0, 5.0):
    t = [cfg * k / 9 for k in range(10)]
    sched[str(cfg)] = dict(t=t, w_standard=[1 + v for v in t], mean_w=float(np.mean([1 + v for v in t])), last_w=1 + t[-1])
OUT["cfg_schedule"] = sched
OUT["cfg_dit_convention"] = "DiT cfg_scale=1.5: logits = uncond + 1.5 (cond - uncond) -> w=1.5 at every step"

# 시간 열 (표 1)의 인용 출처
OUT["table1_time"] = dict(var_time={"d16": 0.4, "d20": 0.5, "d24": 0.6, "d30": 1.0}, dit_L2=31, dit_XL2=45, vqgan_227M=19, vqgan_1_4B=24,
                          note="MaskGIT 0.5와 VQGAN 19는 [17]에서 옮긴 값이고 표 2에도 같은 0.5가 있다(참조 단위가 다른 표인데 같은 값)")

# ----------------------------------------------------------------------------------------------
# 저장
# ----------------------------------------------------------------------------------------------
(HERE / "var_recompute_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
with open(HERE / "var_points.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["source", "depth", "N_B_code", "N_B_eq8", "L_last", "L_all", "Err_last", "Err_all"])
    for r in rows:
        w.writerow(["fig5", r["depth"], f"{r['N_B_code']:.6f}", f"{r['N_B_eq8']:.6f}", f"{r['L_last']:.5f}", f"{r['L_all']:.5f}", f"{r['Err_last']:.5f}", f"{r['Err_all']:.5f}"])
    w.writerow([])
    w.writerow(["source", "C_PFlops", "value"])
    for r in curve_rows:
        w.writerow([r["panel"], f"{r['C_PFlops']:.4g}", f"{r['value']:.5f}"])
print("wrote results json and csv")
for k in FIG5:
    f = fit5[k]
    print(k, "refit alpha", round(f["refit_code_N"]["alpha"], 4), "boot", [round(v, 4) for v in f["alpha_boot95"]], "r", round(f["refit_code_N"]["r"], 4), "printed", f["printed"])
for k, v in fig6.items():
    print(k, "alpha refit", round(v["refit_log_grid"]["alpha"], 4), "all", round(v["refit_all_vertices"]["alpha"], 4), "red", round(v["red_dashed_line_slope"], 4), "printed", v["printed"]["alpha"], "decades", round(v["decades"], 2))
