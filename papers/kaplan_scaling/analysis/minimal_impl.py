"""Kaplan 외(2020)의 스케일링 법칙 최소 구현과 재적합. numpy와 scipy만 쓴다. 신경망 학습은 없다.

논문 식 번호
- 식 2.1, 2.2, 표 1  비임베딩 파라미터 수 N, 순전파 FLOPs
- 식 1.1 - 1.3, 3.1 - 3.3  L(N), L(D), L(C), L(Cmin)
- 식 1.5 = 4.1  L(N, D),  식 4.3 과적합 비율 dL,  식 4.4 D >~ 5e3 N^0.74
- 식 1.6 = 5.6  L(N, Smin),  식 5.3 Bcrit(L),  식 5.4 Smin(S),  식 5.5 Cmin(C)
- 식 1.7, 1.8, 6.3 - 6.5, 부록 B  계산 최적 배분과 지수

실행: 저장소 루트가 아니라 이 폴더에서 `python3 analysis/minimal_impl.py` (analysis/kaplan_points.csv를 읽어
analysis/minimal_impl_results.json을 쓴다). 점은 analysis/extract_figure_points.py가 논문 PDF의 벡터 도형에서 읽은 것이다.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

PF_DAY = 1e15 * 24 * 3600  # 8.64e19 FLOPs

# 논문이 적은 값 (부록 A 표 5, 6, 표 2, 표 3, 식 1.1 - 1.8)
PAPER = dict(
    alpha_N=0.076, N_c=8.8e13, alpha_D=0.095, D_c=5.4e13,
    alpha_C=0.057, C_c=1.6e7, alpha_Cmin=0.050, C_cmin=3.1e8,
    alpha_B=0.21, B_star=2.1e8, alpha_S=0.76, S_c=2.1e3,
    p_N=0.73, N_e=1.3e9, p_B=0.24, B_e=2.0e6, p_S=0.03, S_e=5.4e3, p_D=0.27, D_e=2e10,
)
TABLE2 = dict(alpha_N=0.076, alpha_D=0.103, N_c=6.4e13, D_c=1.8e13)   # L(N, D)
TABLE3 = dict(alpha_N=0.077, alpha_S=0.76, N_c=6.5e13, S_c=2.1e3)     # L(N, S)


# ---------------------------------------------------------------- 파라미터 수와 계산량 (2절, 표 1)
def n_params(n_layer, d_model, d_attn=None, d_ff=None):
    """식 2.1. N = 2 d_model n_layer (2 d_attn + d_ff). 기본은 d_attn = d_model, d_ff = 4 d_model이라 12 n_layer d_model^2."""
    d_attn = d_model if d_attn is None else d_attn
    d_ff = 4 * d_model if d_ff is None else d_ff
    return 2 * d_model * n_layer * (2 * d_attn + d_ff)


def embed_params(d_model, n_vocab=50257, n_ctx=1024):
    """표 1의 Embed 행 (n_vocab + n_ctx) d_model. 논문은 N에서 뺀다."""
    return (n_vocab + n_ctx) * d_model


def flops_forward_per_token(n_layer, d_model, n_ctx=1024, d_attn=None, d_ff=None):
    """식 2.2 / 표 1의 비임베딩 순전파 FLOPs(토큰당). 2N + 2 n_layer n_ctx d_attn."""
    d_attn = d_model if d_attn is None else d_attn
    return 2 * n_params(n_layer, d_model, d_attn, d_ff) + 2 * n_layer * n_ctx * d_attn


def flops_forward_with_embed(n_layer, d_model, n_ctx=1024, n_vocab=50257, d_attn=None, d_ff=None):
    """표 1에서 논문이 뺀 항(임베딩 4 d_model, 디임베딩 2 d_model n_vocab)까지 더한 순전파 FLOPs."""
    return flops_forward_per_token(n_layer, d_model, n_ctx, d_attn, d_ff) + 4 * d_model + 2 * d_model * n_vocab


def train_compute(N, B_tokens, S):
    """C ~ 6 N B S (FLOPs). B_tokens는 배치의 토큰 수(논문 B = 2^19 토큰)."""
    return 6.0 * N * B_tokens * S


def to_pf_days(flops):
    return flops / PF_DAY


# ---------------------------------------------------------------- 법칙
def l_power(x, xc, alpha):
    """식 1.1, 1.2, 1.3, 3.1 - 3.3 공통: L = (xc / x)^alpha."""
    return (xc / np.asarray(x, dtype=float)) ** alpha


np.seterr(over="ignore")


def l_nd(N, D, alpha_N, alpha_D, N_c, D_c):
    """식 1.5: [ (Nc/N)^(aN/aD) + Dc/D ]^aD."""
    N, D = np.asarray(N, dtype=float), np.asarray(D, dtype=float)
    return ((N_c / N) ** (alpha_N / alpha_D) + D_c / D) ** alpha_D


def l_ns(N, S, alpha_N, alpha_S, N_c, S_c):
    """식 1.6 / 5.6: (Nc/N)^aN + (Sc/S)^aS. S는 Smin."""
    return (N_c / np.asarray(N, dtype=float)) ** alpha_N + (S_c / np.asarray(S, dtype=float)) ** alpha_S


def overfit_ratio(N, D, alpha_N, alpha_D, N_c, D_c):
    """식 4.3: dL = L(N, D) / L(N, inf) - 1 = (1 + (N/Nc)^(aN/aD) Dc/D)^aD - 1."""
    return (1.0 + (np.asarray(N, dtype=float) / N_c) ** (alpha_N / alpha_D) * D_c / np.asarray(D, dtype=float)) ** alpha_D - 1.0


def data_needed(N, delta, alpha_N, alpha_D, N_c, D_c):
    """식 4.3을 D에 대해 풀어 dL <= delta를 만족하는 최소 D. 식 4.4는 delta = 0.02에서 계수 약 5e3, 지수 aN/aD."""
    return D_c * (np.asarray(N, dtype=float) / N_c) ** (alpha_N / alpha_D) / ((1.0 + delta) ** (1.0 / alpha_D) - 1.0)


def b_crit(L, B_star=PAPER["B_star"], alpha_B=PAPER["alpha_B"]):
    """식 1.4 / 5.3: Bcrit(L) = B* / L^(1/aB). 토큰 단위."""
    return B_star / np.asarray(L, dtype=float) ** (1.0 / alpha_B)


def s_min(S, B, Bc):
    """식 5.4: Smin = S / (1 + Bcrit / B)."""
    return np.asarray(S, dtype=float) / (1.0 + Bc / B)


def c_min(C, B, Bc):
    """식 5.5: Cmin = C / (1 + B / Bcrit)."""
    return np.asarray(C, dtype=float) / (1.0 + B / Bc)


# ---------------------------------------------------------------- 계산 최적 배분 (1.7, 1.8, 부록 B)
def alpha_c_min(alpha_N, alpha_S, alpha_B):
    """식 1.8 / 6.4 / B.7."""
    return 1.0 / (1.0 / alpha_S + 1.0 / alpha_B + 1.0 / alpha_N)


def optimal_exponents(alpha_N, alpha_S, alpha_B):
    """식 1.7: N, B, S가 Cmin의 몇 제곱으로 크는가. 합은 1이어야 한다(D = B S는 N 제외 나머지)."""
    a = alpha_c_min(alpha_N, alpha_S, alpha_B)
    return dict(alpha_Cmin=a, p_N=a / alpha_N, p_B=a / alpha_B, p_S=a / alpha_S)


def frontier_constants(alpha_N, alpha_S, N_c, S_c, B_star, alpha_B):
    """식 B.7 - B.10: 식 B.3을 N에서 최소화해 얻는 Cc, alpha_C, 그리고 N(C), S(C)의 닫힌 식. C는 FLOPs 단위."""
    aC = alpha_c_min(alpha_N, alpha_S, alpha_B)
    r = alpha_N / alpha_S
    Cc = 6.0 * N_c * B_star * S_c * (1.0 + r) ** (1.0 / alpha_S + 1.0 / alpha_N) * (1.0 / r) ** (1.0 / alpha_S)

    def n_of_c(C):
        return N_c * (C / Cc) ** (aC / alpha_N) * (1.0 + r) ** (1.0 / alpha_N)

    def s_of_c(C):
        return Cc / (6.0 * N_c * B_star) * (1.0 + r) ** (-1.0 / alpha_N) * (C / Cc) ** (aC / alpha_S)

    return dict(alpha_C=aC, C_c=Cc, N_of_C=n_of_c, S_of_C=s_of_c)


def loss_nc(N, C, alpha_N, alpha_S, N_c, S_c, B_star, alpha_B):
    """식 B.3: L = (Nc/N)^aN + (6 B* Sc N / (L^(1/aB) C))^aS. L이 양변에 있어 암시적이다.
    우변의 둘째 항이 L에 대해 감소하므로 g(L) = L - 우변은 증가 함수이고 근이 하나다. brentq로 푼다."""
    term1 = (N_c / N) ** alpha_N
    K = 6.0 * B_star * S_c * N / C

    def g(L):
        return L - term1 - (K / L ** (1.0 / alpha_B)) ** alpha_S

    hi = term1 + 1.0
    while g(hi) < 0:
        hi *= 2.0
    return float(brentq(g, term1, hi, xtol=1e-14, rtol=1e-14))


def numeric_optimal_n(C, alpha_N, alpha_S, N_c, S_c, B_star, alpha_B, lo=1e3, hi=1e13):
    """식 B.3의 L을 로그 N에서 직접 최소화(고정점으로 L 풀이). 닫힌 식 B.9와 맞는지 확인하는 용도."""
    f = lambda logn: loss_nc(math.exp(logn), C, alpha_N, alpha_S, N_c, S_c, B_star, alpha_B)
    r = minimize_scalar(f, bounds=(math.log(lo), math.log(hi)), method="bounded", options=dict(xatol=1e-10))
    return math.exp(r.x), r.fun


def excess_compute(n_ratio, alpha_N, alpha_S):
    """식 B.16: N = ratio * N_eff 로 학습할 때 같은 손실에 드는 추가 계산량 비율 C(N, Neff)/C(Neff, Neff)."""
    r = np.asarray(n_ratio, dtype=float)
    return r * (1.0 + alpha_S / alpha_N * (1.0 - r ** (-alpha_N))) ** (-1.0 / alpha_S)


def excess_steps(n_ratio, alpha_N, alpha_S):
    """식 B.17: S(N, Neff)/S(Neff, Neff)."""
    r = np.asarray(n_ratio, dtype=float)
    return (1.0 + alpha_S / alpha_N * (1.0 - r ** (-alpha_N))) ** (-1.0 / alpha_S)


# ---------------------------------------------------------------- 적합
def huber(res, delta):
    a = np.abs(res)
    return np.where(a <= delta, 0.5 * res ** 2, delta * (a - 0.5 * delta))


def fit_log_loss(model, p0, args, y, huber_delta=None, bounds=None):
    """log 손실의 잔차에 대한 최소제곱(huber_delta=None) 또는 Huber를 L-BFGS-B로 최소화한다.
    model(p, *args) -> 예측 손실. p는 [지수들..., log10 척도들...]로 두는 편이 안정적이다."""
    y = np.asarray(y, dtype=float)

    def obj(p):
        pred = model(p, *args)
        if not np.all(np.isfinite(pred)) or np.any(pred <= 0):
            return 1e6
        res = np.log(pred) - np.log(y)
        return float(np.sum(res ** 2) if huber_delta is None else np.sum(huber(res, huber_delta)))

    best = None
    starts = p0 if isinstance(p0[0], (list, tuple, np.ndarray)) else [p0]
    for s in starts:
        r = minimize(obj, np.asarray(s, dtype=float), method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=5000, ftol=1e-15, gtol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, math.sqrt(2 * best.fun / len(y)) if huber_delta is not None else math.sqrt(best.fun / len(y))


def _power_model(p, x):
    alpha, lxc = p
    return (10.0 ** lxc / x) ** alpha


def fit_power(x, y, huber_delta=None):
    """L = (xc/x)^alpha. 반환 (alpha, xc, rmse_log)."""
    x = np.asarray(x, dtype=float)
    A = np.vstack([np.ones_like(x), np.log(x)]).T
    c = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    alpha0 = -c[1]
    p0 = [alpha0, c[0] / alpha0 / math.log(10)]
    p, rmse = fit_log_loss(_power_model, p0, (x,), y, huber_delta)
    return float(p[0]), float(10.0 ** p[1]), rmse


def _nd_model(p, N, D):
    return l_nd(N, D, p[0], p[1], 10.0 ** p[2], 10.0 ** p[3])


def fit_l_nd(N, D, L, huber_delta=None):
    """식 1.5의 네 모수 (alpha_N, alpha_D, Nc, Dc)."""
    starts = [[0.076, 0.1, 13.8, 13.3], [0.05, 0.2, 13.0, 12.5], [0.1, 0.08, 14.0, 13.5]]
    p, rmse = fit_log_loss(_nd_model, starts, (N, D), L, huber_delta, bounds=[(0.01, 0.5), (0.01, 0.5), (8, 20), (8, 20)])
    return dict(alpha_N=float(p[0]), alpha_D=float(p[1]), N_c=float(10.0 ** p[2]), D_c=float(10.0 ** p[3]), rmse_log=rmse)


def _ns_model(p, N, S):
    return l_ns(N, S, p[0], p[1], 10.0 ** p[2], 10.0 ** p[3])


def fit_l_ns(N, S, L, huber_delta=None):
    """식 1.6의 네 모수 (alpha_N, alpha_S, Nc, Sc)."""
    starts = [[0.077, 0.76, 13.8, 3.3], [0.07, 0.5, 13.0, 3.7], [0.09, 1.0, 14.0, 3.0]]
    p, rmse = fit_log_loss(_ns_model, starts, (N, S), L, huber_delta, bounds=[(0.01, 0.5), (0.1, 3.0), (8, 20), (0, 8)])
    return dict(alpha_N=float(p[0]), alpha_S=float(p[1]), N_c=float(10.0 ** p[2]), S_c=float(10.0 ** p[3]), rmse_log=rmse)


def fit_power_plus_floor(x, y):
    """L = E + (xc/x)^alpha (식 3.1에 기약 항 E를 더한 확장). E는 음수도 허용한다. 반환 (alpha, xc, E, rmse_log)."""
    from scipy.optimize import least_squares
    x = np.asarray(x, dtype=float)
    best = None
    for e0 in (-0.3, 0.0, 0.5):
        r = least_squares(lambda p: np.log(np.maximum(p[2] + (10.0 ** p[1] / x) ** p[0], 1e-9)) - np.log(y), [0.08, 14.0, e0])
        if best is None or r.cost < best.cost:
            best = r
    return float(best.x[0]), float(10.0 ** best.x[1]), float(best.x[2]), float(np.sqrt(np.mean(best.fun ** 2)))


def fit_additive_nd(N, D, L, n_starts=100, seed=1):
    """Chinchilla형 덧셈식 L = E + A/N^a + B/D^b 를 같은 점에 다중 시작으로 적합(비교용). 반환 dict(E, A, alpha, B, beta, rmse_log)."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    lb, ub = [0, 0, 0.02, 0, 0.02], [3, 25, 0.8, 25, 1.0]
    f = lambda p: np.log(p[0] + 10.0 ** p[1] / N ** p[2] + 10.0 ** p[3] / D ** p[4]) - np.log(L)
    best = None
    for _ in range(n_starts):
        p0 = [rng.uniform(0, 2.5), rng.uniform(1, 15), rng.uniform(0.05, 0.5), rng.uniform(1, 15), rng.uniform(0.05, 0.6)]
        r = least_squares(f, p0, bounds=(lb, ub), max_nfev=2000)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    return dict(E=float(p[0]), A=float(10.0 ** p[1]), alpha=float(p[2]), B=float(10.0 ** p[3]), beta=float(p[4]), rmse_log=float(np.sqrt(np.mean(best.fun ** 2))))


def fit_prefactor_power(x, y):
    """y = a x^p (N(C), Smin(C), Bcrit(L)처럼 척도가 앞에 오는 형태). 반환 (a, p)."""
    x = np.asarray(x, dtype=float)
    A = np.vstack([np.ones_like(x), np.log(x)]).T
    c = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
    return float(np.exp(c[0])), float(c[1])


def bootstrap(fn, n_rows, n_boot=500, seed=0, block=1, groups=None):
    """행 부트스트랩. fn(index_array) -> dict(이름 -> 수). block > 1이면 연속 구간을 통째로 뽑는 이동 블록 부트스트랩,
    groups(행마다 곡선 번호)를 주면 곡선 단위 클러스터 부트스트랩. 반환: 이름 -> (2.5%, 중앙값, 97.5%)."""
    rng = np.random.default_rng(seed)
    out = {}
    for _ in range(n_boot):
        if groups is not None:
            ids = np.unique(groups)
            pick = rng.choice(ids, len(ids), replace=True)
            idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        elif block > 1:
            nb = int(math.ceil(n_rows / block))
            starts = rng.integers(0, max(n_rows - block + 1, 1), nb)
            idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n_rows]
        else:
            idx = rng.integers(0, n_rows, n_rows)
        try:
            r = fn(idx)
        except Exception:
            continue
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    return {k: tuple(float(q) for q in np.percentile(v, [2.5, 50, 97.5])) for k, v in out.items()}


# ---------------------------------------------------------------- 읽은 점으로 재적합
def load_points(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return rows


def series(rows, source, prefix):
    sel = [r for r in rows if r["source"] == source and r["series"].startswith(prefix)]
    return sel, np.array([[float(r["x"]), float(r["y"])] for r in sel])


def main(points_csv, out_json, n_boot=500):
    rows = load_points(points_csv)
    res = {}

    # 1. L(N), L(D): 그림 1 점
    for name, key, ref in (("L(N)", "L(N) points", ("alpha_N", "N_c")), ("L(D)", "L(D) points", ("alpha_D", "D_c"))):
        _, xy = series(rows, "fig1", key)
        a, xc, rmse = fit_power(xy[:, 0], xy[:, 1])
        ci = bootstrap(lambda i: dict(zip(("alpha", "xc"), fit_power(xy[i, 0], xy[i, 1])[:2])), len(xy), n_boot)
        hub = fit_power(xy[:, 0], xy[:, 1], huber_delta=0.01)
        res[name] = dict(n_points=len(xy), alpha=a, xc=xc, rmse_log=rmse, huber_alpha=hub[0], huber_xc=hub[1], bootstrap=ci,
                         paper_alpha=PAPER[ref[0]], paper_xc=PAPER[ref[1]])
        # 저자가 그린 직선이 실제로 어떤 식인지(양 끝점)
        _, line = series(rows, "fig1", "fit line " + name)
        la, lxc, _ = fit_power(line[:, 0], line[:, 1])
        res[name]["plotted_line_alpha"], res[name]["plotted_line_xc"] = la, lxc
        if name == "L(N)":
            # 논문은 L(N) 적합에서 1층 모델과 수렴하지 못한 가장 큰 모델을 뺐다(부록 D.7). 어느 점인지 모르므로 양 끝을 k개씩 뺀 민감도를 본다.
            order = np.argsort(xy[:, 0])
            sens = {}
            for lo_k in (0, 1, 2, 3):
                for hi_k in (0, 1, 2, 3):
                    idx = order[lo_k:len(order) - hi_k]
                    a_, xc_, _ = fit_power(xy[idx, 0], xy[idx, 1])
                    sens[f"drop_small{lo_k}_large{hi_k}"] = dict(alpha=a_, xc=xc_)
            res[name]["trim_sensitivity"] = sens
            fa, fxc, fE, frm = fit_power_plus_floor(xy[:, 0], xy[:, 1])
            ci = bootstrap(lambda i: dict(zip(("alpha", "xc", "E"), fit_power_plus_floor(xy[i, 0], xy[i, 1])[:3])), len(xy), min(n_boot, 200))
            res[name]["plus_floor"] = dict(alpha=fa, xc=fxc, E=fE, rmse_log=frm, bootstrap=ci)

    # 2. L(C) (그림 1, 고정 배치)와 L(Cmin) (그림 13): 창(하한)을 바꿔 가며
    for name, src, key, ref in (("L(Cmin)", "fig13", "L(Cmin) frontier", ("alpha_Cmin", "C_cmin")),
                                ("L(C) fig13", "fig13", "L(C) frontier", ("alpha_C", "C_c")),
                                ("L(Cmin) fig1", "fig1", "L(Cmin) frontier", ("alpha_Cmin", "C_cmin"))):
        _, xy = series(rows, src, key)
        out = {}
        for lo in (0.0, 1e-6, 1e-5, 1e-4):
            m = xy[:, 0] > lo
            a, xc, rmse = fit_power(xy[m, 0], xy[m, 1])
            sub = xy[m]
            ci = bootstrap(lambda i: dict(zip(("alpha", "xc"), fit_power(sub[i, 0], sub[i, 1])[:2])), len(sub), n_boot, block=20)
            out[f"C>{lo:g}"] = dict(n_points=int(m.sum()), alpha=a, xc=xc, rmse_log=rmse, bootstrap_block20=ci)
        res[name] = dict(windows=out, paper_alpha=PAPER[ref[0]], paper_xc=PAPER[ref[1]])
    for label, key in (("L(Cmin) dashed", "fit line L(Cmin) dashed"), ("L(C) dashed", "fit line L(C) dashed")):
        _, line = series(rows, "fig13", key)
        la, lxc, _ = fit_power(line[:, 0], line[:, 1])
        res.setdefault("plotted_lines_fig13", {})[label] = dict(alpha=la, xc=lxc)

    # 3. L(N, D): 그림 9 왼쪽
    sel, _ = series(rows, "fig9_left", "L(N,D)")
    N = np.array([float(r["x"]) for r in sel]); L = np.array([float(r["y"]) for r in sel]); D = np.array([float(r["note"][2:]) for r in sel])
    nd = {}
    for label, mask, hd in (("all_38", np.ones(len(N), bool), None), ("drop_D=21M", D > 3e7, None), ("drop_D=21M_huber", D > 3e7, 0.01)):
        f = fit_l_nd(N[mask], D[mask], L[mask], hd)
        sub = np.where(mask)[0]
        ci = bootstrap(lambda i: {k: v for k, v in fit_l_nd(N[sub[i]], D[sub[i]], L[sub[i]], hd).items() if k != "rmse_log"}, len(sub), n_boot)
        nd[label] = dict(fit=f, n_points=int(mask.sum()), bootstrap=ci)
    # 식 4.4의 계수: 표 2 값과 우리 적합 값 둘 다로 delta = 0.02에서 D / N^(aN/aD)
    t2 = TABLE2
    ours = nd["drop_D=21M"]["fit"]
    coef = lambda p: float(data_needed(1.0, 0.02, p["alpha_N"], p["alpha_D"], p["N_c"], p["D_c"]))
    nd["eq44"] = dict(table2_coef=coef(t2), table2_exp=t2["alpha_N"] / t2["alpha_D"], our_coef=coef(ours), our_exp=ours["alpha_N"] / ours["alpha_D"],
                      factor_for_8x_model=8 ** (t2["alpha_N"] / t2["alpha_D"]))
    nd["additive_chinchilla_form_drop_D=21M"] = fit_additive_nd(N[D > 3e7], D[D > 3e7], L[D > 3e7])
    nd["additive_chinchilla_form_all_38"] = fit_additive_nd(N, D, L)
    res["L(N,D)"] = dict(**nd, paper=TABLE2)

    # 4. L(N, Smin): 그림 4 오른쪽 학습 곡선 15개
    sel, _ = series(rows, "fig4_right", "L(N,Smin)")
    Ns = np.array([float(r["note"][2:]) for r in sel]); Sm = np.array([float(r["x"]) for r in sel]); Ls = np.array([float(r["y"]) for r in sel])
    ns = {}
    for cut in (3e3, 5e3, 1e4, 2e4):
        m = (Sm >= cut)
        idx = np.where(m)[0][::4]            # 곡선 점이 매우 촘촘하므로 4개마다 하나
        f = fit_l_ns(Ns[idx], Sm[idx], Ls[idx])
        grp = np.round(np.log10(Ns[idx]), 3)
        ci = bootstrap(lambda i: {k: v for k, v in fit_l_ns(Ns[idx][i], Sm[idx][i], Ls[idx][i]).items() if k != "rmse_log"}, len(idx), min(n_boot, 200), groups=grp)
        ns[f"Smin>={cut:g}"] = dict(fit=f, n_points=len(idx), bootstrap_curve_cluster=ci)
    # 저자가 그린 점선이 어떤 모수인지
    sel, _ = series(rows, "fig4_right_fit", "paper dashed")
    Nf = np.array([float(r["note"][2:]) for r in sel]); Sf = np.array([float(r["x"]) for r in sel]); Lf = np.array([float(r["y"]) for r in sel])
    pl = fit_l_ns(Nf, Sf, Lf)
    ns["plotted_dashed_fit"] = dict(fit=pl, note="Sc가 표 3의 2.1e3의 절반(약 1.05e3)으로 읽힌다")
    res["L(N,Smin)"] = dict(**ns, paper=TABLE3)

    # 5. 임계 배치: 그림 10
    bc = {}
    for label, key in (("N=3M", "Bcrit empirical N=3M"), ("N=85M", "Bcrit empirical N=85M"), ("noise_scale", "Bcrit noise-scale")):
        _, xy = series(rows, "fig10", key)
        a, p = fit_prefactor_power(xy[:, 0], xy[:, 1])
        ci = bootstrap(lambda i: dict(zip(("B_star", "inv_alpha_B"), (lambda ap: (ap[0], -ap[1]))(fit_prefactor_power(xy[i, 0], xy[i, 1])))), len(xy), n_boot)
        bc[label] = dict(n_points=len(xy), B_star=a, inv_alpha_B=-p, alpha_B=-1.0 / p, bootstrap=ci)
    both = np.vstack([series(rows, "fig10", "Bcrit empirical N=3M")[1], series(rows, "fig10", "Bcrit empirical N=85M")[1]])
    a, p = fit_prefactor_power(both[:, 0], both[:, 1])
    bc["N=3M and 85M pooled"] = dict(n_points=len(both), B_star=a, inv_alpha_B=-p, alpha_B=-1.0 / p)
    res["Bcrit(L)"] = dict(**bc, paper=dict(B_star=PAPER["B_star"], alpha_B=PAPER["alpha_B"]))

    # 6. 최적 배분 지수: 그림 14
    al = {}
    for label, src, key, ref in (("N(Cmin)", "fig14_left", "N(Cmin)", ("N_e", "p_N")), ("N(C) fixed batch", "fig14_left", "N(C) fixed", None),
                                 ("Smin(Cmin)", "fig14_right", "Smin adjusted", ("S_e", "p_S"))):
        _, xy = series(rows, src, key)
        a, p = fit_prefactor_power(xy[:, 0], xy[:, 1])
        ci = bootstrap(lambda i: dict(zip(("scale", "exponent"), fit_prefactor_power(xy[i, 0], xy[i, 1]))), len(xy), n_boot)
        al[label] = dict(n_points=len(xy), scale=a, exponent=p, bootstrap=ci, paper=None if ref is None else {k: PAPER[k] for k in ref})
    res["allocation"] = al

    # 7. 서로 다른 출처의 값으로 계산 최적 지수를 유도(식 1.8)
    nB = res["Bcrit(L)"]
    cand = []
    for aN_label, aN in (("paper 0.076", 0.076), ("our L(N,D)", res["L(N,D)"]["drop_D=21M"]["fit"]["alpha_N"]), ("our L(N) fig1", res["L(N)"]["alpha"])):
        for aS_label, aS in (("paper 0.76", 0.76), ("our L(N,Smin) cut1e4", res["L(N,Smin)"]["Smin>=10000"]["fit"]["alpha_S"])):
            for aB_label, aB in (("paper 0.21", 0.21), ("85M curve", nB["N=85M"]["alpha_B"]), ("pooled", nB["N=3M and 85M pooled"]["alpha_B"]), ("noise scale", nB["noise_scale"]["alpha_B"])):
                e = optimal_exponents(aN, aS, aB)
                cand.append(dict(aN=aN_label, aS=aS_label, aB=aB_label, **e))
    res["derived_exponents"] = cand

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = main(os.path.join(here, "kaplan_points.csv"), os.path.join(here, "minimal_impl_results.json"))
    print(json.dumps({k: out[k] for k in ("L(N)", "L(D)")}, indent=1)[:1500])
