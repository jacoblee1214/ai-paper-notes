"""Explaining Data Mixing Scaling Laws (arXiv:2606.08167v3) 검산. 표본 추출·학습·추론 없음.

  V1  식 1(용량 경쟁)의 닫힌 해: 정확한 KKT 해 대 논문의 근사식 (b_i가 같을 때 정확, 다를 때 오차)
  V2  이중 수준 문제가 h*=w로 풀리는 것(식 2): 단체 격자에서 확인
  V3  명제 4.2의 그래디언트를 중심 차분과 대조, 부록 E의 γ_i 표기 오류 확인
  V4  보조정리 D.10의 지수 (b_min+1)/(b_i+1)
  V5  정리 D.9: 이산 상위 N 스케치의 미학습 꼬리 합 대 c x*^{-b}, 오차 상한 (K+2)/x*^α
  V6  정리 D.12: 편향 항의 Gamma 닫힌 식 대 이산 합
  V7  보조정리 D.15의 분산 상수 C_α, I_γ 검산, 가정 D.18의 A(h) in [8,9] 주장 점검
  V8  식 4의 대칭 깨짐: D, N, A_i에 따라 h*가 w에서 어느 쪽으로 움직이는지
  V9  이론이 만든 손실 곡선에 Ye 외의 지수 꼴, 선형(RegMix 꼴), BiMix 꼴을 맞췄을 때의 오차
  V10 표 2, 그림 1-4의 산술 (매개변수 수, MAE/MRE 항등식, 외삽 거리, 로그 차이)
  V11 저자 공개 17도메인 자료: 개수, 0 비중, 분할 두 가지, 기준선 대조(마스크 유무)
  V12 저자 공개 SlimPajama 자료: 설정 수, 122M/10B의 활성 항목 수

실행: OMP_NUM_THREADS=1 python3 analysis/mixing_explained_checks.py  (numpy, scipy, pandas)
데이터는 repo/ (저자 저장소 얕은 clone, 정적 읽기)에서 CSV·JSONL만 읽는다.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo" / "data"
OUT = {}


# ------------------------------------------------------------------ 공통: 식 1의 KKT 해
def solve_x(h, b, c, ncap):
    """min sum h_i c_i x_i^-b_i  s.t. sum x_i = ncap  (H=0, x_i>0). x_i=(b_i c_i h_i/lam)^(1/(b_i+1))."""
    h, b, c = map(np.asarray, (h, b, c))
    num = np.log(b * c * h)
    ex = 1.0 / (b + 1.0)

    def f(loglam):
        return np.sum(np.exp(ex * (num - loglam))) - ncap

    ll = optimize.brentq(f, -300, 300, xtol=1e-14, rtol=1e-14)
    return np.exp(ex * (num - ll)), math.exp(ll)


def paper_closed_form(h, b, c, ncap):
    """4.2절의 근사식: x_i = (b_i c_i h_i N^(bbar+1))^(1/(b_i+1)) / (sum_k (b_k c_k h_k)^(1/(b_k+1)))^((bbar+1)/(b_i+1))."""
    h, b, c = map(np.asarray, (h, b, c))
    bbar = b.mean()
    s = np.sum((b * c * h) ** (1.0 / (b + 1.0)))
    return (b * c * h * ncap ** (bbar + 1.0)) ** (1.0 / (b + 1.0)) / s ** ((bbar + 1.0) / (b + 1.0))


# ------------------------------------------------------------------ V1
def v1():
    res = []
    for alphas in [(1.6, 1.6, 1.6), (1.4, 1.5, 1.6), (1.3, 1.8, 2.4), (1.2, 2.0, 2.8)]:
        al = np.array(alphas)
        b = al - 1
        c = 1 / b
        for ncap in [1e2, 1e4, 1e6]:
            for h in [(1 / 3, 1 / 3, 1 / 3), (0.2, 0.3, 0.5), (0.6, 0.3, 0.1), (0.05, 0.15, 0.8)]:
                x, _ = solve_x(h, b, c, ncap)
                xa = paper_closed_form(h, b, c, ncap)
                rel = np.abs(xa / x - 1)
                loss_x = c * x ** (-b)
                loss_a = c * xa ** (-b)
                res.append({"alpha": alphas, "N": ncap, "h": h, "max_rel_x": float(rel.max()),
                            "sum_x_exact": float(x.sum()), "sum_x_approx": float(xa.sum()),
                            "max_rel_loss": float(np.abs(loss_a / loss_x - 1).max())})
    eq = [r for r in res if r["alpha"][0] == r["alpha"][1] == r["alpha"][2]]
    OUT["V1_closed_form"] = {
        "equal_b_max_rel_x": max(r["max_rel_x"] for r in eq),
        "unequal_b": [r for r in res if r not in eq],
        "unequal_b_max_rel_x_by_alpha": {str(a): max(r["max_rel_x"] for r in res if r["alpha"] == a)
                                         for a in [(1.4, 1.5, 1.6), (1.3, 1.8, 2.4), (1.2, 2.0, 2.8)]},
        "unequal_b_max_sum_x_violation": max(abs(r["sum_x_approx"] / r["N"] - 1) for r in res if r not in eq),
    }


# ------------------------------------------------------------------ V2
def v2():
    al = np.array([1.4, 1.9, 2.6])
    b = al - 1
    c = 1 / b
    w = np.array([0.2, 0.3, 0.5])
    ncap = 1e3
    best = None
    jw = None
    Js = []
    n = 50
    for i in range(1, n - 1):
        for j in range(1, n - i):
            k = n - i - j
            h = np.array([i, j, k]) / n
            x, _ = solve_x(h, b, c, ncap)
            J = float(np.sum(w * c * x ** (-b)))
            Js.append((J, tuple(h)))
            if np.allclose(h, w):
                jw = J
    Js.sort()
    OUT["V2_bilevel_h_eq_w"] = {"grid_points": len(Js), "J_at_w": jw, "argmin_h": Js[0][1], "min_J": Js[0][0],
                                "second_best": Js[1], "min_J_minus_J_at_w": Js[0][0] - jw}


# ------------------------------------------------------------------ V3
def J_full(h, w, al, A, D, ncap):
    b = al - 1
    c = 1 / b
    a = 1 - 1 / al
    x, lam = solve_x(h, b, c, ncap)
    return float(np.sum(w * (A * (D * h) ** (-a) + c * x ** (-b))))


def grad_paper(h, w, al, A, D, ncap):
    b = al - 1
    c = 1 / b
    a = 1 - 1 / al
    x, lam = solve_x(h, b, c, ncap)
    gam = x / (b + 1)
    Rbar = np.sum(gam * w / h) / np.sum(gam)
    g_data = -w * a * A * D ** (-a) * h ** (-a - 1)
    g_cap = lam * x / (h * (b + 1)) * (Rbar - w / h)
    # 논문 식 그대로: lam x_k/(h_k (b_k+1)) * (Rbar - w_k/h_k)
    return g_data + g_cap, g_data, g_cap


def v3():
    al = np.array([1.4, 1.8, 2.4])
    A = np.array([8.0, 8.5, 9.0])
    w = np.array([0.2, 0.3, 0.5])
    out = []
    for D, ncap in [(1e4, 500.0), (1e6, 500.0), (1e8, 5e4)]:
        for h in [np.array([0.3, 0.3, 0.4]), np.array([0.1, 0.2, 0.7])]:
            g, gd, gc = grad_paper(h, w, al, A, D, ncap)
            fd = np.zeros(3)
            for k in range(3):
                e = 1e-6 * h[k]
                hp = h.copy(); hm = h.copy()
                hp[k] += e; hm[k] -= e
                fd[k] = (J_full(hp, w, al, A, D, ncap) - J_full(hm, w, al, A, D, ncap)) / (2 * e)
            # 부록 E를 글자 그대로(γ_i=(b_i+1)/x_i) 쓴 경우
            b = al - 1
            x, lam = solve_x(h, b, 1 / b, ncap)
            gam_wrong = (b + 1) / x
            Rw = np.sum(gam_wrong * w / h) / np.sum(gam_wrong)
            g_wrong = gd + lam * gam_wrong / h * (Rw - w / h)
            out.append({"D": D, "N": ncap, "h": h.tolist(), "paper": g.tolist(), "fd": fd.tolist(),
                        "max_rel_err": float(np.max(np.abs(g / fd - 1))),
                        "literal_appendixE_gamma_max_rel_err": float(np.max(np.abs(g_wrong / fd - 1)))})
    OUT["V3_prop42_gradient"] = out


# ------------------------------------------------------------------ V4
def v4():
    al = np.array([1.5, 2.5])
    b = al - 1
    c = 1 / b
    h = np.array([0.5, 0.5])
    ks = np.arange(4, 13)
    xs = np.array([solve_x(h, b, c, 10.0 ** k)[0] for k in ks])
    slopes = np.diff(np.log(xs), axis=0) / (np.diff(ks)[:, None] * math.log(10))
    OUT["V4_lemma_D10_exponent"] = {"alpha": al.tolist(), "theory": ((b.min() + 1) / (b + 1)).tolist(),
                                    "slope_at_N=1e11-1e12": slopes[-1].tolist(), "slope_at_N=1e4-1e5": slopes[0].tolist()}


# ------------------------------------------------------------------ V5
def v5():
    al = np.array([1.5, 1.8, 2.4])
    K = 3
    h = np.array([0.3, 0.5, 0.2])
    b = al - 1
    c = 1 / b
    rows = []
    for ncap in [1e3, 1e4, 1e5, 1e6]:
        n = int(ncap)
        # 이산 상위 N 스케치: 고유값 h_i k^-alpha_i
        vals = []
        for i in range(K):
            k = np.arange(1, n + 1, dtype=np.float64)
            vals.append(np.stack([h[i] * k ** (-al[i]), np.full(n, i)], 1))
        v = np.concatenate(vals)
        order = np.argsort(-v[:, 0], kind="stable")[:n]
        sel = v[order, 1].astype(int)
        xprime = np.array([np.sum(sel == i) for i in range(K)])
        x, _ = solve_x(h, b, c, ncap)
        approx = special.zeta(al, xprime + 1.0)  # sum_{k>x'} k^-alpha
        cont = x ** (1 - al) / (al - 1)
        gap = np.abs(approx - cont)
        bound = (K + 2) / x ** al
        rows.append({"N": ncap, "x_star": x.tolist(), "x_prime": xprime.tolist(),
                     "max_abs_x_diff": float(np.abs(x - xprime).max()),
                     "approx": approx.tolist(), "cont": cont.tolist(), "gap": gap.tolist(), "bound": bound.tolist(),
                     "gap_over_bound": (gap / bound).tolist()})
    OUT["V5_theorem_D9"] = rows


# ------------------------------------------------------------------ V6
def v6():
    al, h, eta0 = 1.5, 0.3, 0.5
    xstar = 1e7
    rows = []
    for D in [1e3, 1e4, 1e5, 1e6]:
        s = 0.0
        for lo in range(1, int(xstar), 1_000_000):
            k = np.arange(lo, min(lo + 1_000_000, int(xstar) + 1), dtype=np.float64)
            s += np.sum(k ** (-al) * np.exp(-2 * D * eta0 * h * k ** (-al)))
        formula = special.gamma(1 - 1 / al) / (al * (2 * eta0) ** (1 - 1 / al)) * (D * h) ** (-(1 - 1 / al))
        rows.append({"D": D, "discrete_sum": s, "formula": formula, "abs_diff": s - formula,
                     "rel_diff": s / formula - 1, "tail_beyond_xstar": xstar ** (1 - al) / (al - 1)})
    OUT["V6_bias_gamma"] = rows


# ------------------------------------------------------------------ V7
def delta_of_v(v):
    """delta - sin(delta) = pi v, delta in [0, pi]. 1+cos G(pi(1-v)) = 1 - cos(delta) = 2 sin^2(delta/2)."""
    if v <= 0:
        return 0.0
    if v >= 1:
        return math.pi
    return optimize.brentq(lambda d: d - math.sin(d) - math.pi * v, 0.0, math.pi, xtol=1e-15, rtol=1e-14)


def gamma_over_eta0(v):  # gamma(T - s)/eta0 with s = v T
    d = delta_of_v(v)
    return 2 * math.sin(d / 2) ** 2


def I_gamma(al):
    w = 1 / al - 2 + 2 / 3  # v^(1/al-2) * g(v), g = (1+cos)/v^(2/3)

    def g(v):
        return gamma_over_eta0(v) / v ** (2 / 3) if v > 0 else (6 * math.pi) ** (2 / 3) / 2
    val, err = __import__("scipy.integrate", fromlist=["quad"]).quad(g, 0, 1, weight="alg", wvar=(w, 0), limit=200)
    return val


def C_alpha(al):
    return 2 ** (1 / al - 2) * special.gamma(2 - 1 / al) / al


def v7():
    # (a) 분산 상수: 수치 이중 합 대 닫힌 식
    al, h, eta0, sig2 = 1.5, 0.3, 0.5, 1.0
    rows = []
    sgrid_n = 6000
    for D in [1e3, 1e4, 1e5]:
        T = D * eta0
        s = np.concatenate([[0.0], np.logspace(-8, math.log10(T), sgrid_n)])
        gam = np.array([eta0 * gamma_over_eta0(min(si / T, 1.0)) for si in s])
        N = 20000
        tot = 0.0
        for lo in range(1, N + 1, 500):
            k = np.arange(lo, min(lo + 500, N + 1), dtype=np.float64)
            lam = h * k ** (-al)
            # 적분 exp(-2 lam s) gamma(T-s) ds, 사다리꼴
            f = np.exp(-2 * lam[:, None] * s[None, :]) * gam[None, :]
            integ = np.trapz(f, s, axis=1)
            tot += np.sum(h * k ** (-2 * al) * sig2 * integ)
        formula = sig2 * C_alpha(al) * I_gamma(al) * eta0 ** (1 / al) * (D * h) ** (1 / al - 1)
        rows.append({"D": D, "numeric_S1": tot, "formula": formula, "rel_diff": tot / formula - 1,
                     "C_alpha": C_alpha(al), "I_gamma": I_gamma(al),
                     "C_alpha_if_alpha_in_numerator": 2 ** (1 / al - 2) * al * special.gamma(2 - 1 / al)})
    OUT["V7a_variance_constant"] = rows

    # (b) A(h) 범위 (가정 D.18)
    grid = []
    for al in np.linspace(1.05, 2.95, 20):
        ig = I_gamma(al)
        for eta0 in [0.1, 0.3, 1.0]:
            bias = special.gamma(1 - 1 / al) / (al * (2 * eta0) ** (1 - 1 / al))
            var = C_alpha(al) * ig * eta0 ** (1 / al)  # times h sigma^2 (<=1)
            grid.append({"alpha": float(al), "eta0": eta0, "bias_coeff": bias, "var_coeff_at_h_sigma2_1": var,
                         "A_max": bias + var})
    arr = np.array([g["A_max"] for g in grid])
    bias_arr = np.array([g["bias_coeff"] for g in grid])
    OUT["V7b_A_range"] = {
        "n_grid": len(grid), "A_min": float(arr.min()), "A_max": float(arr.max()),
        "bias_min": float(bias_arr.min()), "bias_max": float(bias_arr.max()),
        "frac_in_8_9": float(np.mean((arr >= 8) & (arr <= 9))),
        "bias_over_A_min": float((bias_arr / arr).min()),
        "examples": [g for g in grid if abs(g["alpha"] - 1.05) < 1e-9 or abs(g["alpha"] - 1.5) < 0.05 or abs(g["alpha"] - 2.95) < 1e-9][:9],
        "alpha_where_A_in_8_9": sorted({round(g["alpha"], 3) for g in grid if 8 <= g["A_max"] <= 9}),
    }
    r = np.array([g["bias_coeff"] / g["var_coeff_at_h_sigma2_1"] for g in grid])
    al_arr = np.array([g["alpha"] for g in grid])
    OUT["V7b_A_range"]["bias_over_var_ratio_at_h_sigma2_1"] = {"min": float(r.min()), "max": float(r.max()),
                                                               "frac_bias_ge_10x_var": float(np.mean(r >= 10)),
                                                               "frac_bias_ge_10x_var_when_alpha_le_2": float(np.mean(r[al_arr <= 2] >= 10)),
                                                               "frac_bias_lt_var_when_alpha_gt_2": float(np.mean(r[al_arr > 2] < 1))}
    # 1 < alpha < 3 에서 A(h)=8..9가 되는 알파 (eta0=1, 0.1)
    out = {}
    for eta0 in [0.1, 0.3, 1.0]:
        f = lambda a: special.gamma(1 - 1 / a) / (a * (2 * eta0) ** (1 - 1 / a)) - 8.0
        try:
            out[str(eta0)] = optimize.brentq(f, 1.0001, 1.5)
        except ValueError:
            out[str(eta0)] = None
    OUT["V7b_A_range"]["alpha_with_bias_coeff_eq_8"] = out


# ------------------------------------------------------------------ V8
def v8():
    rows = []
    h1 = np.arange(1, 1000) / 1000.0
    for label, al, A, w in [("a1=1.5,a2=2.5,A같음", (1.5, 2.5), (8.5, 8.5), (0.5, 0.5)),
                            ("a1=1.5,a2=2.5,A1=2*A2", (1.5, 2.5), (17.0, 8.5), (0.5, 0.5)),
                            ("a1=2.5,a2=1.5,A같음(순서 반대)", (2.5, 1.5), (8.5, 8.5), (0.5, 0.5)),
                            ("a1=1.5,a2=2.5,A1=A2/2", (1.5, 2.5), (4.25, 8.5), (0.5, 0.5))]:
        al = np.array(al)
        for ncap in [1e3, 1e5]:
            for D in [1e4, 1e6, 1e8, 1e10, 1e12]:
                Js = np.array([J_full(np.array([a, 1 - a]), np.array(w), al, np.array(A), D, ncap) for a in h1])
                Jc = np.array([J_full(np.array([a, 1 - a]), np.array(w), al, np.array([0.0, 0.0]) + 1e-300, D, ncap) for a in h1])
                rows.append({"case": label, "N": ncap, "D": D, "h1_star": float(h1[Js.argmin()]),
                             "h1_star_no_noise": float(h1[Jc.argmin()])})
    OUT["V8_symmetry_breaking"] = rows


# ------------------------------------------------------------------ V9
def mre(y, p):
    return float(np.mean(np.abs(p - y) / np.abs(y)))


def v9():
    K = 3
    al = np.array([1.3, 1.8, 2.4])
    b = al - 1
    c = 1 / b
    A = np.array([8.0, 8.5, 9.0])
    a = 1 - 1 / al
    pts = []
    n = 20
    for i in range(1, n):
        for j in range(1, n - i):
            pts.append((i / n, j / n, (n - i - j) / n))
    H = np.array(pts)
    res = {}
    for label, ncap, D, noise in [("Eq1만(용량)", 1e3, 1e6, False), ("Eq3(용량+잡음)", 1e3, 1e6, True)]:
        L = np.zeros_like(H)
        for r, h in enumerate(H):
            x, _ = solve_x(h, b, c, ncap)
            L[r] = c * x ** (-b) + (A * (D * h) ** (-a) if noise else 0.0) + 1.0
        train = np.arange(len(H)) % 2 == 0
        test = ~train
        out = {}
        for name in ["linear", "exp", "bimix"]:
            tr_m, te_m = [], []
            for i in range(K):
                y = L[:, i]
                if name == "linear":
                    X = np.c_[np.ones(len(H)), H]
                    beta = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
                    p = X @ beta
                elif name == "exp":
                    def f(th, Hm):
                        return th[0] + th[1] * np.exp(Hm @ th[2:])
                    best = None
                    for k0 in [0.5, 1.0]:
                        th0 = np.r_[y.min() - 0.1, k0, np.zeros(K)]
                        r = optimize.least_squares(lambda th: f(th, H[train]) - y[train], th0, method="lm", max_nfev=4000)
                        if best is None or r.cost < best.cost:
                            best = r
                    p = f(best.x, H)
                else:  # BiMix: L = C h_i^-gamma  (고정 D에서 (B/D^beta+E)*C 는 한 상수)
                    r = optimize.least_squares(lambda th: th[0] * H[train, i] ** (-th[1]) - y[train], np.r_[y.mean(), 0.1],
                                               method="lm", max_nfev=4000)
                    p = r.x[0] * H[:, i] ** (-r.x[1])
                tr_m.append(mre(y[train], p[train]))
                te_m.append(mre(y[test], p[test]))
            out[name] = {"train_MRE_pct": 100 * float(np.mean(tr_m)), "test_MRE_pct": 100 * float(np.mean(te_m)),
                         "params_per_domain": {"linear": K + 1, "exp": K + 2, "bimix": 2}[name]}
        res[label] = out
    res["n_points"] = len(H)
    res["note"] = "K=3, N=1e3, D=1e6, A=(8,8.5,9), alpha=(1.3,1.8,2.4), E=1, 격자 20분할(h_i>=0.05), 짝수 번째 점으로 맞추고 홀수 번째로 검증"
    OUT["V9_empirical_laws_on_theory_curves"] = res


# ------------------------------------------------------------------ V10
def v10():
    o = {}
    K = 17
    o["table2_params"] = {"Additive K(2K+1)": K * (2 * K + 1), "Exponential K(K+2)": K * (K + 2), "BiMix 2K": 2 * K,
                          "RegMix K^2": K * K, "RegMix 선형 K(K+1)": K * (K + 1), "Ours Eq1 3K": 3 * K, "Ours Eq3 5K": 5 * K}
    # MAE/MRE 항등식: sum|d| / sum(|d|/L) = L의 가중 조화평균 -> [min L, max L]
    T2 = {"Additive": (2.209, 0.052), "Exponential": (6.990, 0.059), "BiMix": (2.963, 0.144), "RegMix": (6.480, 0.136),
          "Ours Eq1": (2.064, 0.051), "Ours Eq3": (1.533, 0.034)}
    o["table2_mae_over_mre"] = {k: v[1] / (v[0] / 100) for k, v in T2.items()}
    swapped = dict(T2)
    swapped["Exponential"] = (6.990, 0.144)
    swapped["BiMix"] = (2.963, 0.059)
    o["table2_mae_over_mre_if_Exp_BiMix_MAE_swapped"] = {k: v[1] / (v[0] / 100) for k, v in swapped.items()}
    # 그림 1: N(0,1) 잡음 MRE 환산
    m = math.sqrt(2 / math.pi)
    o["fig1_implied_loss_scale"] = {"E|N(0,1)|": m, "mre_noisy_pct": [0.5737, 0.5753, 0.5777],
                                    "implied_mean_loss_if_error_is_noise_only": [m / (x / 100) for x in [0.5737, 0.5753, 0.5777]],
                                    "noiseless_mre_pct": [0.0626, 0.0670, 0.0760],
                                    "noiseless_rel_increase_20_to_40": 0.0760 / 0.0626 - 1}
    # 그림 2 (퍼플렉시티). 막대 순서(왼쪽부터): Uniform, Exponential, RegMix, BiMix, Additive, Ours (PDF 쪽 13 그림에서 읽음)
    names = ["Uniform", "Exponential", "RegMix", "BiMix", "Additive", "Ours"]
    fig2 = {"200M/4dom": [8.148, 8.367, 8.429, 8.143, 8.135, 8.126],
            "122M/7dom": [13.223, 13.306, 13.330, 13.311, 13.089, 13.076],
            "310M/7dom": [10.587, 10.580, 10.610, 10.539, 10.531, 10.413]}
    f2 = {}
    for k, v in fig2.items():
        d = dict(zip(names, v))
        others = {n: x for n, x in d.items() if n != "Ours"}
        second = min(others, key=others.get)
        f2[k] = {"values": d, "second_best": second, "nats_ours_vs_second": math.log(d[second] / d["Ours"]),
                 "nats_ours_vs_uniform": math.log(d["Uniform"] / d["Ours"]),
                 "rel_ppl_ours_vs_uniform_pct": 100 * (1 - d["Ours"] / d["Uniform"]),
                 "n_baselines_worse_than_uniform": int(sum(1 for n, x in others.items() if n != "Uniform" and x > d["Uniform"]))}
    o["fig2_ppl_gaps"] = f2
    fig34 = {"4dom 700M/16B": {"static": 1.8356, "extrapolated": 1.8281, "additive": 1.8753},
             "7dom 1B/30B": {"static": 2.2103, "extrapolated": 2.1087, "additive_full": 2.1106}}
    o["fig3_4_final_loss_gaps"] = {k: {"extrap_minus_static": v["extrapolated"] - v["static"],
                                       "extrap_minus_baseline": v["extrapolated"] - v.get("additive", v.get("additive_full")),
                                       "rel_extrap_vs_baseline_pct": 100 * (v["extrapolated"] / v.get("additive", v.get("additive_full")) - 1)}
                                   for k, v in fig34.items()}
    o["extrapolation_distance"] = {"4dom": {"N": 700 / 200, "D": 16 / 8, "compute_6ND": (700 * 16) / (200 * 8)},
                                   "7dom": {"N": 1000 / 122, "D": 30 / 10, "compute_6ND": (1000 * 30) / (122 * 10)},
                                   "doremi_ref_params_ratio": 8000 / 280}
    OUT["V10_paper_arithmetic"] = o


# ------------------------------------------------------------------ V11
def load17():
    m = pd.read_csv(REPO / "test_mixture_1B.csv")
    l = pd.read_csv(REPO / "test_pile_loss_1B.csv")
    ev = {}
    for line in open(REPO / "eval.jsonl", encoding="utf-8"):
        o = json.loads(line)
        ev[(o["index"], o["domain"])] = o["avg_loss"]
    dic = {"train_the_pile_nih_exporter": "NIH ExPorter", "train_the_pile_philpapers": "PhilPapers",
           "train_the_pile_enron_emails": "Enron Emails", "train_the_pile_europarl": "EuroParl"}
    H, L = [], []
    for (_, r1), (_, r2) in zip(m.iterrows(), l.iterrows()):
        h, ls = [], []
        for d in m.columns[1:]:
            h.append(r1[d])
            ls.append(ev[(int(r1["index"]) + 1, dic[d])] if d in dic else r2[f"metric/{d[6:]}_val_loss"])
        H.append(h)
        L.append(ls)
    return np.array(H), np.array(L), list(m.columns[1:]), m["index"].values


def split(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    k = int(0.7 * n)
    return perm[:k], perm[k:]


def baselines(H, L, tr, va):
    K = H.shape[1]
    out = {}
    # (1) 도메인별 평균 (훈련 평균)
    mu = L[tr].mean(0)
    for mask_name, mask in [("all", np.ones_like(H[va], bool)), ("h>0", H[va] > 0)]:
        y = L[va][mask]
        p = np.broadcast_to(mu, L[va].shape)[mask]
        out.setdefault("mean_predictor", {})[mask_name] = {"MRE_pct": 100 * mre(y, p), "MAE": float(np.mean(np.abs(y - p)))}
    # (2) 도메인별 선형 (RegMix 꼴, K+1개)
    X = np.c_[np.ones(len(H)), H]
    P = np.zeros_like(L)
    for i in range(K):
        beta = np.linalg.lstsq(X[tr], L[tr, i], rcond=None)[0]
        P[:, i] = X @ beta
    for mask_name, mask in [("all", np.ones_like(H[va], bool)), ("h>0", H[va] > 0)]:
        y, p = L[va][mask], P[va][mask]
        out.setdefault("linear_per_domain", {})[mask_name] = {"MRE_pct": 100 * mre(y, p), "MAE": float(np.mean(np.abs(y - p)))}
    # (3) 지수 꼴 L = E + exp(h·t)  (저자 law_exp의 k=1 고정 꼴; 고정 초기값 t=0, E=min-0.1), 도메인별 독립 적합
    Pe = np.zeros_like(L)
    for i in range(K):
        def f(th, Hm):
            return th[0] + np.exp(Hm @ th[1:])
        th0 = np.r_[L[tr, i].min() - 0.1, np.zeros(K)]
        r = optimize.least_squares(lambda th: f(th, H[tr]) - L[tr, i], th0, method="lm", max_nfev=3000)
        Pe[:, i] = f(r.x, H)
    for mask_name, mask in [("all", np.ones_like(H[va], bool)), ("h>0", H[va] > 0)]:
        y, p = L[va][mask], Pe[va][mask]
        out.setdefault("exp_law_k1", {})[mask_name] = {"MRE_pct": 100 * mre(y, p), "MAE": float(np.mean(np.abs(y - p)))}
    return out


def v11():
    H, L, cols, idx = load17()
    o = {"n_models": int(H.shape[0]), "K": int(H.shape[1]), "index_range": [int(idx.min()), int(idx.max())],
         "row_sum_min_max": [float(H.sum(1).min()), float(H.sum(1).max())],
         "zeros_per_domain": {c[10:]: int((H[:, i] == 0).sum()) for i, c in enumerate(cols)},
         "zero_fraction_entries": float((H == 0).mean()),
         "nonzero_entries": int((H > 0).sum()), "total_entries": int(H.size),
         "loss_min": float(L.min()), "loss_max": float(L.max()), "loss_mean": float(L.mean())}
    o["domains_with_le_11_nonzero_models"] = {c[10:]: int((H[:, i] > 0).sum()) for i, c in enumerate(cols) if (H[:, i] > 0).sum() <= 11}
    n = H.shape[0]
    t42, v42 = split(n, 42)
    t20, v20 = split(n, 20)
    o["split"] = {"n_train": int(len(t42)), "n_val": int(len(v42)), "val_overlap_seed42_seed20": int(len(set(v42) & set(v20))),
                  "val_nonzero_entries_seed42": int((H[v42] > 0).sum()), "val_nonzero_entries_seed20": int((H[v20] > 0).sum()),
                  "val_total_entries": int(H[v42].size),
                  "val_h_gt0_fraction": float((H[v20] > 0).mean())}
    # MAE/MRE 가능 구간
    o["mae_over_mre_feasible_interval"] = [float(L.min()), float(L.max())]
    o["baselines_seed42_split"] = baselines(H, L, t42, v42)
    o["baselines_seed20_split"] = baselines(H, L, t20, v20)
    OUT["V11_public_17domain_data"] = o


# ------------------------------------------------------------------ V12
def v12():
    d = pd.read_csv(REPO / "dmsl_llm_slimpajama.csv")
    cfg = d.groupby(["model_size", "n_tokens"]).size().reset_index(name="rows")
    w = d[[c for c in d.columns if c.startswith("weight")]]
    s = d[(d.model_size == 1.22e8) & d.n_tokens.between(9.9e9, 1.01e10)]
    ws = s[[c for c in s.columns if c.startswith("weight")]].values
    big = d[(d.model_size.isin([9.37e8, 1.235e9])) & d.n_tokens.between(2.7e10, 3.3e10)]
    OUT["V12_slimpajama_data"] = {
        "rows": int(len(d)), "n_configs": int(len(cfg)), "model_sizes": sorted(d.model_size.unique().tolist()),
        "mixtures_at_122M_10B": int(len(s)), "active_entries_h_ge_0.1": int((ws >= 0.1).sum()), "total_entries": int(ws.size),
        "params_7dom_5K_plus_H": 5 * 7 + 1,
        "rows_937M_or_1.235B_near_30B": {f"{int(ms/1e6)}M/{nt/1e9:.1f}B": int(g)
                                          for (ms, nt), g in big.groupby(["model_size", "n_tokens"]).size().items()},
    }


if __name__ == "__main__":
    for fn in [v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12]:
        fn()
        print(fn.__name__, "done", flush=True)
    (ROOT / "analysis" / "mixing_explained_checks_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float))
