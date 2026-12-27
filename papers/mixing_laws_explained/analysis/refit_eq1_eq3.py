"""저자 공개 17도메인 자료(62개 혼합)에 식 1·식 3을 직접 구현해 다시 맞춘 결과. 결정적 단일(또는 두 개) 초기값 L-BFGS가 아니라
최소제곱(trf)을 쓰고, 표본 추출(basin-hopping, 무작위 초기화)은 하지 않는다. 저자 코드를 실행하지 않고 식을 새로 구현했다.

  - 식 3 (law2init 꼴): L_i = c_i x_i*^-b_i + A_i (D h_i)^-a_i + E_i, sum x = 200, D 척도 2500, MIN_X=0.3, h>0 항목만 적합·평가.
    분할은 default_rng(20).permutation, 70/30 (43/19). 초기값은 저자 코드의 c, b, E 초기값, a=0.4, A=0 또는 1.
  - 식 1 (law1 꼴): L_i = c_i x_i*^-b_i + E_i, sum x = 200, MIN_X=0.3, 모든 항목 적합·평가. 분할은 default_rng(42).

실행: OMP_NUM_THREADS=1 python3 analysis/refit_eq1_eq3.py
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mixing_explained_checks import load17, split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MIN_X = 0.3


def solve_batch(h, c, b, M, min_x=MIN_X, renorm=False):
    num = np.maximum(b[None, :] * h * c[None, :], 1e-300)
    ex = 1.0 / (b[None, :] + 1.0)
    lo = np.full((h.shape[0], 1), math.log(1e-30))
    hi = np.full((h.shape[0], 1), math.log(1e25))
    ln = np.log(num)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        x = np.maximum(np.exp(ex * (ln - mid)), min_x)
        over = x.sum(1, keepdims=True) > M
        lo = np.where(over, mid, lo)
        hi = np.where(~over, mid, hi)
    x = np.maximum(np.exp(ex * (ln - hi)), min_x)
    if renorm:
        x = x * (M / (x.sum(1, keepdims=True) + 1e-12))
    return x


def mre(y, p):
    return float(np.mean(np.abs(p - y) / np.abs(y)))


def fit_eq3(H, L, tr, va, a0, A0):
    K = H.shape[1]
    M, Dsc = 200.0, 2500.0
    c0 = np.array([1.254, 1.372, 2.46, 1.206, 1.303, 0.435, 1.401, 0.984, 1.34, 0.337, 1.614, 1.522, 0.789, 2.075, 0.389, 1.237, 1.606])
    b0 = np.array([0.111, 0.134, 0.082, 0.411, 0.09, 0.5, 0.121, 0.179, 0.073, 0.028, 0.088, 0.446, 0.412, 0.271, 0.5, 0.057, 0.062])
    E0 = np.array([0.888, 0.979, 0.01, 1.473, 1.36, 1.056, 0.038, 1.95, 0.673, 2.475, 1.227, 2.691, 1.706, 0.761, 2.548, 1.26, 0.872])
    x0 = np.r_[c0, b0, np.full(K, a0), E0, np.full(K, A0)]
    lb = np.r_[np.zeros(K), np.full(K, 0.01), np.full(K, 0.01), np.zeros(K), np.zeros(K)]
    ub = np.r_[np.full(K, 20.0), np.full(K, 0.8), np.full(K, 0.8), np.full(K, 5.0), np.full(K, 500.0)]
    Htr, Ltr = H[tr], L[tr]
    mask = Htr > 0

    def pred(p, Hm):
        c, b, a, E, A = p[:K], p[K:2 * K], p[2 * K:3 * K], p[3 * K:4 * K], p[4 * K:]
        x = solve_batch(Hm, np.maximum(c, 1e-9), np.maximum(b, 1e-9), M, renorm=True)
        return c * x ** (-b) + E + A * (Dsc * Hm + 1e-12) ** (-a)

    def resid(p):
        return (pred(p, Htr) - Ltr)[mask]

    t0 = time.time()
    r = optimize.least_squares(resid, x0, bounds=(lb, ub), method="trf", max_nfev=120, x_scale="jac")
    out = {"a0": a0, "A0": A0, "train_mse": float(np.mean(r.fun ** 2)), "nfev": int(r.nfev), "status": int(r.status),
           "seconds": time.time() - t0}
    for nm, idx in [("train", tr), ("val", va)]:
        P = pred(r.x, H[idx])
        for mk, mask_ in [("h>0", H[idx] > 0), ("all", np.ones_like(H[idx], bool))]:
            y, p = L[idx][mask_], P[mask_]
            out[f"{nm}_{mk}"] = {"MRE_pct": 100 * mre(y, p), "MAE": float(np.mean(np.abs(y - p)))}
    out["params"] = {"c": r.x[:K].round(3).tolist(), "b": r.x[K:2 * K].round(3).tolist(), "a": r.x[2 * K:3 * K].round(3).tolist(),
                     "E": r.x[3 * K:4 * K].round(3).tolist(), "A": r.x[4 * K:].round(3).tolist()}
    b, a, c = r.x[K:2 * K], r.x[2 * K:3 * K], r.x[:K]
    out["theory_ties"] = {"a_minus_b_over_b+1": (a - b / (b + 1)).round(3).tolist(),
                          "c_times_b (theory 1)": (c * b).round(3).tolist(),
                          "n_at_bound": int(np.sum(np.isclose(r.x, lb)) + np.sum(np.isclose(r.x, ub)))}
    return out


def fit_eq1(H, L, tr, va, start):
    K = H.shape[1]
    M = 200.0
    lb = np.r_[np.full(K, 0.01), np.full(K, 0.1), np.full(K, 0.01)]
    ub = np.r_[np.full(K, 0.5), np.full(K, 20.0), np.full(K, 3.0)]
    if start == "mid":
        x0 = 0.5 * (lb + ub)
    else:
        b0 = np.array([0.111, 0.134, 0.082, 0.411, 0.09, 0.5, 0.121, 0.179, 0.073, 0.028, 0.088, 0.446, 0.412, 0.271, 0.5, 0.057, 0.062])
        c0 = np.array([1.254, 1.372, 2.46, 1.206, 1.303, 0.435, 1.401, 0.984, 1.34, 0.337, 1.614, 1.522, 0.789, 2.075, 0.389, 1.237, 1.606])
        E0 = np.array([0.888, 0.979, 0.01, 1.473, 1.36, 1.056, 0.038, 1.95, 0.673, 2.475, 1.227, 2.691, 1.706, 0.761, 2.548, 1.26, 0.872])
        x0 = np.clip(np.r_[b0, c0, E0], lb + 1e-6, ub - 1e-6)

    def pred(p, Hm):
        b, c, E = p[:K], p[K:2 * K], p[2 * K:]
        x = solve_batch(Hm, c, b, M)
        return c * x ** (-b) + E

    t0 = time.time()
    r = optimize.least_squares(lambda p: (pred(p, H[tr]) - L[tr]).ravel(), x0, bounds=(lb, ub), method="trf", max_nfev=150, x_scale="jac")
    out = {"start": start, "train_mse": float(np.mean(r.fun ** 2)), "nfev": int(r.nfev), "seconds": time.time() - t0}
    for nm, idx in [("train", tr), ("val", va)]:
        P = pred(r.x, H[idx])
        for mk, mask_ in [("h>0", H[idx] > 0), ("all", np.ones_like(H[idx], bool))]:
            y, p = L[idx][mask_], P[mask_]
            out[f"{nm}_{mk}"] = {"MRE_pct": 100 * mre(y, p), "MAE": float(np.mean(np.abs(y - p)))}
    out["n_at_bound"] = int(np.sum(np.isclose(r.x, lb)) + np.sum(np.isclose(r.x, ub)))
    return out


if __name__ == "__main__":
    H, L, cols, idx = load17()
    n = H.shape[0]
    t42, v42 = split(n, 42)
    t20, v20 = split(n, 20)
    res = {"eq1_split42": [fit_eq1(H, L, t42, v42, s) for s in ["mid", "repo"]]}
    print("eq1 done", flush=True)
    res["eq3_split20"] = [fit_eq3(H, L, t20, v20, 0.4, A0) for A0 in [0.0, 1.0]]
    print("eq3 done", flush=True)
    # 교차 분할: 식 1을 분할 20에서, 식 3을 분할 42에서 (분할·평가 항목 효과를 가르기 위함)
    res["eq1_split20"] = [fit_eq1(H, L, t20, v20, s) for s in ["mid", "repo"]]
    res["eq3_split42"] = [fit_eq3(H, L, t42, v42, 0.4, A0) for A0 in [0.0, 1.0]]
    (ROOT / "analysis" / "refit_eq1_eq3_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in res.items():
        for r in v:
            print(k, {kk: r[kk] for kk in r if kk in ("start", "A0", "train_mse", "nfev", "seconds", "val_h>0", "val_all", "train_h>0", "train_all", "n_at_bound")})
