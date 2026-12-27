"""R2 보강: 이론 묶음(c = 1/b, a = b/(b+1)) 식 3의 leave-one-out 오차가 최적화 부족 때문인지 확인한다.
고정된 시작점 6개(결정적 목록, 표본 추출 없음)와 평가 횟수 300으로 묶음 적합을 다시 하고,
시작점은 훈련 잔차 제곱합이 가장 낮은 것을 고른다(검증 오차로 고르지 않는다).
자유 모수 식 3(analysis/refit_eq1_eq3.py의 fit_eq3)도 같은 접힘에서 시작점 A0 = 0, 1 두 개와 평가 횟수 300으로 다시 맞춰 비교한다.
loo_cv.py의 fit_eq3_tied 구조를 재사용하되 시작점과 예산만 바꾼다.
실행: OMP_NUM_THREADS=1 python3 analysis/multistart_tied.py <시작> <끝>   (접힘 [시작, 끝), 결과는 .scratch/ms_<시작>_<끝>.json)
      OMP_NUM_THREADS=1 python3 analysis/multistart_tied.py merge       (analysis/multistart_tied_results.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mixing_explained_checks import load17  # noqa: E402
from refit_eq1_eq3 import solve_batch, fit_eq3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCR = ROOT / ".scratch"
K = 17
B_REPO = np.array([0.111, 0.134, 0.082, 0.411, 0.09, 0.5, 0.121, 0.179, 0.073, 0.028, 0.088, 0.446, 0.412, 0.271, 0.5, 0.057, 0.062])
E_REPO = np.array([0.888, 0.979, 0.01, 1.473, 1.36, 1.056, 0.038, 1.95, 0.673, 2.475, 1.227, 2.691, 1.706, 0.761, 2.548, 1.26, 0.872])
NFEV = 300


def starts(Ltr):
    emin = np.clip(Ltr.min(0) - 0.1, 0, 4.9)
    cl = lambda b: np.clip(b, 0.06, 0.79)
    return [("repo_b_A0", cl(B_REPO), 0.0, E_REPO),
            ("b0.1_A1_Emin", cl(np.full(K, 0.1)), 1.0, emin),
            ("b0.3_A0_Emin", cl(np.full(K, 0.3)), 0.0, emin),
            ("b0.5_A10_Emin", cl(np.full(K, 0.5)), 10.0, emin),
            ("repo_b_x0.5_A1", cl(B_REPO * 0.5), 1.0, E_REPO),
            ("repo_b_x1.5_A5", cl(B_REPO * 1.5), 5.0, E_REPO)]


def fit_tied(H, L, tr, va, b0, A0, E0):
    M, Dsc = 200.0, 2500.0
    x0 = np.r_[b0, np.full(K, A0), np.clip(E0, 0.0, 5.0)]
    lb = np.r_[np.full(K, 0.05), np.zeros(K), np.zeros(K)]
    ub = np.r_[np.full(K, 0.8), np.full(K, 500.0), np.full(K, 5.0)]
    Htr, Ltr = H[tr], L[tr]
    mask = Htr > 0

    def pred(p, Hm):
        b, A, E = p[:K], p[K:2 * K], p[2 * K:]
        c, a = 1.0 / b, b / (b + 1.0)
        x = solve_batch(Hm, c, b, M, renorm=True)
        return c * x ** (-b) + E + A * (Dsc * Hm + 1e-12) ** (-a)

    r = optimize.least_squares(lambda p: (pred(p, Htr) - Ltr)[mask], x0, bounds=(lb, ub), method="trf", max_nfev=NFEV, x_scale="jac")
    P = pred(r.x, H[va])
    rel = np.abs(P - L[va]) / np.abs(L[va])
    m = H[va] > 0
    return {"train_mse": float(np.mean(r.fun ** 2)), "val_pos": [float(rel[m].sum()), int(m.sum())], "nfev": int(r.nfev),
            "n_at_bound": int(np.sum(np.isclose(r.x, lb)) + np.sum(np.isclose(r.x, ub)))}


def fold(H, L, i):
    n = H.shape[0]
    tr = np.array([j for j in range(n) if j != i])
    va = np.array([i])
    t0 = time.time()
    out = {"fold": i, "tied": {}}
    for name, b0, A0, E0 in starts(L[tr]):
        out["tied"][name] = fit_tied(H, L, tr, va, b0, A0, E0)
    m = H[va] > 0
    out["free"] = {}
    for A0 in [0.0, 1.0]:
        e3 = fit_eq3(H, L, tr, va, 0.4, A0)  # fit_eq3의 평가 횟수는 120으로 고정(기존 LOO와 같은 예산)
        out["free"][f"A0={A0}"] = {"train_mse": e3["train_mse"], "val_pos": [e3["val_h>0"]["MRE_pct"] / 100 * int(m.sum()), int(m.sum())],
                                   "nfev": e3["nfev"]}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def merge():
    folds = []
    for p in sorted(SCR.glob("ms_*_*.json")):
        folds += json.loads(p.read_text())
    folds.sort(key=lambda d: d["fold"])
    assert [f["fold"] for f in folds] == list(range(62))
    pooled = lambda pairs: 100 * sum(p[0] for p in pairs) / sum(p[1] for p in pairs)
    res = {"folds": 62, "tied_per_start": {}, "free_per_start": {}}
    names = list(folds[0]["tied"])
    for nm in names:
        res["tied_per_start"][nm] = {"pooled_MRE_pct": round(pooled([f["tied"][nm]["val_pos"] for f in folds]), 4),
                                     "mean_train_mse": float(np.mean([f["tied"][nm]["train_mse"] for f in folds])),
                                     "mean_n_at_bound": float(np.mean([f["tied"][nm]["n_at_bound"] for f in folds])),
                                     "mean_nfev": float(np.mean([f["tied"][nm]["nfev"] for f in folds]))}
    for nm in folds[0]["free"]:
        res["free_per_start"][nm] = {"pooled_MRE_pct": round(pooled([f["free"][nm]["val_pos"] for f in folds]), 4),
                                     "mean_train_mse": float(np.mean([f["free"][nm]["train_mse"] for f in folds]))}
    # 훈련 MSE 최소 시작점 선택
    best = [min(f["tied"].values(), key=lambda v: v["train_mse"]) for f in folds]
    bestf = [min(f["free"].values(), key=lambda v: v["train_mse"]) for f in folds]
    bestn = [min(f["tied"], key=lambda k: f["tied"][k]["train_mse"]) for f in folds]
    res["tied_best_train"] = {"pooled_MRE_pct": round(pooled([b["val_pos"] for b in best]), 4),
                              "mean_train_mse": float(np.mean([b["train_mse"] for b in best])),
                              "mean_n_at_bound": float(np.mean([b["n_at_bound"] for b in best])),
                              "winning_start_counts": {k: bestn.count(k) for k in set(bestn)}}
    res["free_best_train"] = {"pooled_MRE_pct": round(pooled([b["val_pos"] for b in bestf]), 4),
                              "mean_train_mse": float(np.mean([b["train_mse"] for b in bestf]))}
    d = np.array([b["val_pos"][0] / b["val_pos"][1] - c["val_pos"][0] / c["val_pos"][1] for b, c in zip(best, bestf)])
    res["tied_minus_free_best_pct"] = {"mean": round(100 * float(d.mean()), 4), "sd": round(100 * float(d.std(ddof=1)), 4),
                                       "t": round(float(d.mean() / (d.std(ddof=1) / np.sqrt(62))), 2), "n_folds_tied_better": int((d < 0).sum())}
    # 시작점 6개 사이 훈련 MSE 범위(최적화 일관성)
    sp = [max(v["train_mse"] for v in f["tied"].values()) / min(v["train_mse"] for v in f["tied"].values()) for f in folds]
    res["tied_start_train_mse_max_over_min"] = {"median": float(np.median(sp)), "max": float(np.max(sp))}
    res["seconds_total"] = round(sum(f["seconds"] for f in folds), 1)
    (ROOT / "analysis" / "multistart_tied_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        a, b = int(sys.argv[1]), int(sys.argv[2])
        H, L, cols, idx = load17()
        out = []
        for i in range(a, min(b, H.shape[0])):
            out.append(fold(H, L, i))
            print(i, out[-1]["seconds"], "s", {k: round(100 * v["val_pos"][0] / v["val_pos"][1], 2) for k, v in out[-1]["tied"].items()}, flush=True)
        SCR.mkdir(exist_ok=True)
        (SCR / f"ms_{a}_{b}.json").write_text(json.dumps(out))
