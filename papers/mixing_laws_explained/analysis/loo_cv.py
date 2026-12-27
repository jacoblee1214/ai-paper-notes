"""R1·R2: 17도메인 공개 자료 62개 혼합의 leave-one-out 교차 검증(결정적, 표본 추출 없음).
비교: 식 1(전 항목 적합), 식 3 자유 모수(h>0 항목 적합), 식 3 이론 묶음(c = 1/b, a = b/(b+1), 모수 b·A·E만 자유), 지수 꼴(k=1), 도메인 평균 예측기.
평가는 뺀 혼합 한 개의 항목 전부(all)와 h>0 항목만(pos)에 대해 하며, 62개를 모아 항목 단위로 합친 MRE(pooled)와 접힘 평균을 낸다.
식 1과 식 3의 적합 함수는 analysis/refit_eq1_eq3.py(이 폴더)를 쓰고, 이론 묶음 식 3만 여기서 새로 구현한다.
접힘마다 몇 초이므로 조각으로 나눠 실행한다:
  OMP_NUM_THREADS=1 python3 analysis/loo_cv.py <시작> <끝>     (접힘 번호 [시작, 끝), 결과는 .scratch/loo_<시작>_<끝>.json)
  OMP_NUM_THREADS=1 python3 analysis/loo_cv.py merge          (analysis/loo_cv_results.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mixing_explained_checks import load17  # noqa: E402
from refit_eq1_eq3 import MIN_X, fit_eq1, fit_eq3, mre, solve_batch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCR = ROOT / ".scratch"
K = 17


def fit_eq3_tied(H, L, tr, va):
    """식 3에 c = 1/b, a = b/(b+1)을 부과. 자유 모수는 b, A, E (3K개)."""
    M, Dsc = 200.0, 2500.0
    b0 = np.array([0.111, 0.134, 0.082, 0.411, 0.09, 0.5, 0.121, 0.179, 0.073, 0.028, 0.088, 0.446, 0.412, 0.271, 0.5, 0.057, 0.062])
    E0 = np.array([0.888, 0.979, 0.01, 1.473, 1.36, 1.056, 0.038, 1.95, 0.673, 2.475, 1.227, 2.691, 1.706, 0.761, 2.548, 1.26, 0.872])
    x0 = np.r_[np.clip(b0, 0.06, 0.79), np.zeros(K), E0]
    lb = np.r_[np.full(K, 0.05), np.zeros(K), np.zeros(K)]
    ub = np.r_[np.full(K, 0.8), np.full(K, 500.0), np.full(K, 5.0)]
    Htr, Ltr = H[tr], L[tr]
    mask = Htr > 0

    def pred(p, Hm):
        b, A, E = p[:K], p[K:2 * K], p[2 * K:]
        c, a = 1.0 / b, b / (b + 1.0)
        x = solve_batch(Hm, c, b, M, renorm=True)
        return c * x ** (-b) + E + A * (Dsc * Hm + 1e-12) ** (-a)

    r = optimize.least_squares(lambda p: (pred(p, Htr) - Ltr)[mask], x0, bounds=(lb, ub), method="trf", max_nfev=120, x_scale="jac")
    P = pred(r.x, H[va])
    return P, int(r.nfev), int(np.sum(np.isclose(r.x, lb)) + np.sum(np.isclose(r.x, ub)))


def exp_k1_pred(H, L, tr):
    P = np.zeros_like(L)
    for i in range(K):
        f = lambda th, Hm: th[0] + np.exp(Hm @ th[1:])
        th0 = np.r_[L[tr, i].min() - 0.1, np.zeros(K)]
        r = optimize.least_squares(lambda th: f(th, H[tr]) - L[tr, i], th0, method="lm", max_nfev=3000)
        P[:, i] = f(r.x, H)
    return P


def score(H, L, va, P):
    """뺀 혼합의 항목별 상대 오차 합과 개수: pos(h>0), all."""
    rel = np.abs(P - L[va]) / np.abs(L[va])
    m = H[va] > 0
    return {"pos": [float(rel[m].sum()), int(m.sum())], "all": [float(rel.sum()), int(rel.size)]}


def fold(H, L, i):
    n = H.shape[0]
    tr = np.array([j for j in range(n) if j != i])
    va = np.array([i])
    t0 = time.time()
    out = {"fold": i}
    # 식 1, 식 3 자유: refit_eq1_eq3의 함수가 평가 결과(MRE, 항목 수 기준)를 돌려주므로 그대로 쓰되 예측을 다시 얻기 위해 MRE x 개수로 환산
    m = H[va] > 0
    e1 = fit_eq1(H, L, tr, va, "mid")
    e3 = fit_eq3(H, L, tr, va, 0.4, 0.0)
    out["eq1"] = {"pos": [e1["val_h>0"]["MRE_pct"] / 100 * int(m.sum()), int(m.sum())],
                  "all": [e1["val_all"]["MRE_pct"] / 100 * m.size, int(m.size)]}
    out["eq3_free"] = {"pos": [e3["val_h>0"]["MRE_pct"] / 100 * int(m.sum()), int(m.sum())],
                       "all": [e3["val_all"]["MRE_pct"] / 100 * m.size, int(m.size)]}
    Pt, nfev, nb = fit_eq3_tied(H, L, tr, va)
    out["eq3_tied"] = score(H, L, va, Pt)
    out["eq3_tied_nfev"], out["eq3_tied_n_at_bound"] = nfev, nb
    out["exp_k1"] = score(H, L, va, exp_k1_pred(H, L, tr)[va])
    out["mean_pred"] = score(H, L, va, np.broadcast_to(L[tr].mean(0), L[va].shape))
    out["seconds"] = round(time.time() - t0, 1)
    return out


def merge():
    folds = []
    for p in sorted(SCR.glob("loo_*_*.json")):
        folds += json.loads(p.read_text())
    folds.sort(key=lambda d: d["fold"])
    assert [f["fold"] for f in folds] == list(range(62)), [f["fold"] for f in folds]
    res = {"folds": len(folds)}
    for law in ["eq1", "eq3_free", "eq3_tied", "exp_k1", "mean_pred"]:
        res[law] = {}
        for crit in ["pos", "all"]:
            s = sum(f[law][crit][0] for f in folds)
            c = sum(f[law][crit][1] for f in folds)
            per = np.array([f[law][crit][0] / f[law][crit][1] for f in folds])
            res[law][crit] = {"pooled_MRE_pct": round(100 * s / c, 4), "entries": c,
                              "fold_mean_pct": round(100 * float(per.mean()), 4), "fold_sd_pct": round(100 * float(per.std(ddof=1)), 4)}
    for a, b in [("eq1", "eq3_free"), ("eq3_free", "eq3_tied"), ("eq1", "eq3_tied")]:
        for crit in ["pos", "all"]:
            d = np.array([f[a][crit][0] / f[a][crit][1] - f[b][crit][0] / f[b][crit][1] for f in folds])
            res[f"{a}_minus_{b}_{crit}"] = {"mean_pct": round(100 * float(d.mean()), 4), "sd_pct": round(100 * float(d.std(ddof=1)), 4),
                                            "n_folds_second_better": int((d > 0).sum()),
                                            "t": round(float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), 3)}
    res["eq3_tied_n_at_bound_mean"] = round(float(np.mean([f["eq3_tied_n_at_bound"] for f in folds])), 2)
    res["seconds_total"] = round(sum(f["seconds"] for f in folds), 1)
    (ROOT / "analysis" / "loo_cv_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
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
            print(i, out[-1]["seconds"], "s", {k: round(100 * out[-1][k]["pos"][0] / out[-1][k]["pos"][1], 2) for k in ["eq1", "eq3_free", "eq3_tied", "exp_k1", "mean_pred"]}, flush=True)
        SCR.mkdir(exist_ok=True)
        (SCR / f"loo_{a}_{b}.json").write_text(json.dumps(out))
