"""17도메인 공개 자료(62개 혼합)의 결정적 5겹 교차 검증(접힘 = 행 번호 % 5, 무작위 분할 아님).
식 1(전 항목 적합), 식 3(h>0 항목 적합), 지수 꼴(k=1), 도메인 평균 예측기를 같은 접힘에서 비교한다.
검증은 h>0 항목 기준 MRE와 식 1만 모든 항목 기준 MRE를 함께 적는다. 단일 초기값 최소제곱이며 저자 코드를 실행하지 않는다.

실행: OMP_NUM_THREADS=1 python3 analysis/refit_cv.py   (analysis/refit_eq1_eq3.py, mixing_explained_checks.py 필요)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mixing_explained_checks import load17  # noqa: E402
from refit_eq1_eq3 import fit_eq1, fit_eq3, mre  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def exp_k1(H, L, tr, va):
    K = H.shape[1]
    P = np.zeros_like(L)
    for i in range(K):
        f = lambda th, Hm: th[0] + np.exp(Hm @ th[1:])
        th0 = np.r_[L[tr, i].min() - 0.1, np.zeros(K)]
        r = optimize.least_squares(lambda th: f(th, H[tr]) - L[tr, i], th0, method="lm", max_nfev=3000)
        P[:, i] = f(r.x, H)
    m = H[va] > 0
    return 100 * mre(L[va][m], P[va][m])


if __name__ == "__main__":
    H, L, cols, idx = load17()
    n = H.shape[0]
    fold = np.arange(n) % 5
    rows = []
    for k in range(5):
        va = np.where(fold == k)[0]
        tr = np.where(fold != k)[0]
        e1 = fit_eq1(H, L, tr, va, "mid")
        e3 = fit_eq3(H, L, tr, va, 0.4, 0.0)
        mu = L[tr].mean(0)
        m = H[va] > 0
        mean_pred = 100 * mre(L[va][m], np.broadcast_to(mu, L[va].shape)[m])
        rows.append({"fold": k, "n_val": int(len(va)), "val_h>0_entries": int(m.sum()),
                     "eq1_val_all": e1["val_all"]["MRE_pct"], "eq1_val_pos": e1["val_h>0"]["MRE_pct"],
                     "eq3_val_pos": e3["val_h>0"]["MRE_pct"], "exp_k1_val_pos": exp_k1(H, L, tr, va),
                     "mean_pred_val_pos": mean_pred})
        print(rows[-1], flush=True)
    d = np.array([r["eq1_val_pos"] - r["eq3_val_pos"] for r in rows])
    summ = {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))}
            for k in ["eq1_val_all", "eq1_val_pos", "eq3_val_pos", "exp_k1_val_pos", "mean_pred_val_pos"]}
    summ["eq1_minus_eq3_pos"] = {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n_folds_eq3_better": int((d > 0).sum()),
                                 "t_stat": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))}
    (ROOT / "analysis" / "refit_cv_results.json").write_text(json.dumps({"folds": rows, "summary": summ}, indent=1))
    print(json.dumps(summ, indent=1))
