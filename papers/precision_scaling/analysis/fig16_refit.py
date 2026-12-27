"""그림 16(FP 가중치 정밀도)에서 읽은 점·곡선(analysis/fig16_reads.json)으로 부록 N의 주장(g_w = 2.8111, 지수 편향 b = 0.1240)과 N_eff 꼴을 시험한다.
L = A N_eff^-alpha + B D^-alpha + E (A, B, E, alpha는 표 2), N_eff = N * f(Pw). 두 곡선: (N = 220M, D = 13.1B), (N = 30M, D = 6.7B).
f 후보: 오프셋 꼴 1 - exp(-(P/g - b)), 부호 반대 1 - exp(-(P/g + b)), 오프셋 없는 1 - exp(-P/g).
섹션
  H1 부록 N의 g_w = 2.8111, b = 0.1240을 그대로 넣었을 때 읽은 곡선과의 차이(세 부호 꼴)
  H2 곡선에서 (g, b) 복구(A, B, E, alpha 고정): 두 곡선 함께, 각각
  H3 읽은 점 14개에서 (g, b) 재적합과 표준오차
  H4 왼쪽 산점도 139점에서 MSE와 R^2 재계산(그림 16 왼쪽 제목: MSE 0.0027, R^2 0.9678)
실행(논문 폴더에서): OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 analysis/fig16_refit.py   (numpy, scipy)
결과: analysis/fig16_refit_results.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "fig16_reads.json").read_text())
A, ALPHA, B, E = 4.299e3, 0.4965, 1.806e4, 2.7648
G16, B16 = 2.8111, 0.1240
CFG = {"center_N220M_D13.1B": (220e6, 13.1e9), "right_N30M_D6.7B": (30e6, 6.7e9)}


def f(P, g, b, form):
    if form == "minus": return 1 - np.exp(-(P / g - b))
    if form == "plus": return 1 - np.exp(-(P / g + b))
    return 1 - np.exp(-P / g)


def loss(P, N, D, g, b, form):
    return A * (N * f(P, g, b, form)) ** (-ALPHA) + B * D ** (-ALPHA) + E


def collect(kind):
    X = []
    for k, (N, D) in CFG.items():
        for p, y in R[k][kind]:
            X.append((N, D, p, y))
    return np.array(X)


def st(res):
    return {"MAE": float(np.abs(res).mean()), "RMSE": float(np.sqrt((res ** 2).mean())), "max_abs": float(np.abs(res).max()), "mean": float(res.mean())}


OUT = {}
Xc, Xp = collect("curve"), collect("points")
OUT["H1"] = {form: {"vs_curve": st(loss(Xc[:, 2], Xc[:, 0], Xc[:, 1], G16, B16, form) - Xc[:, 3]),
                    "vs_points": st(loss(Xp[:, 2], Xp[:, 0], Xp[:, 1], G16, B16, form) - Xp[:, 3])} for form in ["minus", "plus", "none"]}


def fit(X, form, th0):
    free_b = form != "none"
    fun = lambda th: loss(X[:, 2], X[:, 0], X[:, 1], th[0], th[1] if free_b else 0.0, form) - X[:, 3]
    r = least_squares(fun, th0 if free_b else th0[:1])
    n, k = len(X), len(r.x)
    s2 = (r.fun ** 2).sum() / max(n - k, 1)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(r.jac.T @ r.jac)))
    return {"theta": r.x.tolist(), "se": se.tolist(), "RMSE": float(np.sqrt((r.fun ** 2).mean())), "max_abs": float(np.abs(r.fun).max())}


OUT["H2"] = {form: {"both": fit(Xc, form, [2.8, 0.1])} for form in ["minus", "plus", "none"]}
for k, (N, D) in CFG.items():
    m = (Xc[:, 0] == N)
    for form in ["minus", "plus", "none"]:
        OUT["H2"][form][k] = fit(Xc[m], form, [2.8, 0.1])
OUT["H3"] = {form: fit(Xp, form, [2.8, 0.1]) for form in ["minus", "plus", "none"]}
S = np.array(R["left_scatter"])  # (실제, 예측)
res = S[:, 1] - S[:, 0]
OUT["H4"] = {"points": len(S), "MSE": float((res ** 2).mean()), "R2": float(1 - (res ** 2).sum() / ((S[:, 1] - S[:, 1].mean()) ** 2).sum()),
             "R2_def2(1 - SSE/SST_actual)": float(1 - (res ** 2).sum() / ((S[:, 0] - S[:, 0].mean()) ** 2).sum()),
             "title": {"MSE": 0.0027, "R2": 0.9678}}
(HERE / "fig16_refit_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps(OUT, indent=1)[:5500])
