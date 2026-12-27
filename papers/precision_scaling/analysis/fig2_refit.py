"""그림 2에서 읽은 점(analysis/fig2_reads.json)으로 식 2(PTQ 열화)와 BF16 손실을 다시 적합하고 표 2와 대조한다.
표본 추출 없이 최소제곱(닫힌 식)과 정규 근사 표준오차만 쓴다.

섹션
  F1 No PTQ(BF16) 손실 21점 대 표 2의 Chinchilla 항(A, B, E, alpha)
  F2 δ_PTQ 84점: ln δ = ln C_T + g_D ln D - g_N ln N - P/g_post 최소제곱, 표준오차, R², 표 2 값과 비교
  F3 g_D = g_N(D/N 거듭제곱) 제약 대 자유 적합: F 검정(닫힌 식)
  F4 보류 적합: N <= 110M으로 적합해 220M 예측, 표 2 값으로 예측
  F5 INT3·INT4의 관측 손실 최저점과 식 13의 D_crit(표 2, 재적합 상수)

N은 명목값(30, 60, 110, 220M)을 쓰고 D = (D/N) N. 읽기 오차는 격자 보정 기준 약 1% 이내(점 반경 1.65pt, 로그 1 간격 59.2pt)다.
실행(논문 폴더에서): OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 analysis/fig2_refit.py   (numpy, scipy)
결과: analysis/fig2_refit_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "fig2_reads.json").read_text())
OUT = {}
T2 = dict(A=4.299e3, ALPHA=0.4965, B=1.806e4, E=2.7648, CT=0.0598, GD=0.5068, GN=0.3439, GP=0.5907)
BITS = {"INT3": 3, "INT4": 4, "INT5": 5, "INT6": 6}

# ------------------------------------------------------------------ F1
rows = []
for n, v in R.items():
    N = float(n[2:-1]) * 1e6
    for dn, loss in v["NoPTQ"]["top"]:
        rows.append((N, dn * N, loss))
rows = np.array(rows)
pred = T2["A"] * rows[:, 0] ** -T2["ALPHA"] + T2["B"] * rows[:, 1] ** -T2["ALPHA"] + T2["E"]
res = rows[:, 2] - pred
OUT["F1"] = {
    "points": len(rows),
    "mean_resid_obs_minus_table2": float(res.mean()),
    "rmse": float(np.sqrt((res ** 2).mean())),
    "max_abs": float(np.abs(res).max()),
    "by_N": {f"{int(N/1e6)}M": [float(x) for x in res[rows[:, 0] == N]] for N in sorted(set(rows[:, 0]))},
    "observed_loss_range": [float(rows[:, 2].min()), float(rows[:, 2].max())],
}

# ------------------------------------------------------------------ F2
recs = []
for n, v in R.items():
    N = float(n[2:-1]) * 1e6
    for s, bits in BITS.items():
        for dn, d in v[s]["bot"]:
            recs.append((N, dn * N, bits, d))
recs = np.array(recs)
N, D, P, dl = recs.T
y = np.log(dl)
X = np.column_stack([np.ones_like(y), np.log(D), -np.log(N), -P])
beta, rss, *_ = np.linalg.lstsq(X, y, rcond=None)
n_pts, k = X.shape
resid = y - X @ beta
s2 = resid @ resid / (n_pts - k)
cov = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
ct, gd, gn, inv_gp = math.exp(beta[0]), beta[1], beta[2], beta[3]
r2_log = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
fit_lin = np.exp(X @ beta)
r2_lin = 1 - ((dl - fit_lin) ** 2).sum() / ((dl - dl.mean()) ** 2).sum()
t2 = CT = T2["CT"]
t2_pred = T2["CT"] * D ** T2["GD"] / N ** T2["GN"] * np.exp(-P / T2["GP"])
ratio = t2_pred / dl
OUT["F2"] = {
    "points": int(n_pts),
    "params": {"C_T": ct, "g_D": gd, "g_N": gn, "g_post": 1 / inv_gp},
    "se_lnCT": float(se[0]), "se_gD": float(se[1]), "se_gN": float(se[2]), "se_inv_gpost": float(se[3]),
    "ci95_gD": [float(gd - 1.99 * se[1]), float(gd + 1.99 * se[1])],
    "ci95_gN": [float(gn - 1.99 * se[2]), float(gn + 1.99 * se[2])],
    "resid_sd_ln": float(np.sqrt(s2)),
    "R2_ln": float(r2_log),
    "R2_linear_delta": float(r2_lin),
    "table2": T2 | {},
    "table2_over_data_ratio": {"geo_mean": float(np.exp(np.log(ratio).mean())), "min": float(ratio.min()), "max": float(ratio.max())},
    "table2_ratio_by_N": {f"{int(m/1e6)}M": float(np.exp(np.log(ratio[N == m]).mean())) for m in sorted(set(N))},
    "table2_ratio_by_P": {f"INT{int(b)}": float(np.exp(np.log(ratio[P == b]).mean())) for b in sorted(set(P))},
}
# 표 2의 지수만 고정하고 C_T만 맞춘 값
Xfix = np.log(dl) - (T2["GD"] * np.log(D) - T2["GN"] * np.log(N) - P / T2["GP"])
OUT["F2"]["implied_C_T_with_table2_exponents"] = float(math.exp(Xfix.mean()))
OUT["F2"]["implied_C_T_resid_sd_ln"] = float(Xfix.std(ddof=1))
# 잔차의 패턴: N별, P별 평균 잔차
OUT["F2"]["mean_resid_ln_by_N"] = {f"{int(m/1e6)}M": float(resid[N == m].mean()) for m in sorted(set(N))}
OUT["F2"]["mean_resid_ln_by_P"] = {f"INT{int(b)}": float(resid[P == b].mean()) for b in sorted(set(P))}

# ------------------------------------------------------------------ F3  g_D = g_N 제약
Xc = np.column_stack([np.ones_like(y), np.log(D) - np.log(N), -P])
bc, *_ = np.linalg.lstsq(Xc, y, rcond=None)
rc = y - Xc @ bc
F = ((rc @ rc - resid @ resid) / 1) / (resid @ resid / (n_pts - k))
OUT["F3"] = {"gamma_DN_constrained": float(bc[1]), "R2_ln": float(1 - rc @ rc / ((y - y.mean()) @ (y - y.mean()))), "F": float(F), "p": float(stats.f.sf(F, 1, n_pts - k)), "resid_sd_ln": float(np.sqrt(rc @ rc / (n_pts - 3)))}

# ------------------------------------------------------------------ F4 보류: 220M
tr, te = N < 200e6, N > 200e6
b4, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
pred_te = X[te] @ b4
t2_te = np.log(t2_pred[te])
OUT["F4"] = {
    "train_points": int(tr.sum()), "test_points": int(te.sum()),
    "fit_params_N_le_110M": {"C_T": math.exp(b4[0]), "g_D": b4[1], "g_N": b4[2], "g_post": 1 / b4[3]},
    "test_ln_error_refit_mean": float((pred_te - y[te]).mean()), "test_ln_error_refit_rmse": float(np.sqrt(((pred_te - y[te]) ** 2).mean())),
    "test_ratio_pred_over_obs_range": [float(np.exp((pred_te - y[te]).min())), float(np.exp((pred_te - y[te]).max()))],
    "test_ln_error_table2_mean": float((t2_te - y[te]).mean()),
}

# ------------------------------------------------------------------ F5 최저점과 D_crit
def dcrit(Nn, P, ct_, gd_, gn_, gp_, a=T2["ALPHA"], b=T2["B"]):
    return (a * b * Nn ** gn_ * math.exp(P / gp_) / (gd_ * ct_)) ** (1 / (gd_ + a))


mins = {}
for n, v in R.items():
    Nn = float(n[2:-1]) * 1e6
    for s in ["INT3", "INT4"]:
        top = v[s]["top"]
        i = int(np.argmin([t[1] for t in top]))
        mins[f"{n},{s}"] = {
            "observed_min_at_D/N": top[i][0], "min_is_last_point": bool(i == len(top) - 1),
            "increase_after_min": float(top[-1][1] - top[i][1]),
            "Dcrit/N_table2": dcrit(Nn, BITS[s], T2["CT"], T2["GD"], T2["GN"], T2["GP"]) / Nn,
            "Dcrit/N_refit": dcrit(Nn, BITS[s], ct, gd, gn, 1 / inv_gp) / Nn,
            "Dcrit/N_refit_with_beta_B_table2": dcrit(Nn, BITS[s], ct, gd, gn, 1 / inv_gp) / Nn,
        }
OUT["F5"] = mins
# 관측 D/N 범위(D8): 점마다
OUT["grid_D_over_N"] = {n: [t[0] for t in v["NoPTQ"]["top"]] for n, v in R.items()}
OUT["grid_D_tokens_nominal_N"] = {n: [t[0] * float(n[2:-1]) * 1e6 for t in v["NoPTQ"]["top"]] for n, v in R.items()}
(HERE / "fig2_refit_results.json").write_text(json.dumps(OUT, indent=1, default=float))
print(json.dumps(OUT, indent=1, default=float))
