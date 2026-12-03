"""그림 1(a)의 점 5+5개(digitize_fig1a.py)로 스케일링 법칙(표 3)을 다시 적합하고 '약 2배'의 불확실성을 본다.

  R1 표 3 식이 읽어 낸 점과 맞는지 (잔차)
  R2 점들에 로그-로그 최소제곱으로 L = a*C^-b 적합, 표 3과 비교
  R3 같은 손실에서의 FLOPs 비율 C_Muon / C_AdamW: 표 3 식, 우리 적합, 점별 보간(외삽 없는 것만)
  R4 한 점 빼기(jackknife)와 기울기 반올림의 영향
  R5 환원 불가능한 손실 E를 가정했을 때의 비율
  R6 표 2 모델 크기와 FLOPs(6ND)의 일치, 표 9 식의 내부 일관성
실행: python3 analysis/scaling_refit.py   (numpy, scipy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
pts = json.loads((ROOT / "analysis" / "fig1a_points.json").read_text())
M = np.array(pts["Muon"]); A = np.array(pts["AdamW"])
out = {}

T3 = {"Muon": (2.506, 0.052), "AdamW": (2.608, 0.054)}
tab = lambda k, C: T3[k][0] * np.asarray(C) ** (-T3[k][1])

# R1
out["R1_table3_residual_vs_points"] = {
    k: dict(C=[round(c, 3) for c in d[:, 0]], L=[round(l, 4) for l in d[:, 1]],
            resid=[round(float(r), 4) for r in d[:, 1] - tab(k, d[:, 0])])
    for k, d in [("Muon", M), ("AdamW", A)]}

# R2
def fit(d, E=0.0):
    x, y = np.log(d[:, 0]), np.log(d[:, 1] - E)
    r = stats.linregress(x, y)
    return dict(a=math.exp(r.intercept), b=-r.slope, b_se=r.stderr, rss=float(np.sum((y - (r.intercept + r.slope * x)) ** 2)),
                r2=r.rvalue ** 2, intercept_se_lnA=r.intercept_stderr)
fM, fA = fit(M), fit(A)
out["R2_fit"] = dict(Muon=fM, AdamW=fA)

# R3
def ratio_from_fits(aM, bM, aA, bA, C_A):
    """AdamW의 C_A에서의 손실과 같아지는 Muon FLOPs / C_A."""
    L = aA * C_A ** (-bA)
    C_M = (L / aM) ** (-1 / bM)
    return C_M / C_A
def ratio_at_muon_C(aM, bM, aA, bA, C_M):
    L = aM * C_M ** (-bM)
    C_A = (L / aA) ** (-1 / bA)
    return C_M / C_A, C_A
r3 = {}
for name, (aM, bM, aA, bA) in {"table3": (2.506, 0.052, 2.608, 0.054), "refit": (fM["a"], fM["b"], fA["a"], fA["b"])}.items():
    r3[name] = {f"C_Muon={c:.3g}": dict(zip(["ratio_CM_over_CA", "C_A_needed"], [float(v) for v in ratio_at_muon_C(aM, bM, aA, bA, c)]))
                for c in [M[0, 0], M[2, 0], M[4, 0], 10.0, 100.0]}
    cross = None
    # 비율이 1이 되는 FLOPs (외삽, 참고)
    # 2.506 C_M^-0.052 = 2.608 C_A^-0.054, C_M=C_A -> C^(bA-bM)=aA/aM ... 
    if abs(bA - bM) > 1e-12:
        cross = (aA / aM) ** (1 / (bA - bM))
    r3[name]["C_where_ratio_equals_1_PFLOPs_days"] = float(cross) if cross else None
out["R3_ratio_fits"] = r3
# 점별 보간: Muon 점의 손실을 AdamW 점들(로그-로그 선형 보간)로 맞추는 AdamW FLOPs. AdamW 최소 손실보다 낮으면 외삽
lc, ll = np.log(A[:, 0]), np.log(A[:, 1])
inter = []
for c, l in M:
    if l >= A[:, 1].min():
        CA = float(np.exp(np.interp(math.log(l), ll[::-1], lc[::-1])))
        inter.append(dict(C_Muon=round(float(c), 3), L=round(float(l), 3), C_AdamW=round(CA, 3), ratio=round(float(c) / CA, 3), extrapolated=False))
    else:
        # AdamW 마지막 두 점으로 선형 외삽
        s = (ll[-1] - ll[-2]) / (lc[-1] - lc[-2])
        CA = float(np.exp(lc[-1] + (math.log(l) - ll[-1]) / s))
        inter.append(dict(C_Muon=round(float(c), 3), L=round(float(l), 3), C_AdamW=round(CA, 3), ratio=round(float(c) / CA, 3), extrapolated=True))
out["R3_pointwise_interpolation"] = inter
out["R3_gap_in_loss_by_point"] = [round(float(a - m), 4) for a, m in zip(A[:, 1], M[:, 1])]

# R4 jackknife
jk = []
for i in range(5):
    keep = [j for j in range(5) if j != i]
    f1, f2 = fit(M[keep]), fit(A[keep])
    r, CA = ratio_at_muon_C(f1["a"], f1["b"], f2["a"], f2["b"], M[4, 0]) if i != 4 else ratio_at_muon_C(f1["a"], f1["b"], f2["a"], f2["b"], M[3, 0])
    jk.append(dict(dropped_point=i + 1, bM=round(f1["b"], 4), bA=round(f2["b"], 4), ratio_at_largest_kept_Muon_point=round(float(r), 3)))
out["R4_jackknife"] = jk
# t 분포 신뢰구간(자유도 3)으로 기울기 차이
t = stats.t.ppf(0.975, 3)
out["R4_slope"] = dict(bM=fM["b"], bM_ci95=[fM["b"] - t * fM["b_se"], fM["b"] + t * fM["b_se"]],
                       bA=fA["b"], bA_ci95=[fA["b"] - t * fA["b_se"], fA["b"] + t * fA["b_se"]],
                       diff_bA_minus_bM=fA["b"] - fM["b"],
                       diff_se=math.sqrt(fA["b_se"] ** 2 + fM["b_se"] ** 2))
# 표 3 지수 반올림(0.0005)이 C_Muon=4.04에서 비율에 미치는 폭
rr = []
for dbM in (-0.0005, 0.0005):
    for dbA in (-0.0005, 0.0005):
        r, _ = ratio_at_muon_C(2.506, 0.052 + dbM, 2.608, 0.054 + dbA, 4.037)
        rr.append(float(r))
out["R4_table3_rounding_ratio_range_at_C4.04"] = [min(rr), max(rr)]

# R5
r5 = {}
for E in [0.0, 0.5, 1.0, 1.5, 1.8, 2.0]:
    f1, f2 = fit(M, E), fit(A, E)
    # 같은 손실: (L-E) 비교
    CM = M[4, 0]; L = f1["a"] * CM ** (-f1["b"]) + E
    CA = ((L - E) / f2["a"]) ** (-1 / f2["b"])
    # 큰 FLOPs(100)에서
    L100 = f1["a"] * 100 ** (-f1["b"]) + E
    CA100 = ((L100 - E) / f2["a"]) ** (-1 / f2["b"])
    r5[f"E={E}"] = dict(bM=round(f1["b"], 4), bA=round(f2["b"], 4), rss_M=f1["rss"], rss_A=f2["rss"],
                        ratio_at_C_4p04=round(CM / CA, 3), ratio_at_C_100=round(100 / CA100, 3))
out["R5_irreducible_loss_scan"] = r5

# R6 표 2와 FLOPs
t2 = [(399e6, 12, 1536, 8.92e9), (545e6, 14, 1792, 14.04e9), (822e6, 16, 2048, 20.76e9), (1.1e9, 18, 2304, 28.54e9), (1.5e9, 20, 2560, 38.91e9)]
PFD = 1e15 * 86400
rows = []
for (N, L, H, D), c in zip(t2, M[:, 0]):
    N_from_C = c * PFD / (6 * D)
    rows.append(dict(table2_N=N, layers=L, hidden=H, tokens=D, tokens_per_N=round(D / N, 2),
                     C_digitized_PFLOPsday=round(float(c), 3), C_6ND_table2=round(6 * N * D / PFD, 3),
                     N_implied_by_C=round(N_from_C / 1e6, 1), N_12Lh2=round(12 * L * H * H / 1e6, 1)))
out["R6_table2_vs_fig"] = rows
# 표 9
cN, aN, cD, aD, ce, ae, cb, ab = 0.0483359, 0.5112684, 3.4480927, 0.4887316, 0.0127339, -0.0574752, 0.0065202, 0.4137915
out["R6_table9"] = dict(exponent_sum=aN + aD, coef_product_6ND=6 * cN * cD)
chk = []
for (N, L, H, D), r_ in zip(t2, rows):
    C = 6 * N * D
    chk.append(dict(table2_N=N, table2_D=D, N_pred=cN * C ** aN, D_pred=cD * C ** aD, lr_pred=ce * C ** ae, batch_pred_tokens=cb * C ** ab))
out["R6_table9_pred_vs_table2"] = chk
# 표 2 LR/배치
lr_t2 = [9.503e-4, 9.143e-4, 8.825e-4, 8.561e-4, 8.305e-4]; bs_t2 = [96, 128, 160, 192, 256]
for c, l, b in zip(chk, lr_t2, bs_t2):
    c["lr_table2"] = l; c["batch_table2_examples8K"] = b; c["batch_pred_examples8K"] = c["batch_pred_tokens"] / 8192
out["R6_table9_pred_vs_table2"] = chk
(ROOT / "analysis" / "scaling_refit_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
