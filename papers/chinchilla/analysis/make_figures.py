"""우리가 그린 그래프(논문 그림이 아님). minimal_impl_results.json과 minimal_impl.py의 표 값을 읽어 report/figures/own_refits.png를 만든다.
실행: python3 analysis/make_figures.py   (matplotlib)"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "report", "figures")
os.makedirs(out, exist_ok=True)
R = json.load(open(os.path.join(here, "minimal_impl_results.json")))
BLUE, ORANGE, GRAY, RED = "#1f6fb5", "#d9730d", "#555555", "#b3261e"

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

# (a) a = beta/(alpha+beta)의 추정치: 설정에 따라
S, B = R["sens"], R["boot"]
rows = [
    ("Table 2 (paper): 0.46 (0.454-0.455)", 0.46, (0.454, 0.455), GRAY),
    ("our refit of mean-Huber, default tol", S["mean_default_tol"]["a"], None, RED),
    ("paper unrounded coefs (alpha, beta)", mi.exponent_a(mi.PAPER_UNROUNDED["alpha"], mi.PAPER_UNROUNDED["beta"]), None, GRAY),
    ("sum-Huber, delta=1e-3, converged", S["base_tight"]["a"], tuple(B["epoch_style"]["a_10_90"]), BLUE),
    ("delta=1e-1 (near squared log loss)", S["delta_0.1_tight"]["a"], None, BLUE),
    ("raw loss instead of log", S["raw_loss_target_tight"]["a"], None, BLUE),
    ("C >= 1e19 only (n=192)", S["C_ge_1e+19"]["a"], None, ORANGE),
    ("C >= 1e20 only (n=104)", S["C_ge_1e+20"]["a"], None, ORANGE),
    ("with the 5 outliers (n=245)", R["fit"]["grid_sum_245"]["a"], None, ORANGE),
]
for i, (lab, v, ci, c) in enumerate(rows[::-1]):
    ax[0].plot(v, i, "o", color=c, ms=7)
    if ci:
        ax[0].plot(ci, [i, i], "-", color=c, lw=3, alpha=0.5)
    ax[0].text(0.665, i, lab, va="center", fontsize=7.5)
ax[0].axvline(0.5, color="k", lw=0.6, ls=":")
ax[0].set_xlim(0.36, 0.95); ax[0].set_yticks([]); ax[0].set_xlabel("a = beta/(alpha+beta)  (N_opt ~ C^a)")
ax[0].set_title("(a) Approach 3 exponent a by fitting choice\n(240 pts unless noted; bar = bootstrap 10-90%)", fontsize=9)

# (b) 토큰/파라미터 비
C = np.geomspace(1e19, 1e27, 100)
for name, c, col, ls in (("Approach 3, paper unrounded", mi.PAPER_UNROUNDED, GRAY, "-"), ("our refit (240 pts)", R["fit"]["grid_sum_240"], BLUE, "-"), ("Besiroglu 2024 refit", mi.BESIROGLU, ORANGE, "--")):
    ax[1].plot(C, mi.tokens_per_param(C, c), ls, color=col, lw=2, label=name)
F1 = mi.TABLE3_FLOPS; F2 = mi.TABLEA3_2_FLOPS
ax[1].plot(F1, mi.TABLE3_TOKENS / mi.TABLE_N, "s", color=RED, ms=5, label="Approach 1 (Table 3)")
ax[1].plot(F2, mi.TABLEA3_2_TOKENS / mi.TABLE_N, "^", color="#2a8a5b", ms=5, label="Approach 2 (Table A3)")
ax[1].axhline(20, color="k", lw=0.6, ls=":")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("training FLOPs C"); ax[1].set_ylabel("optimal tokens / parameter")
ax[1].set_title("(b) tokens per parameter vs compute", fontsize=9); ax[1].legend(fontsize=7)

# (c) 임베딩 정의 장난감
T = R["toy"]["paper_unrounded"]["local_N_E_vs_C_E"]
xs = [float(k) for k in T]; ys = list(T.values())
ax[2].plot(xs, ys, "o-", color=BLUE, label="local slope of N_E vs C_E (alpha, beta unrounded)")
T2 = R["toy"]["besiroglu"]["local_N_E_vs_C_E"]
ax[2].plot([float(k) for k in T2], list(T2.values()), "o--", color=ORANGE, label="same, Besiroglu coefficients")
ax[2].axhline(0.73, color=GRAY, ls=":", lw=1); ax[2].text(1.5e3, 0.735, "Kaplan 0.73", fontsize=7)
ax[2].axhline(0.4565, color=GRAY, ls=":", lw=1)
ax[2].set_xscale("log"); ax[2].set_xlabel("non-embedding params N_E"); ax[2].set_ylabel("local exponent of N_E vs C_E")
ax[2].set_title("(c) toy: Kaplan-style reading of a Chinchilla-true law", fontsize=9); ax[2].legend(fontsize=7)
for a in ax:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(out, "own_refits.png"), dpi=130)
print("saved")
