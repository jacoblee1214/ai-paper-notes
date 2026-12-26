"""식 (5) FLOPs 감소율 그래프(우리가 그린 차트). 실행: python3 fastv/analysis/plot_eq5.py (matplotlib 필요)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d, m, T, N_IMG = 4096, 11008, 32, 576


def lf(n):
    return 4 * n * d * d + 2 * n * n * d + 2 * n * d * m


def reduction(n, K, R):
    nh = n - R * N_IMG
    return 100 * (1 - (K * lf(n) + (T - K) * lf(nh)) / (T * lf(n)))


R = np.linspace(0, 0.95, 96)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for K in (0, 2, 5, 10, 20):
    ax[0].plot(100 * R, [reduction(611, K, r) for r in R], label=f"K={K}")
ax[0].set(xlabel="R: % of image tokens dropped", ylabel="theoretical FLOPs reduction (%)",
          title="Eq. (5), 7B dims, n = 576 + 35")
ax[0].legend(fontsize=8)
for extra, ls in ((0, "-"), (135, "--"), (285, ":")):
    ax[1].plot(100 * R, [reduction(611 + extra, 2, r) for r in R], ls, label=f"+{extra} text tokens")
ax[1].set(xlabel="R: % of image tokens dropped", title="K=2: dependence on prompt length")
ax[1].legend(fontsize=8)
for a in ax:
    a.grid(alpha=.3)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "eq5_flops_reduction.png"
fig.savefig(out, dpi=130)
print(out)
