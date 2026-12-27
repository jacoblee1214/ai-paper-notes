"""run_checks_results.json -> figures/own_bias_variance.png, own_future_weight.png (우리가 그린 그래프). 실행: analysis/ 안에서 python3 plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
R = json.loads((here / "run_checks_results.json").read_text())
fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)

C = {"exact": "#2a6f97", "n05": "#e07a1f", "n20": "#9b2d5e"}
labels = {"seed1_exact_V": ("V exact", C["exact"]), "seed1_noisy_V_0.5": ("V error 0.5", C["n05"]),
          "seed1_noisy_V_2.0": ("V error 2.0", C["n20"])}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)
for key, (lab, col) in labels.items():
    rows = R[key]["rows"]
    lam = [r["lambda"] for r in rows]
    ax[0].plot(lam, [r["bias_norm"] for r in rows], "o-", color=col, label=lab)
    ax[1].plot(lam, [r["total_var"] for r in rows], "o-", color=col, label=lab)
ax[0].set(xlabel="lambda", ylabel="bias  ||E[g_hat] - g^gamma||", title="Bias (exact enumeration)")
ax[1].set(xlabel="lambda", ylabel="total variance  tr Cov[g_hat]", title="Variance", yscale="log")
for a in ax:
    a.grid(alpha=0.3)
    a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False)
fig.suptitle(f"GAE on a depth-3 binary tree, gamma = {R['gamma']} (8 trajectories enumerated, no sampling)", fontsize=10)
fig.savefig(fig_dir / "own_bias_variance.png", dpi=150)
plt.close(fig)

lam = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
for g, col in ((0.99, "#2a6f97"), (0.995, "#e07a1f"), (0.9, "#6b8f3a")):
    ax.plot(lam, g * (1 - lam) / (1 - g * lam), color=col, label=f"gamma = {g}")
ax.axvspan(0.96, 0.99, color="0.9", zorder=0)
ax.text(0.975, 0.05, "paper's biped\nbest lambda", ha="center", fontsize=8)
ax.set(xlabel="lambda", ylabel="gamma(1-lambda)/(1-gamma*lambda)",
       title="Weight on future V errors (deterministic chain)")
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.savefig(fig_dir / "own_future_weight.png", dpi=150)
