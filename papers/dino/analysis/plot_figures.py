"""우리가 계산한 값으로 그래프 두 장을 그린다(논문 그림은 쓰지 않음). 실행: python3 plot_figures.py"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from minimal_impl import DTYPE, entropy, teacher_probs, update_center

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
res = json.loads((HERE / "results.json").read_text())

# 그림 1: 센터링 x 샤프닝 2x2 (엔트로피와 목표 다양성)
tab = res["A_2x2"]["table"]["0.05"]
names = [("neither(c=0,tau=1)", "neither"), ("center_only(c=mean,tau=1)", "center only"),
         ("sharpen_only(c=0,tau=0.04)", "sharpen only"), ("both(c=mean,tau=0.04)", "both")]
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
hs = [tab[k]["h"] for k, _ in names]
js = [tab[k]["jsd"] for k, _ in names]
cols = ["#9aa0a6", "#4c78a8", "#e45756", "#54a24b"]
ax[0].bar([n for _, n in names], hs, color=cols)
ax[0].axhline(math.log(64), ls="--", c="k", lw=1)
ax[0].text(0.02, math.log(64) + 0.08, "log K = 4.16", fontsize=8)
ax[0].set_ylabel("teacher entropy h (nat)")
ax[1].bar([n for _, n in names], js, color=cols)
ax[1].set_ylabel("diversity of per-sample targets (nat)")
for a in ax:
    a.tick_params(axis="x", labelsize=8, rotation=20)
fig.suptitle("fixed logits (K=64, B=32, sample spread 0.05), one step", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_center_sharpen_2x2.png", dpi=150)

# 그림 2: 센터 EMA 모멘텀별 교사 엔트로피 (고정 로짓, 센터를 0에서 시작)
K, B = 64, 32
g0 = torch.Generator().manual_seed(0)
noise = torch.randn(B, K, generator=g0, dtype=DTYPE)
mu = (torch.rand(K, generator=g0, dtype=DTYPE) - 0.5) * 0.2
mu[0] = 0.9
g = mu + 0.05 * noise
fig, ax = plt.subplots(figsize=(5.4, 3.2))
for m, col in ((0.9, "#4c78a8"), (0.99, "#f58518"), (0.999, "#e45756")):
    c = torch.zeros(1, K, dtype=DTYPE)
    xs, ys = [], []
    for step in range(1, 4001):
        c = update_center(c, g, m)
        if step % 10 == 0 or step < 10:
            xs.append(step)
            ys.append(entropy(teacher_probs(g, c, 0.04)).mean().item())
    ax.plot(xs, ys, label=f"m = {m}", c=col)
ax.set_xscale("log")
ax.set_xlabel("center updates (fixed teacher logits)")
ax.set_ylabel("teacher entropy (nat)")
ax.axhline(entropy(teacher_probs(g, g.mean(0, keepdim=True), 0.04)).mean().item(), ls=":", c="k", lw=1)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_center_lag.png", dpi=150)
print("saved")
