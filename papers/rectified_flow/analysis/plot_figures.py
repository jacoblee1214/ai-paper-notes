"""우리가 직접 계산해 그리는 그래프 세 장(논문 그림은 쓰지 않는다). run_checks_results.json과 닫힌 식 흐름을 쓴다."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import FuncFormatter

from minimal_impl import (
    DT, Mix1D, flow, gauss, marginal, quantile_grid, rf_interp, subvp_interp, velocity, vp_interp,
)

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
R = json.loads((HERE / "run_checks_results.json").read_text())

for fam in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False)
        plt.rcParams["font.family"] = fam
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
FMT_G = FuncFormatter(lambda v, _: f"{v:g}")
C = ["#1b6ca8", "#d1495b", "#4a7c59", "#8a6d1f", "#6b4c9a"]

pi0 = gauss(0.0, 1.0)
pi1 = Mix1D([0.5, 0.5], [-1.0, 1.0], [0.1, 0.1])

# 1. 입자 경로: 1-rectified, 2-rectified(직선), VP ODE, sub-VP ODE (모두 닫힌 식 속도장, 분위수 17점)
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.6), sharey=True)
u = (torch.arange(16, dtype=DT) + 0.5) / 16
ts = np.linspace(0, 1, 201)
panels = []
for nm, ip in [("1-rectified flow", rf_interp()), ("VP ODE", vp_interp()), ("sub-VP ODE", subvp_interp())]:
    m0 = marginal(0.0, pi0, pi1, ip)
    P = flow(m0.quantile(u), pi0, pi1, ip, 200)
    panels.append((nm, P.numpy()))
    if nm == "1-rectified flow":
        z0, z1 = P[0].numpy(), P[-1].numpy()
        straight = (1 - ts)[:, None] * z0[None, :] + ts[:, None] * z1[None, :]
        panels.insert(1, ("2-rectified flow (직선)", straight))
for ax, (nm, P) in zip(axes, panels):
    for j in range(P.shape[1]):
        ax.plot(ts, P[:, j], color=C[0] if "rectified" in nm else C[1], lw=1.0)
    ax.set_title(nm, fontsize=10); ax.set_xlabel("t"); ax.grid(alpha=.3)
axes[0].set_ylabel("z_t")
fig.suptitle("닫힌 식 속도장의 입자 경로 ($\\pi_0$=N(0,1), $\\pi_1$=두 봉우리 ±1, 폭 0.1; 분위수 16점)", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "own_paths.png", dpi=150); plt.close(fig)

# 2. 오일러 N스텝의 W2 (정확한 1차원 분위수 결합으로 계산)
fig, ax = plt.subplots(figsize=(7.0, 4.4))
E4 = R["E4_interpolation_curves"]
series = [("1-rectified flow", E4["interps"]["RF"]["euler_w2"], C[0], "o"), ("2-rectified flow", E4["RF2"]["euler_w2"], C[2], "s"),
          ("VP ODE", E4["interps"]["VP"]["euler_w2"], C[1], "^"), ("sub-VP ODE", E4["interps"]["subVP"]["euler_w2"], C[3], "v"),
          ("VP (α=t, 상수 속도)", E4["interps"]["VP_const_speed"]["euler_w2"], C[4], "x")]
for nm, d, c, m in series:
    Ns = sorted(int(k) for k in d)
    if nm == "2-rectified flow":
        continue  # 모든 N에서 4e-9 이하라 축 밖. 아래 주석으로 표시
    ax.plot(Ns, [d[str(n)] for n in Ns], color=c, marker=m, ms=5, label=nm)
ax.set_xscale("log"); ax.set_yscale("log"); ax.xaxis.set_major_formatter(FMT_G); ax.yaxis.set_major_formatter(FMT_G)
ax.set_ylim(2e-3, 3)
ax.text(1.05, 3e-3, "2-rectified flow: 모든 N에서 W2 < 4e-9 (격자 오차 수준, 축 밖)", fontsize=8, color=C[2])
ax.set_xlabel("오일러 스텝 수 N"); ax.set_ylabel("$\\pi_1$과의 2-Wasserstein 거리 W2")
ax.set_title("오일러 N스텝 표본의 W2 (닫힌 식 속도장, 두 봉우리 토이)", fontsize=10.5)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_euler_w2.png", dpi=150); plt.close(fig)

# 3. 다차원 가우시안 reflow: 비용 대 W2 최적
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=False)
for ax, key, ttl in [(axes[0], "2D_noncommuting", "공분산이 가환이 아닌 경우 (2차원)"), (axes[1], "2D_commuting", "공분산이 가환인 경우 (2차원)")]:
    d = R["E5_gaussian_reflow"][key]
    ks = [0] + [r["k"] for r in d["rows"]]
    cost = [d["E_cost_indep"]] + [r["cost_Zk"] for r in d["rows"]]
    ax.plot(ks, cost, color=C[0], marker="o", label="E|Z1-Z0|² (k회 reflow 뒤)")
    ax.axhline(d["W2_sq"], color=C[1], ls="--", label="W2² (최적 운송, 닫힌 식)")
    ax.set_xticks(ks); ax.set_xlabel("reflow 횟수 k"); ax.set_title(ttl, fontsize=10); ax.grid(alpha=.3)
    ax.set_ylim(0, d["E_cost_indep"] * 1.08)
axes[0].set_ylabel("이차 운송 비용"); axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("가우시안 결합의 reflow: 한 번에 고정점, 비가환이면 최적이 아님", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "own_gaussian_reflow.png", dpi=150); plt.close(fig)
print("saved", sorted(p.name for p in FIG.iterdir()))
