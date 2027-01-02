"""run_checks_results.json으로 우리가 직접 그리는 그래프 세 장(논문 그림은 쓰지 않는다)."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import FuncFormatter

from minimal_impl import T, lognormal_cdf, vp_sigma_train_cdf, ve_sigma_train_cdf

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
FMT_E = FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
C = ["#1b6ca8", "#d1495b", "#4a7c59", "#8a6d1f", "#6b4c9a"]

# 1. NFE별 전역 오차 (토이 A, 기준 해 대비 RMSE)
tab = R["E3_samplers"]["error_vs_nfe"]["toyA"]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
styles = [("EDM rho=7 heun", C[0], "-", "o"), ("EDM rho=7 euler", C[0], "--", "o"), ("VP heun", C[2], "-", "s"),
          ("VP euler", C[2], "--", "s"), ("VE heun", C[1], "-", "^"), ("VE euler", C[1], "--", "^")]
for k, c, ls, m in styles:
    ax.plot(tab[k]["nfe"], tab[k]["rmse"], color=c, ls=ls, marker=m, ms=4, label=k.replace("heun", "헌").replace("euler", "오일러").replace("rho", "ρ"))
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.yaxis.set_major_formatter(FMT_E); ax.xaxis.set_major_formatter(FMT_G); ax.set_xlabel("NFE (D 호출 수)"); ax.set_ylabel("기준 해 대비 RMSE")
ax.set_title("결정적 샘플러의 전역 오차 (닫힌 식 D, 1차원 두 봉우리, 직접 계산)")
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "own_nfe_error.png", dpi=150); plt.close(fig)

# 2. 국소 절단 오차 대 sigma (헌, N=64, rho 스윕)
fig, ax = plt.subplots(figsize=(7.4, 4.6))
d = R["E4_local_truncation"]["toyA"]
for (rho, v), c in zip(d.items(), [C[3], C[4], C[1], C[2], C[0], "#555555"]):
    ax.plot(v["curve"]["sigma"], [max(e, 1e-12) for e in v["curve"]["heun"]], color=c, label=f"ρ={rho}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-9, 1)
ax.xaxis.set_major_formatter(FMT_G); ax.yaxis.set_major_formatter(FMT_E); ax.set_xlabel("스텝 끝 σ"); ax.set_ylabel("국소 절단 오차 RMSE (헌, N=64)")
ax.set_title("부록 D.1 재현 시도: ρ별 국소 오차 (토이, 직접 계산)")
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_lte_rho.png", dpi=150); plt.close(fig)

# 3. 손실 여유와 학습 잡음 분포
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
grid = torch.exp(torch.linspace(math.log(1e-3), math.log(1e2), 400, dtype=torch.float64))
dens = {}
for nm, cdf, col in (("EDM 로그정규", lognormal_cdf, C[0]), ("VP 균등 t", vp_sigma_train_cdf, C[2]), ("VE 로그균등", ve_sigma_train_cdf, C[1])):
    c = cdf(grid)
    dens[nm] = (col, (c[1:] - c[:-1]) / (torch.log(grid[1:]) - torch.log(grid[:-1])))
mid = torch.sqrt(grid[1:] * grid[:-1])
for ax, name in zip(axs, ("A", "B")):
    e = R["E2_loss_headroom"][name]
    ax.plot(e["curve"]["sigma"], e["curve"]["headroom"], color="black", lw=2, label="손실 여유 1 - λ·MMSE")
    for nm, (col, rho) in dens.items():
        ax.plot(mid, rho, color=col, ls="--", label=f"{nm}: σ 학습 밀도(ln σ당)")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FMT_G); ax.set_xlabel("σ"); ax.set_title(f"토이 {name} (σdata={e['sigma_data']:.3f})")
    ax.grid(alpha=.3); ax.set_ylim(0, 1.05)
axs[0].legend(fontsize=7.5, loc="upper right")
fig.suptitle("최적 잡음 제거기의 손실 여유가 있는 σ와 학습 잡음 분포 (직접 계산)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_loss_headroom.png", dpi=150); plt.close(fig)
print("saved 3 figures")
