"""직접 그린 그래프 3개를 report/figures/에 쓴다. 입력은 analysis/collapse_checks_results.json, fig3a_sigma_c_scan_results.json.

실행: 논문 폴더에서 python3 analysis/make_figures.py   (수 초)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(HERE, "collapse_checks_results.json")))
S = json.load(open(os.path.join(HERE, "fig3a_sigma_c_scan_results.json")))
fam = "DejaVu Sans"
for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        fam = name
        break
plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
C = {"blue": "#1f5fae", "red": "#b5402a", "gold": "#8c6d1f", "grey": "#55544f", "green": "#2f7d4f"}

# 1. 수축 상수 rho(w)와 합격률, 한 단계 이득 인자 rho^2
B = R["B_rho"]
w = [b["w"] for b in B]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
ax[0].plot(w, [b["rho_halfwidth_formula"] for b in B], "o-", color=C["blue"], label=r"수축 상수 $\rho$")
ax[0].plot(w, [b["accept_rate_at_center"] for b in B], "s--", color=C["gold"], label="합격률(구간 중심)")
ax[0].set_xlabel(r"검증기 반폭 $w=(r+\sigma_c)/\sigma$")
ax[0].set_ylabel("값")
ax[0].legend(frameon=False)
ax[0].set_title(r"좁은 검증기는 $\rho$가 작지만 합격률도 낮다", fontsize=10)
ax[1].semilogy(w, [b["rho_halfwidth_formula"] ** 2 for b in B], "o-", color=C["red"], label=r"한 단계 이득 인자 $\rho^2$ (n1→∞, 편향 0)")
ax[1].semilogy(w, [b["plateau_const"] for b in B], "s--", color=C["grey"], label=r"고정 n 고원 상수 $\rho/(1-\rho^2)$ (×1/n)")
ax[1].set_xlabel(r"검증기 반폭 $w$")
ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("고원 오차는 n에 반비례하고 w에 따라 커진다", fontsize=10)
for a in ax:
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")) if a is ax[1] else None
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_rho.png"), dpi=170)
plt.close(fig)

# 2. 반복 궤적: n=100 고정, w=1, 편향 delta별 오차, 식 7 상계, 비필터 랜덤워크
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
ks = list(range(0, 11))
cols = {0.0: C["green"], 0.05: C["blue"], 0.1: C["gold"], 0.2: C["red"]}
for d, c in cols.items():
    m = R["C_iterative"][f"n_const_100|w=1.0|delta={d}"]["mse_all"][:11]
    ax[0].semilogy(ks, m, "o-", ms=3, color=c, label=fr"$\delta$={d}")
ax[0].axhline(0.01, color=C["grey"], ls=":", label=r"실데이터 $1/n_0$")
ax[0].set_xlabel("라운드 k (n_k = 100 고정, w=1)")
ax[0].set_ylabel(r"방향당 MSE (σ=1)")
ax[0].set_title("1라운드에 이득, 약 5라운드에 고원 (δ>0이면 되돌림)", fontsize=10)
ax[0].legend(frameon=False, fontsize=8)
# 오른쪽: 장기 오차 대 편향
ds = [0.0, 0.05, 0.1, 0.2, 0.5]
fin = [R["C_iterative"][f"n_linear_100_5500|w=1.0|delta={d}"]["mse_final"] for d in ds]
ax[1].loglog([max(d, 0.01) for d in ds], fin, "o-", color=C["blue"], label=r"60라운드 후 MSE (n: 100→5500)")
xx = np.linspace(0.01, 0.5, 50)
ax[1].loglog(xx, xx**2, "--", color=C["red"], label=r"$\delta^2$ (장기 한계)")
ax[1].axhline(0.01, color=C["grey"], ls=":", label=r"실데이터 $1/n_0$")
ax[1].set_xlabel(r"검증기 편향 $\delta$ (δ=0은 0.01 위치에 표시)")
ax[1].set_title(r"장기 개선 조건: $\delta<1/\sqrt{n_0}=0.1$", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
for a in ax:
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_iter.png"), dpi=170)
plt.close(fig)

# 3. 한 단계 손익분기 편향: 이론 대 논문 그림 3a에서 읽은 값
fig, ax = plt.subplots(figsize=(5.8, 3.6))
Rs = [0.1, 0.2, 0.3, 0.4, 0.5]
for key, c in (("sigma_c=0.000|n1_retained_800", C["blue"]), ("sigma_c=0.798|n1_retained_800", C["gold"])):
    be = R["E_one_step_landscape"][key]["breakeven_Delta"]
    ax.plot(Rs, be, "o-", color=c, label="우리 계산 " + key.split("|")[0].replace("sigma_c", r"$\sigma_c$"))
row = [o for o in S if o.get("sigma_c") == 1.4][0]
ax.plot([0.1, 0.5], [row["be_r01"], row["be_r05"]], "s--", color=C["green"], label=r"우리 계산 $\sigma_c$=1.4 (양 끝점)")
ax.axhline(np.sqrt(8 / 100), color=C["grey"], ls=":", label=r"$\sqrt{p/n_0}=0.283$ (r→0 극한)")
ax.axhspan(0.30, 0.34, color=C["red"], alpha=0.18, label="논문 그림 3a에서 읽은 영 등고선 (약 0.32)")
ax.set_xlabel("검증기 반지름 r")
ax.set_ylabel(r"손익분기 편향 $\Delta$")
ax.set_ylim(0.25, 0.7)
ax.legend(frameon=False, fontsize=8)
ax.set_title("p=8, n0=100, n1=800: 이론의 손익분기 편향", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_breakeven.png"), dpi=170)
plt.close(fig)
print("figures ok")
