"""재계산 결과로 그래프 네 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것).

  own_loss_shape.png : 식 6(논문)과 loss.py(코드)의 lv 대 손실 곡선
  own_ctm_deficit.png: 표 9 FID(로그)와 CTM-gamma 샘플러의 잡음 크기 부족 비율
  own_time_proposal.png: 부록 A.2 시간 제안 분포 네 가지(r, t의 밀도)와 표 5 FID
  own_noise_band.png : 인쇄된 표의 상대 개선율과 시드 잡음(CoV 1%, 2%) 가정 구간

먼저 python3 -I analysis/dmf_recompute.py 로 dmf_recompute_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy, scipy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.special import logit, ndtr

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "dmf_recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.6)
    ax.set_axisbelow(True)


# 1 손실 곡선
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
lv = np.linspace(-8, 4, 400)
for ax, m in zip(axes, (0.1, 1.0)):
    paper = np.log(np.exp(-lv) * m + 1) + lv / 2
    code = np.log(np.exp(-lv) * m + 0.01) + lv
    ax.plot(lv, paper, color=BLUE, lw=2, label="식 6: log(e^-ϕ m + 1) + ϕ/2")
    ax.plot(lv, code, color=ORANGE, lw=2, label="loss.py: log(e^-lv m + 0.01) + lv")
    ax.axvline(np.log(m), color=BLUE, ls=":", lw=1)
    ax.axhline(np.log(m), color=ORANGE, ls=":", lw=1)
    ax.set_title(f"평균 제곱 오차 m = {m}")
    ax.set_xlabel("ϕ (lv)")
    clean(ax)
axes[0].set_ylabel("손실 값")
axes[0].legend(fontsize=7.5, frameon=False, loc="upper center")
fig.suptitle("논문 식은 ϕ=log m에 최소점, 코드 식은 lv가 작을수록 단조 감소", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_loss_shape.png", dpi=170)
plt.close(fig)

# 2 CTM-gamma
rows = R["S6_samplers"]["table9_fid_vs_noise_deficit"]
g = np.array([r["gamma"] for r in rows])
fid = np.array([r["fid"] for r in rows])
dp = np.array([r["deficit_paper_pct"] for r in rows])
dc = np.array([r["deficit_code_pct"] for r in rows])
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.semilogy(g, fid, "o-", color=RED, lw=1.8, label="표 9 FID (NFE 4, 왼쪽 축)")
ax.set_xlabel("γ")
ax.set_ylabel("FID")
clean(ax)
ax2 = ax.twinx()
ax2.plot(g, dp, "s--", color=BLUE, ms=4, label="잡음 크기 부족 %, 부록 C 식 (오른쪽 축)")
ax2.plot(g, dc, "^:", color=GREEN, ms=4, label="잡음 크기 부족 %, 코드 ctm_sampler")
ax2.set_ylabel("목표 σ 대비 잡음 부족 (%)")
ax2.spines["top"].set_visible(False)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="lower center")
ax.set_title("γ=0.5에서 FID가 가장 나쁘고, 부족 비율의 최대점과 같은 위치", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "own_ctm_deficit.png", dpi=170)
plt.close(fig)

# 3 시간 제안 분포
def ln_pdf(z, mu):
    return np.exp(-0.5 * (logit(z) - mu) ** 2) / np.sqrt(2 * np.pi) / (z * (1 - z))


def ln_cdf(z, mu):
    return ndtr(logit(z) - mu)


z = np.linspace(0.002, 0.998, 1500)
fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
for ax, (m1, m2) in zip(axes, [(-0.4, -0.4), (0.4, -0.4), (0.4, -0.8), (0.4, -1.2)]):
    fmax = ln_pdf(z, m1) * ln_cdf(z, m2) + ln_pdf(z, m2) * ln_cdf(z, m1)
    fmin = ln_pdf(z, m1) * (1 - ln_cdf(z, m2)) + ln_pdf(z, m2) * (1 - ln_cdf(z, m1))
    ax.plot(z, fmax, color=RED, lw=1.8, label="t = max")
    ax.plot(z, fmin, color=BLUE, lw=1.8, label="r = min")
    k = f"({m1},{m2})"
    fidv = R["S5_time_proposal"]["table5_fid_1step"][k]
    gap = R["S5_time_proposal"][k]["E_t_minus_r"]
    ax.set_title(f"(mu1,mu2)={k[1:-1]}\nFID {fidv}, E[t-r]={gap}", fontsize=8.5)
    ax.set_xlabel("시간")
    clean(ax)
axes[0].set_ylabel("밀도")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "own_time_proposal.png", dpi=170)
plt.close(fig)

# 4 잡음 구간
T = R["S2_tables"]
items = []
for key, label in [("table2", ""), ("table1_nomg", ""), ("table1_other", ""), ("table5", ""), ("tables34", "")]:
    for r in T[key]:
        items.append(r)
sel = [
    "T2 B/2 1-NFE: MF 240ep vs DMF 200ep", "T2 B/2 1-NFE: MF 240ep vs DMF 240ep", "T2 XL/2 1-NFE: MF 240ep vs DMF 240ep", "T2 XL/2 2-NFE: MF 240ep vs DMF 240ep",
    "T1 1-step MF-L/2 vs DMF d=18", "T1 1-step MG+REPA: MF vs DMF d=18", "T1 2-step MG+REPA: MF vs DMF d=18",
    "T5 (-0.4,-0.4) vs (0.4,-1.2)", "T4 4-NFE DMF-XL/2+ 1.68 vs AYF-S* 1.70 (280M)", "T3 4-NFE DMF 1.51 vs SiT-XL/2+REPA 1.37 (434 NFE)",
]
by = {r["name"]: r for r in items}
rows = [by[s] for s in sel]
short = ["표2 B/2 1-NFE (200 대 240ep)", "표2 B/2 1-NFE (240ep)", "표2 XL/2 1-NFE", "표2 XL/2 2-NFE", "표1 1-step 기본", "표1 1-step MG+REPA", "표1 2-step MG+REPA",
         "표5 제안 분포 전체", "표4 4-NFE 대 AYF-S", "표3 4-NFE 대 SiT-REPA(434)"]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
y = np.arange(len(rows))[::-1]
gain = np.array([r["rel_gain_pct"] for r in rows])
for yi, r in zip(y, rows):
    s = r["base"], r["dmf"]
    band2 = 1.96 * 0.02 * np.sqrt(s[0] ** 2 + s[1] ** 2) / s[0] * 100
    band1 = 1.96 * 0.01 * np.sqrt(s[0] ** 2 + s[1] ** 2) / s[0] * 100
    ax.barh(yi, 2 * band2, left=-band2, height=0.55, color="#e9d9c8", zorder=1)
    ax.barh(yi, 2 * band1, left=-band1, height=0.55, color="#d9b48f", zorder=2)
ax.scatter(gain, y, color=RED, zorder=3, s=26)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks(y)
ax.set_yticklabels(short, fontsize=8)
ax.set_xlabel("상대 개선율 % (비교 대상 FID 기준, 음수는 DMF가 나쁨)  /  띠: 시드 CoV 1%(진), 2%(연) 가정의 95% 구간")
ax.xaxis.label.set_size(8)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_noise_band.png", dpi=170)
plt.close(fig)
print("figures ok")
