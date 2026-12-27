"""mixture_checks_results.json으로 우리 그래프를 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다(arXiv 비독점 배포 라이선스).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "mixture_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def rho(r, r1):
    return r1 * (1 - np.exp(-(r - 1) / r1))


# ---- 그림 1: 반복 토큰의 평균 가치와 r* 상한
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
r = np.linspace(1, 40, 400)
for r1, c in ((5, GREY), (10, ORANGE), (15.39, BLUE), (30, GREEN)):
    ax[0].plot(r, (1 + rho(r, r1)) / r, color=c, label=f"r1 = {r1:g}")
ax[0].axvspan(15, 20, color="#fde9c9", alpha=0.6, lw=0)
ax[0].text(15.3, 0.93, "논문의 최적\n반복 15-20", fontsize=8, va="top")
ax[0].set_xlabel("반복 횟수 r (목표 데이터를 지나간 횟수)")
ax[0].set_ylabel("목표 토큰 한 개의 평균 가치 (1+ρ(r))/r")
ax[0].set_title("식 5.1: 반복 토큰의 평균 가치", fontsize=10)
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.25)
taus = np.array([1.5, 2, 3, 5, 10, 30])
for r1, c in ((5, GREY), (10, ORANGE), (15.39, BLUE), (30, GREEN)):
    ax[1].plot(taus, 1 + r1 * np.log(taus), "o-", color=c, label=f"r1 = {r1:g}")
ax[1].axhspan(15, 20, color="#fde9c9", alpha=0.6, lw=0)
ax[1].set_xscale("log")
ax[1].set_xlabel("τ (목표 토큰 대 일반 토큰의 상대 가치)")
ax[1].set_ylabel("r* 상한 = 1 + r1·ln τ")
ax[1].set_title("1차 조건에서 나오는 최적 반복의 상한", fontsize=10)
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "own_value_cap.png", dpi=150)
plt.close(fig)

# ---- 그림 2: 그림 9 읽은 값에 맞춘 예시 모수에서 r*(D)
ill = R["s4_illustrative_fits_to_fig9_reads"]["top6"][:3]
reads = R["s4_illustrative_fits_to_fig9_reads"]["reads"]
Dt = 1e9


def rstar(D, alv, a0, r1, tau, g):
    A = a0 * (1e9) ** alv
    rg = np.linspace(1, min(D / Dt, 300), 6000)
    h = rg * Dt / D
    rr = h * D / Dt
    de = (1 - h) * D + tau * Dt * (1 + rho(rr, r1))
    L = A * de ** (-alv) + g * h
    return rg[np.argmin(L)]


Ds = np.geomspace(2e9, 6e11, 40)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
cols = (BLUE, ORANGE, GREEN)
for f, c in zip(ill, cols):
    ys = [rstar(D, f["alpha"], f["a0"], f["r1"], f["tau"], f["gamma"]) for D in Ds]
    ax.plot(Ds / 1e9, ys, color=c, label=f"r1={f['r1']}, τ={f['tau']}, γ={f['gamma']}, α={f['alpha']} (상한 {f['cap']:.0f})")
ax.plot([d for d, _ in reads], [v for _, v in reads], "kD", label="그림 9 파선에서 읽은 값(±0.5)")
ax.axvline(20, color=GREY, ls=":")
ax.text(21, 1.5, "논문 그림 9의\n오른쪽 끝(20B)", fontsize=8, color=GREY)
ax.set_xscale("log")
ax.set_xlabel("총 학습 토큰 D (B)")
ax.set_ylabel("식 5.3 L_fix가 예측하는 최적 r*")
ax.set_title("목표 풀 1B: 읽은 4점에 맞춘 예시 모수의 외삽", fontsize=10)
ax.legend(fontsize=7)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "own_rstar_extrap.png", dpi=150)
plt.close(fig)

# ---- 그림 3: 낭비 토큰 비율을 필요한 토큰 배수로
rows = [("L_fix 중앙", 26), ("L_fix 평균", 34), ("L_fix p90", 76), ("Rep-agn. 중앙", 88), ("Util. dec. 중앙", 31), ("L_size 독일어 539M", 58), ("L_size 수학 936M", 24)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
vals = [1 / (1 - w / 100) for _, w in rows]
ax.barh([n for n, _ in rows][::-1], vals[::-1], color=BLUE)
for i, (v, (_, w)) in enumerate(zip(vals[::-1], rows[::-1])):
    ax.text(v + 0.1, i, f"{v:.2f}배 (낭비 {w}%)", va="center", fontsize=8)
ax.axvline(1, color=GREY)
ax.set_xlim(0, 10)
ax.set_xlabel("오라클과 같은 손실에 닿는 데 필요한 토큰 배수 1/(1-낭비)")
ax.set_title("표 2·8: 식이 권한 혼합을 따를 때의 비용", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "own_waste.png", dpi=150)
plt.close(fig)
print("ok")
