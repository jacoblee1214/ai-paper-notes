"""Matryoshka 분석의 자체 그림 세 장(논문 그림 아님). report/figures/ 에 저장.

  own_curves.png   : 표 2 토큰 수별 정확도(M3 대 SS), 8개 벤치마크. 막대는 문항 수 기반 95% 구간(독립 이항 상한)
  own_m3_minus_ss.png : 표 2 M3 - SS 차이 40칸과 95% 구간(독립 이항 상한)
  own_prefill.png  : 표 9 사전 채우기 시간 대 시각 토큰 수와 V100 롤라인(계산 한계, 가중치 읽기 한계)

실행: python3 -I analysis/plot_figures.py   (같은 폴더의 recompute.py 를 불러 값을 쓴다)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recompute as rc  # noqa: E402

OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GREY, BLUE, ORANGE = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e"
xs = np.array([1, 9, 36, 144, 576])


def ci(p, n):
    return 196 * np.sqrt(p / 100 * (1 - p / 100) / n)  # 1.96 * SE in percent points


# ---- 그림 1: 곡선
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.0), dpi=200, sharex=True)
for j, (ax, b) in enumerate(zip(axes.ravel(), rc.BENCH2)):
    m3 = np.array(rc.col(rc.T2_M3, j)[::-1])
    ss = np.array(rc.col(rc.T2_SS, j)[::-1])
    n = rc.NQ[b]
    ax.errorbar(xs * 0.97, m3, yerr=[ci(v, n) for v in m3], color=BLUE, marker="o", ms=3.5, lw=1.4, capsize=2, label="M3")
    ax.errorbar(xs * 1.03, ss, yerr=[ci(v, n) for v in ss], color=ORANGE, marker="s", ms=3.2, lw=1.2, ls="--", capsize=2, label="SS(단일 토큰 수 학습)")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(f"{b} (n={n})", fontsize=8.5, color=INK)
    ax.grid(alpha=0.25)
fig.supxlabel("격자당 시각 토큰 수", fontsize=9)
fig.supylabel("정확도", fontsize=9)
axes[0, 0].legend(fontsize=7, frameon=False)
fig.suptitle("표 2: M3와 SS의 토큰 수별 정확도(막대 = 95% 구간, 독립 이항 상한)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "own_curves.png")
plt.close(fig)

# ---- 그림 2: M3 - SS 차이
fig, ax = plt.subplots(figsize=(9.0, 3.8), dpi=200)
cols = ["#7a1f1f", "#c8641e", "#8a8981", "#3a8a5a", BLUE]
for i, sc in enumerate(rc.SC):
    d, e = [], []
    for j, b in enumerate(rc.BENCH2):
        m, s = rc.T2_M3[i][j], rc.T2_SS[i][j]
        d.append(m - s)
        e.append(196 * rc.se_unp(m, s, rc.NQ[b]) / 100)
    xp = np.arange(8) + (i - 2) * 0.13
    ax.errorbar(xp, d, yerr=e, fmt="o", ms=3.5, color=cols[i], capsize=1.5, lw=1, label=f"{sc}")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(8))
ax.set_xticklabels(rc.BENCH2, fontsize=8)
ax.set_ylabel("M3 - SS (점)", fontsize=9)
ax.legend(title="토큰 수", fontsize=7, title_fontsize=7, ncol=5, frameon=False, loc="lower left")
ax.grid(axis="y", alpha=0.25)
ax.set_title("표 2: 같은 토큰 수에서 M3가 SS보다 높은가(막대 = 95% 구간, 독립 이항 상한, 단일 실행)", fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT / "own_m3_minus_ss.png")
plt.close(fig)

# ---- 그림 3: 사전 채우기 시간
v = np.array(sorted(rc.T9))
tms = np.array([rc.T9[k][1] for k in v])
fl = np.array([rc.T9[k][0] for k in v])
tt = np.linspace(1, 620, 400)
comp = 2 * rc.N_LLM * (tt + 30) / 125e12 * 1000
mem = np.full_like(tt, rc.N_LLM * 2 / 900e9 * 1000)
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
ax.plot(tt, np.maximum(comp, mem), color=GREY, lw=1.2, label="롤라인 직접 계산(V100 125 TFLOPS, 900 GB/s)")
ax.plot(tt, comp, color=GREY, lw=0.8, ls=":", label="계산 한계(2NT/125T)")
ax.axhline(mem[0], color=GREY, lw=0.8, ls="--", label="가중치 읽기 한계 15.0 ms")
ax.plot(v, tms, "o-", color=BLUE, lw=1.4, label="표 9 사전 채우기 시간")
for k, t in zip(v, tms):
    if k in (1, 9):
        continue
    ax.annotate(f"{t:g}", (k, t), textcoords="offset points", xytext=(4, 5), fontsize=7)
ax.annotate("1, 9토큰: 17.6, 17.7", (5, 17.6), textcoords="offset points", xytext=(-2, -14), fontsize=7)
ax.set_xlabel("시각 토큰 수(텍스트 30토큰 별도)", fontsize=9)
ax.set_ylabel("ms", fontsize=9)
ax.set_ylim(0, 75)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.grid(alpha=0.25)
ax.set_title("표 9 사전 채우기 시간: 약 140토큰 아래는 가중치 읽기가 바닥", fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT / "own_prefill.png")
plt.close(fig)
print("figures written")
