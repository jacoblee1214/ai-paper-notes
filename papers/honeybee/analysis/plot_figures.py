"""Honeybee 분석의 자체 그림 두 장(논문 그림 아님). report/figures/ 에 저장.

  own_table3_error.png : 표 3의 AvgN(여섯 공간 과제)에 문항 수 기반 95% 구간(독립 이항 상한)과 점 추정을 함께 그림
  own_steptime_avgn.png: (좌) 표 8 단계 시간 대 시각 토큰 수와 직선 적합, (우) 표 8 AvgN 대 토큰 수와 95% 구간

실행: python3 -I analysis/plot_figures.py   (analysis/recompute.py 를 먼저 돌려 recompute_results.json 을 만들 것)
"""
import json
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
INK, GREY, BLUE, ORANGE, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e", "#3a8a5a"

# ---- 그림 1: 표 3
keys = ["B2 Resampler 144", "B3 C-Abs 144", "B4 Linear 256", "B5 Resampler 256", "B6 C-Abs 256"]
labels = ["B2\n리샘플러\nM=144", "B3\nC-Abs\nM=144", "B4\n선형\nM=256", "B5\n리샘플러\nM=256", "B6\nC-Abs\nM=256"]
cols = [ORANGE, BLUE, GREY, ORANGE, BLUE]
vals = [rc.T3[k][8] for k in keys]
ses = [rc.avgn3_se_unpaired(rc.T3[k]) for k in keys]
fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
x = np.arange(len(keys))
ax.bar(x, vals, color=cols, alpha=0.85, width=0.6)
ax.errorbar(x, vals, yerr=[1.96 * s for s in ses], fmt="none", ecolor=INK, capsize=4, lw=1.2)
for i, (v, s) in enumerate(zip(vals, ses)):
    ax.text(i, v + 1.96 * s + 0.8, f"{v:.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylim(30, 72)
ax.set_ylabel("AvgN (여섯 공간 과제 평균)")
ax.set_title("표 3: 문항 수가 작아 95% 구간이 ±5점 안팎 (독립 이항 상한)", fontsize=10, color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.text(0.01, 0.98, "문항 수: MMB 45/81/24, SEED 657/978, MME POS 30장\n(MMB 세 값은 인쇄값 간격에서 복원, 나머지는 공개 통계)", transform=ax.transAxes,
        ha="left", va="top", fontsize=7, color=GREY)
fig.tight_layout()
fig.savefig(OUT / "own_table3_error.png")
plt.close(fig)

# ---- 그림 2: 표 8
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.7), dpi=200)
styles = {"Resampler": (ORANGE, "o", "리샘플러"), "C-Abs": (BLUE, "s", "C-Abstractor")}
ax = axs[0]
for proj, (c, m, lab) in styles.items():
    Ms = np.array([64, 144, 256, 400])
    ts = np.array([rc.T8[(proj, int(M))][0] for M in Ms])
    a, b = np.polyfit(Ms, ts, 1)
    ax.plot(Ms, ts, m, color=c, label=f"{lab}", ms=6)
    xs = np.linspace(40, 420, 10)
    ax.plot(xs, a * xs + b, "-", color=c, lw=0.8, alpha=0.6)
ax.plot([256], [rc.T8[("Linear", 256)][0]], "^", color=GREY, ms=7, label="선형 (M=256만 가능)")
ax.set_xlabel("시각 토큰 수 M")
ax.set_ylabel("사전학습 단계 시간 (s/step)")
ax.set_title("단계 시간은 M에 선형 (R²>0.999)", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

ax = axs[1]
for proj, (c, m, lab) in styles.items():
    Ms = [64, 144, 256, 400]
    av = [rc.T8[(proj, M)][4] for M in Ms]
    se = [rc.avgn_se(*rc.T8[(proj, M)][1:4]) for M in Ms]
    ax.errorbar(Ms, av, yerr=[1.96 * s for s in se], fmt=m + "-", color=c, capsize=3, lw=1, ms=5, label=lab)
l = rc.T8[("Linear", 256)]
ax.errorbar([256], [l[4]], yerr=[1.96 * rc.avgn_se(*l[1:4])], fmt="^", color=GREY, capsize=3, ms=6, label="선형")
ax.set_xlabel("시각 토큰 수 M")
ax.set_ylabel("AvgN (MMB, SEED-I, MME-P)")
ax.set_title("AvgN과 95% 구간 (독립 이항 상한)", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_steptime_avgn.png")
plt.close(fig)
print("wrote", OUT)
