"""Dead Salmons 분석용 그래프 두 장 (matplotlib). recompute_results.json 이 아니라 식에서 직접 그린다.

  report/figures/own_B_vs_tests.png      널 추출 수 B 대 Bonferroni로 동시에 검정 가능한 가설 수
  report/figures/own_two_pathways.png    부록 B 예시의 회로 x 질의 손실(p = 0.5)과 식별되는 질의 집합

실행: python3 -I analysis/plot_figures.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

INK, ACC, WARN, GRID = "#1b1b1a", "#1f5fae", "#b4472f", "#dcdad3"

# ---- 그림 1: B 대 검정 가능 가설 수
B = np.arange(1, 1001)
m_max = np.floor(0.05 * (B + 1))
fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=160)
ax.step(B, m_max, where="post", color=ACC, lw=1.8)
for b, lab, xy in [(20, "B = 20 (논문 §5): m ≤ 1", (60, 24)), (100, "B = 100 (부록 A): m ≤ 5", (150, 19))]:
    y = math.floor(0.05 * (b + 1))
    ax.plot([b], [y], "o", color=WARN, zorder=3)
    ax.annotate(lab, (b, y), xytext=xy, fontsize=8, color=WARN, arrowprops=dict(arrowstyle="-", color=WARN, lw=0.8))
ax.axhline(12, color=INK, lw=0.8, ls="--")
ax.annotate("BERT-base 12층 (층별 검정)", (520, 12.8), fontsize=8, color=INK)
b12 = math.ceil(12 / 0.05) - 1
ax.plot([b12], [12], "s", color=INK, zorder=3)
ax.annotate(f"B ≥ {b12}가 필요", (b12, 12), xytext=(300, 6), fontsize=8, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
ax.set_xlim(0, 1000); ax.set_ylim(0, 52)
ax.set_xlabel("널 추출 수 B"); ax.set_ylabel("Bonferroni(α = 0.05)로 기각 가능한 동시 가설 수 m")
ax.set_title("최소 p = 1/(B+1) 때문에 m ≤ floor(0.05(B+1))", fontsize=10.5)
ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_B_vs_tests.png"); plt.close(fig)

# ---- 그림 2: 두 경로 예시
p = 0.5
circuits = ["{}", "{A}", "{B}", "{A,B}"]
queries = ["q0", "do(A=0)", "do(A=1)", "do(B=0)", "do(B=1)"]
L = np.array([
    [p, p, 1, p, 1],
    [0, p, 0, 0, 1 - p],
    [0, 0, 1 - p, p, 0],
    [0, 0, 0, 0, 0],
])
fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=160)
im = ax.imshow(L, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels(queries, fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels(circuits, fontsize=10)
for i in range(4):
    for j in range(5):
        ax.text(j, i, f"{L[i, j]:.1f}", ha="center", va="center", fontsize=9, color="white" if L[i, j] > 0.55 else INK)
ax.set_title("부록 B 예시의 손실 L(회로, 질의), p = 0.5\n0인 칸이 많아 q0만으로는 {A}, {B}, {A,B}가 구별되지 않음", fontsize=10)
ax.set_xlabel("질의 (q0 관측, do(·) 개입)"); ax.set_ylabel("회로")
fig.text(0.5, 0.005, "식별되는 최소 질의 쌍(전수 계산): {do(A=0), do(A=1)}, {do(B=0), do(B=1)}, {do(A=0), do(B=0)}, {do(A=1), do(B=1)}",
         ha="center", fontsize=7.5, color=INK)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "own_two_pathways.png"); plt.close(fig)
print("wrote", FIG / "own_B_vs_tests.png", FIG / "own_two_pathways.png")
