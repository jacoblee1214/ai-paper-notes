"""3ViewSense 분석 그래프 세 장 (matplotlib). recompute_results.json을 읽는다. 논문 그림은 쓰지 않는다.
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for name in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, BLUE, ORANGE, GRID, RED = "#1b1b1a", "#55544f", "#1f5fae", "#c8661a", "#dcdad3", "#b3261e"
R = json.load(open(ROOT / "analysis" / "recompute_results.json"))


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# 1. v1 대 v3: 같은 벤치마크에서 3ViewSense-rl-slack - Qwen3-VL-4B 차이
g = R["v1_vs_v3"]["slack_minus_base"]
cols = ["CVBench2D", "OmniSpatial", "SPBench", "ViewSpatial"]
labs = ["CV-Bench 2D\n(n=1438)", "OmniSpatial\n(n=102)", "SPBench-SI\n(n=306)", "ViewSpatial\n(n=2769)"]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
x = range(len(cols))
w = 0.36
b1 = ax.bar([i - w / 2 for i in x], [g[c]["v1_gain"] for c in cols], w, color=ORANGE, label="arXiv v1 (2026-03)")
b2 = ax.bar([i + w / 2 for i in x], [g[c]["v3_gain"] for c in cols], w, color=BLUE, label="arXiv v3 (2026-10, ICML 판)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"+{b.get_height():.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(list(x))
ax.set_xticklabels(labs, fontsize=9)
ax.set_ylabel("rl-slack - Qwen3-VL-4B (정확도 %p)", color=MUTED, fontsize=9)
ax.set_title("같은 벤치마크, 같은 모델의 개선폭이 판에 따라 달라짐", fontsize=11, color=INK, loc="left")
ax.legend(frameon=False, fontsize=9)
clean(ax)
ax.xaxis.grid(False)
ax.yaxis.grid(True, color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig(FIG / "own_v1_v3_external.png", dpi=170)
plt.close(fig)

# 2. 기준선 대비 개선(rl-slack) + 비짝지음 95% 구간
rows = R["table2_vs_base"]["3VS-4B-rl-slack"]
names = {"BC": "OOD 블록 수(카디널리티)", "BCa": "OOD 블록 수(속성)", "OC": "OOD 물체 수", "OP": "OOD 물체 위치",
         "MindCube": "MindCube-Tiny", "CVBench2D": "CV-Bench 2D", "OmniSpatial": "OmniSpatial", "SPBench": "SPBench-SI",
         "ViewSpatial": "ViewSpatial"}
import math
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for i, r in enumerate(rows):
    n = r["n"]
    pa, pb = r["base"] / 100, r["model"] / 100
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    d = r["delta"]
    sig = r["p_holm"] < 0.05
    ax.errorbar(d, i, xerr=1.96 * se * 100, fmt="o", color=BLUE if sig else MUTED, capsize=3, ms=6)
    ax.text(d + 1.96 * se * 100 + 1.2, i, f"{d:+.1f} (n={n}, Holm p={r['p_holm']:.3f})", va="center", fontsize=8, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([names[r["col"]] for r in rows], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(-14, 48)
ax.set_xlabel("rl-slack - Qwen3-VL-4B (%p), 막대는 비짝지음 95% 구간(짝지음이면 더 좁을 수 있음)", color=MUTED, fontsize=8.5)
ax.set_title("표 2 개선폭: 파란 점만 Holm 보정 후 유의", fontsize=11, color=INK, loc="left")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_delta_vs_base.png", dpi=170)
plt.close(fig)

# 3. 표 11: 세 시점 설명을 넣었을 때 변화(블록 수 n=500)와 구간
t = R["table11_tests"]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for i, r in enumerate(t):
    a, b = r["BC"]
    n = 500
    se = math.sqrt(a / 100 * (1 - a / 100) / n + b / 100 * (1 - b / 100) / n) * 100
    d = b - a
    sig = r["BC_p_holm"] < 0.05
    ax.errorbar(d, i, xerr=1.96 * se, fmt="o", color=BLUE if sig else MUTED, capsize=3, ms=6)
    ax.text(max(d + 1.96 * se, 0) + 1.0, i, f"{d:+.1f}", va="center", fontsize=8, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(t)))
ax.set_yticklabels([r["model"] for r in t], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("블록 수(카디널리티) 정확도 변화 %p (n=500), 세 시점 설명을 입력에 추가(설명의 생성 방식은 본문에 불명확)", color=MUTED, fontsize=8.5)
ax.set_title("표 11: 세 시점 설명 주입 효과는 모델마다 다름 (파란 점: Holm 후 유의)", fontsize=11, color=INK, loc="left")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_table11_effect.png", dpi=170)
plt.close(fig)
print("ok")
