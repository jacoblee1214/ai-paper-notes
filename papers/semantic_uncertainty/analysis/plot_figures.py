"""우리가 그린 그림 한 장(두 패널): 식 4 추정량의 정확한 기댓값(열거 계산, 표집 없음).
실행: python semantic_uncertainty/analysis/plot_figures.py -> figures/own_eq4_bias.png
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import minimal_impl as m  # noqa: E402

BLUE, ORANGE, GRAY = "#2a6fbb", "#d9731a", "#6b6b6b"
for f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
Ms = [1, 2, 3, 4, 6, 8, 10, 15, 20, 30]
for p, col, ls, name in [([0.8, 0.2], BLUE, "-", "p=(0.8, 0.2)"), ([0.9, 0.05, 0.05], ORANGE, "-", "p=(0.9, 0.05, 0.05)")]:
    vals = [m.exact_expectations(p, M) for M in Ms]
    ax[0].plot(Ms, [v["eq4_distinct"] for v in vals], color=col, ls=ls, marker="o", ms=4, label=f"식 4 {name}")
    ax[0].axhline(vals[0]["H"], color=col, ls=":", lw=1.2)
    ax[0].plot(Ms, [v["plugin_disc"] for v in vals], color=col, ls="--", lw=1.2, label=f"이산 플러그인 {name}")
ax[0].set_xlabel("표본 수 M")
ax[0].set_ylabel("기댓값 (nat)")
ax[0].set_title("(a) 점선(가로): 참 엔트로피 H", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)

ps = np.linspace(0.05, 0.95, 19)
for M, col in [(3, BLUE), (10, ORANGE)]:
    d = [m.exact_expectations([p, 1 - p], M)["eq4_distinct"] - m.shannon([p, 1 - p]) for p in ps]
    ax[1].plot(ps, d, color=col, marker="o", ms=3, label=f"M={M}")
ax[1].axhline(0, color=GRAY, lw=0.8)
ax[1].set_xlabel("군집 하나의 참 확률 p (K=2)")
ax[1].set_ylabel("E[식 4] - H")
ax[1].set_title("(b) p=0.5에서만 편향 0", fontsize=10)
ax[1].legend(fontsize=8, frameon=False)
for a in ax:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "figures", "own_eq4_bias.png")
fig.savefig(out, dpi=150)
print(out)
