"""우리가 그린 그래프 두 장 (matplotlib). minimal_impl.py, fig_curves.json, recompute_results.json을 읽는다.
  own_vote_curves.png : 정확식으로 그린 표본 수 m에 따른 다수결 정답 확률 (정답 최빈, 오답 최빈, 쉬운+어려운 혼합)
  own_curve_fit.png   : 그림 8에서 읽은 PaLM-540B 곡선(점)과 Beta 혼합 정확식 맞춤(선), 탐욕 디코딩 값(점선)
실행: python3 -I analysis/plot_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minimal_impl as mi  # noqa: E402

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, RED, GRAY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#888888", "#2e8b57", "#d9822b"

# 1. 정확식 곡선
ms = np.arange(1, 81)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
for p, c, lab in (([0.6, 0.3, 0.1], BLUE, "정답이 최빈 (0.6/0.3/0.1)"), ([0.4, 0.35, 0.25], GREEN, "정답이 아슬하게 최빈 (0.4/0.35/0.25)"),
                  ([0.4, 0.45, 0.15], ORANGE, "오답이 아슬하게 최빈 (0.4/0.45/0.15)"), ([0.3, 0.45, 0.25], RED, "오답이 최빈 (0.3/0.45/0.25)")):
    ax[0].plot(ms, [mi.majority_correct_prob(p, m) for m in ms], color=c, label=lab)
ax[0].axhline(0.5, color=GRAY, lw=0.6, ls=":")
ax[0].set_xlabel("표본 수 m"); ax[0].set_ylabel("다수결이 정답일 확률"); ax[0].set_ylim(0, 1.02)
ax[0].set_title("문항 하나: 정답이 최빈일 때만 1로 간다", fontsize=10); ax[0].legend(fontsize=7.5, loc="center right")
easy = np.array([mi.majority_correct_prob([0.9, 0.06, 0.04], m) for m in ms])
hard = np.array([mi.majority_correct_prob([0.4, 0.6], m) for m in ms])
ax[1].plot(ms, easy, color=BLUE, ls="--", label="쉬운 문항 (정답 0.90)")
ax[1].plot(ms, hard, color=RED, ls="--", label="어려운 문항 (정답 0.40 대 오답 0.60)")
ax[1].plot(ms, 0.7 * easy + 0.3 * hard, color="k", lw=2, label="섞은 집합 (쉬운 70%, 어려운 30%)")
k = int(np.argmax(0.7 * easy + 0.3 * hard))
ax[1].annotate(f"정점 m={k+1}", (k + 1, (0.7 * easy + 0.3 * hard)[k]), (k + 14, 0.93), arrowprops=dict(arrowstyle="->", color=GRAY), fontsize=8)
ax[1].set_xlabel("표본 수 m"); ax[1].set_ylim(0, 1.02); ax[1].set_title("문항 집합: 오르다가 내려갈 수 있다", fontsize=10); ax[1].legend(fontsize=7.5, loc="center right")
for a in ax:
    a.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(FIG / "own_vote_curves.png", dpi=170); plt.close(fig)

# 2. 읽은 곡선과 맞춤
C = {(c["model"], c["task"]): c for c in json.load(open(HERE / "recompute_results.json"))["C_mixture_fits"]}
curves = json.load(open(HERE / "fig_curves.json"))["fig8_palm540b"]
tasks = ["GSM8K", "AQuA", "SVAMP", "ASDiv", "MultiArith", "StrategyQA"]
mm = list(range(1, 41))
fig, axs = plt.subplots(2, 3, figsize=(10, 5.6))
for a, t in zip(axs.ravel(), tasks):
    cv, fit = curves[t], C[("PaLM-540B", t)]
    y = mi.mixture_curve(fit["a"], fit["b"], mm, "random", fit["rho"], 4, 40) * 100
    a.plot(mm, y, color=BLUE, lw=1.4, label="정확식 혼합 맞춤")
    sd = [s or 0 for s in cv["sd_from_errorbar"]]
    a.errorbar(cv["m"], cv["mean"], yerr=sd, fmt="o", color=ORANGE, ms=4, capsize=2, label="그림 8에서 읽은 값 (10회 평균, ±SD)")
    a.axhline(cv["greedy"], color=GRAY, ls=":", lw=1, label="탐욕 디코딩")
    a.axhline(fit["limit_pp_at_best"], color=GREEN, ls="--", lw=0.8, label="맞춤의 m→∞ 극한")
    a.set_title(f"{t}  (RMSE {fit['best_rmse_pp']}%p)", fontsize=9); a.set_xlabel("표본 수 m", fontsize=8); a.grid(alpha=0.25)
axs[0, 0].set_ylabel("정확도 (%)"); axs[1, 0].set_ylabel("정확도 (%)")
axs[0, 0].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "own_curve_fit.png", dpi=170); plt.close(fig)
print("wrote figures")
