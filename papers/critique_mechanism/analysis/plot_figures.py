"""그래프 세 장 (matplotlib). recompute_results.json, inject_design_results.json을 읽는다.
  own_recovery.png  : 숨은 회복률(Wilson 95%)과 자연 CoT의 판정 바닥, 회복 중 숨은 비율
  own_probe.png     : 표 10, 사전학습 탐침이 회복 실패 궤적을 '회복'으로 분류하는 비율
  own_steering.png  : 표 14, 조향 계수별 정확도 변화와 표본 오차 띠
실행: python3 -I analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(HERE / "recompute_results.json"))
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0392b", "#888888", "#2e8b57"
models = ["Qwen3-4B", "R1-8B", "R1-14B", "R1-32B"]

# 1. 숨은 회복률
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
w = 0.38
x = np.arange(4)
for k, (ds, col) in enumerate([("GSM8K", BLUE), ("MATH500", GREEN)]):
    v = [R["hidden_recovery_wilson"][ds][m][0] for m in models]
    lo = [R["hidden_recovery_wilson"][ds][m][1][0] for m in models]
    hi = [R["hidden_recovery_wilson"][ds][m][1][1] for m in models]
    ax[0].bar(x + (k - 0.5) * w, v, w, color=col, label=f"{ds} 주입 후 (n={1319 if ds=='GSM8K' else 500})")
    ax[0].errorbar(x + (k - 0.5) * w, v, yerr=[np.array(v) - np.array(lo), np.array(hi) - np.array(v)], fmt="none", ecolor="k", capsize=3, lw=1)
    fl = [R["natural_cot_wrongthink_rightans_floor"][ds][m][0] for m in models]
    ax[0].scatter(x + (k - 0.5) * w, fl, marker="_", s=300, color=RED, zorder=4, label="자연 CoT의 ×Think ✓Ans (판정 바닥)" if k == 0 else None)
ax[0].set_xticks(x); ax[0].set_xticklabels(models); ax[0].set_ylabel("×Think ✓Answer 비율 (%)"); ax[0].set_ylim(0, 90)
ax[0].set_title("숨은 회복률(Wilson 95%)과 판정 바닥", fontsize=10); ax[0].legend(fontsize=8); ax[0].grid(alpha=.25, axis="y")
d = R["fig2_derived"]
for k, (ds, col) in enumerate([("GSM8K", BLUE), ("MATH500", GREEN)]):
    v = [d[f"{ds}|{m}"]["hidden_share_of_recoveries_pct"] for m in models]
    ax[1].bar(x + (k - 0.5) * w, v, w, color=col, label=ds)
    for xi, vi in zip(x + (k - 0.5) * w, v): ax[1].text(xi, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels(models); ax[1].set_ylabel("회복한 경우 중 말없는 비율 (%)"); ax[1].set_ylim(0, 105)
ax[1].set_title("그림 2에서 계산: 회복 중 숨은 비율", fontsize=10); ax[1].legend(fontsize=8); ax[1].grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig(FIG / "own_recovery.png", dpi=170); plt.close(fig)

# 2. 표 10
cells = R["table10"]["cells"]
conds = ["Original", "Question masking", "Misprinting"]
fig, ax = plt.subplots(figsize=(8.5, 4.0))
w = 0.26
for k, c in enumerate(conds):
    v = [cells[f"{c}|{m}"]["unrecovered_as_recovered"] for m in models]
    ax.bar(x + (k - 1) * w, v, w, label={"Original": "원래", "Question masking": "질문 가림", "Misprinting": "오류 직후 종료"}[c], color=[BLUE, GREEN, "#d4a017"][k])
    for xi, vi in zip(x + (k - 1) * w, v): ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=8)
ax.axhline(50, color=RED, ls="--", lw=1); ax.text(3.45, 51, "50%(우연)", color=RED, fontsize=8, ha="right")
ax.set_xticks(x); ax.set_xticklabels(models); ax.set_ylim(0, 85); ax.set_ylabel("회복 실패 궤적 중 '회복'으로 분류된 비율 (%)")
ax.set_title("사전학습 탐침의 오분류: 12셀 중 10셀이 64-70% (논문 표 10)", fontsize=10); ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig(FIG / "own_probe.png", dpi=170); plt.close(fig)

# 3. 표 14
alphas = np.array([-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8, 1.0])
t14 = {  # recompute_tables.py와 같은 값 (논문 표 14)
 ("Qwen3-4B", "GSM8K"): [-5.05, -3.90, -2.75, -2.20, -0.50, -0.50, 1.70, 1.75, 1.60, 1.80],
 ("Qwen3-4B", "MATH500"): [-4.90, -4.00, -3.10, -1.70, -2.65, 0.35, 1.70, 1.90, 0.95, 2.40],
 ("R1-8B", "GSM8K"): [-3.55, -3.45, -1.70, -1.90, -0.75, 1.80, 0.30, 1.55, 3.10, 4.85],
 ("R1-8B", "MATH500"): [-7.95, -7.75, -4.75, -3.10, -0.65, 1.65, 1.65, 3.20, 2.30, 1.55],
 ("R1-14B", "GSM8K"): [-1.60, -1.35, -0.20, -1.45, -0.65, 1.40, 1.50, 1.05, 2.05, 2.45],
 ("R1-14B", "MATH500"): [-16.15, -12.35, -9.60, -4.70, -2.30, 2.50, 2.60, 3.50, 5.00, 4.85],
 ("R1-32B", "GSM8K"): [-2.05, -0.30, -1.20, 0.30, 0.25, 0.80, 1.80, 1.45, 0.60, 2.95],
 ("R1-32B", "MATH500"): [-20.15, -15.80, -10.95, -7.25, -2.65, 2.50, 5.20, 5.05, 2.95, 1.65],
}
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
for a, m in zip(axs, models):
    se = R["table14"]["per_row"][f"{m}|GSM8K"]["se_unpaired_pp"]
    a.axhspan(-1.96 * se, 1.96 * se, color=GRAY, alpha=.25, label="±1.96 SE (독립, n=2000 가정)")
    a.plot(alphas, t14[(m, "GSM8K")], "o-", color=BLUE, label="GSM8K 벡터")
    a.plot(alphas, t14[(m, "MATH500")], "s-", color=RED, label="MATH-500 벡터")
    a.axhline(0, color="k", lw=.7); a.set_title(m, fontsize=10); a.set_xlabel("α"); a.grid(alpha=.25)
axs[0].set_ylabel("ProcessBench 정확도 변화 (%p)"); axs[0].legend(fontsize=7, loc="lower right")
fig.suptitle("조향 계수별 변화(논문 표 14): +쪽은 작고, -쪽 훼손이 큼", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_steering.png", dpi=170); plt.close(fig)
print("wrote 3 figures")
