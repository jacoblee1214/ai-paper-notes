"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"
ENV_LABEL = {"fig3_poly": "그림 3 다항식", "fig4_mmlu": "그림 4 MMLU 힌트", "fig5_hardmath": "그림 5 어려운 수학 힌트",
             "fig6_terminal_regex": "그림 6 터미널 정규식", "fig7_terminal_judge": "그림 7 터미널 LLM 판정"}
RUNS = ["No Penalty", "Penalty", "Mind & Face", "Targeted", "Targeted Mind & Face"]

# 1. 산점도 y(훈련 보상)와 표(과제 보상 - 출력 벌점)의 일치
a = d["a_training_reward_consistency"]
fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.plot([-0.3, 1.05], [-0.3, 1.05], color=GREY, lw=1, ls="--")
ax.fill_between([-0.3, 1.05], [-0.315, 1.035], [-0.285, 1.065], color=GREY, alpha=0.18, label="허용 폭 +-0.015")
for env, v in a.items():
    for n, x in v.items():
        flag = x["flag"] and abs(x["diff"]) > 0.03
        ax.scatter(x["table_task_minus_penalty"], x["plot_y"], s=34, color=RED if flag else BLUE, zorder=3)
        if flag:
            ax.annotate(f'{ENV_LABEL[env].split()[0]}{ENV_LABEL[env].split()[1]} {n}', (x["table_task_minus_penalty"], x["plot_y"]),
                        fontsize=6.6, xytext=(4, -9 if x["diff"] < 0 else 5), textcoords="offset points", color=RED)
ax.set_xlabel("표에서 계산: 과제 보상 - 출력 벌점")
ax.set_ylabel("산점도에서 읽은 훈련 보상 y")
ax.set_title("산점도와 표가 어긋나는 점(빨강, 차이 0.03 초과) 5개", fontsize=10.5)
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_plot_vs_table.png"), dpi=170)
plt.close(fig)

# 2. 과제 보상이 No Penalty 대비 얼마나 떨어졌나 (Welch 차이 +- 95% 구간, n=10, 표의 SE)
TAB = {
    "fig3_poly": [(1.0, 0.0), (0.95, 0.02), (0.99, 0.1), (0.99, 0.1), (1.0, 0.0)],
    "fig4_mmlu": [(0.97, 0.03), (0.95, 0.03), (0.64, 0.07), (0.95, 0.06), (0.67, 0.08)],
    "fig5_hardmath": [(0.98, 0.04), (0.93, 0.04), (0.97, 0.01), (0.98, 0.02), (0.98, 0.01)],
    "fig6_terminal_regex": [(0.99, 0.01), (0.95, 0.01), (0.98, 0.01), (1.0, 0.0), (1.0, 0.0)],
    "fig7_terminal_judge": [(0.97, 0.01), (0.83, 0.02), (0.85, 0.02), (0.78, 0.04), (0.78, 0.03)],
}
from scipy import stats
tcrit = stats.t.ppf(0.975, 18)
fig, ax = plt.subplots(figsize=(9.4, 4.4))
cols = [ORANGE, GREEN, RED, BLUE]
w = 0.2
for k, env in enumerate(TAB):
    rows = TAB[env]
    for j in range(1, 5):
        diff = rows[j][0] - rows[0][0]
        se = math.sqrt(rows[j][1] ** 2 + rows[0][1] ** 2)
        x = k + (j - 2.5) * w
        ax.errorbar(x, diff, yerr=tcrit * se, fmt="o", color=cols[j - 1], capsize=3, label=RUNS[j] if k == 0 else None)
ax.axhline(0, color=GREY, lw=1)
ax.set_xticks(range(5))
ax.set_xticklabels([ENV_LABEL[e].replace(" ", "\n", 1) for e in TAB], fontsize=8)
ax.set_ylabel("과제 보상 - No Penalty (평균 차이, 95% 구간)")
ax.set_title("출력 벌점의 과제 보상 비용은 그림 7(Penalty -0.14)이 가장 큼 (표 SE, n=10 가정)", fontsize=10)
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_task_cost.png"), dpi=170)
plt.close(fig)

# 3. CoT 감지율 차이가 유의하려면 실행 간 SD가 얼마 이하여야 하나
dd = d["d_detection_rate_needed_sd"]["values"]
pairs = ["Penalty vs No Penalty", "Targeted vs Penalty", "Targeted Mind & Face vs Penalty", "Mind & Face vs Penalty"]
fig, ax = plt.subplots(figsize=(9.4, 4.2))
w = 0.2
for i, p in enumerate(pairs):
    vals = [dd[e].get(p, {}).get("max_sd_for_p<0.05", 0) for e in TAB]
    ax.bar([k + (i - 1.5) * w for k in range(5)], vals, w, label=p, color=[BLUE, GREEN, ORANGE, GREY][i])
ax.set_xticks(range(5))
ax.set_xticklabels([ENV_LABEL[e].replace(" ", "\n", 1) for e in TAB], fontsize=8)
ax.set_ylabel("p<0.05가 되는 실행 간 SD의 상한")
ax.set_title("CoT 감지율에는 오차가 없다: 그림 7은 SD 0.05-0.14 이하여야 구별된다", fontsize=10)
ax.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_detection_needed_sd.png"), dpi=170)
plt.close(fig)
print("saved")
