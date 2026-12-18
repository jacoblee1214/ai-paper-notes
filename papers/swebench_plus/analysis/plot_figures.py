"""recompute_results.json 으로 우리 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py   (논문 폴더에서)
"""
import json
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
INK, GREY, BLUE, ORANGE, RED, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b", "#b3261e", "#2e7d32"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


# 1. SWE-Agent+GPT-4: 주장된 해결 286개의 분해 (논문 표 1과 2.2절, 분모 2294)
a = d["A_arithmetic"]["decomposition_of_286"]
labels = ["주장된 해결\n286", "해법 누출\n82", "약한 테스트\n78", "로그에서\n전부 통과 아님 35", "정정 후\n91"]
vals = [286, 82, 78, 35, 91]
fig, ax = plt.subplots(figsize=(7.4, 3.9))
clean(ax)
bottoms = [0, 204, 126, 91, 0]
cols = [GREY, RED, ORANGE, "#b8b6ad", BLUE]
ax.bar(range(5), vals, bottom=bottoms, color=cols, width=0.62)
for i, (v, b0) in enumerate(zip(vals, bottoms)):
    ax.text(i, b0 + v + 4, f"{v} ({100 * v / 2294:.2f}%)", ha="center", fontsize=8.5, color=INK)
ax.set_xticks(range(5))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("문항 수 (분모 2,294)")
ax.set_title("12.47%가 3.97%가 되는 과정 (35개 분류 불명은 본문 5.49%와 그림 3.97%를 가르는 몫)", fontsize=9.5, color=INK)
ax.set_ylim(0, 320)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_decomposition.png"), dpi=170)
plt.close(fig)

# 2. SWE-Bench+ 모델별: 정정 해결률, 원 통과율(표 3 합계), 리더보드 값과 Wilson
b = d["B_table3_4"]["rows"]
names = list(b)
fig, ax = plt.subplots(figsize=(7.6, 3.9))
clean(ax)
import numpy as np
x = np.arange(len(names))
corr = [b[m]["rate_correct_pct"] for m in names]
lo = [corr[i] - b[m]["wilson_correct"][0] for i, m in enumerate(names)]
hi = [b[m]["wilson_correct"][1] - corr[i] for i, m in enumerate(names)]
raw = [b[m]["raw_pass_rate_pct_printed_total"] for m in names]
lead = [b[m].get("leaderboard_pct", 12.47 if m.startswith("SWE-Agent") else np.nan) for m in names]
ax.bar(x - 0.27, lead, 0.25, color="#c9c7bd", label="리더보드(SWE-bench 전체, 필터 전)")
ax.bar(x, raw, 0.25, color=ORANGE, label="SWE-Bench+ 원 통과율(표 3 합계/548)")
ax.bar(x + 0.27, corr, 0.25, color=BLUE, yerr=[lo, hi], capsize=3, label="SWE-Bench+ 정정 해결률 (Wilson 95%)")
ax.set_xticks(x)
ax.set_xticklabels([m.replace("+", "+\n") for m in names], fontsize=8.5)
ax.set_ylabel("%")
ax.legend(fontsize=7.8, frameon=False)
ax.set_title("같은 기준(필터 전 통과율)으로 보면 RAG 두 모델은 SWE-Bench+에서 오히려 높다", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_plus_rates.png"), dpi=170)
plt.close(fig)

# 3. 이슈 생성 시기 대 모델 컷오프 (공개 548문항, 연결 이슈 중 가장 이른 것)
di = d["C_dataset"]["release"]["issue_dates"]
yrs = di["earliest_issue_year_counts"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
clean(ax)
ks = list(yrs)
ax.bar(ks, [yrs[k] for k in ks], color=BLUE, width=0.7)
for i, k in enumerate(ks):
    ax.text(i, yrs[k] + 4, str(yrs[k]), ha="center", fontsize=8.5)
ax.set_ylabel("문항 수")
ax.set_xlabel("연결 이슈 중 가장 이른 것의 생성 연도")
pp = di["earliest_issue_before_pct"]
ax.set_title(f"이슈가 컷오프 이전: GPT-4o 컷오프(2023-10) 전 {pp['GPT-4o (2023-10-31)']}% , GPT-4 1106(2023-04) 전 {pp['GPT-4-1106 (2023-04-30)']}%", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_issue_years.png"), dpi=170)
plt.close(fig)
print("ok")
