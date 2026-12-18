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
DEV = ["MetaGPT", "GPT-Pilot", "OpenHands"]


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


# 1. 정렬률 대 '모두 실패' 바닥 (개발자별, 판정자 네 종류)
al = d["alignment_table_in_counts"]
floor = d["all_fail_floor_pct"]
fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.8), sharey=True)
names = ["LLM black-box", "LLM gray-box", "Agent black-box", "Agent gray-box"]
cols = [GREY, "#b8b6ad", "#7aa6d8", BLUE]
for ax, dev in zip(axes, DEV):
    clean(ax)
    vals = [al[n][dev]["paper_pct"] for n in names]
    ax.bar(range(4), vals, color=cols, width=0.7)
    ax.axhline(floor[dev], color=RED, lw=1.4, ls="--")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_title(f"{dev}\n(점선: 모두 실패 {floor[dev]:.1f}%)", fontsize=9.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["LLM\nblack", "LLM\ngray", "Agent\nblack", "Agent\ngray"], fontsize=8)
    ax.set_ylim(40, 100)
axes[0].set_ylabel("사람 합의와의 정렬률 (%)")
fig.suptitle("표 3의 정렬률과 상수 바닥(모두 실패)", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_alignment_vs_floor.png"), dpi=170)
plt.close(fig)

# 2. 정렬률과 양성률로 역산한 Youden J
der = d["derived_from_published_table3"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
clean(ax)
w = 0.2
for k, (n, c) in enumerate(zip(names, cols)):
    vals = [der[n][dev]["J"] for dev in DEV]
    ax.bar([i + (k - 1.5) * w for i in range(3)], vals, width=w, color=c, label=n)
    for i, v in enumerate(vals):
        ax.text(i + (k - 1.5) * w, max(v, 0) + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(range(3))
ax.set_xticklabels(DEV)
ax.set_ylabel("Youden J = 민감도 + 특이도 - 1")
ax.set_ylim(0, 1)
ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
ax.set_title("정렬률·양성률 두 값으로 역산한 판정자 J (바닥은 J = 0)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_youden_derived.png"), dpi=170)
plt.close(fig)

# 3. 에이전트(gray-box) 정확도 - 바닥의 격차: 점추정, 과제 군집 부트스트랩 구간
fig, ax = plt.subplots(figsize=(6.6, 3.6))
clean(ax)
pdv = d["per_developer"]
for i, dev in enumerate(DEV):
    g = pdv[dev]["agent_gray"]["acc_minus_all_fail"] * 100
    lo, hi = [x * 100 for x in pdv[dev]["cluster_boot"]["acc_minus_all_fail"]]
    ax.errorbar(i, g, yerr=[[g - lo], [hi - g]], fmt="o", color=BLUE, capsize=5)
    ax.text(i + 0.08, g, f"{g:.1f}%p", fontsize=8.5, va="center")
p = d["pooled"]
lo, hi = [x * 100 for x in p["gap_boot"]]
g = (p["acc"] - p["all_fail_floor"]) * 100
ax.errorbar(3, g, yerr=[[g - lo], [hi - g]], fmt="s", color=INK, capsize=5)
ax.text(3.08, g, f"{g:.1f}%p", fontsize=8.5, va="center")
ax.axhline(0, color=RED, lw=1)
ax.set_xticks(range(4))
ax.set_xticklabels(DEV + ["합침"])
ax.set_ylabel("정렬률 - 모두 실패 바닥 (%p)")
ax.set_title("Agent-as-a-Judge(gray-box)의 바닥 대비 이득, 과제 55개 군집 부트스트랩 95%", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_gap_over_floor.png"), dpi=170)
plt.close(fig)
print("wrote 3 figures")
