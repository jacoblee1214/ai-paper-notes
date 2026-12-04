"""우리가 그린 그래프 세 장(공개 가능). 입력: closed_forms_results.json, bigbench_meta_results.json.
실행: python3 -I plot_figures.py  ->  ../figures/own_*.png
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures"); os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
B = json.load(open(os.path.join(HERE, "bigbench_meta_results.json")))
cols = ["#cfd8e6", "#9db4d6", "#5f86bf", "#2f5aa3", "#102a63"]

# ---- 그림 1: 같은 곡선, 다른 표집 (수식 모형 alpha=0.5, c=2e9)
x = np.linspace(8.3, 11.6, 400); p = lambda g: np.exp(-(10 ** g / 2e9) ** -0.5)
pts = np.array([8.544, 9.114, 9.826, 11.301])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
for L, c in zip(range(1, 6), cols):
    ax[0].plot(x, p(x) ** L, color=c, lw=1.4, label=f"L={L}")
    ax[0].plot(pts, p(pts) ** L, "o", color=c, ms=4)
    ax[1].plot(x, L * (1 - p(x)), color=c, lw=1.4)
    ax[1].plot(pts, L * (1 - p(pts)), "o", color=c, ms=4)
ax[0].set_title("정확 일치율 p^L (점은 논문의 4개 크기)"); ax[1].set_title("토큰 편집 거리 L(1-p)")
ax[1].invert_yaxis()
for a in ax: a.set_xlabel("log10 파라미터 수"); a.grid(alpha=.3)
ax[0].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_model_sampling.png"), dpi=170); plt.close(fig)

# ---- 그림 2: 기저율
w = B["wei_preferred_metric_counts"]; n67 = B["wei_n_matched"]
a = [B["wei_top2_share"] * 100, B["all_tasks_top2_share"] * 100]
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.bar(["창발로 분류된\nBIG-Bench 과제 67개", f"전체 과제 {B['n_tasks_with_scores']}개"], a, color=["#5f86bf", "#9aa7b8"])
for i, v in enumerate(a): ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_ylim(0, 105); ax.set_ylabel("선호 지표가 MCG 또는 정확 일치인 비율(%)"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_base_rate.png"), dpi=170); plt.close(fig)

# ---- 그림 3: 그림 6 재계산 (BIG-G, 2샷)
F = B["fig6_recompute_BIG-G_T0"]
tasks = ["irony_identification", "logical_args", "sports_understanding", "swahili_english_proverbs"]
fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.0))
for a_, t in zip(axs, tasks):
    d = F[f"{t},shots=2"]; g = np.log10(d["params"]); m = np.array(d["mcg"]); br = -np.array(d["brier"])
    nz = lambda v: (v - v.min()) / (v.max() - v.min())
    a_.plot(g, nz(m), "o-", color="#c0392b", ms=3, label="MCG"); a_.plot(g, nz(br), "s-", color="#2f5aa3", ms=3, label="-Brier")
    a_.set_title(t.replace("_", " "), fontsize=9); a_.set_xlabel("log10 파라미터"); a_.grid(alpha=.3)
axs[0].set_ylabel("최소-최대 정규화"); axs[0].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_fig6_recompute.png"), dpi=170); plt.close(fig)
print("ok")
