"""ViT 개념 회로 분석용 그래프 두 장 (matplotlib). recompute_results.json 을 읽어 그린다.

  report/figures/own_table1_vs_random.png   표 1: 무작위 절제 대비 정확도 변화(모델 x 선택 방법)
  report/figures/own_table2_wilson.png      표 2: 최악 집단 정확도와 Wilson 95% 구간(test n=642, val n=133 가정)

실행: python3 -I analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "analysis" / "recompute_results.json"))

for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, ACC, WARN, MUTE, GRID = "#1b1b1a", "#1f5fae", "#b4472f", "#8a8a84", "#dcdad3"

# ---- 그림 1
t1 = R["S1_table1"]
models = ["CLIP", "DINO", "ViT"]
meths = [("ours", "전역 가중치(식 3)", ACC), ("raw", "원시 가중치(식 2)", MUTE), ("coact", "공동 활성만", "#c9a227")]
fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=160)
w = 0.25
x = np.arange(3)
for i, (k, lab, c) in enumerate(meths):
    v = [t1[m][k]["delta_vs_random"] for m in models]
    ax.bar(x + (i - 1) * w, v, w, color=c, label=lab)
    for xi, vi in zip(x + (i - 1) * w, v):
        ax.text(xi, vi - 0.015, f"{vi:+.2f}", ha="center", va="top", fontsize=7, color=INK)
ax.axhline(0, color=INK, lw=0.8)
# 무작위 절제가 원래 정확도에서 움직인 폭
for xi, m in zip(x, models):
    d = t1[m]["random"]["delta_vs_original"]
    ax.annotate(f"무작위-원래 {d:+.2f}", (xi, 0.015), ha="center", fontsize=7, color=WARN)
ax.set_xticks(x, models)
ax.set_ylim(-0.52, 0.08)
ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("정확도 변화 (방법 - 무작위 절제)")
ax.set_title("표 1 재계산: 상위 10개 개념 평균 절제, 무작위 절제 기준", fontsize=10, color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.legend(fontsize=8, frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_table1_vs_random.png")
plt.close(fig)

# ---- 그림 2
names = ["Original", "SpLiCE", "SAE", "BatchTopKSAE", "Ours"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8), dpi=160, sharey=True)
for ax, key, title in ((axes[0], "test_n642", "test 분할 가정 (n = 642)"), (axes[1], "val_n133", "val 분할 가정 (n = 133)")):
    wg = R["S2_table2"][key]["worst_group"]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        p = wg[n]["p"]
        lo, hi = wg[n]["wilson95"]
        c = ACC if n == "Ours" else MUTE
        ax.plot([lo, hi], [yi, yi], color=c, lw=2)
        ax.plot([p], [yi], "o", color=c)
        ax.text(hi + 0.01, yi, f"{p:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, names)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlim(0.3, 0.9)
    ax.set_xlabel("물새-육지 집단 정확도")
    ax.grid(axis="x", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle("표 2 재계산: 최악 집단 정확도와 Wilson 95% 구간", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(FIG / "own_table2_wilson.png")
plt.close(fig)
print("ok")
