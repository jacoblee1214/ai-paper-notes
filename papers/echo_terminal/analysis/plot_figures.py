"""재계산 결과에서 그래프 세 장을 그린다(논문 그림은 쓰지 않는다). 실행: python3 -I plot_figures.py"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import EVAL, TABLE1

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
DG = json.loads((HERE / "digitize_fig2_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

# 1) TB2 pass@1 와 Wilson 95% 구간 (시행 445개를 독립으로 본 가장 좁은 구간)
fig, ax = plt.subplots(figsize=(7.4, 3.8))
labels, y = [], 0
cols = {"Base": GREY, "SFT": GREY, "GRPO": BLUE, "ECHO": ORANGE}
N = EVAL["TB2"][0] * EVAL["TB2"][1]
from math import sqrt
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
for m, rows in TABLE1.items():
    for s, v in rows.items():
        k = round(v[3] / 100 * N); lo, hi = wil(k, N)
        ax.errorbar(v[3], y, xerr=[[v[3] - lo], [hi - v[3]]], fmt="o", color=cols[s], capsize=3, ms=5)
        labels.append(f"{m} {s}"); y += 1
    y += 0.6
ax.set_yticks([i + (0.6 * (i // 3)) for i in range(9)])
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("TerminalBench-2.0 pass@1 (%), 89과제 x 5회 = 445 시행, Wilson 95% 구간(시행 독립 가정)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_tb2_ci.png", dpi=160); plt.close(fig)

# 2) 그림 2 디지타이즈: ECHO - GRPO 차이 (학습 단계별, pp)
fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.6), sharex=True)
for i, model in enumerate(("Qwen3-8B", "Qwen3-14B")):
    for j, ds in enumerate(("val100", "ITD", "TBLite")):
        d = DG[f"{model}|{ds}"]
        diff = [e - g for e, g in zip(d["echo"], d["grpo"])]
        ax = axes[i][j]
        ax.axhline(0, color="black", lw=0.6)
        ax.bar(d["steps"], diff, width=14, color=[BLUE if x > 0 else RED for x in diff])
        ax.set_title(f"{model} {ds}", fontsize=8.5)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.set_ylabel("ECHO - GRPO (pp)", fontsize=7.5)
        if i == 1:
            ax.set_xlabel("학습 단계", fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "own_curve_gap.png", dpi=160); plt.close(fig)

# 3) SFT 격차 회복 비율 (표 4)과 두 가지 설계 효과 가정의 95% 구간
fig, ax = plt.subplots(figsize=(7.4, 3.6))
cs = ["val100", "ITD", "TBLite", "TB2 p@1"]
for i, c in enumerate(cs):
    g = SG["sft_gap_ratio_uncertainty"][c]
    for dk, off, col, lab in (("deff1", -0.12, BLUE, "시행 독립(DEFF 1)"), ("deff4", 0.12, ORANGE, "과제 군집 가정(DEFF 4)")):
        r = g[dk]
        lo, hi = max(r["ratio_CI95_pct"][0], -150), min(r["ratio_CI95_pct"][1], 300)
        ax.plot([lo, hi], [i + off, i + off], color=col, lw=2, label=lab if i == 0 else None)
        ax.plot([r["ratio_pct_median"]], [i + off], "o", color=col, ms=5)
ax.axvline(100, color="black", lw=0.6, ls="--"); ax.axvline(0, color="black", lw=0.6)
ax.set_yticks(range(4)); ax.set_yticklabels(cs); ax.invert_yaxis()
ax.set_xlabel("ECHO가 메운 SFT 격차 비율 (%), 95% 구간(-150에서 300으로 자름)")
ax.legend(fontsize=8)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_gap_ratio.png", dpi=160); plt.close(fig)
print("ok")
