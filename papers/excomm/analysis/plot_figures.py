"""표 전사값과 significance_check 결과에서 그래프 세 장을 그린다(matplotlib). 실행: python3 -I plot_figures.py"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import table_data as T

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

# 1) 벤치마크별 이득(가장 강한 병렬 기준선 대비)과 가정 s=0.3의 95% 구간
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
for ax, row in zip(axes, SG["per_benchmark_vs_strongest_parallel"]):
    cells = row["cells"]
    xs = range(len(cells))
    d = [c["d_pp"] for c in cells]
    half = [1.96 * 0.3 / math.sqrt(c["n"]) * 100 for c in cells]
    half2 = [1.96 * 0.2 / math.sqrt(c["n"]) * 100 for c in cells]
    ax.bar(xs, d, color=BLUE, alpha=0.85, zorder=2)
    ax.errorbar(xs, d, yerr=half, fmt="none", ecolor="black", capsize=3, lw=1.2, zorder=3, label="s=0.3 가정 95% 구간")
    ax.errorbar([x + 0.18 for x in xs], d, yerr=half2, fmt="none", ecolor=ORANGE, capsize=3, lw=1.2, zorder=3, label="s=0.2 가정")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{c['bench']}\nn={c['n']}" for c in cells], fontsize=7.5)
    ax.set_title(row["model"], fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("ExComm - 가장 강한 병렬 기준선 (%p)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=2)
fig.suptitle("표 2: 벤치마크별 이득과 문항 표본 오차(문항별 짝 차이 SD 가정)", fontsize=10)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(FIG / "own_gain_ci.png", dpi=170)
plt.close(fig)

# 2) 비용-정확도(그림 2에서 읽은 값)와 비용 맞춤 구간
fig, ax = plt.subplots(figsize=(6.4, 4.6))
styles = {"Independent": ("o", BLUE), "Independent + SR": ("s", "#7b4fb5"), "Tree Search": ("^", GREEN), "ExComm": ("*", RED)}
for m, pts in T.FIG2.items():
    mk, col = styles[m]
    xs = [pts[4][0], pts[8][0]]
    ys = [pts[4][1], pts[8][1]]
    ax.plot(xs, ys, color=col, lw=1, alpha=0.6)
    ax.scatter(xs, ys, marker=mk, s=110 if m == "ExComm" else 55, color=col, zorder=3, label=m)
    ax.annotate("N=4", (xs[0], ys[0]), fontsize=7, xytext=(4, -9), textcoords="offset points")
    ax.annotate("N=8", (xs[1], ys[1]), fontsize=7, xytext=(4, -9), textcoords="offset points")
cm = SG["cost_matched_aime24_gemini"]
x = cm["excomm_N4"][0]
ax.vlines(x, cm["indep_acc_at_excomm_cost_linear"], cm["indep_acc_upper_bound"], color=BLUE, lw=5, alpha=0.25)
ax.annotate("같은 비용의 Independent 추정\n68.2(현) ~ 71.5(상한)", (x, 69.8), fontsize=7.5, xytext=(14, -40), textcoords="offset points",
            arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7))
ax.set_xlabel("정규화 API 비용(그림 2에서 읽은 근사값, Independent N=4 = 1.0)")
ax.set_ylabel("AIME 2024 다수결 정확도 (%)")
ax.set_title("AIME 2024, Gemini-2.5-Flash-Lite: 비용 대비 정확도", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_cost_accuracy.png", dpi=170)
plt.close(fig)

# 3) 절제의 증분: 정확도와 오류 회복률 (누적 방식)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
labels = ["+ 일관성\n(hard)", "+ soft\nupdate", "+ 다양화"]
for ax, kind, title in zip(axes, ("acc", "rec"), ("다수결 정확도 증분 (%p)", "오류 회복률 증분 (%p)")):
    names = list(T.TABLE6[kind])
    for k, (bench, col, off) in enumerate((("AIME 2024 (n=30)", BLUE, -0.19), ("GAIA L3 (n=27)", ORANGE, 0.19))):
        d = [T.TABLE6[kind][b][k] - T.TABLE6[kind][a][k] for a, b in zip(names[:-1], names[1:])]
        xs = [i + off for i in range(3)]
        ax.bar(xs, d, width=0.36, color=col, label=bench, zorder=2)
        for x_, v in zip(xs, d):
            ax.text(x_, v + (0.4 if v >= 0 else -1.4), f"{v:+.1f}", ha="center", fontsize=7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=7.5)
fig.suptitle("표 6: 구성 요소를 하나씩 더했을 때의 변화(저자 보고 값)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_ablation.png", dpi=170)
plt.close(fig)
print("ok")
