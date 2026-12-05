"""RESKILL 분석 그래프 네 장(우리가 recompute_results.json에서 다시 그림). 논문 그림은 쓰지 않는다.
실행: python3 -I plot_figures.py  -> ../report/figures/own_*.png
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = {"Direct": "#8a8a85", "Hypothesis": "#d89b3c", "RESKILL": "#1f5fae"}
CELLS = ["ALFWorld/Qwen3-1.7B", "ALFWorld/Qwen2.5-3B", "ALFWorld/Qwen3-4B",
         "TextCraft/Qwen3-1.7B", "TextCraft/Qwen2.5-3B", "TextCraft/Qwen3-4B"]
LAB = [c.replace("Qwen", "Q").replace("ALFWorld/", "ALF ").replace("TextCraft/", "TC ") for c in CELLS]

# 1. 셀별 최종 성공률(Wilson 95% 구간, 비짝)
fig, ax = plt.subplots(figsize=(9, 4.2))
w = 0.26
for j, me in enumerate(("Direct", "Hypothesis", "RESKILL")):
    xs, ys, lo, hi = [], [], [], []
    for i, c in enumerate(CELLS):
        d = R["T7_wilson_final"][f"{c}/{me}"]
        xs.append(i + (j - 1) * w); ys.append(d["p"]); lo.append(d["p"] - d["ci95"][0]); hi.append(d["ci95"][1] - d["p"])
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", color=C[me], capsize=3, label=me)
ax.set_xticks(range(6)); ax.set_xticklabels(LAB, fontsize=9)
ax.set_ylabel("최종 누적 성공률(%)")
ax.set_title("셀별 최종 성공률과 비짝 Wilson 95% 구간(단일 실행, TextCraft 1.7B·3B는 N=778 가정)", fontsize=10)
ax.legend(frameon=False, fontsize=9); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "own_final_success.png", dpi=150); plt.close(fig)

# 2. 짝지은 검정 민감도: 불일치 시나리오별 Holm(12) 조정 p
scn = ["min_discordant", "discordant_10pct_of_pool", "discordant_20pct_of_pool", "max_discordant"]
slab = ["최소 불일치\n(한쪽만 이김)", "불일치 = 풀의 10%", "불일치 = 풀의 20%", "최대 불일치"]
keys = R["T4_paired_bounds"]["holm"]["all12/min_discordant"]["keys"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, vs in zip(axes, ("Direct", "Hypothesis")):
    for i, c in enumerate(CELLS):
        k = keys.index(f"{c}/vs_{vs}")
        ys = [max(1e-6, R["T4_paired_bounds"]["holm"][f"all12/{s}"]["holm"][k]) for s in scn]
        ax.plot(range(4), ys, marker="o", label=LAB[i], color=plt.cm.tab10(i))
    ax.axhline(0.05, color="#b3261e", lw=1, ls="--")
    ax.set_yscale("log"); ax.set_ylim(5e-7, 1.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ("%g" % v)))
    ax.set_xticks(range(4)); ax.set_xticklabels(slab, fontsize=7.5)
    ax.set_title(f"RESKILL 대 {vs}", fontsize=10); ax.grid(alpha=0.25)
axes[0].set_ylabel("Holm 조정 p (12 비교, 로그, 하한 1e-6로 잘림)")
axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.suptitle("불일치 쌍 수를 모르므로 시나리오별로 본 McNemar 정확 검정(점선 0.05)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_paired_sensitivity.png", dpi=150); plt.close(fig)

# 3. 예산별 격차(RESKILL - Direct)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, bench in zip(axes, ("ALFWorld", "TextCraft")):
    for i, m in enumerate(("Qwen3-1.7B", "Qwen2.5-3B", "Qwen3-4B")):
        g = R["T6_budget_gap"]["cells"][f"{bench}/{m}/vs_Direct"]["gap_by_round"]
        ax.plot(range(len(g)), g, marker="o", color=plt.cm.tab10(i), label=m)
    ax.axhline(0, color="#555", lw=0.8); ax.set_xticks(range(len(g)))
    ax.set_title(f"{bench}: RESKILL - Direct (%p)", fontsize=10); ax.set_xlabel("재시험 예산 R"); ax.grid(alpha=0.25)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("격차는 대부분 늘지만 ALFWorld Qwen2.5-3B는 R2에서 4.8%p였다가 R7에서 1.4%p로 줄어듭니다", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "own_gap_vs_budget.png", dpi=150); plt.close(fig)

# 4. 기여 분해: 셀별 Hypothesis-Direct, RESKILL-Hypothesis, 합 = RESKILL-Direct
hd = R["T3_headline"]["hyp_minus_direct"]; rh = R["T3_headline"]["delta_vs_hypothesis"]
fig, ax = plt.subplots(figsize=(9, 3.9))
x = range(6)
a = [hd[c] for c in CELLS]; b = [rh[c] for c in CELLS]
ax.bar([i - 0.2 for i in x], a, 0.38, color=C["Hypothesis"], label="Hypothesis - Direct (귀인만 얹은 몫)")
ax.bar([i + 0.2 for i in x], b, 0.38, color=C["RESKILL"], label="RESKILL - Hypothesis (후보 풀·선택·갱신 몫)")
ax.axhline(0, color="#555", lw=0.8)
ax.set_xticks(list(x)); ax.set_xticklabels(LAB, fontsize=9); ax.set_ylabel("%p")
ax.set_title("귀인만 얹은 몫은 ALFWorld 3셀에서 음수(-3.0, -1.1, -0.4)이고 TextCraft 3셀에서 양수", fontsize=10)
ax.legend(frameon=False, fontsize=8.5); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "own_decomposition.png", dpi=150); plt.close(fig)
print("wrote 4 figures to", OUT)
