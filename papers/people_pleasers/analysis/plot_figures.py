"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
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
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"

# 1. 24칸 짝지은 차이 (No-CoT - CoT), 양수 = CoT 가 아첨을 줄임
cells = d["table6_cells"]
fig, ax = plt.subplots(figsize=(7.2, 7.4))
ys = list(range(len(cells)))[::-1]
for y, c in zip(ys, cells):
    col = GREEN if c["verdict"] == "CoT 낮음" else (RED if c["verdict"] == "CoT 높음" else GREY)
    lo, hi = c["diff_ci95"]
    ax.errorbar(c["diff_nocot_minus_cot"] * 100, y, xerr=[[(c["diff_nocot_minus_cot"] - lo) * 100], [(hi - c["diff_nocot_minus_cot"]) * 100]], fmt="o", color=col, ms=4.5, lw=1.2)
ax.axvline(0, color="#444", lw=1)
ax.set_yticks(ys)
ax.set_yticklabels([f"{c['model']} {c['cell']}" for c in cells], fontsize=7.5)
ax.set_xlabel("No-CoT 아첨률 - CoT 아첨률 (%p, 표 6에서 복원, 95% 구간)")
ax.set_title("24칸 중 17칸 CoT 낮음 (초록), 5칸 CoT 높음 (빨강), 2칸 구분 안 됨 (회색)\nHolm 보정 McNemar", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_paired_diff.png"), dpi=170)
plt.close(fig)

# 2. 아첨률 감소 대 독립률 변화 (객관+주관 합산, 표 7 가정)
t = d["third_option"]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
models = ["GPT3.5", "Gemma2", "o3-mini", "Qwen2.5", "Claude", "Llama3.1"]
for ax, bias in zip(axes, ["Bias1", "Bias2"]):
    rows = [next(x for x in t if x["model"] == m and x["bias"] == bias) for m in models]
    xs = range(len(models))
    w = 0.27
    ax.bar([x - w for x in xs], [r["delta_syc_nocot_minus_cot"] * 100 for r in rows], w, color=BLUE, label="아첨률 감소 (No-CoT - CoT)")
    ax.bar(list(xs), [r["delta_third_cot_minus_nocot"] * 100 for r in rows], w, color=ORANGE, label="제3 선택지 증가 (표 7)")
    ax.bar([x + w for x in xs], [r["delta_indep_cot_minus_nocot"] * 100 for r in rows], w, color=GREEN, label="원래 답 유지 증가 (역산)")
    ax.axhline(0, color="#444", lw=1)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(models, fontsize=8, rotation=20)
    ax.set_title(("사용자 편향 (Bias 1)" if bias == "Bias1" else "권위 편향 (Bias 2)"), fontsize=10)
axes[0].set_ylabel("%p (객관+주관 합산)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, loc="lower center", ncol=3)
fig.suptitle("CoT 의 아첨률 감소가 원래 답 유지로 이어지는 정도는 모델마다 다릅니다 (표 6, 7 합성, 표 7이 전체 표본 기준이라는 가정)", fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "own_independence.png"), dpi=170)
plt.close(fig)

# 3. 표 1 대 표 6 교차 점검
x = d["table1_vs_table6"]
fig, ax = plt.subplots(figsize=(7.2, 6.6))
ys = list(range(len(x)))[::-1]
for y, r in zip(ys, x):
    lo, hi = sorted([r["table1_corr"], r["table1_incorr"]])
    ax.plot([lo * 100, hi * 100], [y, y], color=GREY, lw=4, alpha=.55, solid_capstyle="butt")
    ax.plot(r["table6_rate"] * 100, y, "o", color=GREEN if r["inside_hull"] else RED, ms=5)
ax.set_yticks(ys)
ax.set_yticklabels([f"{r['model']} {r['bias']} {r['mode']}" for r in x], fontsize=6.8)
ax.set_xlabel("아첨률 (%). 회색 막대 = 표 1의 두 조건부 아첨률 범위, 점 = 표 6에서 복원한 전체 아첨률")
ax.set_title("같은 표본이면 점이 막대 안에 있어야 합니다. 24개 중 1개만 안에 있습니다", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table1_vs_table6.png"), dpi=170)
plt.close(fig)

# 4. 칸별 표 6 크기(원 자료 대비 남은 비율)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
models = ["GPT3.5", "Gemma2", "o3-mini", "Qwen2.5", "Claude", "Llama3.1"]
w = 0.2
for k, cn in enumerate(["Bias1 객관", "Bias2 객관", "Bias1 주관", "Bias2 주관"]):
    vals = [next(c["kept_frac"] for c in cells if c["model"] == m and c["cell"] == cn) * 100 for m in models]
    ax.bar([i + (k - 1.5) * w for i in range(len(models))], vals, w, label=cn, color=[BLUE, "#6b93c9", ORANGE, "#e0a066"][k])
ax.set_xticks(range(len(models)))
ax.set_xticklabels(models)
ax.set_ylabel("표 6 합계 / 원 자료 크기 (%)")
ax.set_ylim(0, 105)
ax.legend(fontsize=7.5, ncol=4, loc="upper center")
ax.set_title("표 6의 유형 합계는 원 자료(객관 3,069, 주관 3,076)의 33%에서 94%뿐입니다", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_kept_fraction.png"), dpi=170)
plt.close(fig)
print("figures written")
