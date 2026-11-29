"""그래프 세 장 -> report/figures/own_*.png. 세 *_check.py를 먼저 실행할 것. 실행: python3 analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
B = json.load(open(HERE / "budget_control_results.json"))
T = json.load(open(HERE / "table_stats_results.json"))
P = json.load(open(HERE / "param_memory_results.json"))
C = {"ink": "#1b1b1a", "gray": "#8a8982", "blue": "#1f5fae", "orange": "#d9731a", "red": "#b3342b", "green": "#2e8b57"}

# 1. 그림 1(우)의 주석: 점수 차이(점)와 상대 증가(%), 그리고 같은 정확도에서의 지연 배수
ann = B["fig1_right_annotations"]
x = range(len(ann)); lab = [a["baseline_budget"] for a in ann]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.9))
a1.bar([i - 0.2 for i in x], [a["gain_pts"] for a in ann], 0.4, color=C["blue"], label="점수 차(점)")
a1.bar([i + 0.2 for i in x], [a["gain_relative_pct"] for a in ann], 0.4, color=C["orange"], label="상대 증가(%, 기준선 그림 판독)")
for i, a in enumerate(ann):
    a1.text(i - 0.2, a["gain_pts"] + 0.8, f'{a["gain_pts"]}', ha="center", fontsize=8)
    a1.text(i + 0.2, a["gain_relative_pct"] + 0.8, f'{a["gain_relative_pct"]:.0f}', ha="center", fontsize=8)
se = B["se_of_avg6_score_difference_pts"]["q=0.2"]
a1.axhspan(0, 1.96 * se, color=C["gray"], alpha=0.25, label="6개 평균 차의 95% 잡음대 ±3.4(q=0.2 가정)")
a1.set_xticks(list(x)); a1.set_xticklabels(["1k", "4k", "16k", "64k"]); a1.set_xlabel("기준선(30B-30B)의 사고 토큰 예산")
a1.set_title("'정확도 16%'는 1k에서만, 점수 차이(점)", fontsize=9.5); a1.legend(fontsize=7, loc="upper right")
a2.bar(list(x), [a["speedup_same_accuracy"] for a in ann], 0.5, color=C["green"])
for i, a in enumerate(ann):
    a2.text(i, a["speedup_same_accuracy"] + 0.03, f'{a["speedup_same_accuracy"]}x', ha="center", fontsize=8.5)
a2.set_ylim(1, 2.1); a2.set_xticks(list(x)); a2.set_xticklabels(["1k", "4k", "16k", "64k"])
a2.set_xlabel("같은 정확도가 되는 기준선 예산"); a2.set_title("'지연 1.9배'는 4k 정확도에서, 다른 동작점", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_budget_gain.png", dpi=170); plt.close(fig)

# 2. 표 1: 12B, 23B 대 Qwen3-30B-A3B 차이와 95% 한계(최악 상한, q=0.2)
import math
fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.3), sharey=True)
for ax, key, title in zip(axes, ("E23_vs_Qwen3_30B", "E12_vs_Qwen3_30B"), ("Elastic-23B - Qwen3-30B-A3B", "Elastic-12B - Qwen3-30B-A3B")):
    rows = T["paired_bounds"][key]
    names = list(rows.keys())
    for i, n in enumerate(names):
        r = rows[n]; d = r["diff_pts"]
        lo, hi = r["ci95_upper_bound_pts"]
        ax.plot([lo, hi], [i, i], color=C["gray"], lw=2.2, alpha=0.5, solid_capstyle="butt")
        w = 1.96 * r["se_pts_if_discordant_20pct"]
        ax.plot([d - w, d + w], [i, i], color=C["blue"], lw=2.2, solid_capstyle="butt")
        ax.plot([d], [i], "o", color=C["red"] if r["excludes_zero_even_in_worst_case"] else C["ink"], ms=5)
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
    ax.set_title(title, fontsize=9.5); ax.set_xlabel("점수 차(점)")
fig.text(0.5, 0.01, "회색: 최악 한계 95%, 파랑: q=0.2 가정 95%, 붉은 점: 최악 한계에서도 0과 구별", ha="center", fontsize=8)
fig.suptitle("같은 크기 독립 기준이 아니라 30B 모델과 비교: 12B는 4칸에서 12-28점 낮음", fontsize=10)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "own_vs_qwen.png", dpi=170); plt.close(fig)

# 3. 크기 비 대 속도 비
v = P["variants"]
fig, ax = plt.subplots(figsize=(7.4, 3.9))
cats = ["총 파라미터 비", "활성 파라미터 비", "표 2 최대 배치 비", "표 2 처리량 속도 향상"]
vals23 = [v["23B"]["ratio_to_30b_total"], P["flops_ratio_vs_30b"]["23B"], 108 / 36, 1.8]
vals12 = [v["12B"]["ratio_to_30b_total"], P["flops_ratio_vs_30b"]["12B"], 224 / 36, 2.4]
for j, (vals, lab, col) in enumerate([(vals23, "23B (30B 대비)", C["blue"]), (vals12, "12B (30B 대비)", C["orange"])]):
    ax.bar([i + (j - 0.5) * 0.36 for i in range(4)], vals, 0.36, color=col, label=lab)
    for i, y in enumerate(vals):
        ax.text(i + (j - 0.5) * 0.36, y + 0.08, f"{y:.2f}", ha="center", fontsize=8)
ax.axhline(1, color=C["ink"], lw=0.8)
ax.set_xticks(range(4)); ax.set_xticklabels(cats, fontsize=8)
ax.set_title("속도 향상(1.8x, 2.4x)은 활성 파라미터 비(1.24x, 1.76x의 역수)보다 크고 최대 배치 비와 함께 커짐", fontsize=9)
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "own_size_vs_speed.png", dpi=170); plt.close(fig)
print("ok")
