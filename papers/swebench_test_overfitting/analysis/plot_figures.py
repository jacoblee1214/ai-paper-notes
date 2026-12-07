"""recompute_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).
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
INK, GREY, BLUE, ORANGE, LIGHT, RED = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b", "#a9c4e8", "#b3261e"


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.grid(axis=grid, color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


tb = d["B_claude_fig3_and_2x2"]["two_by_two"]["기준선 해결 228(v1 본문 50.8%, v3 순이익 +5)"]

# 1. 생성 테스트 통과 여부별 숨은 테스트 미해결률
fig, ax = plt.subplots(figsize=(7.2, 3.3))
clean(ax, "y")
labels = ["상수 바닥\n(전부 통과로 침)", "t_gen 통과\n(논문의 과적합률)", "t_gen 실패"]
vals = [tb["base_unresolved_pct"], tb["pass_unresolved_pct"], tb["fail_unresolved_pct"]]
lo = [None, tb["pass_unresolved_wilson"][0], tb["fail_unresolved_wilson"][0]]
hi = [None, tb["pass_unresolved_wilson"][1], tb["fail_unresolved_wilson"][1]]
cols = [GREY, ORANGE, BLUE]
for i, (v, c) in enumerate(zip(vals, cols)):
    ax.bar(i, v, 0.55, color=c)
    ax.text(i + (0.33 if lo[i] is not None else 0), v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    if lo[i] is not None:
        ax.plot([i, i], [lo[i], hi[i]], color=INK, lw=1.4)
        ax.plot([i - 0.07, i + 0.07], [lo[i]] * 2, color=INK, lw=1.4)
        ax.plot([i - 0.07, i + 0.07], [hi[i]] * 2, color=INK, lw=1.4)
ax.set_xticks(range(3))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("숨은 테스트 미해결 비율 (%)", color=INK)
ax.set_ylim(0, 100)
ax.set_title("t_gen 통과는 미해결률을 49%에서 22%로 낮춥니다 (Claude-3.7, 449문항, Wilson 95%)", fontsize=9.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_filter_rates.png"), dpi=170)
plt.close(fig)

# 2. 정제 루프 입력 220건의 흐름
fl = d["B_claude_fig3_and_2x2"]["rq2_flow"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
clean(ax, "x")
rows = [("루프 입력 220건 중\n처음부터 해결", fl["already_resolved"][0], BLUE),
        ("  그중 해결에서 미해결로\n  (손실)", fl["lost_among_already_resolved"][0], RED),
        ("처음 미해결 171건 중\n해결로 (이득)", fl["gained_among_unresolved"][0], "#2e7d32"),
        ("새로 t_gen 통과 22건 중\n정제 뒤 여전히 미해결", 14, ORANGE),
        ("  그중 정제 전에도 미해결\n  (최소)", 13, ORANGE)]
for i, (lab, v, c) in enumerate(rows[::-1]):
    ax.barh(i, v, 0.6, color=c)
    ax.text(v + 1, i, str(v), va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5)
ax.set_xlabel("문항 수", color=INK)
ax.set_xlim(0, 60)
ax.set_title("'늘어난 과적합' 14건의 거의 전부는 정제 전에도 숨은 테스트에서 실패했습니다", fontsize=9.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_refinement_flow.png"), dpi=170)
plt.close(fig)

# 3. 오라클 층: 생성 테스트 통과 후 숨은 실패, 숨은 통과 후 개발자 테스트 실패 / 차분 테스트, 449 안팎의 차분
ps = d["E_repo_cluster_and_patchdiff"]["patchdiff_by_subset"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
clean(ax, "x")
items = [
    ("1층 생성 테스트 통과 → 숨은 테스트 실패\n(이 논문, Claude-3.7)", 21.8, [17.0, 27.6], ORANGE),
    ("1층 같은 지표, GPT-4o\n(이 논문)", 33.0, [26.4, 40.2], ORANGE),
    ("2층 숨은 테스트 통과 → 개발자 테스트 실패\n(PatchDiff, 449문항 안)", ps["pooled_in449"]["incorrect"][1], ps["pooled_in449"]["incorrect"][2], BLUE),
    ("2층 숨은 테스트 통과 → 정답과 다르게 동작\n(PatchDiff, 449문항 안)", ps["pooled_in449"]["suspicious"][1], ps["pooled_in449"]["suspicious"][2], BLUE),
    ("2층 같은 지표, 449 밖 51문항\n(PatchDiff)", ps["pooled_out"]["suspicious"][1], ps["pooled_out"]["suspicious"][2], LIGHT),
]
for i, (lab, v, ci, c) in enumerate(items[::-1]):
    ax.barh(i, v, 0.6, color=c)
    ax.plot(ci, [i, i], color=INK, lw=1.4)
    ax.text(ci[1] + 1, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([x[0] for x in items[::-1]], fontsize=8)
ax.set_xlabel("비율 (%), 선은 Wilson 95% 구간", color=INK)
ax.set_xlim(0, 70)
ax.set_title("두 연구는 다른 층을 셉니다: 거짓 통과가 층마다 남습니다", fontsize=9.5, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_oracle_layers.png"), dpi=170)
plt.close(fig)
print("saved figures")
