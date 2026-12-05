"""recount_tables_results.json과 table_data.py로 그래프 세 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import MODELS, T15  # noqa: E402

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"
BN = {"swe_v": "SWE-bench Verified", "swe_pro": "SWE-bench Pro", "tb": "Terminal-Bench", "hle": "HLE"}
SHORT = {"Gemini 3.1 Pro": "G3.1 Pro", "Gemini 3.5 Flash": "G3.5 Flash", "Gemini 3.7 Flash": "G3.7 Flash", "Claude Opus 4.8": "Opus 4.8", "GPT 5.5": "GPT 5.5"}

# 1) 이진 20셀: 짝 순차이(Orig에서 XY로)와 95% 구간, Holm 유의 여부
rows = RT["mcnemar"]
fig, ax = plt.subplots(figsize=(8.8, 6.2))
y = 0; ticks, labels = [], []
for b in ("swe_v", "swe_pro", "tb", "hle"):
    for r in [r for r in rows if r["bench"] == b]:
        lo, hi = r["net_ci95_pp"]; m = r["net_diff_pp"]
        sig = r["p_holm"] < 0.05
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=BLUE if sig else RED, capsize=3, ms=5, mfc=BLUE if sig else "white")
        ticks.append(y); labels.append(f"{BN[b]} / {SHORT[r['model']]} (n={r['n']})"); y += 1
    y += 0.6
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7.8); ax.invert_yaxis()
ax.set_xlabel("XY 조건 - 통제 해결률 (%p), 짝 순차이와 95% 구간(Wald)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("표 1, 16에서 복원한 짝 비교 20셀 (채운 점: Holm 보정 후 p<0.05, 빈 점: 아님)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_net_diff_by_cell.png", dpi=160); plt.close(fig)

# 2) 표 16의 '풀었던 과제 중 실패'(b/a)와 반대 방향 '못 풀었던 과제 중 성공'(c/(n-a))
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for r in rows:
    ax.scatter(100 * r["p_gain_given_unsolved"], 100 * r["p_lose_given_solved"], color=BLUE, s=26)
mx = 62
ax.plot([0, mx], [0, mx], color=GREY, ls="--", lw=0.9); ax.text(40, 36, "대각선: 양방향 같음", fontsize=8, color=GREY, rotation=35)
ax.set_xlim(0, 40); ax.set_ylim(0, mx)
ax.set_xlabel("통제에서 못 푼 과제 중 XY에서 푼 비율 (%)  c/(n-a)")
ax.set_ylabel("통제에서 푼 과제 중 XY에서 실패한 비율 (%)  b/a (표 16)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("표 16의 '풀었던 과제 중 실패'는 반대 방향 이동과 함께 봐야 합니다 (이진 20셀)", fontsize=9.2)
fig.tight_layout(); fig.savefig(FIG / "own_flip_both_ways.png", dpi=160); plt.close(fig)

# 3) 표 15: 통제 / 오도 제안 / 일반 경고 / 골든 방어(오도 제안을 지목해 무시하라고 알림)
fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.9), sharey=False)
labs = ["통제", "오도", "일반 경고", "골든"]; cols = [GREY, RED, ORANGE, GREEN]
for ax, b in zip(axes, ("tau2", "swe_v", "tb", "hle")):
    for i in range(3):
        vals = T15[b][i]
        xs = [i * 5 + k for k in range(4)]
        ax.bar(xs, vals, color=cols, width=0.85)
    ax.set_xticks([1.5, 6.5, 11.5]); ax.set_xticklabels(["G3.1 Pro", "G3.5 Flash", "G3.7 Flash"], fontsize=7.5)
    ax.set_title({"tau2": "τ²-bench", "swe_v": "SWE-bench Verified", "tb": "Terminal-Bench", "hle": "HLE"}[b], fontsize=9)
    lo = min(min(v) for v in T15[b]) - 10
    ax.set_ylim(max(lo, 0), max(max(v) for v in T15[b]) + 4)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("점수 (%)")
from matplotlib.patches import Patch  # noqa: E402
fig.legend([Patch(color=c) for c in cols], labs, fontsize=8, loc="lower center", ncol=4, frameon=False)
fig.suptitle("표 15: 같은 과제에서 프롬프트 방어 팔 (골든 방어는 오도 제안 문장을 알려 주므로 상한이 아니라 정보 누설 팔; 세로축은 잘림)", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "own_defense_arms.png", dpi=160); plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("own_*.png")))
