"""Chameleon 분석의 자체 그래프 네 장을 그린다(논문 그림 아님). report/figures/ 에 저장.

  own_winrate.png    : 표 11–14의 승률(전체·혼합 모달·텍스트만)과 다항 부트스트랩 95% 구간, 본문 60.4%의 위치
  own_curve_gaps.png : 그림 5b·5c·6c 곡선(PDF 벡터에서 읽음)의 손실 차이(절제 쪽 - 기준 쪽)
  own_bench.png      : 표 6의 Chameleon-34B 대 Llama-2 70B 차이와 비짝지음 95% 구간(분할 크기 가정)
  own_agreement.png  : 그림 10(절대 평가 질문별)과 표 4(상대 평가)의 평가자 일치 비율

실행: python3 -I analysis/plot_figures.py   (eval_results.json, figure_curves.json, figure10_results.json, stability 계산 필요, matplotlib)
"""
import json
from math import sqrt
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
E = json.loads((HERE / "eval_results.json").read_text(encoding="utf-8"))
C = json.loads((HERE / "figure_curves.json").read_text(encoding="utf-8"))
F10 = json.loads((HERE / "figure10_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GREY, BLUE, ORANGE, GREEN, RED = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e", "#3a8a5a", "#b3261e"

# ---- 1 승률
H2 = E["H2_win_rate_intervals"]
fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
bs = ["Gemini+", "GPT-4V+", "Gemini", "GPT-4V"]
y = 0
ticks, labels = [], []
for b in bs:
    for r, col, lab in (("Overall", BLUE, "전체 1048"), ("Mixed-modal", ORANGE, "혼합 모달 441"), ("Text-only", GREEN, "텍스트만 607")):
        d = H2[f"{b}|{r}"]
        ax.errorbar(d["win_rate_%"], y, xerr=[[d["win_rate_%"] - d["ci95_%"][0]], [d["ci95_%"][1] - d["win_rate_%"]]], fmt="o", color=col, capsize=3, ms=5)
        ax.text(d["ci95_%"][1] + 0.7, y, f'{d["win_rate_%"]:.1f}', va="center", fontsize=7.5, color=INK)
        ticks.append(y)
        labels.append(f"{b} {lab}")
        y -= 1
    y -= 0.6
ax.plot([60.4], [ticks[0]], marker="x", color=RED, ms=9, mew=2)
ax.annotate("본문·초록의 60.4%", (60.4, ticks[0]), (64.2, ticks[0] + 0.6), fontsize=8, color=RED, arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
ax.axvline(50, color=GREY, lw=1, ls="--")
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel("승률 % = (승 + 0.5·무) / N, 막대 = 프롬프트 다항 부트스트랩 95% 구간", fontsize=8)
ax.set_title("Chameleon-34B의 쌍별 승률(표 11–14에서 재계산)", fontsize=10)
ax.set_xlim(40, 78)
ax.tick_params(axis="x", labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_winrate.png")
plt.close(fig)

# ---- 2 곡선 차이
def curve(name, key):
    v = np.array(C[name][key], float)
    o = np.argsort(v[:, 0], kind="stable")
    return v[o, 0], v[o, 1]


def smooth(xs, ys, grid, w):
    return np.array([ys[(xs >= g - w / 2) & (xs <= g + w / 2)].mean() if ((xs >= g - w / 2) & (xs <= g + w / 2)).any() else np.nan for g in grid])


fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), dpi=200)
panels = (
    ("fig5b_loss_qknorm", "w/o QK-norm", "w/ QK-norm", np.arange(10000, 166001, 250), 2000, "그림 5b: QK-norm 없음 - 있음 (7B)"),
    ("fig5c_loss_dropout", "w/ dropout", "w/o dropout", np.arange(8000, 72001, 250), 2000, "그림 5c: 드롭아웃 있음 - 없음 (7B)"),
    ("fig6c_loss_34b_norm_reorder", "w/ norm reordering", "w/o norm reordering", np.arange(500, 5400, 50), 200, "그림 6c: 노름 재배치 있음 - 없음 (34B)"),
)
for ax, (name, a, b, grid, w, title) in zip(axes, panels):
    xa, ya = curve(name, a)
    xb, yb = curve(name, b)
    g = smooth(xa, ya, grid, w) - smooth(xb, yb, grid, w)
    ax.plot(grid / 1000, g, color=BLUE, lw=1.4)
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("단계 (천)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("손실 차이 (읽은 값)", fontsize=8)
axes[0].text(0.03, 0.92, "120k 이후 0.02 안팎으로 벌어짐\n(치솟는 발산은 아님)", transform=axes[0].transAxes, fontsize=7.5, color=INK, va="top")
axes[1].text(0.03, 0.92, "드롭아웃이 손실을 약 0.03 높임", transform=axes[1].transAxes, fontsize=7.5, color=INK, va="top")
axes[2].text(0.03, 0.92, "재배치 쪽이 3–5k 단계에서\n0.14–0.31 높음", transform=axes[2].transAxes, fontsize=7.5, color=INK, va="top")
fig.suptitle("안정화 절제 곡선의 손실 차이 (학습 1회씩, 시드 없음)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "own_curve_gaps.png")
plt.close(fig)

# ---- 3 벤치마크
B = E["B_table6"]
rows = B["C34_vs_L70 (논문 '8개 중 5개 우위')"]["rows_[task, A, B, diff, n_assumed, p_unpaired_z, p_holm]"]
fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
for i, (t, x, yv, d, n, p, ph) in enumerate(rows[::-1]):
    pp = (x + yv) / 200
    se = 100 * sqrt(2 * pp * (1 - pp) / n)
    col = (GREEN if d > 0 else RED) if ph < 0.05 else GREY
    ax.errorbar(d, i, xerr=1.96 * se, fmt="o", color=col, capsize=3, ms=5)
    ax.text(14.2, i, f"n≈{n}", fontsize=7, va="center", color=GREY)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
ax.set_xlim(-10, 17)
ax.set_xlabel("Chameleon-34B - Llama-2 70B (점수, %p). 막대 = 비짝지음 95%, 색 = Holm 보정 후 유의(11과제)", fontsize=8)
ax.set_title("표 6: 같은 크기가 아닌 비교의 차이와 표본 오차(분할 크기는 가정)", fontsize=9.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_bench.png")
plt.close(fig)

# ---- 4 일치
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
ax = axes[0]
qs = [k for k in F10 if not k.startswith("_")]
for i, q in enumerate(qs[::-1]):
    s = F10[q]["share_%"]
    ax.barh(i, s["all"], color=BLUE, label="세 명 일치" if i == 0 else None)
    ax.barh(i, s["two"], left=s["all"], color=ORANGE, label="두 명 일치" if i == 0 else None)
    ax.barh(i, s["none"], left=s["all"] + s["two"], color=GREEN, label="불일치" if i == 0 else None)
    ax.text(s["all"] / 2, i, f'{s["all"]:.0f}', color="white", fontsize=7, ha="center", va="center")
ax.set_yticks(range(len(qs)))
ax.set_yticklabels(qs[::-1], fontsize=7.5)
ax.set_xlabel("% (그림 10 막대 길이에서 환산)", fontsize=8)
ax.set_title("절대 평가: 질문별 일치", fontsize=9)
ax.legend(fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32), frameon=False)
T4 = E["H4_agreement"]["observed"]
ax = axes[1]
names = list(T4.keys())
for i, nme in enumerate(names[::-1]):
    s = T4[nme]
    ax.barh(i, s["all3_%"], color=BLUE)
    ax.barh(i, s["two_of_three_%"], left=s["all3_%"], color=ORANGE)
    ax.barh(i, s["none_%"], left=s["all3_%"] + s["two_of_three_%"], color=GREEN)
    ax.text(s["all3_%"] / 2, i, f'{s["all3_%"]:.0f}', color="white", fontsize=7, ha="center", va="center")
rb = E["H4_agreement"]["random_annotator_baseline_%"]
ax.set_yticks(range(len(names)))
ax.set_yticklabels([f"vs {n}" for n in names[::-1]], fontsize=8)
ax.set_xlabel(f"% (표 4). 무작위 평가자면 세 명 일치 {rb['all3']:.0f}%, 불일치 {rb['none']:.0f}%", fontsize=8)
ax.set_title("상대 평가: 승·무·패 일치", fontsize=9)
for a in axes:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_agreement.png")
plt.close(fig)
print("wrote 4 figures")
