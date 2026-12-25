"""우리가 그린 그래프 네 장 (matplotlib). 입력: elo_results.json, bench_results.json, fig9_points.json, data_results.json.
출력: report/figures/own_*.png    실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = ["Apple SD Gothic Neo", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tables import ARENA, T1  # noqa: E402

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
E = json.load(open(HERE / "elo_results.json"))
F9 = json.load(open(HERE / "fig9_points.json"))
D = json.load(open(HERE / "data_results.json"))
C = {"API": "#8c8c8c", "open-weight": "#4c72b0", "open+data": "#55a868", "Molmo": "#dd8452"}

# 1. 학술 평균 대 사람 선호 Elo (왼쪽), 자체 평가 대 Chatbot Arena (오른쪽)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
ax = axs[0]
for g, col in C.items():
    xs = [r[3] for r in T1 if r[1] == g]
    ys = [r[4] for r in T1 if r[1] == g]
    ax.scatter(xs, ys, c=col, s=34, label={"API": "API 전용", "open-weight": "가중치 공개", "open+data": "가중치+데이터 공개", "Molmo": "Molmo"}[g])
for r in T1:
    if r[0] in ("Molmo-72B", "GPT-4o-0513", "Qwen2-VL-72B", "Gemini 1.5 Pro", "Claude-3.5 Sonnet", "Molmo-7B-D"):
        ax.annotate(r[0], (r[3], r[4]), fontsize=7, xytext=(3, 3), textcoords="offset points")
fit = E["elo_vs_avg"]["fit_non_molmo"]
xs = np.linspace(40, 82, 10)
ax.plot(xs, fit["intercept"] + fit["slope_elo_per_point"] * xs, "k--", lw=1, label="Molmo 제외 23개 직선")
ax.axhspan(1077 - 4.5, 1077 + 4.5, color="#dd8452", alpha=0.15)
ax.set_xlabel("표 1의 11개 벤치마크 평균")
ax.set_ylabel("자체 사람 선호 Elo (표 1)")
ax.set_title("평균 대 Elo: Molmo는 직선보다 14~22 위")
ax.legend(fontsize=7, loc="lower right")
ax = axs[1]
a = np.array([[x[1], x[2]] for x in ARENA], dtype=float)
err = np.array([[x[3], x[4]] for x in ARENA], dtype=float).T
for i, x in enumerate(ARENA):
    col = C["Molmo"] if x[0].startswith("Molmo") else "#4c72b0"
    ax.errorbar(a[i, 0], a[i, 1], yerr=[[err[1][i]], [err[0][i]]], fmt="o", color=col, capsize=2)
    ax.annotate(x[0], (a[i, 0], a[i, 1]), fontsize=7, xytext=(4, -9), textcoords="offset points")
lo, hi = 960, 1090
ax.plot([lo, hi], [lo + 90, hi + 90], color="#bbb", lw=1)
ax.set_xlabel("자체 Elo (표 1)")
ax.set_ylabel("Chatbot Arena 영어 시각 점수 (표 9, 95% 구간)")
ax.set_title(f"같은 모델 {len(ARENA)}개: Spearman {E['arena_cross']['spearman']}")
fig.tight_layout()
fig.savefig(FIG / "own_elo_vs_avg_arena.png", dpi=150)
plt.close(fig)

# 2. 표 5 승률(동점 제외)과 가정한 표본 수의 Wilson 구간
fig, ax = plt.subplots(figsize=(8.5, 4.4))
t5 = E["table5"][::-1]
y = np.arange(len(t5))
for i, r in enumerate(t5):
    lo5, hi5 = r["N500_ci"]
    lo1, hi1 = r["N1000_ci"]
    ax.plot([lo5, hi5], [i, i], color="#bbbbbb", lw=6, solid_capstyle="butt")
    ax.plot([lo1, hi1], [i, i], color="#4c72b0", lw=3, solid_capstyle="butt")
    ax.plot(r["win_excl_ties_pct"], i, "o", color="#dd8452", ms=6)
ax.axvline(50, color="k", lw=1, ls="--")
ax.set_yticks(y)
ax.set_yticklabels([r["model"] for r in t5], fontsize=8)
ax.set_xlabel("Molmo-7B-D 기본 대비 승률 (동점 제외, %)")
ax.set_title("표 5 승률의 95% 구간 (회색 N=500, 파랑 N=1000 가정)")
fig.tight_layout()
fig.savefig(FIG / "own_table5_ci.png", dpi=150)
plt.close(fig)

# 3. 그림 9 재현: 점 22개와 최저점 제외 적합
pts = np.array(F9["points_capF1_11avg"])
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.scatter(pts[:, 0], pts[:, 1], s=26, color="#4c72b0")
xs = np.linspace(46, 55, 10)
ax.plot(xs, F9["fit"]["intercept"] + F9["fit"]["slope"] * xs, color="#c44e52", label=f"전체 22개 r={F9['pearson']}")
low = pts[np.argmin(pts[:, 1])]
b = np.array([p for p in pts if not (p[0] == low[0] and p[1] == low[1])])
sl, ic = np.polyfit(b[:, 0], b[:, 1], 1)
ax.plot(xs, ic + sl * xs, color="#55a868", ls="--", label=f"최저점 제외 21개 r={F9['pearson_without_lowest']}")
ax.set_xlabel("cap F1 (사전학습 뒤)")
ax.set_ylabel("11-avg")
ax.set_title("그림 9를 PDF 벡터에서 읽어 다시 계산")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_fig9_recompute.png", dpi=150)
plt.close(fig)

# 4. PixMo-Count 구성: 클래스 점유와 누출
cr = D.get("pixmo_count_release")
if cr:
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax = axs[0]
    names = ["검증", "테스트", "훈련"]
    sp = [cr["val"]["share_people"], cr["test"]["share_people"], cr["train"]["share_people"]]
    ax.bar(names, [100 * s for s in sp], color="#4c72b0", width=0.5)
    for i, s in enumerate(sp):
        ax.text(i, 100 * s + 1, f"{100 * s:.0f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 80)
    ax.set_ylabel("people 클래스 비율 (%)")
    ax.set_title("PixMo-Count의 people 비중")
    ax = axs[1]
    ps = D["pixmo_points_eval_release"]["points_hist"]
    ks = sorted(int(k) for k in ps)
    ax.bar([str(k) for k in ks], [ps[str(k)] for k in ks], color="#dd8452")
    ax.set_xlabel("항목당 정답 점 수")
    ax.set_ylabel("항목 수 (공개 436개)")
    ax.set_title("PixMo-Points-Eval: 단일 대상 72%")
    fig.tight_layout()
    fig.savefig(FIG / "own_pixmo_composition.png", dpi=150)
    plt.close(fig)
print("figures:", sorted(p.name for p in FIG.glob("own_*.png")))
