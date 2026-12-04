"""우리가 그린 그래프 세 장 (matplotlib). digitize_results.json, recompute_results.json, minimal_impl.py를 읽는다.
  own_fig5_scaling.png : 그림 5에서 읽은 미세조정 대 검증(6B, 175B)과 3회 실행 점, 학습 집합 크기별
  own_best_of_n_peak.png : 그림 7a 읽은 곡선(점)과 점수 모형의 정확식 곡선(오답 분산비 r별). 정점과 하락이 r에 얼마나 민감한가
  own_topk_vote.png : 그림 7b 읽은 곡선과 상위 k 투표 토이(오답 분포 가정)
실행: python3 -I analysis/plot_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as mi  # noqa: E402

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, RED, GRAY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#888888", "#2e8b57", "#d9822b"
R = json.load(open(HERE / "recompute_results.json"))
D = json.load(open(HERE / "digitize_results.json"))

# 1. 그림 5
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, name in zip(axs, ["6B", "175B"]):
    rows = R["fig5"][name]
    xs = sorted(int(x) for x in rows)
    ax.plot(xs, [rows[str(x)]["ft_mean"] for x in xs], "o-", color=GRAY, label="미세조정 (T=0)")
    ax.plot(xs, [rows[str(x)]["ver_mean"] for x in xs], "s-", color=BLUE, label="검증 (100개 중 선택)")
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels(["500", "1K", "2K", "4K", "7.5K"])
    ax.set_title(f"{name}  (그림 5에서 읽음)"); ax.set_xlabel("학습 집합 크기"); ax.grid(alpha=0.3)
    cr = R["fig5_crossover"][name]["crossover_interp"]
    if cr:
        ax.axvline(cr, color=RED, ls=":", lw=1); ax.text(cr * 1.03, 5, f"교차 약 {cr:,.0f}", color=RED, fontsize=8)
axs[0].set_ylabel("테스트 정답률 (%)"); axs[0].legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_fig5_scaling.png", dpi=150); plt.close(fig)

# 2. best-of-N 정점
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
Ns = np.unique(np.round(np.logspace(0, 6, 60)).astype(int))
for r, c in ((1.0, GREEN), (1.1, BLUE), (1.2, ORANGE), (1.3, RED), (1.5, "#7a3b8f")):
    ax.plot(Ns, 100 * np.array(mi.best_of_n_curve(0.3, Ns, 1.5, r)), color=c, label=f"오답 분산비 r={r}")
ax.axhline(30, color=GRAY, ls=":", lw=1); ax.text(1.2, 31, "N=1 (p=0.3)", color=GRAY, fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("후보 수 N"); ax.set_ylabel("best-of-N 정답률 (%)")
ax.set_title("점수 모형의 정확식 (한 문제, p=0.3, 분리도 d=1.5)", fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax = axs[1]
cur = R["fig7a"]["curve"]
xs = sorted(int(x) for x in cur)
ax.plot(xs, [cur[str(x)] for x in xs], "o-", color=BLUE, label="그림 7a에서 읽음 (6B 검증)")
sd = R["fig7a"]["subsets"]
ax.errorbar([x for x in xs if sd[str(x)]["sd_pp"]], [cur[str(x)] for x in xs if sd[str(x)]["sd_pp"]], yerr=[sd[str(x)]["sd_pp"] for x in xs if sd[str(x)]["sd_pp"]], fmt="none", ecolor=GRAY, capsize=2, label="부분 집합 하나의 표준편차")
fit = R["fit_fig7a_qualitative"]
ax.plot([25, 50, 100, 200, 400, 800, 1600, 3200], [100 * v for v in fit["curve"]], "--", color=RED, label=f"점수 모형 맞춤 (RMSE {fit['rmse_pp']:.1f}%p)")
ax.set_xscale("log"); ax.set_xlabel("후보 수 N"); ax.set_ylabel("테스트 정답률 (%)"); ax.set_title("논문 곡선과 정성 비교", fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_best_of_n_peak.png", dpi=150); plt.close(fig)

# 3. 상위 k 투표
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
cols = [GRAY, BLUE, GREEN, ORANGE, RED, "#7a3b8f"]
for (comp, v), c in zip(R["fig7b"].items(), cols):
    pts = v["points"]; axs[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, ms=3, label=f"{comp}개")
axs[0].set_xscale("log"); axs[0].set_title("그림 7b에서 읽음 (6B 검증)", fontsize=9); axs[0].set_xlabel("투표에 참여하는 상위 표본 수 k"); axs[0].set_ylabel("테스트 정답률 (%)"); axs[0].legend(fontsize=7, title="완성 수"); axs[0].grid(alpha=0.3)
for (key, v), c in zip([(k, v) for k, v in R["topk_toy"].items() if k.startswith("rho=0.3")], [BLUE, GREEN, RED]):
    ks = sorted(int(k) for k in v["acc_pct"]); axs[1].plot(ks, [v["acc_pct"][str(k)] for k in ks], "o-", color=c, ms=3, label=key.split(",")[1])
axs[1].set_xscale("log"); axs[1].set_title("토이: 점수 모형(d=1.5, r=1.3) + 오답 집중(rho=0.3)", fontsize=9); axs[1].set_xlabel("k"); axs[1].legend(fontsize=7); axs[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_topk_vote.png", dpi=150); plt.close(fig)
print("saved", [p.name for p in FIG.iterdir()])
