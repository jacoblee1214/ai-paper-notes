"""우리가 그린 그래프 세 장 (matplotlib). recompute_figures_results.json을 읽는다.
  own_flops_exchange.png : 식 (Sec 7) 작은 모델 추론 배수 k(R)와 논문의 세 R 값, 예측 난이도 추정 비용(2048 생성)이 들어가는 R
  own_vs_14x.png         : 그림 9에서 읽은 구간별 (계산 최적 점수 - 14배 큰 모델 점수)와 표본 오차 띠(구간당 100문항)
  own_efficiency.png     : 그림 4·8에서 읽은 compute-optimal 이득(같은 예산의 기준선 대비 %p)과 표본 오차 띠
실행: python3 -I analysis/plot_figures.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(HERE / "recompute_figures_results.json"))
BLUE, RED, GRAY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#888888", "#2e8b57", "#d9822b"

# 1. FLOPs 대응식
fig, ax = plt.subplots(figsize=(6.6, 4.2))
Rs = np.logspace(-2.3, 1.8, 300)
for M, col in ((14, BLUE), (4, GREEN)):
    ax.plot(Rs, M + 3 * (M - 1) / Rs, color=col, label=f"M = {M}")
for r, k in ((0.16, 257.8), (0.79, 63.4), (22, 15.8)):
    ax.scatter([r], [k], color=RED, zorder=5)
    ax.annotate(f"R={r}\nk={k:g}", (r, k), textcoords="offset points", xytext=(6, 6), fontsize=8)
ax.axhline(2048, color=GRAY, ls="--", lw=1)
ax.annotate("예측 난이도 추정: 문항당 2048 생성 (R<0.019에서만 예산 안)", (0.006, 2048), textcoords="offset points", xytext=(0, 4), fontsize=8, color=GRAY)
ax.axvline(0.0192, color=GRAY, ls=":", lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("R = 추론 토큰 / 사전학습 토큰"); ax.set_ylabel("k = 작은 모델 추론 계산 배수 (M배 큰 모델과 FLOPs 동일)")
ax.set_title("Sec 7 대응식: k = M + 3(M-1)/R"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_flops_exchange.png", dpi=170); plt.close(fig)

# 2. 14배 모델 대 compute-optimal
rows = R["fig9"]["rows"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, method, title in zip(axes, ("revisions", "search"), ("수정(revisions)", "PRM 검색(search)")):
    for j, (Rk, col) in enumerate((("R=0.16", BLUE), ("R=0.79", GREEN), ("R=22", RED))):
        xs, ys, es = [], [], []
        for b in range(1, 6):
            r = next(x for x in rows if x["method"] == method and x["R"] == Rk and x["bin"] == b)
            p1, p2 = r["ttc"] / 100, r["star"] / 100
            e = 1.96 * math.sqrt(max(p1 * (1 - p1), 1e-4) / 100 + max(p2 * (1 - p2), 1e-4) / 100) * 100
            xs.append(b + (j - 1) * 0.2); ys.append(r["diff_pp"]); es.append(e)
        ax.errorbar(xs, ys, yerr=es, fmt="o", color=col, capsize=3, label=Rk + " (k=" + str({"R=0.16": 258, "R=0.79": 63, "R=22": 16}[Rk]) + ")")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("난이도 구간 (1 쉬움, 5 어려움; 구간당 100문항)")
    ax.set_title(title); ax.grid(alpha=0.3)
axes[0].set_ylabel("작은 모델 + 추론 계산  -  14배 큰 모델 (%p)")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("그림 9에서 읽은 FLOPs 대응 비교. 막대는 비짝 95% 구간(두 값 모두 이항 분산 가정, 보수적)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_vs_14x.png", dpi=170); plt.close(fig)

# 3. compute-optimal 이득
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
f4 = R["fig4_search"]
for key, lab, col in (("oracle_vs_prm_bon", "오라클 난이도", BLUE), ("predicted_vs_prm_bon", "예측 난이도", ORANGE)):
    xs = [r["co_budget"] for r in f4[key]]; ys = [r["gain_pp_same_budget"] for r in f4[key]]
    axes[0].plot(xs, ys, "o-", color=col, label=lab)
f8 = R["fig8_revisions"]
for key, lab, col in (("oracle_vs_parallel_bonw", "오라클 난이도", BLUE), ("predicted_vs_parallel_bonw", "예측 난이도", ORANGE)):
    xs = [r["co_budget"] for r in f8[key]]; ys = [r["gain_pp_same_budget"] for r in f8[key]]
    axes[1].plot(xs, ys, "o-", color=col, label=lab)
for ax, t, n in zip(axes, ("검색: PRM 최선 N 가중 대비", "수정: 병렬 최선 N 가중 대비"), (500, 500)):
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(-2.1 * 1.96 / 1.96 * 1, 2.1, color=GRAY, alpha=0.15, label="한 점의 표준오차 +-2.1%p")
    ax.set_xscale("log", base=2); ax.set_xlabel("생성 예산 N"); ax.set_ylabel("같은 예산에서의 정확도 이득 (%p)")
    ax.set_title(t); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.suptitle("그림 4, 8에서 읽은 compute-optimal 이득. 회색 띠는 MATH 500문항 한 점의 표준오차(비짝)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_efficiency.png", dpi=170); plt.close(fig)
print("wrote 3 figures")
