"""우리가 그린 그래프 세 장(논문 그림은 쓰지 않음). 입력: data_tables.py, recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data_tables import *  # noqa: E402

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"

# 1. 예산 대 평균 오차(757M, 1.17B 네 칸 평균). SL는 지평 수가 늘수록, RA는 같은 비용에서 지평 수가 늘수록
big = ["757M", "1.17B"]
cells = [(ds, s) for ds in T1_SL for s in big]
bud = [6.2, 18.7, 43.7, 93.7]
sl = [np.mean([T1_SL[ds][s][h] for ds, s in cells]) for h in range(4)]
ra = [np.mean([T1_RA[ds][s][h] for ds, s in cells]) for h in range(4)]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.plot(bud, sl, "o-", color=BLUE, label="scaling-law 외삽 (SL)")
ax.plot(bud, ra, "s-", color=ORG, label="반복 통제 (RA)")
for i, (x, y) in enumerate(zip(bud, sl)): ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=((-16, -4) if i in (1, 3) else (0, 7)), ha="center", color=BLUE, fontsize=8)
for i, (x, y) in enumerate(zip(bud, ra)): ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=((16, 6) if i in (1, 3) else (0, 8)), ha="center", color=ORG, fontsize=8)
ax.axhline(0.05, color=GREY, ls=":", lw=1); ax.text(7, 0.012, "점선 = 스윕 간격 0.05", ha="left", color=GREY, fontsize=8)
ax.set_xlabel("목표 토큰 대비 누적 예산 (%)  [표 5: 1, 2, 3, 4 지평]")
ax.set_ylabel("목표 최적 혼합비 예측 오차 (평균 |차|)")
ax.set_title("757M·1.17B 4칸 평균: 같은 예산에서 SL 2지평(18.7%)이 RA 1지평(6.2%)보다 낮음", fontsize=10)
ax.legend(frameon=False); ax.set_xscale("log"); ax.set_xticks(bud); ax.set_xticklabels(["6.2", "18.7", "43.7", "93.7"])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_budget_vs_error.png"), dpi=160); plt.close(fig)

# 2. 표 16: 1.17B 목표 지평 손실 곡선과 시드 잡음 띠
W = dict(r=[0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90], loss=[3.6058, 3.4138, 3.1777, 3.2998, 3.1145, 3.1098, 3.1908])
P = dict(r=[0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90], loss=[4.4201, 3.8595, 3.5539, 3.4284, 3.0449, 2.8889, 2.7339, 2.9091, 2.7141, 2.7237, 2.8684])
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.1))
for ax, D, name in [(axs[0], W, "WikiText (3.74B)"), (axs[1], P, "PubMed (3.84B)")]:
    r, L = np.array(D["r"]), np.array(D["loss"]); k = int(np.argmin(L))
    ax.plot(r, L, "o-", color=BLUE)
    ax.plot(r[k], L[k], "o", ms=11, mfc="none", mec=RED, mew=2, label=f"최소 {r[k]:.2f}")
    ax.fill_between(r, L - 0.0031, L + 0.0031, color=ORG, alpha=0.6, label="시드 범위 ±0.0031 (표 6, 다른 지평)")
    ax.set_ylim(L.min() - 0.05, min(L.max(), L.min() + 0.9) + 0.05)
    ax.set_xlabel("FineWeb 비율"); ax.set_ylabel("검증 손실"); ax.set_title(name, fontsize=10); ax.legend(frameon=False, fontsize=8)
axs[0].set_title("WikiText (3.74B): 인접 비율 손실차 중앙값 0.15", fontsize=10)
axs[1].set_title("PubMed (3.84B): 인접 비율 손실차 중앙값 0.17", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_loss_landscape.png"), dpi=160); plt.close(fig)

# 3. 대리 지평 최적 대 목표 최적(10개 구성)
rk = rc["rank_corr_across_configs"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
for ax, key, name, col in [(axs[0], "SL_H1_proxy_vs_target", "SL: 가장 작은 지평의 최적", BLUE), (axs[1], "RA_H1_proxy_vs_target", "RA: 1/16 부분표본의 최적", ORG)]:
    x, y = np.array(rk[key]["proxy"]), np.array(rk[key]["target"])
    ax.scatter(x, y, color=col, s=45)
    ax.plot([0, 1], [0, 1], color=GREY, ls=":")
    lo, hi, _ = rk[key]["ci95"]
    ax.set_title(f"{name}\nSpearman {rk[key]['spearman']:.2f} [{lo:.2f}, {hi:.2f}], 순열 p={rk[key]['perm_p']:.3f}", fontsize=9)
    ax.set_xlabel("대리 지평에서 찾은 FineWeb 비율"); ax.set_xlim(-0.03, 1.0); ax.set_ylim(0.15, 0.95)
axs[0].set_ylabel("목표 지평 최적 FineWeb 비율")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_proxy_vs_target.png"), dpi=160); plt.close(fig)
print("ok")
