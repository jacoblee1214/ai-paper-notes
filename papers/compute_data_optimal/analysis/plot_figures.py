"""우리가 그린 그래프 세 장(논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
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

# 1. 같은 공개 점에서 다시 맞춘 R*(TPP=20)의 N 의존과 구간, 논문 그림 8 값과 비교
fig, ax = plt.subplots(figsize=(8.6, 4.6))
NS = [30e6, 600e6, 3e9, 7e9]
keys = [f"N={n:.0e}" for n in NS]
C = rc["C_public_points_refit"]["subsets"]
styles = [("dc182_only", "공개 182점만", BLUE, -0.04), ("all", "182점 + Chinchilla C4 54점", ORG, 0.0), ("epochs<=16", "위에서 16에폭 이하", GRN, 0.04)]
for name, lab, col, off in styles:
    if name not in C:
        continue
    b = C[name]["bootstrap_cd"]["R_star_TPP20"]
    pt = np.array([b[k]["point"] for k in keys]); lo = np.array([b[k]["lo"] for k in keys]); hi = np.array([b[k]["hi"] for k in keys])
    x = np.array(NS) * 10 ** off
    ax.errorbar(x, pt, yerr=[pt - lo, hi - pt], fmt="o-", color=col, capsize=3, label=lab + " (CD 식, 부트스트랩 95%)")
    rconst = C[name]["bootstrap_cd"]["R_const"]
    ax.axhline(rconst["point"], color=col, ls=":", lw=1)
# 논문 그림 8 (TPP=20) 반복 행
fig8 = [12, 8.8, 5.4, 4.1, 3.4, 2.7, 1.7, 1.2]
nf = [30e6, 60e6, 190e6, 370e6, 600e6, 1e9, 3e9, 7e9]
ax.plot(nf, fig8, "s--", color=RED, label="논문 그림 8 (반복, TPP=20)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e9:g}B" if v >= 1e9 else f"{v/1e6:g}M"))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.set_xlabel("모델 크기 N (파라미터)"); ax.set_ylabel("포화 한계 R* (고유 토큰의 배수)")
ax.set_title("공개 점에서 다시 맞춘 R*(N): 점선은 상수 R* 적합(Muennighoff형)")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_rstar_public_refit.png"), dpi=150); plt.close(fig)

# 2. 논문 안 수치 일치: 표 1 대 표 2 대 그림 8 (패러프레이즈 log K와 σ)
A = rc["A_printed_numbers"]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
ax = axs[0]
labels = ["표 1 점추정", "표 2 (k=15)", "그림 8 재적합"]
vals = [30.50, 31.02, A["fig8_refit"]["par"]["refit"]["logK"]]
ax.errorbar([0], [30.5], yerr=[[0.1], [0.3]], fmt="o", color=BLUE, capsize=5)
ax.plot([1], [31.02], "o", color=ORG); ax.plot([2], [vals[2]], "o", color=RED)
ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("log K (패러프레이즈)"); ax.set_title("표 1의 구간 [30.4, 30.8] 밖에 표 2·그림 8이 있음", fontsize=9)
ax.grid(alpha=0.3)
ax = axs[1]
ks = [r[0] for r in [(0,), (5,), (10,), (15,), (20,), (25,), (30,)]]
for N_, col in ((6e8, BLUE), (3e9, ORG), (7e9, RED)):
    v = A["trim_sensitivity_Rstar_TPP20"][f"N={N_:.0e}".replace("e+0", "e+0")]["rep"]
    ax.plot(ks, np.array(v) / v[3], "o-", color=col, label=f"N={N_/1e9:g}B")
ax.axhline(1, color="k", lw=0.8)
ax.set_xlabel("잔차 제거 개수 k (표 2)"); ax.set_ylabel("R*(반복, TPP=20) / k=15 값")
ax.set_title("제거 개수에 따른 R*의 흔들림 (ρ는 표 1 값으로 고정)", fontsize=9)
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_internal_consistency.png"), dpi=150); plt.close(fig)

# 3. 손실 격차 L_Chin - L_D 대 held-out RMSE
B = rc["B_paper_coefficients"]["gap"]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
cases = [("N3e+07", "30M"), ("N4e+08", "370M"), ("N6e+08", "600M"), ("N3e+09", "3B"), ("N7e+09", "7B")]
x = np.arange(len(cases)); w = 0.38
rep = [B[f"rep_{c}_TPP20"]["gap_rel"] * 100 for c, _ in cases]
par = [B[f"par_{c}_TPP20"]["gap_rel"] * 100 for c, _ in cases]
ax.bar(x - w / 2, rep, w, color=BLUE, label="반복 (표 1 계수)")
ax.bar(x + w / 2, par, w, color=ORG, label="패러프레이즈 (표 1 계수)")
ax.axhspan(4.9, 7.9, color=GREY, alpha=0.3, label="held-out RMSE 구간 (log L 0.049–0.079)")
ax.set_xticks(x); ax.set_xticklabels([l for _, l in cases]); ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.set_xlabel("모델 크기 (TPP=20, 가장 큰 적합 크기는 600M)"); ax.set_ylabel("자료 최적 한계가 주는 손실 감소 (%)")
ax.set_title("3B, 7B의 예측 이득은 홀드아웃 오차와 같은 크기이거나 작음"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_gap_vs_rmse.png"), dpi=150); plt.close(fig)
print("figures written")
