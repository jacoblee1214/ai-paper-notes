"""재계산 결과 그래프 세 장을 report/figures/ 에 그린다.
own_n_models.png, own_cohort.png, own_snapshots.png
실행: python3 -I analysis/plot_figures.py (matplotlib, pandas, numpy, scipy). repo/ 에 저자 저장소를 clone 해 둘 것.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
D = ROOT / "repo" / "data" / "output"

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8984", "#b3412f"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def load(snap):
    p = D / snap
    r = pd.read_csv(p / "final_bhi_rankings.csv")
    c = pd.read_csv(p / "capability_discrimination_final.csv")[["Benchmark", "N_Models", "EDR", "Robust_CV"]]
    return r.merge(c, on="Benchmark")


a = load("april_baseline")
j = load("june_historical")
a["rank"] = a.BHI.rank(ascending=False, method="min")

# 1. 표본 모델 수 N 과 BHI
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax[0].hist(a.N_Models, bins=[3, 4, 5, 6, 8, 12, 20, 40, 80], color=BLUE, alpha=0.85, edgecolor="white")
ax[0].set_xscale("log")
ax[0].set_xlabel("벤치마크당 점수가 있는 모델 수 N (로그)")
ax[0].set_ylabel("벤치마크 수")
ax[0].set_title(f"158개 중 N<=5가 {int((a.N_Models <= 5).sum())}개, N=3이 {int((a.N_Models == 3).sum())}개")
clean(ax[0])
ax[1].scatter(a.N_Models, a.BHI, s=16, color=GREY, alpha=0.7)
top = a.nsmallest(10, "rank")
ax[1].scatter(top.N_Models, top.BHI, s=34, color=RED, label="BHI 상위 10")
for _, r in top.iterrows():
    if r.N_Models <= 6:
        ax[1].annotate(r.Benchmark.replace("(no limited)", ""), (r.N_Models, r.BHI), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax[1].set_xscale("log")
ax[1].set_xlabel("N (로그)")
ax[1].set_ylabel("BHI")
rho = stats.spearmanr(a.N_Models, a.BHI)[0]
ax[1].set_title(f"BHI와 N의 스피어만 상관 {rho:.2f}")
ax[1].legend(frameon=False, fontsize=8)
clean(ax[1])
fig.tight_layout()
fig.savefig(FIG / "own_n_models.png", dpi=160)
plt.close(fig)

# 2. 외부 검증 코호트: 구성 지표별 값
sat = ["HumanEval", "MMLU", "MBPP", "GSM8K", "HellaSwag", "C-Eval", "ARC-Challenge"]
act = ["Humanity's Last Exam", "SWE-Lancer(no limited)", "BrowseComp", "ARC-AGI-2", "LiveCodeBench-V6"]
coh = a.set_index("Benchmark").loc[sat + act]
fig, ax = plt.subplots(figsize=(9.5, 4.2))
x = np.arange(len(coh))
w = 0.2
for k, (col, lab, color) in enumerate([("S_Disc", "S_Disc", BLUE), ("S_Sat", "S_Sat (= 1 - 능력 가중 평균 점수 쪽)", ORANGE), ("S_Imp", "S_Imp", GREY), ("BHI", "BHI", RED)]):
    ax.bar(x + (k - 1.5) * w, coh[col], w, label=lab, color=color)
ax.axvline(len(sat) - 0.5, color="k", lw=0.8, ls="--")
ax.set_xticks(x)
ax.set_xticklabels([n.replace("(no limited)", "").replace("Humanity's Last Exam", "HLE").replace("LiveCodeBench-V6", "LCB-V6") for n in coh.index], rotation=35, ha="right", fontsize=8)
ax.text(2.8, 1.04, "저자 지정 포화 코호트(7)", ha="center", fontsize=8)
ax.text(len(sat) + 1.8, 1.04, "저자 지정 활성 코호트(5)", ha="center", fontsize=8)
ax.set_ylim(0, 1.1)
ax.set_ylabel("지표 값")
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_cohort.png", dpi=160)
plt.close(fig)

# 3. 4월-6월 스냅샷
c = a.merge(j[["Benchmark", "BHI"]], on="Benchmark", suffixes=("_a", "_j"))
c["ra"] = c.BHI_a.rank(ascending=False, method="min")
c["rj"] = c.BHI_j.rank(ascending=False, method="min")
c["d"] = (c.ra - c.rj).abs()
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].scatter(c.ra, c.rj, s=14, color=BLUE, alpha=0.75)
lim = [0, len(c) + 3]
ax[0].plot(lim, lim, color=GREY, lw=0.8)
ax[0].set_xlabel("4월 스냅샷 순위(공통 151개 안)")
ax[0].set_ylabel("6월 스냅샷 순위")
ax[0].set_title(f"스피어만 {stats.spearmanr(c.BHI_a, c.BHI_j)[0]:.3f}, 순위 이동 중앙값 {np.median(c.d):.0f}, 평균 {c.d.mean():.1f}")
clean(ax[0])
bins = [(3, 5), (6, 12), (13, 100)]
vals = [c.d[(c.N_Models >= lo) & (c.N_Models <= hi)] for lo, hi in bins]
ax[1].boxplot(vals, tick_labels=["N<=5", "6<=N<=12", "N>=13"], showfliers=True, medianprops={"color": RED})
ax[1].set_ylabel("|순위 이동| (4월 대 6월)")
ax[1].set_title("중앙값은 비슷하고 N<=5에서 꼬리가 김(최대 34칸)")
clean(ax[1])
fig.tight_layout()
fig.savefig(FIG / "own_snapshots.png", dpi=160)
plt.close(fig)
print("wrote 3 figures")
