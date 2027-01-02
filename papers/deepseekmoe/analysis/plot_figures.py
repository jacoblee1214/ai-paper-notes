"""results.json, balance_floor_results.json 으로 그래프 세 장을 ../figures/ 에 그린다(모두 직접 계산한 값). 실행: python plot_figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import minimal_impl as mi

plain = FuncFormatter(lambda v, _: f"{v:g}")
here = Path(__file__).parent
fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)
R = json.load(open(here / "results.json"))
B = json.load(open(here / "balance_floor_results.json"))
plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C1, C2, C3, GR = "#1f6fb4", "#d9660a", "#2a9d5c", "#555555"

# 1. 세분화 배수 m에 따른 조합 수와 토큰이 닿는 장치 수 (N=16, K=2, D=8)
ms = [1, 2, 3, 4, 5, 6, 8]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogy(ms, [mi.n_combinations_fine(16, 2, m) for m in ms], "o-", color=C1, label="공유 전문가 없음 C(16m, 2m)")
ax[0].semilogy(ms, [mi.n_combinations_fine(16, 2, m, Ks=1) for m in ms], "s--", color=C2, label="공유 전문가 1개 C(16m-1, 2m-1)")
ax[0].annotate("120", (1, 120), (1.2, 400), color=GR); ax[0].annotate("4.43e9 (m=4)", (4, 4.426e9), (1.3, 3e10), color=GR, arrowprops=dict(arrowstyle="-", color=GR))
ax[0].set_xlabel("세분화 배수 m"); ax[0].set_ylabel("토큰이 고를 수 있는 활성 전문가 조합 수"); ax[0].legend(frameon=False, loc="lower right")
ax[0].set_title("조합 수는 m에 따라 폭발한다 (N=16, K=2)")
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(np.log10(v))}"))
D = 8
ax[1].plot(ms, [mi.expected_devices_touched(16 * m, 2 * m, D) / D for m in ms], "o-", color=C1, label="K'/N' = 1/8 고정 (N=16, K=2)")
ax[1].plot([1, 2, 4], [mi.expected_devices_touched(n, k, D) / D for n, k in ((16, 2), (32, 4), (64, 8))], "o", color=C1)
ax[1].axhline(1, color=GR, ls="--", lw=1)
ax[1].set_xlabel("세분화 배수 m"); ax[1].set_ylabel("토큰이 보내지는 장치 수 / 장치 수 D (D = 8)"); ax[1].set_ylim(0, 1.05)
ax[1].set_title("같은 계산량에서 통신 대상 장치가 는다"); ax[1].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(fig_dir / "own_combinations_fanout.png", dpi=150); plt.close(fig)

# 2. 균형 손실 값의 하한 (상계): 허브 구성 닫힌 식과 소규모 국소 탐색
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
Ks = np.arange(2, 17)
for N, c in ((16, C3), (64, C1), (128, C2)):
    kk = [k for k in Ks if k < N]
    ax[0].semilogy(kk, [N / (k * (N - k + 1)) for k in kk], "-", color=c, label=f"허브 구성 N'={N}")
ax[0].axhline(1, color=GR, ls="--", lw=1); ax[0].text(9, 1.08, "균등 배정의 값 = 1", color=GR, fontsize=9)
for key, v in B.items():
    if v["K_prime"] >= 2:
        ax[0].plot(v["K_prime"], v["local_search_min"], "k^", ms=5)
ax[0].plot([], [], "k^", label="소규모 국소 탐색값 (N' ≤ 8)")
ax[0].set_xlabel("토큰당 활성 라우팅 전문가 수 K'"); ax[0].set_ylabel("sum f_i P_i 의 (알려진) 최소"); ax[0].yaxis.set_major_formatter(plain); ax[0].legend(frameon=False)
ax[0].set_title("허브 구성의 값은 1보다 훨씬 작다 (K' >= 2)")
half = [(2, 1), (4, 2), (6, 3), (8, 4)]
ax[1].plot([n for n, k in half], [B[f"{n},{k}"]["local_search_min"] for n, k in half], "o-", color=C1, label="K'/N' = 1/2 국소 탐색")
ax[1].plot([n for n, k in half], [n / (k * (n - k + 1)) if k >= 2 else 0.875 for n, k in half], "s--", color=C2, label="허브 닫힌 식 (K'=1은 Switch 분석 값 7/8)")
ax[1].axhline(1, color=GR, ls="--", lw=1)
ax[1].set_xlabel("N' (세분화 배수를 키우며 K'/N' 고정)"); ax[1].set_ylabel("sum f_i P_i 의 최소"); ax[1].set_ylim(0, 1.1); ax[1].legend(frameon=False)
ax[1].set_title("세분화할수록 하한이 더 내려간다")
fig.tight_layout(); fig.savefig(fig_dir / "own_balance_floor.png", dpi=150); plt.close(fig)

# 3. 표 1의 DeepSeekMoE - GShard 차이와 95% 구간 (문항 수 가정)
T = R["E6_table1_8_9_item_level_tests"]["DeepSeekMoE vs GShard (표 1, 같은 총·활성 파라미터)"]
names = list(T)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
y = np.arange(len(names))[::-1]
for yi, n in zip(y, names):
    r = T[n]
    sig = r["p_fisher_holm"] < 0.05
    ax.plot(r["ci95_pp"], [yi, yi], "-", color=C1 if sig else GR, lw=2)
    ax.plot(r["diff_pp"], yi, "o", color=C1 if sig else GR)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([f"{n} ({r['k_first']}→{r['k_second']}개)" for n, r in T.items()], fontsize=8)
ax.set_xlabel("DeepSeekMoE - GShard (퍼센트포인트, 95% 구간)")
ax.set_title("표 1 재계산: Holm 보정 후 유의한 칸은 파란색 (문항 수는 표준 분할 가정)", fontsize=9)
fig.tight_layout(); fig.savefig(fig_dir / "own_table1_intervals.png", dpi=150); plt.close(fig)
print("saved", sorted(p.name for p in fig_dir.glob("own_*.png")))
