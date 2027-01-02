"""results.json 로 그래프 세 장을 ../figures/ 에 그린다(모두 직접 계산한 값). 실행: python plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

plain = FuncFormatter(lambda v, _: f"{v:g}")

import minimal_impl as mi

here = Path(__file__).parent
fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)
R = json.load(open(here / "results.json"))
plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C1, C2, C3, GR = "#1f6fb4", "#d9660a", "#2a9d5c", "#555555"

# 1. 용량 계수에 따른 기대 버림 비율 (균등 무작위 배정, 정확한 이항 합)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
cfs = np.arange(1.0, 2.01, 0.05)
N = 64
for m, c in ((8, C2), (64, C1), (256, C3)):
    T = N * m
    ys = [100 * mi.expected_drop_fraction(T, [1 / N] * N, mi.expert_capacity(T, N, cf)) for cf in cfs]
    ax.semilogy(cfs, np.maximum(ys, 1e-4), "-o", ms=3, color=c, label=f"전문가당 평균 {m}토큰 (T={T})")
ax.axhline(1, color=GR, ls="--", lw=1); ax.text(1.62, 0.55, "논문: 버림 보통 1% 미만", color=GR, fontsize=9)
ax.set_xlabel("용량 계수"); ax.set_ylabel("버려지는 토큰 비율 (%)"); ax.set_ylim(1e-3, 30)
ax.set_title("같은 용량 계수라도 그룹이 작으면 더 많이 버려진다 (N=64, 균등 무작위)")
ax.yaxis.set_major_formatter(plain); ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))
fig.tight_layout(); fig.savefig(fig_dir / "own_drop_vs_capacity.png", dpi=150); plt.close(fig)

# 2. 보조 손실 값의 범위
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
a = np.linspace(0.5, 1, 200)
ax[0].plot(a, 2 * (a ** 2 + (1 - a) ** 2), color=C1, label="보정된 라우터 (P = f)")
ax[0].plot(a, a + 2 * (1 - a) ** 2, color=C2, label="argmax와 모순 없는 최소 (N=2)")
ax[0].plot([0.5], [1], "ko"); ax[0].annotate("균등: 1", (0.5, 1), (0.53, 1.3), arrowprops=dict(arrowstyle="-", color=GR))
ax[0].plot([0.75], [0.875], "s", color=C2); ax[0].annotate("f = (3/4, 1/4)에서 7/8", (0.75, 0.875), (0.55, 0.8), arrowprops=dict(arrowstyle="-", color=GR))
ax[0].set_xlabel("한 전문가가 받는 토큰 비율 f (N=2)"); ax[0].set_ylabel("N Σ f_i P_i"); ax[0].legend(frameon=False)
ax[0].set_title("균등에서 1이지만 1이 하한은 아니다")
Ns = [2, 4, 8, 16, 64]
ax[1].semilogy(Ns, [R["E4_aux_loss"]["min_two_level"][str(n)]["loss"] for n in Ns], "o-", color=C2, label="argmax와 모순 없는 하한 (탐색값)")
ax[1].semilogy(Ns, [1] * len(Ns), "-", color=C1, label="균등 배정의 값")
ax[1].set_xscale("log", base=2); ax[1].yaxis.set_major_formatter(plain); ax[1].set_xlabel("전문가 수 N"); ax[1].set_ylabel("N Σ f_i P_i"); ax[1].legend(frameon=False)
ax[1].set_title("전문가가 많을수록 하한이 더 내려간다")
fig.tight_layout(); fig.savefig(fig_dir / "own_aux_loss_range.png", dpi=150); plt.close(fig)

# 3. bf16 라우터 오차
E5 = R["E5_selective_precision_single_instance"]
sc = sorted(E5, key=float)
std = [E5[s]["logit_std"] for s in sc]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(std, [E5[s]["bf16_all"]["max_abs_prob_err"] for s in sc], "o-", color=C2, label="전부 bf16")
ax[0].loglog(std, [E5[s]["bf16_matmul_fp32_softmax"]["max_abs_prob_err"] for s in sc], "s--", color=C1, label="행렬곱만 bf16, softmax는 fp32 (부록 F 의사코드)")
ax[0].xaxis.set_major_formatter(plain); ax[0].yaxis.set_major_formatter(plain); ax[1].xaxis.set_major_formatter(plain)
ax[0].set_xlabel("로짓 표준편차"); ax[0].set_ylabel("게이트 확률의 최대 절대 오차 (fp32 대비)"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("확률 오차는 로짓 크기와 함께 커진다")
ax[1].semilogx(std, [100 * E5[s]["bf16_all"]["argmax_flip_frac"] for s in sc], "o-", color=C2, label="argmax가 fp32와 다른 토큰")
ax[1].semilogx(std, [100 * E5[s]["bf16_all"]["top1_tie_frac"] for s in sc], "^-", color=C3, label="상위 두 로짓이 bf16에서 같은 토큰")
ax[1].set_ylim(0, 3); ax[1].set_xlabel("로짓 표준편차"); ax[1].set_ylabel("토큰 비율 (%) (T=512)"); ax[1].legend(frameon=False, fontsize=8)
ax[1].set_title("선택이 바뀌는 비율은 배율과 무관하다 (상대 정밀도)")
fig.tight_layout(); fig.savefig(fig_dir / "own_bf16_router.png", dpi=150); plt.close(fig)
print("saved")
