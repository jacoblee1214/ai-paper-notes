"""rlvr_sgd_checks_results.json 과 fig5_points.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "rlvr_sgd_checks_results.json").read_text())
P = json.loads((HERE / "fig5_points.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def frac_quad(s):
    from math import erf, erfc, sqrt
    tot = 0.0
    for e in range(-24, 3):
        for m in range(128):
            lo = (1 + m / 128) * 2.0**e
            hi = lo + 2.0**e / 128
            tot += (erf(hi / sqrt(2)) - erf(lo / sqrt(2))) * erfc(2.0**e / 128 / 2 / (s * sqrt(2)))
    return tot


def fig_sparsity():
    s = np.logspace(-7, -1.5, 60)
    f = [100 * frac_quad(x) for x in s]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.loglog(s, f, color=BLUE, label="모형: 갱신된 가중치 비율 (bf16 격자, 가우시안 w와 D)")
    sA, sS = R["bf16_implied_scale"]["adamw_updated_8.7pct_s"], R["bf16_implied_scale"]["sgd_updated_0.01pct_s"]
    ax.scatter([sA], [8.7], color=RED, zorder=3, label=f"AdamW 8.7% (표 4, Qwen3-8B 수학) → s = {sA:.1e}")
    ax.scatter([sS], [0.01], color=GREEN, zorder=3, label=f"SGD 0.01% → s = {sS:.1e}")
    ax.annotate(f"s 비 약 {sA / sS:.0f}배 (갱신 비율 비 870배)", (1e-5, 20), color=GREY, ha="center", fontsize=9)
    from matplotlib.ticker import FuncFormatter
    fm = FuncFormatter(lambda v, _: "1e%d" % round(math.log10(v)) if v > 0 else "")
    ax.xaxis.set_major_formatter(fm)
    ax.yaxis.set_major_formatter(fm)
    ax.set_xlabel("s = 누적 갱신 표준편차 / 가중치 표준편차")
    ax.set_ylabel("갱신된 가중치 비율 (%, 지수 표기)")
    ax.set_title("작은 s에서는 갱신 비율이 s에 비례합니다 (정확한 bf16 반올림 규칙)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "own_bf16_sparsity.png", dpi=170)
    plt.close(fig)


def fig_diff():
    se = R["t2_mean_diff_se"]
    names = list(se)
    d = [se[k]["diff"] for k in names]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    y = np.arange(len(names) + 1)[::-1]
    for yy, k in zip(y[1:], names):
        ax.errorbar(se[k]["diff"], yy, xerr=[[1.96 * se[k]["se_rho0.0"]], [1.96 * se[k]["se_rho0.0"]]], fmt="o", color=GREY, capsize=3,
                    label="문항 추출 오차 95%, 짝 상관 0" if yy == y[1] else None)
        ax.errorbar(se[k]["diff"], yy - 0.18, xerr=[[1.96 * se[k]["se_rho0.5"]], [1.96 * se[k]["se_rho0.5"]]], fmt="o", color=BLUE, capsize=3, ms=4,
                    label="짝 상관 0.5" if yy == y[1] else None)
    pp = R["t2_pooled"]
    ax.errorbar(pp["mean_diff"], y[0], xerr=[[1.96 * pp["se_rho0.5"]], [1.96 * pp["se_rho0.5"]]], fmt="s", color=RED, capsize=3, label="6구성 평균(독립 가정, 짝 상관 0.5)")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvspan(-2, 2, color=ORANGE, alpha=0.12, label="±2점(예시 동등 한계)")
    ax.set_yticks(y)
    ax.set_yticklabels(["6구성 평균"] + names, fontsize=8)
    ax.set_xlabel("SGD 빼기 AdamW, 표 2 평균 점수 차 (점)")
    ax.set_title("표 2: 평균 차이는 문항 표본 오차보다 작습니다 (훈련 시드 분산 제외)", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_t2_diff.png", dpi=170)
    plt.close(fig)


def fig5():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for k, c, lab in (("adamw_1e-6", "k", "AdamW 1e-6"), ("sgd_1e-1", BLUE, "SGD 1e-1"), ("sgd_1e0", RED, "SGD 1e0"), ("sgd_1e-2", GREEN, "SGD 1e-2")):
        a = np.array(P[k])
        ax.plot(a[:, 0], a[:, 1], color=c, lw=1.2, label=lab, ls="--" if k.startswith("adamw") else "-")
    ax.axhline(0.5, color=GREY, lw=0.7)
    f5 = R["fig5"]
    ax.text(140, 0.08, "보상 0.5에 처음 닿는 스텝: AdamW %d, SGD 1e-1 %d, SGD 1e0 %d" % (f5["adamw_1e-6"]["first_step_reward_ge_0.5"], f5["sgd_1e-1"]["first_step_reward_ge_0.5"], f5["sgd_1e0"]["first_step_reward_ge_0.5"]), fontsize=8, ha="center")
    ax.set_xlabel("스텝")
    ax.set_ylabel("학습 보상 (5점 이동평균)")
    ax.set_title("그림 5 왼쪽에서 읽은 값(Qwen3-8B, NuminaMath): 후반 평균은 같고 초반은 SGD가 빠릅니다", fontsize=9.5)
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_fig5_reread.png", dpi=170)
    plt.close(fig)


def fig4():
    g = R["fig4_updated_fraction_growth"]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for k, c, lab in (("qwen3_1.7b_adamw", RED, "AdamW (Qwen3-1.7B)"), ("qwen3_1.7b_sgd", GREEN, "SGD (Qwen3-1.7B)"), ("qwen3_8b_adamw", ORANGE, "AdamW (Qwen3-8B)")):
        ax.plot(g[k]["steps"], g[k]["updated_pct"], "o-", color=c, label=lab)
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.set_xlabel("스텝")
    ax.set_ylabel("갱신된 가중치 비율 (%, 로그 축)")
    ax.set_title("그림 4에서 읽은 값을 갱신 비율로 바꾸면 SGD(1.7B)도 비슷한 비율로 늘어납니다 (읽기 해상도 약 ±0.01%p)", fontsize=9.5)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_fig4_updated.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig4()
    fig_sparsity()
    fig_diff()
    fig5()
    print("ok")
