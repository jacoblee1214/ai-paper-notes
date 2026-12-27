"""sf_checks_results.json 과 fig3_reads.json 으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "sf_checks_results.json").read_text())
F3 = json.loads((HERE / "fig3_reads.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_weights():
    """그림 4의 닫힌 식: 시점 t에서 s번째 기울기가 x_t, y_t에 들어가는 비중."""
    s = np.linspace(0, 1, 200)  # s/t
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    ax[0].plot(s, 1 - s, color=GREY, ls="--", label="선형 감쇠(끝이 t인 일정)")
    ax[0].plot(s, 1 - s, color=BLUE, lw=2, alpha=0.6, label="x_t (모든 beta에서 동일)")
    ax[0].set_title("x_t에 들어가는 비중 = (t - s)/t")
    ax[1].plot(s, 1 - s, color=GREY, ls="--", label="선형 감쇠")
    for beta, c in ((0.0, ORANGE), (0.6, BLUE), (0.9, GREEN), (1.0, RED)):
        ax[1].plot(s, (1 - beta) + beta * (1 - s), color=c, label=f"beta={beta}")
    ax[1].set_title("y_t에 들어가는 비중 = (1 - beta) + beta (t - s)/t")
    for a in ax:
        a.set_xlabel("기울기 시점 s / 현재 시점 t")
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    ax[0].set_ylabel("가장 최근 기울기 대비 비중(gamma 단위)")
    fig.tight_layout()
    fig.savefig(OUT / "own_weights.png", dpi=170)
    plt.close(fig)


def fig_stability():
    rows = R["V7_large_lr_stability"]["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    b = np.linspace(0.0, 0.96, 200)
    ax.plot(b, 2 / (1 - b), color=GREY, ls="--", label="식 2/(lambda(1-beta)), lambda=1")
    ax.plot([r["beta"] for r in rows], [r["gamma_crit_measured(lam=1,T=20000)"] for r in rows], "o-", color=BLUE, label="스칼라 이차함수 측정(T=20000)")
    fr = [x for x in F3["rows"] if x["gamma_c"] > 1]
    ax.plot([x["beta"] for x in fr], [x["gamma_c"] / 1.0 for x in fr], ".", color=RED, label="그림 3에서 읽은 경계(눈금 가정, lambda_max 불명)")
    ax.set_yscale("log")
    ax.set_xlabel("beta")
    ax.set_ylabel("안정 구간의 최대 학습률 gamma")
    ax.set_title("beta가 클수록 큰 학습률이 안정(1/(1-beta) 법칙)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_stability.png", dpi=170)
    plt.close(fig)


def fig_z():
    rows = R["V8_fig5_SF_vs_baseline"]
    names = [r["problem"] for r in rows]
    z = [abs(r["z"]) if r["z"] is not None else 0 for r in rows]
    cols = [GREEN if r["significant_p<0.05"] and r["SF_better"] else (GREY if not r["significant_p<0.05"] else RED) for r in rows]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.barh(range(len(rows)), z, color=cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(1.96, color="k", ls=":", lw=1)
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xlabel("|z| = |차이| / sqrt(SE_SF^2 + SE_기준^2)  (점선 1.96)")
    ax.set_title("그림 5 범례 수치로 다시 계산한 Schedule-Free 대 기준 일정의 차이(시드 수는 부록 G)")
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "own_fig5_z.png", dpi=170)
    plt.close(fig)


def fig_algoperf():
    ratios = R["V9_algoperf_self_tuning"]["SF_over_baseline_runtime_ratio(<1 means SF faster)"]
    ks = list(ratios)
    v = [ratios[k] for k in ks]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(ks, v, color=[GREEN if x < 0.97 else (RED if x > 1.05 else GREY) for x in v])
    ax.axhline(1.0, color="k", lw=1)
    ax.set_ylabel("SF-AdamW / 자체 조정 기준선 (실행 시간 비, 낮을수록 SF가 빠름)")
    ax.set_title("AlgoPerf 자체 조정 트랙 작업별 비(Kasimbeg 외 2025 표 1b, ResNet은 둘 다 미도달=1)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    for i, x in enumerate(v):
        ax.text(i, x + 0.02, f"{x:.2f}", ha="center", fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "own_algoperf.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_weights(); fig_stability(); fig_z(); fig_algoperf()
    print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
