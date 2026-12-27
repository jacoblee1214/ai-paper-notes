"""ot_checks_results.json 으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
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
R = json.loads((HERE / "ot_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
DS = ["c4_original", "rpj", "rw_original"]
DSN = {"c4_original": "C4", "rpj": "RedPajama", "rw_original": "RefinedWeb"}
DSC = {"c4_original": BLUE, "rpj": ORANGE, "rw_original": GREEN}


def fig_decomp():
    """N≥1.4B 목표 9개: 손실 예측 오차, 식 (5)에 실제 손실을 넣은 오차, 연쇄 예측 오차 (부호 있는 상대 오차, %)."""
    T = R["K"]["targets"]
    keys = [k for k, v in T.items() if not v["in_fit_err"]]
    lab = [k.replace("c4_original", "C4").replace("rw_original", "RW").replace("rpj", "RPJ").replace("|", " ") for k in keys]
    x = np.arange(len(keys))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.bar(x - w, [100 * T[k]["loss_signed"] for k in keys], w, color=GREY, label="손실 예측 오차 (식 4)")
    ax.bar(x, [100 * T[k]["eq5_true_loss_signed"] for k in keys], w, color=ORANGE, label="식 (5)에 실제 손실을 넣은 오차")
    ax.bar(x + w, [100 * T[k]["chain_signed"] for k in keys], w, color=BLUE, label="연쇄 예측 오차 (식 4 → 식 5)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("부호 있는 상대 오차 (%)  (예측-실제)/실제")
    ax.set_title("하류 오차 연쇄 예측: 두 단계의 오차가 서로 상쇄하는 경우가 있습니다", fontsize=10.5)
    ax.set_ylim(-6, 11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_decomp.png", dpi=170)
    plt.close(fig)


def fig_noise():
    """17개 과제 평균 오차: 연쇄 예측의 절대 오차 대 이항 표본 오차(문항 수로 계산, 비짝 기준)."""
    E = R["E_noise"]
    keys = list(E)
    lab = [k.replace("c4_original", "C4").replace("rw_original", "RW").replace("rpj", "RPJ").replace("open_lm_1b", "1.4B").replace("open_lm_7b", "6.9B").replace("|", " ") for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x - 0.2, [100 * E[k]["abs_diff_chain"] for k in keys], 0.4, color=BLUE, label="|예측-실제| (연쇄)")
    ax.bar(x + 0.2, [100 * E[k]["se_binom_unpaired"] for k in keys], 0.4, color=GREY, label="이항 표준오차 (문항 수, 비짝)")
    ax.set_xticks(x)
    ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylabel("평균 top-1 오차의 차이 (%p)")
    ax.set_title("17개 과제 평균 오차: 6.9B의 0.0–0.07%p는 표준오차 0.65%p보다 훨씬 작습니다", fontsize=10)
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_noise.png", dpi=170)
    plt.close(fig)


def fig_sweep():
    """과제 포함 임계값 t 훑기: 6.9B 연쇄 예측 상대 오차 (그림 8 왼쪽 재현)."""
    S = R["F_threshold_sweep_6.9B"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for ds in DS:
        ax.plot([r["t_pp"] for r in S], [100 * r[ds] for r in S], "o-", color=DSC[ds], label=DSN[ds])
    ax.axvline(10, color="k", lw=0.8, ls="--")
    ax.text(10.5, 20, "논문의 17개 과제 (t=10)", fontsize=8.5)
    for r in S:
        ax.text(r["t_pp"], -2.2, str(r["n_tasks"]), ha="center", fontsize=7.5, color=GREY)
    ax.text(-5, -4.3, "과제 수:", fontsize=7.5, color=GREY)
    ax.set_ylim(-5, 23)
    ax.set_xlabel("포함 기준 t: 0.154B 모델 중 하나가 무작위보다 t%p 이상 높은 과제만 포함")
    ax.set_ylabel("6.9B 연쇄 예측 상대 오차 (%)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_sweep.png", dpi=170)
    plt.close(fig)


def fig_swap():
    """식 (4) 적합에서 M=320 점을 다른 점으로 바꿨을 때 1.4B 최대 M 예측 상대 오차."""
    G = R["G_extra_point_swap"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True)
    for ax, ds in zip(axes, DS):
        rows = G[ds]
        sizes = {"0.011B": "o", "0.079B": "s", "0.154B": "D", "0.411B": "^"}
        for r in rows:
            n, m = r["extra"].split("|")
            mm = int(m[1:])
            ax.scatter(mm, 100 * r["1.4B_Mmax"], marker=sizes[n], color=BLUE, s=34, alpha=0.85)
        ax.scatter([320 if ds != "c4_original" else 320], [100 * [r for r in rows if r["extra"] == "0.011B|M320"][0]["1.4B_Mmax"]], marker="o", facecolors="none", edgecolors=RED, s=130, lw=1.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([5, 10, 40, 160, 640])
        ax.set_xticklabels(["5", "10", "40", "160", "640"])
        ax.set_title(DSN[ds], fontsize=10)
        ax.set_xlabel("바꿔 넣은 점의 M")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("1.4B 최대 M 손실 예측 상대 오차 (%)")
    h = [plt.Line2D([0], [0], marker=v, ls="", color=BLUE, label=k) for k, v in {"0.011B": "o", "0.079B": "s", "0.154B": "D", "0.411B": "^"}.items()]
    h.append(plt.Line2D([0], [0], marker="o", ls="", mfc="none", mec=RED, mew=1.6, ms=10, label="논문 선택(0.011B, M=320)"))
    axes[2].legend(handles=h, fontsize=7.5, loc="upper right")
    fig.suptitle("M=20 점 4개에 더하는 5번째 점이 over-training 외삽을 결정합니다 (M≥40 점이면 0.0-3.4%, M=5 점이면 0.0-17%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_swap.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_decomp()
    fig_noise()
    fig_sweep()
    fig_swap()
    print("wrote 4 figures to", OUT)
