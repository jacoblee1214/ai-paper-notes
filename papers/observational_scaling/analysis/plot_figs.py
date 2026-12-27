"""obs_checks_results.json 으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, LogLocator


def logfmt(ax):
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "obs_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_mse():
    """창발 과제 4개: 예측기별 MSE_test (그림 4 설정, 시험 = 컷오프 위 모델 + prereg 모델)."""
    D = R["D"]
    tasks = list(D)
    kinds = [("flops", "FLOPs", GREY), ("size", "모델 크기", "#b9b9b3"), ("pc1", "PC 1개", "#9db9e0"), ("pc2", "PC 2개", "#6e97d3"),
             ("pc3", "PC 3개 (논문)", BLUE), ("pc4", "PC 4개", "#3b6fb0"), ("bench8_direct", "벤치마크 8개 직접", ORANGE)]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    w = 0.11
    for j, (k, lab, c) in enumerate(kinds):
        vals = [D[t][f"{k}_prereg1"]["mse_test"] for t in tasks]
        ax.bar(np.arange(len(tasks)) + (j - 3) * w, vals, w, color=c, label=lab)
    # 가장 잘 맞은 단일 벤치마크(시험 기준 오라클)
    vals = [D[t]["best_single_by_test_oracle"]["mse_test"] for t in tasks]
    ax.bar(np.arange(len(tasks)) + 4 * w, vals, w, color=GREEN, label="단일 벤치마크 최선(시험 기준 오라클)")
    ax.set_yscale("log")
    logfmt(ax)
    ax.set_xticks(np.arange(len(tasks)), [D[t]["name"] for t in tasks])
    ax.set_ylabel("MSE_test (정규화 정확도, 로그축)")
    ax.set_title("PC 3개가 FLOPs보다 낮지만, PC 1-2개는 산술에서 FLOPs보다 나쁘다", fontsize=10.5)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_mse_by_predictor.png", dpi=170)
    plt.close(fig)


def fig_profile():
    P = R["E"]["profile"]
    c3 = [p["pc3_coef"] for p in P]
    sse = [p["train_sse"] for p in P]
    te = [p["test_mse"] for p in P]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot(c3, sse, "o-", color=BLUE)
    ax[0].set_ylim(0, max(sse) * 1.15)
    ax[0].set_xlabel("PC3 계수 (고정)"); ax[0].set_ylabel("학습 SSE (나머지 계수 최적화)")
    ax[0].set_title("학습 SSE는 PC3 계수 -3에서 2까지 1% 안에서 같다", fontsize=10)
    ax[1].plot(c3, te, "o-", color=RED)
    ax[1].axhline(R["D"]["parsinlu_qa_2_acc"]["paper"]["flops_te"], color=GREY, ls="--", lw=1)
    ax[1].text(-2.9, R["D"]["parsinlu_qa_2_acc"]["paper"]["flops_te"] * 0.93, "FLOPs 기준 2.1e-2 (그림 4)", fontsize=8, color=GREY)
    ax[1].axhline(R["D"]["parsinlu_qa_2_acc"]["paper"]["obs_te"], color=GREEN, ls="--", lw=1)
    ax[1].text(-2.9, R["D"]["parsinlu_qa_2_acc"]["paper"]["obs_te"] * 1.08, "논문 PC 기준 3.2e-3 (그림 4)", fontsize=8, color=GREEN)
    ax[1].set_xlabel("PC3 계수 (고정)"); ax[1].set_ylabel("MSE_test")
    ax[1].set_title("같은 구간에서 시험 MSE는 4배 넘게 변한다 (Persian QA)", fontsize=10)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_persian_profile.png", dpi=170)
    plt.close(fig)


def fig_family():
    rows = [r for r in R["C"]["rows"] if r.get("in_fig3")]
    rows.sort(key=lambda r: r["n"])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(range(len(rows)), [r["r2"] for r in rows], color=BLUE)
    for i, r in enumerate(rows):
        ax.text(i, r["r2"] + 0.005, f"n={r['n']}\n귀무 {r['p_r2_gt_0.9_under_null']:.3f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(rows)), [r["family"] for r in rows], rotation=35, ha="right", fontsize=8)
    ax.axhline(0.9, color=RED, ls="--", lw=1)
    ax.set_ylim(0.8, 1.04)
    ax.set_ylabel("PC1 대 log10 FLOPs의 R²")
    ax.set_title("그림 3 계열 12개의 R² (막대 위: 모델 수 n, 관계 없을 때 R²>0.9일 확률)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_family_r2.png", dpi=170)
    plt.close(fig)


def fig_agent():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, name in zip(ax, ("AgentBench", "AgentBoard")):
        L = R["H"][name]["loo"]
        keys = ["pc1", "pc2", "pc3", "pc4", "MMLU", "HumanEval", "GSM8K"]
        labs = ["PC 1", "PC 2", "PC 3 (논문)", "PC 4", "MMLU만", "HumanEval만", "GSM8K만"]
        cols = ["#9db9e0", "#6e97d3", BLUE, "#3b6fb0", GREEN, ORANGE, GREY]
        a.bar(range(len(keys)), [L[k]["mse"] for k in keys], color=cols)
        a.set_xticks(range(len(keys)), labs, rotation=35, ha="right", fontsize=8)
        a.set_yscale("log")
        a.set_yticks([5e-4, 1e-3, 2e-3, 5e-3])
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        a.set_title(f"{name}: 하나 빼기 교차검증 MSE (모델 {R['H'][name]['n_models']}개)", fontsize=10)
        a.grid(axis="y", alpha=0.3)
    ax[0].set_ylabel("LOO MSE (정규화 점수)")
    fig.tight_layout()
    fig.savefig(OUT / "own_agent_loo.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_mse(); fig_profile(); fig_family(); fig_agent()
    print("done")
