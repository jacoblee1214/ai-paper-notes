"""mixing_explained_checks_results.json, refit_eq1_eq3_results.json 과 논문 표·그림 라벨 값으로 우리 그래프를 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다(arXiv 비독점 배포 라이선스). 그림 2의 막대 값은 그림에 적힌 라벨 값(그림에서 읽은 값)이다.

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
R = json.loads((HERE / "mixing_explained_checks_results.json").read_text())
F = json.loads((HERE / "refit_eq1_eq3_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_mae_mre():
    t = R["V10_paper_arithmetic"]["table2_mae_over_mre"]
    lo, hi = R["V11_public_17domain_data"]["mae_over_mre_feasible_interval"]
    names = list(t)
    vals = [t[n] for n in names]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.axhspan(lo, hi, color="#e8f0fa", label=f"가능 구간 (공개 자료 손실 최소 {lo:.2f} 최대 {hi:.2f})")
    cols = [RED if (v < lo + 0.2 or v > hi) else BLUE for v in vals]
    ax.bar(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("표 2의 MAE ÷ MRE (손실 척도)")
    ax.set_title("표 2에서 MAE/MRE가 가능 구간 밖이거나 가장자리인 행")
    ax.legend(fontsize=8, loc="upper left")
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, 5.4)
    fig.tight_layout()
    fig.savefig(OUT / "own_mae_over_mre.png", dpi=160)
    plt.close(fig)


def fig_eval_set():
    e1 = F["eq1_split42"][0]
    e1b = F["eq1_split20"][0]
    e3 = F["eq3_split20"][0]
    e3b = F["eq3_split42"][0]
    labels = ["식 1\n(분할 42)", "식 1\n(분할 20)", "식 3\n(분할 20)", "식 3\n(분할 42)"]
    all_ = [e1["val_all"]["MRE_pct"], e1b["val_all"]["MRE_pct"], np.nan, np.nan]
    pos = [e1["val_h>0"]["MRE_pct"], e1b["val_h>0"]["MRE_pct"], e3["val_h>0"]["MRE_pct"], e3b["val_h>0"]["MRE_pct"]]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(x - 0.19, all_, 0.38, color=GREY, label="검증 모든 항목 (h=0 포함)")
    ax.bar(x + 0.19, pos, 0.38, color=BLUE, label="검증 h>0 항목만")
    for i in range(4):
        if not np.isnan(all_[i]):
            ax.text(x[i] - 0.19, all_[i] + 0.03, f"{all_[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.19, pos[i] + 0.03, f"{pos[i]:.2f}", ha="center", fontsize=8)
    ax.text(2.69, 1.0, "h=0 항목은\n식 3 발산\n(1e4% 이상)", ha="center", fontsize=8, color=RED, linespacing=1.4)
    ax.axhline(2.064, color=RED, ls="--", lw=1, label="논문 표 2의 식 1: 2.064")
    ax.axhline(1.533, color=GREEN, ls="--", lw=1, label="논문 표 2의 식 3: 1.533")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("검증 MRE (%)")
    ax.set_ylim(0, 2.8)
    ax.set_title("식 1과 식 3의 검증 오차: 같은 항목이면 비슷합니다 (직접 다시 맞춘 값)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "own_eval_set.png", dpi=160)
    plt.close(fig)


def fig_symmetry():
    rows = R["V8_symmetry_breaking"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharey=True)
    for ax, ncap in zip(axes, [1e3, 1e5]):
        for case, col in [("a1=1.5,a2=2.5,A같음", BLUE), ("a1=1.5,a2=2.5,A1=2*A2", RED), ("a1=1.5,a2=2.5,A1=A2/2", GREEN)]:
            rs = [r for r in rows if r["case"] == case and r["N"] == ncap]
            lab = {"a1=1.5,a2=2.5,A같음": "A₁=A₂", "a1=1.5,a2=2.5,A1=2*A2": "A₁=2A₂", "a1=1.5,a2=2.5,A1=A2/2": "A₁=A₂/2"}[case]
            ax.plot([r["D"] for r in rs], [r["h1_star"] for r in rs], "o-", color=col, label=lab)
        ax.axhline(0.5, color=GREY, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"N={ncap:.0e}", fontsize=10)
        ax.set_xlabel("D")
    axes[0].set_ylabel("h₁* (w=(0.5, 0.5), α=(1.5, 2.5))")
    axes[0].legend(fontsize=8)
    fig.suptitle("식 4의 최적 혼합은 단조롭지 않고 (N, D, A) 척도에 크게 달라집니다 (점선은 w)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_symmetry_break.png", dpi=160)
    plt.close(fig)


def fig_A_range():
    from scipy import special
    al = np.linspace(1.05, 2.95, 200)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for eta0, col in [(0.1, BLUE), (1.0, ORANGE)]:
        bias = special.gamma(1 - 1 / al) / (al * (2 * eta0) ** (1 - 1 / al))
        ax.plot(al, bias, color=col, label=f"편향 계수 Γ(1-1/α)/(α(2η0)^(1-1/α)), η0={eta0}")
    ax.axhspan(8, 9, color="#fbe3e0", label="논문이 주장하는 A(h) 범위 8 이상 9 이하")
    ax.set_yscale("log")
    ax.set_xlabel("α")
    ax.set_ylabel("A(h)의 편향 항 계수 (로그 척도)")
    ax.set_title("가정 D.18의 'A(h)는 8 이상 9 이하'는 α가 1과 3 사이일 때 성립하지 않습니다")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_A_range.png", dpi=160)
    plt.close(fig)


def fig_fig2():
    f2 = R["V10_paper_arithmetic"]["fig2_ppl_gaps"]
    names = ["Uniform", "Exponential", "RegMix", "BiMix", "Additive", "Ours"]
    cols = [GREY, "#8fb8e8", "#5b9bd5", "#3a7fc1", BLUE, RED]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), sharey=True)
    for ax, (k, v) in zip(axes, f2.items()):
        vals = v["values"]
        d = [np.log(vals[n] / vals["Uniform"]) * 1000 for n in names]
        ax.bar(range(6), d, color=cols)
        ax.set_xticks(range(6))
        ax.set_xticklabels([n[:4] for n in names], fontsize=8)
        ax.set_title(k, fontsize=10)
        ax.axhline(0, color="k", lw=0.6)
        for i, x in enumerate(d):
            ax.annotate(f"{x:.0f}", (i, x), xytext=(0, 3 if x >= 0 else -10), textcoords="offset points", ha="center", fontsize=7)
        ax.set_ylim(-24, 42)
    axes[0].set_ylabel("균등 혼합 대비 로그 퍼플렉시티 차이 (×10⁻³ nats)")
    fig.suptitle("그림 2의 라벨 값을 균등 혼합 대비로 다시 그림 (그림에서 읽은 값)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_fig2_vs_uniform.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_mae_mre()
    fig_eval_set()
    fig_symmetry()
    fig_A_range()
    fig_fig2()
    print("wrote figures to", OUT)
