"""check_*_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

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
C = json.loads((HERE / "check_curvature_results.json").read_text())
T2 = json.loads((HERE / "check_table2_results.json").read_text())
M = json.loads((HERE / "check_hole_mech_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
NS = ["22", "64", "124", "203", "417", "707"]
CM = plt.cm.viridis(np.linspace(0.05, 0.9, len(NS)))


def fig_optima():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for n, col in zip(NS, CM):
        rows = C["optima_cubic"][n]
        D = np.array([r["D_B"] for r in rows]) * 1e9
        b = np.array([r["log2eta"] for r in rows])
        ax[0].plot(np.log2(D), b, "-", color=col, lw=1.4, label=f"{n}M")
        s = (D >= 2e10) & (D <= 4e10)
        c = np.polyfit(np.log2(D[s]), b[s], 1)
        xx = np.linspace(np.log2(2e10), np.log2(1e11), 20)
        ax[0].plot(xx, np.polyval(c, xx), "--", color=col, lw=0.9)
    for y in range(-13, -8):
        ax[0].axhline(y, color=GREY, lw=0.4, ls=":")
    ax[0].set_xlabel("log2 D (D = 단계 수 × 0.5M, 5B-100B)"); ax[0].set_ylabel("log2 η* (3차 적합 최소점)")
    ax[0].set_title("공개 격자에서 다시 맞춘 최적 학습률 (점선: D 20-40B 직선 외삽)\n회색 점선은 격자 칸(간격 1)", fontsize=9.5)
    ax[0].legend(fontsize=8, ncol=2, loc="lower left")
    labs = [("cubic_all", "3차 전체", BLUE), ("cubic_even_k", "짝수 k만", ORANGE), ("cubic_odd_k", "홀수 k만", GREEN),
            ("quad5_window", "포물선 ±2칸", RED), ("quad3_window", "포물선 ±1칸", GREY)]
    w = 0.16
    for j, (key, lab, col) in enumerate(labs):
        vals = [C["sensitivity_data_axis"][n].get(key, {}).get("a", np.nan) for n in NS]
        ax[1].bar(np.arange(len(NS)) + (j - 2) * w, vals, w, color=col, label=lab)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xticks(range(len(NS)), [n + "M" for n in NS])
    ax[1].set_ylabel("곡률 a (log2 η* 대 log2 D의 이차항)")
    ax[1].set_title("추정기와 격자 간격에 따른 곡률 (D 전체 구간, 데이터축)", fontsize=9.5)
    ax[1].legend(fontsize=7.5, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "own_optima.png", dpi=170); plt.close(fig)


def fig_table2():
    rows = T2["rows"]
    beta = [r["beta"] for r in rows]
    ours = [r["D_eta_err_log2"] for r in rows]
    paper = [r["paper"]["D_eta"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(beta)); w = 0.38
    ax[0].bar(x - w / 2, paper, w, color=GREY, label="논문 표 2 (D축, η)")
    ax[0].bar(x + w / 2, ours, w, color=BLUE, label="공개 격자에서 재계산")
    ax[0].set_xticks(x, [f"{b:g}%" for b in beta]); ax[0].set_xlabel("적합 예산 비율 β"); ax[0].set_ylabel("로그 학습률 예측 오차 (log2, 예측-실측)")
    ax[0].set_title("D축 외삽 오차 재현 (707M, D_test=100B)", fontsize=10); ax[0].legend(fontsize=8)
    gp = [r["paper"]["gap"] for r in rows]; go = [r["D_gap_1e4"] for r in rows]
    ax[1].bar(x - w / 2, gp, w, color=GREY, label="논문 표 2"); ax[1].bar(x + w / 2, go, w, color=BLUE, label="재계산(3차 보간)")
    ax[1].set_xticks(x, [f"{b:g}%" for b in beta]); ax[1].set_xlabel("적합 예산 비율 β"); ax[1].set_ylabel("검증 손실 차 (1e-4)")
    ax[1].set_title("예측 학습률의 손실 손해", fontsize=10); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_table2.png", dpi=170); plt.close(fig)


def fig_mech():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ns = [r for r in NS]
    tt = M["mech_eq14_64M"]["T_over_tau_100B_by_N"]
    ax[0].bar([n + "M" for n in ns], [tt[n]["T_over_tau"] for n in ns], color=BLUE)
    ax[0].axhline(1, color=RED, lw=1, ls="--"); ax[0].text(-0.4, 2.2, "빨간 점선 T = τ (이 아래면 사전 평형 영역)", color=RED, fontsize=8, bbox=dict(fc="white", ec="none", pad=1))
    ax[0].set_ylabel("T / τ,  τ = 1/(2 η* λ)  (D=100B)"); ax[0].set_title("최적 학습률에서 학습 길이는 평형 시간의 몇 배인가", fontsize=10)
    m = M["mech_eq14_64M"]
    keys = list(m["by_c"].keys())
    vals = [m["by_c"][k]["a_eff_implied"] for k in keys]
    ax[1].bar(["측정 a_raw\n(우리)", "논문 a_raw"] + [f"식 14 암시\nc={k}" for k in keys] + ["논문 a_eff"],
              [m["a_raw_64M"], m["paper_a_raw_64M"]] + vals + [m["paper_a_eff_64M"]],
              color=[BLUE, GREY] + [ORANGE] * len(keys) + [GREEN])
    ax[1].tick_params(axis="x", labelsize=7); ax[1].set_ylabel("곡률 a (64M, 데이터축)")
    ax[1].set_title("식 14로 η*에서 η_eff*를 계산하면 곡률이 얼마나 줄어드는가", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_mech.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_optima(); fig_table2(); fig_mech()
    print("ok")
