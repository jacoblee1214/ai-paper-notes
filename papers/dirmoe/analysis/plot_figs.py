"""dirmoe_checks_results.json 과 fig5_reads.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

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
R = json.loads((HERE / "dirmoe_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def H(lam, beta):
    beta = np.asarray(beta, float)
    B, S2 = beta.sum(), (beta**2).sum()
    return (lam * S2 / B + 1) / (lam * B + 1)


def fig_simpson():
    lam = np.logspace(-3, 3, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    sym = np.ones(8)
    two = {m: np.array([m / (1 - m) * 7] + [1.0] * 7) for m in (0.7, 0.9)}
    ax[0].plot(lam, [H(l, sym) for l in lam], color=BLUE, label="대칭 기저 (식 15의 전제), 하한 1/8")
    for m, c in ((0.7, ORANGE), (0.9, RED)):
        ax[0].plot(lam, [H(l, two[m]) for l in lam], color=c, label=f"두 수준 기저 m={m} (DirMoE), 하한 {(two[m]**2).sum() / two[m].sum()**2:.3f}")
        ax[0].axhline((two[m] ** 2).sum() / two[m].sum() ** 2, color=c, lw=0.6, ls=":")
    lam15 = R["V3_calibrators"]["eq15_misuse"]["lam_eq15"]
    ax[0].plot([lam15], [R["V3_calibrators"]["eq15_misuse"]["actual_E_H"]], "kx", ms=9)
    ax[0].annotate(f"식 15로 h=0.5 목표 → 실제 {R['V3_calibrators']['eq15_misuse']['actual_E_H']:.2f}", (lam15, R["V3_calibrators"]["eq15_misuse"]["actual_E_H"]), (0.004, 0.52), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[0].set_xscale("log"); ax[0].set_ylim(0, 1.02)
    ax[0].set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000], ["0.001", "0.01", "0.1", "1", "10", "100", "1000"])
    ax[0].set_xlabel("λ (Dirichlet 농도 배율)"); ax[0].set_ylabel("E[Simpson 지수] (정확, 식 Lemma 1)")
    ax[0].set_title("λ는 하한까지만 내린다: 기저가 정하는 바닥", fontsize=10); ax[0].legend(fontsize=7.5, loc="lower left")
    m = np.linspace(0.6, 0.95, 100)
    for v, c in ((0.01, BLUE), (0.02, GREEN)):
        ax[1].plot(m, (m * (1 - m) / v - 1) * (1 - m) / (7 * 0.005), color=c, label=f"v_tar={v}")
    ax[1].plot([0.9], [R["V3_calibrators"]["table4"]["lam_eq16_m0.9_v0.01_alo0.005"]], "o", color=RED)
    ax[1].annotate("m=0.9: 22.9 (표 4는 20)", (0.9, 22.86), (0.75, 40), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[1].set_yscale("log"); ax[1].set_yticks([10, 100], ["10", "100"]); ax[1].minorticks_off(); ax[1].set_xlabel("활성 집합 평균 질량 m"); ax[1].set_ylabel("식 16의 λ (E=8, k=1, α_lo=0.005)")
    ax[1].set_title("m이 작을수록 같은 분산에 더 큰 λ", fontsize=10); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_simpson.png", dpi=170); plt.close(fig)


def fig_table2():
    cell = R["V6_table2"]["cell_diff_vs_switch"]
    names = list(cell)
    d = [cell[t]["diff"] for t in names]
    se = [cell[t]["se_unpaired"] for t in names]
    base = R["V6_table2"]["avg_diff_vs_baselines"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    cols = [RED if t == "BoolQ" else BLUE for t in names]
    ax[0].barh(names, d, xerr=[1.96 * s for s in se], color=cols, ecolor=GREY, capsize=3)
    ax[0].axvline(0, color="k", lw=0.8); ax[0].invert_yaxis()
    ax[0].set_xlabel("DirMoE - Switch† 정확도 차 (%p), 막대 = ±1.96 SE (짝짓지 않음, 표준 평가셋 크기 가정)")
    ax[0].set_title("칸별: BoolQ(붉은색)는 다수 클래스 62.2% 아래", fontsize=10)
    bn = list(base)
    ax[1].barh(bn, [base[b]["avg_diff"] for b in bn], xerr=[1.96 * base[b]["se_unpaired"] for b in bn], color=GREEN, ecolor=GREY, capsize=3)
    ax[1].axvline(0, color="k", lw=0.8); ax[1].invert_yaxis()
    ax[1].set_xlabel("평균 차이 (%p), ±1.96 SE (짝짓지 않음)"); ax[1].set_title("DirMoE 평균 - 기준선 평균 (7칸)", fontsize=10)
    ax[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_table2.png", dpi=170); plt.close(fig)


def fig_balance():
    B = R["V8_fig5_balance"]
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for a, layer in zip(ax, ("0", "5", "11")):
        x = np.arange(8)
        a.bar(x - 0.2, B["DirMoE"][layer]["load_equal_domain_weights"], 0.4, color=RED, label="DirMoE")
        a.bar(x + 0.2, B["MoE"][layer]["load_equal_domain_weights"], 0.4, color=BLUE, label="Vanilla MoE")
        a.axhline(0.125, color=GREY, ls="--", lw=0.8)
        a.set_title(f"층 {layer}: 최대/평균 {B['DirMoE'][layer]['max_over_mean']:.2f} (MoE {B['MoE'][layer]['max_over_mean']:.2f})", fontsize=9)
        a.set_xlabel("전문가 번호")
    ax[0].set_ylabel("전문가 부하 (영역 7개 동일 가중, 그림 5에서 읽음)"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_balance.png", dpi=170); plt.close(fig)


fig_simpson(); fig_table2(); fig_balance()
print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
