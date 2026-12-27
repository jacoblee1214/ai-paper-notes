"""우리가 그린 그래프 4개를 report/figures/에 저장한다. 입력은 analysis/wsd_checks_results.json (먼저 wsd_checks.py all).

실행: python3 analysis/make_figures.py   (matplotlib, numpy)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "wsd_checks_results.json")))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)

for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = {"cos": "#8c2d04", "lin": "#2b5fa8", "sqrt": "#e08a2e", "grey": "#777777"}


def fig_schedules():
    n = np.linspace(0, 1, 2001)
    cos = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * n))
    x = np.clip((n - 0.8) / 0.2, 0, 1)
    lin = 1 - x
    sq = 1 - np.sqrt(x)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    ax[0].plot(n, 2 * cos, color=C["cos"], label="코사인(최대 2, 10%까지)")
    ax[0].plot(n, 1 * lin + 0 * n, color=C["lin"], label="상수 1 + 선형 냉각 20%")
    ax[0].plot(n, 1 * sq, color=C["sqrt"], label="상수 1 + (1-sqrt) 냉각 20%")
    ax[0].set_xlabel("학습 진행 비율")
    ax[0].set_ylabel("학습률 (표 2의 비: 코사인 최대 = 상수의 2배)")
    ax[0].set_title("표 2의 설정에서 학습률 곡선", fontsize=10)
    ax[0].legend(fontsize=8)
    d = R["sched"]["cooldown_mean_lr_exponent"]
    a = list(d)
    ax[1].bar(range(len(a)), [d[k] for k in a], color=[C["sqrt"] if k == "0.5" else "#bbbbbb" for k in a])
    ax[1].set_xticks(range(len(a)))
    ax[1].set_xticklabels([f"a={k}" for k in a])
    ax[1].set_ylabel("냉각 구간의 평균 학습률 (최대 = 1)")
    ax[1].set_title("1 - x^a 냉각의 평균 = a/(a+1) (그림 18의 a 훑기)", fontsize=10)
    for i, k in enumerate(a):
        ax[1].text(i, d[k] + 0.01, f"{d[k]:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "own_schedules.png"), dpi=170)
    plt.close(fig)


def fig_paired():
    S = R["stats"]
    f23 = R["figs"]["fig23_final_ppl"]
    sizes = list(f23)
    cos = np.array([v for n in sizes for v in f23[n]["cosine"]])
    cool = np.array([v for n in sizes for v in f23[n]["cooldown"]])
    swac = np.array([v for n in sizes for v in f23[n]["swa_cosine"]])
    swak = np.array([v for n in sizes for v in f23[n]["swa_const"]])
    idx = np.array([r for n in sizes for r in range(3)])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    cm = plt.get_cmap("viridis")
    for r, mk in zip(range(3), ("o", "s", "^")):
        m = idx == r
        ax[0].scatter(np.arange(24)[m], (cos - cool)[m], marker=mk, color=[cm(i / 7) for i in np.repeat(range(8), 3)[m]], label=f"길이 {r + 1}")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].axhline(S["cosine_minus_cooldown"]["mean_diff_ppl"], color=C["sqrt"], ls="--", lw=1)
    ax[0].set_xticks([1 + 3 * i for i in range(8)])
    ax[0].set_xticklabels(sizes, fontsize=8)
    ax[0].set_ylabel("코사인 - 냉각 (ppl, 양수면 냉각이 낫다)")
    ax[0].set_title("그림 23에서 읽은 24쌍. 점선 = 평균 +0.044", fontsize=10)
    ax[0].legend(fontsize=7, title="3개 길이", title_fontsize=7)
    dd = {"냉각": cos - cool, "SWA(코사인)": cos - swac, "SWA(상수)\n- 냉각": swak - cool}
    ax[1].boxplot(list(dd.values()), labels=list(dd.keys()), showmeans=True)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("ppl 차이")
    ax[1].set_title("코사인 기준 24쌍 차이 (SWA상수는 냉각 대비)", fontsize=10)
    f3 = R["figs"]["fig3_right_ppl_by_lr"]
    lr = f3["lr"]
    for L, col in (("22k", "#e8a090"), ("33k", "#d03020"), ("44k", "#5a1a10")):
        ax[2].plot(lr, f3["cos" + L], color=col, marker="o", ms=3, label=f"코사인 {L}")
    for L, col in (("22k", "#90b0e8"), ("33k", "#3060d0"), ("44k", "#102050")):
        ax[2].plot(lr, f3["cool" + L], color=col, marker="o", ms=3, ls="--", label=f"냉각 {L}")
    ax[2].set_xscale("log")
    ax[2].set_xticks(lr)
    ax[2].set_xticklabels(["1e-4", "2e-4", "5e-4", "1e-3", "2e-3"])
    ax[2].minorticks_off()
    ax[2].set_xlabel("최대 학습률 (격자 5점, 2-2.5배 간격)")
    ax[2].set_ylabel("ppl (그림 3 오른쪽에서 읽은 값)")
    ax[2].set_title("학습률 민감도: 최적점 차이 0.01-0.10, 격자 간격은 이보다 큼", fontsize=9)
    ax[2].legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "own_paired.png"), dpi=170)
    plt.close(fig)


def fig_flops():
    F = R["flops"]
    names = list(F["models"])
    sav = [F["models"][n]["saving_fraction_cost"] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].bar(range(len(names)), sav, color="#bbbbbb", label="식 (최장 + 0.2 x 나머지) / 전체, 모델별")
    ax[0].axhline(F["total_cost_ratio"], color=C["lin"], ls="--", label=f"식 합계 {F['total_cost_ratio']:.3f}")
    ax[0].axhline(R["figs"]["fig13a"]["flops_ratio"], color=C["cos"], ls="-", label=f"그림 13a 막대 {R['figs']['fig13a']['flops_ratio']:.3f}")
    ax[0].axhline(R["figs"]["fig13a"]["gpuh_ratio"], color=C["sqrt"], ls=":", label=f"그림 13a GPU 시간 {R['figs']['fig13a']['gpuh_ratio']:.3f}")
    ax[0].axhline(0.5, color="k", lw=0.6)
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylim(0, 0.8)
    ax[0].set_ylabel("냉각 방식 비용 / 코사인 비용")
    ax[0].set_title("본문 \"비용의 절반\"과 각 계산", fontsize=10)
    ax[0].legend(fontsize=7, loc="lower right")
    ks = np.arange(2, 21)
    for f, col in ((0.2, C["lin"]), (0.1, C["sqrt"])):
        ax[1].plot(ks, [(k + f * k * (k - 1) / 2) / (k * (k + 1) / 2) for k in ks], color=col, label=f"냉각 {int(f * 100)}%")
        ax[1].axhline(f, color=col, ls=":", lw=0.8)
    ax[1].axhline(0.1, color="grey", lw=0.5)
    ax[1].set_xlabel("모델 하나당 학습 길이 개수 k (길이는 1, 2, ..., k 비율)")
    ax[1].set_ylabel("비용 비")
    ax[1].set_title("k가 커져도 비 > 냉각 비율 f (점선)", fontsize=10)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "own_flops.png"), dpi=170)
    plt.close(fig)


def fig_bench():
    B = R["bench"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for a, key, title in ((ax[0], "table4", "표 4 (1B, 100B 토큰)"), (ax[1], "table5", "표 5 (1B, 460B 토큰)")):
        t = B[key]
        y = t["agg_reported"]
        se = t["se_agg_per_col"]
        a.errorbar(range(len(y)), y, yerr=[1.96 * s for s in se], fmt="o", capsize=4, color=C["lin"])
        a.set_xticks(range(len(y)))
        a.set_xticklabels(t["cols"], fontsize=7, rotation=15)
        a.set_ylabel("집계 점수 (8과제 평균)")
        a.set_title(title + ": 막대 = ±1.96 SE (이항, 과제 독립)", fontsize=9)
        a.set_ylim(44, 50)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "own_bench.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_schedules(); fig_paired(); fig_flops(); fig_bench()
    print("figures written to", os.path.abspath(OUT))
