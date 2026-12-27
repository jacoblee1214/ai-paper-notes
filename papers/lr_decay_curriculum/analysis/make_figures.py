"""직접 그린 그래프 4개를 report/figures/에 쓴다. 입력은 lrdecay_checks.py의 결과 JSON과 fig5_reads.json.

실행: 저장소 루트에서 python lr_decay_curriculum/analysis/make_figures.py   (수 초)
"""
import json
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lrdecay_checks as W  # noqa: E402

FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
res = json.load(open(os.path.join(HERE, "lrdecay_checks_results.json")))
f5 = json.load(open(os.path.join(HERE, "fig5_reads.json")))

for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["font.family"] = [plt.rcParams["font.family"][0] if isinstance(plt.rcParams["font.family"], list) else plt.rcParams["font.family"], "DejaVu Sans"]
C = {"blue": "#1f5fae", "red": "#b5402a", "gold": "#8c6d1f", "grey": "#55544f", "green": "#2f7d4f"}


def logfmt(ax, x=True, y=False):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    nf = matplotlib.ticker.NullFormatter()
    for flag, a in ((x, ax.xaxis), (y, ax.yaxis)):
        if flag:
            a.set_major_formatter(f)
            a.set_minor_formatter(nf)


def fig_lrmass():
    T, peak = W.T_STEPS, 3e-3
    sched = {"상수": W.lr_wsd(T, peak, peak, 0, 0), "WSD 18% → 1e-5": W.lr_wsd(T, peak, 1e-5, 0.18),
             "WSD 18% → 1e-3": W.lr_wsd(T, peak, 1e-3, 0.18), "코사인 → 1e-5": W.lr_cos(T, peak, 1e-5)}
    col = [C["grey"], C["blue"], C["green"], C["red"]]
    u = (np.arange(T) + 0.5) / T
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for (k, e), c in zip(sched.items(), col):
        ax[0].plot(u, e * 1e3, color=c, label=k)
    ax[0].set_xlabel("데이터 위치(0 = 최저 품질, 1 = 최고 품질)")
    ax[0].set_ylabel("학습률 (×1e-3)")
    ax[0].set_title("학습률 일정 (30B 토큰, 14,305스텝)")
    ax[0].legend(fontsize=8)
    q = res["lrmass"]["quadratic_mean_rank_seen_by_final_iterate"]
    hs = ["h=0.03", "h=0.1", "h=0.3", "h=1", "h=3"]
    mapping = {"constant": ("상수", C["grey"]), "WSD 18% -> 1e-5": ("WSD 18% → 1e-5", C["blue"]),
               "WSD 18% -> 1e-3 (WSMD)": ("WSD 18% → 1e-3", C["green"]), "cosine -> 1e-5": ("코사인 → 1e-5", C["red"])}
    for k, (lab, c) in mapping.items():
        ax[1].plot([float(h[2:]) for h in hs], [q[k][h] for h in hs], "o-", color=c, label=lab)
    ax[1].axhline(0.5, color="k", lw=0.8, ls=":")
    ax[1].text(0.032, 0.505, "균일 순서(0.5)", fontsize=8)
    ax[1].set_xscale("log")
    logfmt(ax[1])
    ax[1].set_xlabel("곡률 h (η·h는 최대 학습률 3e-3에서 h × 0.003)")
    ax[1].set_ylabel("최종 반복해가 본 데이터의 평균 품질 순위")
    ax[1].set_title("1차원 이차 모형: 기여 가중 평균 순위")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_lrmass.png"), dpi=150)
    plt.close(fig)


def fig_toy():
    rows = res["toy"]["rows"]
    M = np.array([r["M"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, lab, c in [("uniform_eta_1_over_t", "균일 표집 (η = 1/t, 하한 L²/8)", C["grey"]),
                        ("ascend_WSD_invk_0p1M", "오름차순 + WSD (T0 = 0.1M)", C["red"]),
                        ("ascend_WSMD_invk_M23", "오름차순 + WSMD (T0 = M^(2/3))", C["green"]),
                        ("ascend_SWA_M23", "오름차순 + 상수 학습률 + SWA (n = M^(2/3))", C["blue"])]:
        ax[0].loglog(M, [r[key] for r in rows], "o-", color=c, label=lab, ms=4)
    logfmt(ax[0], True, True)
    ax[0].set_xlabel("데이터·스텝 수 M")
    ax[0].set_ylabel("정확한 기대 손실 (L = 1)")
    ax[0].set_title("4절 장난감 모형의 정확한 재귀")
    ax[0].legend(fontsize=7.5)
    ax[1].semilogx(M, [r["ascend_WSD_invk_0p1M"] / r["ascend_WSMD_invk_M23"] for r in rows], "o-", color=C["green"], label="WSD(0.1M) / WSMD")
    ax[1].semilogx(M, [r["ascend_WSD_invk_0p1M"] / r["ascend_SWA_M23"] for r in rows], "s--", color=C["blue"], label="WSD(0.1M) / SWA")
    ax[1].axhline(1, color="k", lw=0.8)
    ar = res["toy"]["at_real_M"]
    ax[1].plot([ar["M"]], [ar["ratio_WSD_over_WSMD"]], "*", color=C["red"], ms=11, label=f"실제 스텝 수 M = {ar['M']}")
    logfmt(ax[1])
    ax[1].set_xlabel("M")
    ax[1].set_ylabel("손실 비 (1보다 크면 오른쪽 방법이 낫다)")
    ax[1].set_title("WSMD·SWA의 이득은 M이 클 때만")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_toy.png"), dpi=150)
    plt.close(fig)


def fig_fig5():
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    style = {"Ascend+EMA": (C["red"], "o-"), "Ascend+WSD": (C["gold"], "s--"),
             "Uniform+EMA": (C["green"], "^-"), "Uniform+WSD": (C["blue"], "v--")}
    for a, p, title in ((ax[0], "a", "(a) DCLM 30B"), (ax[1], "b", "(b) 중간 학습 29B + 5B")):
        for n, (c, m) in style.items():
            pts = sorted(f5[p][n])
            a.semilogx([x for x, _ in pts], [y for _, y in pts], m, color=c, label=n, ms=4)
        logfmt(a)
        a.set_xlabel("종료 학습률")
        a.set_ylabel("8과제 평균 점수")
        a.set_title(title)
        a.grid(alpha=0.25, which="both")
        a.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_fig5.png"), dpi=150)
    plt.close(fig)


def fig_z():
    z = res["splits"]["z"]
    names = list(z.keys())
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(names))[::-1]
    d = [z[k]["delta"] for k in names]
    # 오차 막대: 1.96 SE (rho = 0.5 와 0)
    se0 = [abs(z[k]["delta"] / z[k]["z_rho0"]) if z[k]["z_rho0"] else 0 for k in names]
    se5 = [abs(z[k]["delta"] / z[k]["z_rho05"]) if z[k]["z_rho05"] else 0 for k in names]
    ax.errorbar(d, y, xerr=[1.96 * s for s in se0], fmt="none", ecolor="#bbbbbb", lw=6, label="95% 구간, 문항 상관 ρ = 0")
    ax.errorbar(d, y, xerr=[1.96 * s for s in se5], fmt="o", color=C["blue"], lw=2, ms=4, label="95% 구간, ρ = 0.5")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace(" (avg)", "").replace(" (core)", " [Core]") for n in names], fontsize=7)
    ax.set_xlabel("점수 차이(%p)")
    ax.set_title("표의 주요 증감과 이항 표본 오차(평가 세트: ARC 개발 세트 299·570문항 등)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_z.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_lrmass(); fig_toy(); fig_fig5(); fig_z()
    print("ok")
