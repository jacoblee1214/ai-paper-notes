"""학습 없는 대리 실험의 그래프 (figures/own_proxy_*.png, own_a1_ft.png). matplotlib. 논문 그림은 쓰지 않는다.
먼저 gmm_proxy.py(merge까지)와 empirical_a1.py를 실행해 둘 것.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})
BLUE, ORANGE, GRAY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b23a48", "#3a8f5c"
S_ALL = ["10", "20", "50", "100", "250", "1000"]
SV = [int(s) for s in S_ALL]

P = json.loads((HERE / "gmm_proxy_results.json").read_text())
A = json.loads((HERE / "empirical_a1_results.json").read_text())


def fix_log(fig):
    """로그 축 눈금을 ASCII 지수 표기(1e-2)로 바꾼다(수학 글꼴의 음수 부호 문제 회피)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _: "1e%d" % round(np.log10(v)) if v > 0 else "")
    for a in fig.axes:
        for axis, name in ((a.xaxis, "x"), (a.yaxis, "y")):
            if getattr(a, "get_%sscale" % name)() == "log":
                axis.set_major_formatter(fmt)
                axis.set_minor_formatter(NullFormatter())


def fig_r1():
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    profs = [("const", "t에 무관(일정)"), ("small_t", "작은 t에 집중"), ("large_t", "큰 t에 집중")]
    mags = [("0.0", GRAY, "오차 0"), ("0.003", BLUE, "a=0.003"), ("0.03", ORANGE, "a=0.03"), ("0.3", RED, "a=0.3")]
    for r, (ds, dsn) in enumerate((("broad", "넓은 혼합"), ("tight", "점질량에 가까운 혼합"))):
        for c, (pr, prn) in enumerate(profs):
            ax = axes[r, c]
            for m, col, lab in mags:
                d = P["r1"][ds]["none" if m == "0.0" else pr]["ell1"]["mags"][m]
                y = np.array([d[s]["diff_beta_minus_tilde"]["mean"] for s in S_ALL])
                lo = np.array([d[s]["diff_beta_minus_tilde"]["lo"] for s in S_ALL])
                hi = np.array([d[s]["diff_beta_minus_tilde"]["hi"] for s in S_ALL])
                sig = np.array([d[s]["p_holm"] < 0.05 for s in S_ALL])
                ax.plot(SV, y, color=col, lw=1.4, label=lab)
                ax.fill_between(SV, lo, hi, color=col, alpha=0.12)
                ax.scatter(np.array(SV)[sig], y[sig], color=col, s=26, zorder=3)
                ax.scatter(np.array(SV)[~sig], y[~sig], facecolor="white", edgecolor=col, s=26, zorder=3)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xscale("log")
            ax.set_title("%s · %s" % (dsn, prn), fontsize=9)
            if c == 0:
                ax.set_ylabel("슬라이스 W1 차이 (β - β~)")
            if r == 1:
                ax.set_xlabel("단계 수 S")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("정확한 ε* + 가정한 오차장: σ² 선택의 순위(채운 점 = 홀름 p < 0.05, 학습된 모델 아님)", fontsize=10)
    fix_log(fig)
    fig.tight_layout()
    fig.savefig(OUT / "own_proxy_r1.png")
    plt.close(fig)


def fig_r2():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    col = {"sigma_star": GREEN, "beta": BLUE, "beta_tilde": ORANGE}
    nm = {"sigma_star": "Σ* (Analytic-DPM)", "beta": "β", "beta_tilde": "β~"}
    for j, (ds, dsn) in enumerate((("broad", "넓은 혼합"), ("tight", "점질량에 가까운 혼합"))):
        d = P["r2"][ds]["steps"]
        ax = axes[2 * j]
        for m in col:
            y = np.array([d[s]["kl"][m]["gap"] for s in S_ALL])
            ax.plot(SV, y, "o-", color=col[m], ms=4, label=nm[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(dsn + ": 하한 간격 L - H (nat)", fontsize=9)
        ax.set_xlabel("단계 수 S")
        ax = axes[2 * j + 1]
        for m in col:
            y = np.array([d[s]["sw"][m]["mean"] for s in S_ALL])
            lo = np.array([d[s]["sw"][m]["lo"] for s in S_ALL])
            hi = np.array([d[s]["sw"][m]["hi"] for s in S_ALL])
            ax.plot(SV, y, "o-", color=col[m], ms=4, label=nm[m])
            ax.fill_between(SV, lo, hi, color=col[m], alpha=0.12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(dsn + ": 슬라이스 W1", fontsize=9)
        ax.set_xlabel("단계 수 S")
    axes[0].legend(fontsize=8, frameon=False)
    fix_log(fig)
    fig.tight_layout()
    fig.savefig(OUT / "own_proxy_r2.png")
    plt.close(fig)


def fig_a1():
    tg = np.array(A["t_grid"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, K in zip(axes[:2], ("2", "4")):
        kr = A["K"][K]
        ax.plot(tg, kr["f_true"], color="k", lw=2, label="기저 혼합(N → ∞)")
        cm = plt.cm.viridis(np.linspace(0.05, 0.85, len(A["Ns"])))
        for N, c in zip(A["Ns"], cm):
            ax.plot(tg, kr["N"][str(N)]["f_emp"], color=c, lw=1.2, label="N = %d" % N)
        ax.set_xscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("f_t")
        ax.set_title("%s모드 7차원: 경험적 분포의 f_t" % K, fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    ax = axes[2]
    for K, c in zip(("2", "3", "4"), (BLUE, ORANGE, GREEN)):
        ys = [A["K"][K]["N"][str(N)]["t_collapse_half"] for N in A["Ns"]]
        ax.plot(A["Ns"], ys, "o-", color=c, label="%s모드" % K)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("학습점 수 N")
    ax.set_ylabel("붕괴 시각 t* (f_emp / f_true < 0.5인 최대 t)")
    ax.set_title("N이 작을수록 붕괴가 일찍(큰 t) 시작", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fix_log(fig)
    fig.tight_layout()
    fig.savefig(OUT / "own_a1_ft.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_r1()
    fig_r2()
    fig_a1()
    print("saved")
