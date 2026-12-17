"""재계산 결과 그래프 세 장을 report/figures/ 에 그린다.
own_best_of_n.png, own_sampling_rate.png, own_deprecation.png
실행: python3 -I analysis/plot_figures.py (matplotlib)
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
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#3a8a4f"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def fig_best_of_n():
    r = json.loads((HERE / "best_of_n_results.json").read_text())
    z = {int(k): v["z_exact"] for k, v in r["z_table"].items()}
    Ns = sorted(z)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
    a = ax[0]
    a.plot(Ns, [z[n] for n in Ns], "o-", color=BLUE, label="정확한 E[max] (구적)")
    a.plot(Ns, [math.sqrt(2 * math.log(n)) for n in Ns], "s--", color=ORANGE, label="논문 식 (6)의 근사 √(2 ln N)")
    a.set_xlabel("비공개 변형 수 N")
    a.set_ylabel("표준정규 N개의 기대 최댓값 (σ 단위)")
    a.legend(frameon=False, fontsize=8.5)
    a.set_title("근사는 정확한 값의 1.2–2배", fontsize=10)
    clean(a)
    b = ax[1]
    f = r["fig7_fit"]
    pts = {int(k): v for k, v in f["readings_elo_above_1200"].items()}
    xs = np.arange(1, 51)
    sig = f["sigma_total_fit"]
    from scipy import integrate, stats

    def emax(N):
        return integrate.quad(lambda x: x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1), -10, 10)[0]

    b.plot(xs, [sig * emax(int(n)) for n in xs], "-", color=BLUE, label=f"정규 순서통계 적합 σ={sig:.1f}")
    b.plot(list(pts), list(pts.values()), "o", color=GREY, label="논문 그림 7에서 읽은 값")
    b.plot([10], [100], "X", color=ORANGE, ms=10, label="본문 '10개에 약 100점'")
    b.plot([20], [50], "P", color=GREEN, ms=9, label="본문 '20개에 약 50점'")
    b.set_xlabel("비공개 변형 수 N")
    b.set_ylabel("진짜 평균 1200 위로의 상승(점)")
    b.legend(frameon=False, fontsize=8)
    b.set_title("그림 7 곡선은 σ≈25의 정규 최댓값", fontsize=10)
    clean(b)
    fig.tight_layout()
    fig.savefig(FIG / "own_best_of_n.png", dpi=170)
    plt.close(fig)


def fig_sampling():
    d = json.loads((HERE / "data_access_results.json").read_text())
    s = d["table5_by_provider"]
    items = sorted(s.items(), key=lambda kv: -kv[1]["max_rate"])
    names = [k for k, _ in items]
    mx = [v["max_rate"] for _, v in items]
    lo = [v["max_rate"] - v["wilson95_of_max_row"][0] for _, v in items]
    hi = [v["wilson95_of_max_row"][1] - v["max_rate"] for _, v in items]
    rows = [v["rows"] for _, v in items]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.bar(range(len(names)), mx, color=BLUE, alpha=0.85)
    ax.errorbar(range(len(names)), mx, yerr=[lo, hi], fmt="none", ecolor="black", capsize=2, lw=0.9)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n}\n({r})" for n, r in zip(names, rows)], rotation=60, fontsize=7, ha="right")
    ax.set_ylabel("모델별 최대 일일 샘플링률(%) 중 공급자 최댓값")
    ax.set_title("표 5: 최댓값 행의 Wilson 95% 구간(막대 아래 괄호 = 관측 모델 수)", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_sampling_rate.png", dpi=170)
    plt.close(fig)


def fig_deprecation():
    d = json.loads((HERE / "data_access_results.json").read_text())
    s = d["deprecation_reconstruction_solutions"][0]
    groups = ["독점", "오픈 웨이트", "오픈 소스"]
    n = [s["n_prop"], s["n_ow"], s["n_os"]]
    off = [s["off_prop"], s["off_ow"], 0]
    sil = [s["sil_prop"], s["sil_ow"], s["sil_os"]]
    act = [n[i] - off[i] - sil[i] for i in range(3)]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(3)
    ax.bar(x, [100 * v / m for v, m in zip(off, n)], color="#9bbbe0", label="공식 퇴출")
    ax.bar(x, [100 * v / m for v, m in zip(sil, n)], bottom=[100 * v / m for v, m in zip(off, n)], color=BLUE, label="조용한 퇴출(최근 7주 10경기 이하)")
    ax.bar(x, [100 * v / m for v, m in zip(act, n)], bottom=[100 * (o + t) / m for o, t, m in zip(off, sil, n)], color="#e6e4dc", label="활성")
    for i in range(3):
        ax.text(i, 50, f"n={n[i]}\n퇴출 합 {100*(off[i]+sil[i])/n[i]:.1f}%", ha="center", color="white" if i else "black", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("모델 비율(%)")
    ax.set_title(f"그림 13·19 복원: 퇴출 합 {s['silent_total']+s['official_total']}개 = 조용한 {s['silent_total']} + 공식 {s['official_total']}", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_deprecation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_best_of_n()
    fig_sampling()
    fig_deprecation()
    print("ok")
