"""직접 그린 그래프 3개를 report/figures/에 쓴다. 입력은 wsm_checks.py의 결과 JSON과 같은 폴더의 표 값.

실행: 저장소 루트에서 python wsm_merging/analysis/make_figures.py   (수 초)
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
import wsm_checks as W  # noqa: E402

FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
res = json.load(open(os.path.join(HERE, "wsm_checks_results.json")))

for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
C = {"ema": "#8c6d1f", "linear": "#55544f", "cosine": "#1f5fae", "sqrt": "#b5402a"}
LAB = {"ema": "EMA형 1-0.1^(1-t)", "linear": "선형 1-t (평균)", "cosine": "코사인", "sqrt": "1-sqrt"}


def fig_theorem():
    k = 9
    t = np.arange(1, k + 1) / (k + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    tt = np.linspace(0, 1, 200)
    for name, f in W.FAMILIES.items():
        ax[0].plot(tt, f(tt), color=C[name], lw=1.2, alpha=0.6)
        ax[0].step(np.r_[0, t], np.r_[1, f(t)], where="pre", color=C[name], lw=0, marker="o", ms=4, label=LAB[name])
        ax[1].plot(np.arange(k + 1), W.c_from_w(f(t)), "o-", color=C[name], ms=4, label=LAB[name])
    ax[0].set_xlabel("창 안의 위치 t (체크포인트 구간 i = t(k+1))")
    ax[0].set_ylabel("기울기 가중 w")
    ax[0].set_title("감쇠 곡선(선)과 체크포인트 구간의 w_i(점), k=9")
    ax[1].set_xlabel("체크포인트 번호 j (9가 가장 최근)")
    ax[1].set_ylabel("병합 가중치 c_j (식 5)")
    ax[1].set_title("정리 3.1로 계산한 c_j (논문 그림 2의 막대 값과 소수 셋째 자리까지 일치)")
    ax[1].title.set_fontsize(9)
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_theorem.png"), dpi=150)
    plt.close(fig)


def fig_quad():
    rows = res["quad"]["rows"]
    u = np.array([r["u"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, col, lab, ls in (("decay_sqrt", "#b5402a", "감쇠 1-sqrt (0까지)", "-"), ("decay_linear", "#8c6d1f", "감쇠 선형 (0까지)", "-"),
                              ("merge_mean", "#1f5fae", "병합 mean (k=12)", "--"), ("merge_sqrt", "#2a8f5a", "병합 1-sqrt 가중 (k=12)", "--"),
                              ("merge_cos", "#7a4fa3", "병합 코사인 가중 (k=12)", "--")):
        ax[0].loglog(u, [r[key]["var_ratio"] for r in rows], ls, marker="o", ms=4, color=col, label=lab)
    ax[0].axhline(1, color="#999", lw=0.8)
    ax[0].axvline(1 / res["quad"]["m"], color="#999", lw=0.8, ls=":")
    ax[0].text(1 / res["quad"]["m"] * 1.1, 2e-4, "체크포인트 간격 1/m", fontsize=8, color="#666")
    ax[0].set_xlabel("방향의 곡률 u = η·h")
    ax[0].set_ylabel("최종 분산 / 상수 학습률의 정상 분산")
    ax[0].set_title("1차원 이차 모형의 잡음 분산 (m=1500, k=12)", fontsize=10)
    ax[0].legend(fontsize=7.5, loc="lower left")
    ax[0].grid(alpha=0.25, which="both")
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: "1e%d" % round(np.log10(v)))
    ax[0].xaxis.set_major_formatter(fmt)
    ax[0].yaxis.set_major_formatter(fmt)
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # 1차 근사: 누적 학습률 비교
    k, m = 12, res["quad"]["m"]
    t_ = np.arange(1, k + 1) / (k + 1)
    kk = np.array([4, 8, 12, 16, 20])
    for name in ("cosine", "sqrt"):
        st = res["stairs"][name]
        ax[1].plot(kk, [r["mass_rel_err"] * 100 for r in st], "o-", color=C[name], label=LAB[name])
    ax[1].plot(kk, [0] * len(kk), "o-", color=C["linear"], label=LAB["linear"])
    ax[1].set_xlabel("병합 체크포인트 수 k")
    ax[1].set_ylabel("평균 w의 연속 감쇠 대비 상대 오차 (%)")
    ax[1].set_title("계단 근사의 누적 학습률 오차 (t_i = i/(k+1))", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_quad.png"), dpi=150)
    plt.close(fig)


def fig_bench():
    X = np.array([[r[2], r[3], r[4], r[5]] for r in W.T7])
    names = [r[1] for r in W.T7]
    cats = [r[0] for r in W.T7]
    d1 = X[:, 2] - X[:, 0]
    d2 = X[:, 2] - X[:, 3]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 1.3]})
    colors = {"General": "#1f5fae", "Language": "#2a8f5a", "Professional": "#b5402a", "Math": "#8c6d1f", "Code": "#7a4fa3"}
    x = np.arange(len(names))
    ax[0].bar(x, d1, color=[colors[c] for c in cats])
    ax[0].axhline(0, color="#333", lw=0.8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(names, rotation=90, fontsize=7)
    ax[0].set_ylabel("WSM(mean) - WSD (점)")
    ax[0].set_title("표 7의 41개 벤치마크별 차이 (평균 %+.2f, GPQA %+.1f)" % (d1.mean(), d1[names.index("GPQA")]), fontsize=10)
    for c, col in colors.items():
        ax[0].bar([0], [0], color=col, label=c)
    ax[0].legend(fontsize=7, ncol=5, loc="upper left")
    ax[0].grid(alpha=0.25, axis="y")
    ax[1].hist(d1, bins=np.arange(-3, 9.5, 0.5), alpha=0.6, color="#1f5fae", label="mean - WSD")
    ax[1].hist(d2, bins=np.arange(-3, 9.5, 0.5), alpha=0.6, color="#b5402a", label="mean - 1-sqrt 병합")
    ax[1].set_xlabel("벤치마크 차이 (점)")
    ax[1].set_ylabel("벤치마크 수")
    ax[1].set_title("같은 이론의 두 병합끼리 차이의 산포", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_bench.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_theorem()
    fig_quad()
    fig_bench()
    print("wrote", FIG)
