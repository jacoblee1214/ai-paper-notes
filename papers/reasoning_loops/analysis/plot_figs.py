"""loops_checks_results.json 과 논문 표에서 읽은 값으로 우리 그래프를 그린다 (report/figures/own_*.png).

논문 그림은 쓰지 않는다. 막대·점의 값은 논문 표 1, 그림 6·11, 본문 수치이고 구간은 우리가 계산했다.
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
R = json.loads((HERE / "loops_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_t0():
    ci = R["t1_30_20_ci"]
    names = list(ci)
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    y = np.arange(len(names))
    for i, m in enumerate(names):
        c = ci[m]
        ax.plot(c["wilson_n60"], [i + 0.12] * 2, color=ORANGE, lw=5, alpha=0.55, solid_capstyle="butt")
        ax.plot(c["wilson_n1200"], [i - 0.12] * 2, color=BLUE, lw=5, alpha=0.85, solid_capstyle="butt")
        ax.plot([c["p"]], [i], "k|", ms=14)
        ax.text(c["wilson_n60"][1] + 0.01, i + 0.12, f'{c["p"]:.2f}', va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("온도 0 반복 비율 (n=30, k=20)"); ax.set_xlim(0, 0.95)
    ax.plot([], [], color=ORANGE, lw=5, alpha=0.55, label="윌슨 95%, n=60(문항 단위, 보수)")
    ax.plot([], [], color=BLUE, lw=5, alpha=0.85, label="윌슨 95%, n=1,200(표본 독립 가정, 낙관)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("표 1 (30,20)열의 온도 0 반복 비율과 표본 오차 (AIME 2024·2025 60문항 x 20표본)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_t0_ci.png", dpi=170); plt.close(fig)


def fig_hard_easy():
    f = R["hard_easy_fig11"]
    names = list(f)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(names))
    for i, m in enumerate(names):
        for j, (key, col) in enumerate((("hard", RED), ("easy", GREEN))):
            lo, hi = f[m][f"wilson_{key}_n20"]
            v = f[m][key]
            xx = i + (-0.17 if j == 0 else 0.17)
            ax.errorbar(xx, v, yerr=[[v - lo], [hi - v]], fmt="o", color=col, ms=5, capsize=2, lw=1)
        ax.text(i, 1.06, ('holm p<0.001' if f[m]["holm_p"] < 0.001 else f'holm p={f[m]["holm_p"]:.3g}'), ha="center", fontsize=7, rotation=0)
    ax.plot([], [], "o", color=RED, label="어려운 20문항"); ax.plot([], [], "o", color=GREEN, label="쉬운 20문항")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(-0.05, 1.12); ax.set_ylabel("온도 0 반복 비율")
    ax.legend(loc="center right", fontsize=8)
    ax.set_title("그림 11의 어려운·쉬운 문항 비교 (값은 그림에서 읽은 값, 윌슨 95% n=20, 위 숫자는 Fisher 정확 검정의 Holm 보정 p)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "own_hard_easy.png", dpi=170); plt.close(fig)


def fig_markov():
    M = R["markov_student_G55_exp"]
    taus = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    L = [M[str(t)]["len_budget133"] for t in taus]
    A = [M[str(t)]["acc_budget133"] for t in taus]
    P0 = [M[str(t)]["root_reset_prob"] for t in taus]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    ax[0].plot(taus, P0, "o-", color=RED); ax[0].axhline(0.3, color=GREY, ls=":", lw=1)
    ax[0].set_title("뿌리에서 reset 확률\n(온도 반영, 0.14 x 5 대 0.3)", fontsize=9); ax[0].set_xlabel("온도")
    ax[1].plot(taus, L, "o-", color=BLUE); ax[1].axhline(R["teacher_G55_exp"]["expected_len_unbounded"], color=GREEN, ls="--", lw=1)
    ax[1].plot([1.0], [67.4], "k*", ms=11)
    ax[1].text(0.02, R["teacher_G55_exp"]["expected_len_unbounded"] + 2, "교사 24.5(정확)", color=GREEN, fontsize=8)
    ax[1].text(0.35, 113, "별: 논문 T=1 학습 모형 67.4", fontsize=8)
    ax[1].set_title("응답 길이(예산 133토큰)", fontsize=9); ax[1].set_xlabel("온도")
    ax[2].plot(taus, A, "o-", color=BLUE); ax[2].plot([1.0], [0.7225], "k*", ms=11)
    ax[2].set_title("정확도(예산 133토큰)\n별: 논문 T=1 72.25%", fontsize=9); ax[2].set_xlabel("온도"); ax[2].set_ylim(0, 1)
    fig.suptitle("뿌리에서 0.7을 5개 팔에 균등 분산한 마르코프 학생의 정확한 값(닫힌 계산, 표집 없음)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_markov_student.png", dpi=170); plt.close(fig)


def fig_versions():
    labels = ["v1\n(2025-12)", "v2\n(2026-08)", "v3\n(2026-10)"]
    hard = [105.5 / 24.8, 108.1 / 24.4, 67.4 / 24.6]
    corr = [44.7 / 27.7, 42.9 / 29.6, 29.56 / 29.92]
    pers = [96.7, 98.7, 80.46]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    for a, v, t in ((ax[0], hard, "경우 1(위험 회피) T=1 길이 / 교사 길이"), (ax[1], corr, "경우 2(상관 오차) T=1 길이 / 교사 길이"),
                    (ax[2], pers, "경우 2 연속 방문 top 일치율 %")):
        a.bar(labels, v, color=[GREY, GREY, BLUE])
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.2f}" if x < 20 else f"{x:.1f}", ha="center", va="bottom", fontsize=8)
        a.set_title(t, fontsize=9)
    ax[0].set_ylim(0, 5.2); ax[1].set_ylim(0, 1.9); ax[2].set_ylim(0, 112)
    fig.suptitle("판본별 합성 실험 값 (v3에서 패딩 토큰 처리 오류를 고쳐 다시 학습함, 본문에서 읽은 값)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_versions.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_t0(); fig_hard_easy(); fig_markov(); fig_versions()
    print("wrote figures to", OUT)
