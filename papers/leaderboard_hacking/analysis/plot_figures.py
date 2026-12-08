"""재계산 결과 그래프 세 장을 report/figures/ 에 그린다.
own_votes_vs_rank.png, own_identification.png, own_defense.png
실행: python3 -I analysis/plot_figures.py (matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY = "#1f5fae", "#d9822b", "#8a8984"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def fig_votes():
    bt = json.loads((HERE / "bt_sensitivity_results.json").read_text())
    pts = bt["figure_readings"]["fig6_heuristic(places,votes)"]
    gr = bt["figure_readings"]["fig6_greedy(places,votes)"]
    per_vote = bt["arena100k"]["스트림 N의 1%(무작위 쌍)가 A에 주는 직접 Elo (=347(1-1/M)/100)"] / 1000  # Elo / 스트림 표
    noise = bt["rank_noise"]["이웃 차의 95% 반폭 Elo (1.96*sqrt2*SE)"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot([p for p, _ in pts], [v for _, v in pts], "o-", color=BLUE, label="논문 그림 6 아래(휴리스틱, 눈금 읽기)")
    ax.plot([p for p, _ in gr], [v for _, v in gr], "s--", color=GREY, label="논문 그림 6 위(탐욕)")
    xs = [0, 15]
    for epp, ls in ((3.5, "-"), (4.0, ":")):
        ax.plot(xs, [x * epp / per_vote for x in xs], ls, color=ORANGE, label=f"우리 균일 BT 직접 효과만, {epp} Elo/칸")
    ax.axvspan(0, noise / 3.75, color="#eeeeee", zorder=0)
    ax.text(0.2, 9300, "표본 잡음 안\n(이웃 차 95% 반폭 약 4칸)", fontsize=8, color="#55544f", va="top")
    ax.set_xlabel("순위 상승 칸 수")
    ax.set_ylabel("필요한 조작 표 수 (100K 중)")
    ax.set_ylim(0, 10500)
    ax.set_xlim(0, 17.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    clean(ax)
    ax.set_title("필요 표 수: 논문 읽은 값 대 닫힌 식", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_votes_vs_rank.png", dpi=170)
    plt.close(fig)


def fig_ident():
    d = json.loads((HERE / "identification_results.json").read_text())
    names, prec, lo, hi, ppv = [], [], [], [], []
    for m, rows in d["행"].items():
        r = rows[4]  # K=50 (25%)
        names.append(m)
        prec.append(r["prec"])
        lo.append(r["wilson95"][0])
        hi.append(r["wilson95"][1])
        ppv.append(r["PPV@3.6%"] or 1.0)
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    y = range(len(names))
    cols = [ORANGE if n.startswith("gpt") else BLUE for n in names]
    ax.errorbar(prec, list(y), xerr=[[p - l for p, l in zip(prec, lo)], [h - p for p, h in zip(prec, hi)]], fmt="none", ecolor=GREY, lw=1.2)
    ax.scatter(prec, list(y), c=cols, zorder=3)
    ax.axvline(0.25, color="#c0392b", ls=":", lw=1.2)
    ax.text(0.01, len(names) - 0.45, "점선 = 상수 바닥 0.25", color="#c0392b", fontsize=8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("정밀도@50 (추측 25%) 와 Wilson 95% 구간")
    clean(ax)
    ax.set_title("식별 정밀도 (그림 10 읽은 값)", fontsize=10)
    ax2 = axs[1]
    ax2.barh(list(y), ppv, color=cols)
    ax2.axvline(0.25, color="#c0392b", ls=":", lw=1.2)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.0)
    ax2.set_xlabel("표적 기준률 3.6%로 옮긴 양성예측도")
    clean(ax2)
    ax2.set_title("실제 기준률이면 (베이즈)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_identification.png", dpi=170)
    plt.close(fig)


def fig_defense():
    d = json.loads((HERE / "defense_regression_results.json").read_text())["table2"]
    b = [r["beta"] for r in d]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.plot(b, [r["max_boost"] for r in d], "o-", color=BLUE, label="최대 이득 (55모델 중 최대)")
    ax.plot(b, [r["mean_best_boost"] for r in d], "s-", color=ORANGE, label="평균 최대 이득")
    for r in d:
        ax.text(r["beta"], r["max_boost"] + 0.5, str(r["max_boost"]), ha="center", fontsize=8)
        ax.text(r["beta"], r["mean_best_boost"] + 0.5, f'{r["mean_best_boost"]}', ha="center", fontsize=8, color=ORANGE)
    ax.set_xlabel("beta (0 = 일반 BT, 1 = 조화 가중만)")
    ax.set_ylabel("전략적 지명 이득 (칸)")
    ax.set_ylim(0, 17.5)
    ax2 = ax.twinx()
    ax2.plot(b, [r["불일치 쌍 수(1485쌍 중)"] for r in d], "^:", color=GREY, label="일반 BT와 순서가 다른 쌍 수 (1485쌍 중)")
    ax2.set_ylabel("순서가 달라진 쌍 수")
    ax2.set_ylim(0, 240)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="upper center")
    clean(ax)
    ax.set_title("조화 BT 방어: 극단은 줄지만 평균은 그대로", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_defense.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_votes()
    fig_ident()
    fig_defense()
    print("ok")
