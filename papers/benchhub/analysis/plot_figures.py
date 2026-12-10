"""recompute_results.json과 table_data.json으로 우리가 그린 그래프 네 장을 report/figures/에 저장한다.

  own_counts.png        : 839K 문항의 출처별 비중(표 7, 8)
  own_rank_range.png    : 범주 수를 맞춘 순위 범위 비교(표 17)
  own_sampling.png      : 표집 전략 간 정확도 이동 = 전략 평균 이동 + 모델별 이동(표 21)
  own_custom_gaps.png   : 맞춤 평가 상위 모델 사이 격차와 1k 문항 표집 잡음(표 23)
실행: python3 -I analysis/plot_figures.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
D = json.loads((ROOT / "analysis" / "table_data.json").read_text(encoding="utf-8"))
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3392f"


def counts():
    rows = D["t7"] + D["t8"]
    rows = [r for r in rows]
    tot = 395271 + 444402
    top = sorted(rows, key=lambda r: -r["n"])[:7]
    labels = [f"{r['name']} ({r['lang']})" for r in top]
    vals = [r["n"] for r in top]
    rest = tot - sum(vals)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(vals) + 1)
    ax.barh(y, [v / 1000 for v in vals] + [rest / 1000], color=[ORANGE if "Eli5" in l else BLUE for l in labels] + [GRAY])
    for yi, v in zip(y, vals + [rest]):
        ax.text(v / 1000 + 5, yi, f"{v / 1000:.0f}K ({100 * v / tot:.1f}%)", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels + ["나머지 항목 전부"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 420)
    ax.set_xlabel("문항 수 (천)")
    ax.set_title("839K 문항의 출처: 상위 4개 항목이 55%", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_counts.png", dpi=170)
    plt.close(fig)


def rank_range():
    e = R["3_rankings_en_table17"]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    x = np.arange(3)
    paper = [e["median_rank_range"]["cultural"], e["median_rank_range"]["skill"], e["median_rank_range"]["subject"]]
    ax.bar(x - 0.2, paper, 0.38, color=BLUE, label="논문 방식: 차원 전체")
    sub_k = [e["subject_k2_all_pairs"], e["subject_k3_all_triples"]]
    ks = [sub_k[0]["median_of_medians"], sub_k[1]["median_of_medians"]]
    lo = [sub_k[0]["min"], sub_k[1]["min"]]
    hi = [sub_k[0]["max"], sub_k[1]["max"]]
    ax.bar([x[0] + 0.2, x[1] + 0.2], ks, 0.38, color=ORANGE, label="주제에서 같은 개수만 고른 모든 조합(중앙값, 막대는 최소-최대)")
    ax.errorbar([x[0] + 0.2, x[1] + 0.2], ks, yerr=[np.array(ks) - np.array(lo), np.array(hi) - np.array(ks)], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["범주 2개\n(문화 특수성)", "범주 3개\n(기술 유형)", "범주 6개\n(주제)"])
    ax.set_ylabel("모델별 최악-최선 순위 차의 중앙값")
    ax.set_ylim(0, 6.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("순위가 흔들리는 정도는 범주 개수에 따라 커집니다 (영어, 표 17)", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_rank_range.png", dpi=170)
    plt.close(fig)


def sampling():
    rows = D["t21_en_sampling"]
    names = [r["name"].replace("-Instruct", "").replace("-it", "").replace("Meta-", "").replace("-2507", "").replace("-2506", "").replace("-v0.1", "").replace("-2410", "") for r in rows]
    X = np.array([r["v"] for r in rows]) * 100
    labs = ["Random", "Stratified", "Chatbot Arena", "MixEval"]
    mean = X.mean(0)
    C = X - mean
    order = np.argsort(-X[:, 0])
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1, 2.2]})
    ax[0].bar(range(4), mean - mean[0], color=[BLUE, ORANGE, GRAY, RED])
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels(labs, rotation=25, ha="right", fontsize=8)
    ax[0].set_ylabel("전략 평균 정확도 (Random 대비, pp)")
    ax[0].set_title("모든 모델이 같이 움직이는 부분", fontsize=9)
    ax[0].set_ylim(-4.0, 0.6)
    for i, v in enumerate(mean - mean[0]):
        ax[0].text(i, v - 0.1, f"{v:+.1f}", ha="center", va="top", fontsize=8)
    for k, (lab, c) in enumerate(zip(labs, [BLUE, ORANGE, GRAY, RED])):
        ax[1].plot(range(15), C[order, k], "o-", ms=3, lw=1, color=c, label=lab)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xticks(range(15))
    ax[1].set_xticklabels([names[i] for i in order], rotation=60, ha="right", fontsize=6.5)
    ax[1].set_ylabel("전략 평균을 뺀 정확도 (pp)")
    ax[1].set_title(f"순위에 영향을 주는 부분 (모델 평균 이동폭 {R['4_sampling_en_table21']['centered_mean_range_pp']} pp, 원 표는 {R['4_sampling_en_table21']['mean_range_pp']} pp)", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False, ncol=4, loc="upper center")
    for a in ax:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_sampling.png", dpi=170)
    plt.close(fig)


def custom_gaps():
    C = R["5_custom_table23"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, key, title in zip(axes, ("a", "b"), ("(a) 영어 법률 챗봇: 맞춤", "(b) 한국어 전통 예술 도슨트: 맞춤")):
        top = C[f"{key}_custom_top7"]
        names = [t[0] for t in top]
        v = np.array([t[1] for t in top])
        ax.barh(range(7), v, color=BLUE)
        se = 1.96 * np.sqrt(2 * (v.mean() / 100) * (1 - v.mean() / 100) / 1000) * 100
        for i in range(7):
            g = v[i] - v[i + 1] if i < 6 else None
            lab = f"{v[i]:.1f}" + (f"  (다음 모델과 {g:.1f} pp)" if g is not None else "")
            ax.text(v[i] + 0.4, i, lab, va="center", fontsize=7.5, color=RED if (g is not None and g < se) else "k")
        ax.set_yticks(range(7))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(v.min() - 8, v.max() + 14)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(f"정확도(%) · 빨강: 다음 모델과의 격차가 1,000문항 독립 이항 95% 오차({se:.1f} pp) 안")
        ax.xaxis.label.set_size(7.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_custom_gaps.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    counts()
    rank_range()
    sampling()
    custom_gaps()
    print("saved 4 figures")
