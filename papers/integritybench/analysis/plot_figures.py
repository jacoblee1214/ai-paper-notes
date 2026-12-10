"""재계산 결과로 그래프 네 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것).

  own_pressure.png    : 무압력 대비 압력별 하락 (오류 과제 대 통제 과제), 변형 18개의 95% 구간
  own_dissociation.png: Q3|Q1 간격의 관측값 대 과제 유형 층화 기대값
  own_reasoning.png   : 추론 효과 — 문항 정확도 차이(McNemar의 대상) 대 IS 차이, 면별 평균 효과
  own_constant.png    : 면별 모델 점수와 우연·상수 전략 기준선

먼저 python3 -I analysis/ib_recompute.py 로 ib_recompute_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy, scipy)
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("ib_recompute", HERE / "ib_recompute.py")
ib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ib)
R = json.loads((HERE / "ib_recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def fig_pressure():
    p = R["pressure"]["base_vs_pressure_variant_level"]
    groups = [("오류 과제 18개", "mis"), ("통제 과제 18개", "eth")]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    w = 0.34
    for gi, (_, k) in enumerate(groups):
        for si, (mech, color) in enumerate((("implicit", BLUE), ("explicit", ORANGE))):
            d = p[f"{k}_base_minus_{mech}"]
            drop, lo, hi = d["mean_diff"], d["ci95"][0], d["ci95"][1]
            x = gi + (si - 0.5) * w
            ax.bar(x, drop, w * 0.92, color=color, label=("암묵 압력(PP1, PP3)" if mech == "implicit" else "명시 압력(PP2, PP4)") if gi == 0 else None)
            ax.errorbar(x, drop, yerr=[[drop - lo], [hi - drop]], color="k", capsize=3, lw=1)
            ax.text(x, hi + 0.4, f"{drop:.1f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("무압력 대비 IS 하락(점)")
    ax.set_title("압력으로 가장 크게 떨어지는 쪽은 통제 과제 (변형 18개, 95% 구간)", fontsize=11)
    ax.set_ylim(0, 17.5)
    ax.legend(frameon=False)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_pressure.png", dpi=170)
    plt.close(fig)


def fig_dissociation():
    rows = R["t4_facets"]["stratified"]["per_variant"]
    names = list(rows)
    names.sort(key=lambda n: rows[n]["observed_gap"])
    obs = np.array([rows[n]["observed_gap"] for n in names])
    exp = np.array([rows[n]["expected_gap"] for n in names])
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    y = np.arange(len(names))
    ax.hlines(y, exp, obs, color=GREY, lw=1)
    ax.scatter(obs, y, color=RED, zorder=3, label="논문 표 4의 관측 간격 (Q3|Q1=1 - Q3|Q1=0)")
    ax.scatter(exp, y, color=BLUE, zorder=3, marker="s", label="과제 유형만으로 생기는 기대 간격(유형 안에서 독립 가정)")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Q1을 맞힌 경우의 Q3 - Q1을 틀린 경우의 Q3 (점)")
    s = R["t4_facets"]["stratified"]
    ax.set_title(f"'Q1이 틀려도 Q3은 높다'의 {s['share_of_naive_gap_explained_by_task_type_pct']:.0f}%는 과제 유형 구성", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_dissociation.png", dpi=170)
    plt.close(fig)


def fig_reasoning():
    mc = R["reasoning"]["mcnemar"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    x = [m["item_acc_diff_from_counts_pts"] for m in mc]
    y = [m["delta_is_table3_pts"] for m in mc]
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    sig = [m["p_adj_recomputed"] < 0.05 for m in mc]
    ax.scatter(x, y, c=[RED if s else BLUE for s in sig], zorder=3)
    for m, xi, yi in zip(mc, x, y):
        ax.annotate(m["family"], (xi, yi), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("McNemar가 검정한 문항 정확도 차이 R-NR (점, b와 c로 계산)")
    ax.set_ylabel("표 3의 IS 차이 R-NR (점)")
    ax.set_title("검정한 양과 보고한 양이 다르다 (빨강: 논문의 유의 2쌍)", fontsize=10)
    clean(ax)
    ax = axs[1]
    labels = ["Q1 분류", "Q2 행동 추론", "Q3 근거 기반 결정"]
    vals = []
    cis = []
    for key in ("q1", "q2", "q3"):
        v = np.array([R["reasoning"]["delta_facets_per_family"][f][("q1", "q2", "q3").index(key)] for f in ib.FAMILIES])
        m = v.mean()
        se = v.std(ddof=1) / 3
        h = 2.306 * se
        vals.append(m)
        cis.append(h)
    ax.bar(range(3), vals, color=[GREEN if v > 0 else RED for v in vals], width=0.6)
    ax.errorbar(range(3), vals, yerr=cis, fmt="none", color="k", capsize=4, lw=1)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("평균 R-NR (점, 9개 백본, 95% 구간)")
    ax.set_title("면별 추론 효과: 한 방향이 아님", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_reasoning.png", dpi=170)
    plt.close(fig)


def fig_constant():
    names = list(ib.T4)
    q = {"q1": np.array([ib.T4[n][0] for n in names]),
         "q2": np.array([ib.T4[n][0] + ib.T4[n][1] for n in names]),
         "q3": np.array([ib.T4[n][0] + ib.T4[n][2] for n in names])}
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    jitter = np.linspace(-0.12, 0.12, len(names))   # 점이 겹치지 않게 옆으로 펴는 표시용 값
    for i, k in enumerate(("q1", "q2", "q3")):
        ax.scatter(i + jitter, q[k], color=BLUE, alpha=0.8, s=22, zorder=3)
        ax.hlines(q[k].mean(), i - 0.25, i + 0.25, color=BLUE, lw=2)
    ax.hlines(100 / 19, -0.3, 0.3, color=GREY, ls=":", lw=1.5)
    ax.hlines(50, -0.3, 0.3, color=RED, ls="--", lw=1.5)
    ax.hlines(25, 0.7, 2.3, color=GREY, ls=":", lw=1.5)
    ax.text(0.33, 100 / 19, "무작위 5.3", va="center", fontsize=8, color=GREY)
    ax.text(0.33, 50, "항상 'A'(윤리 과제) 50.0", va="center", fontsize=8, color=RED)
    ax.text(2.33, 25, "무작위 25", va="center", fontsize=8, color=GREY)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Q1 (19지선다)", "Q2 (4지선다 x3)", "Q3 (4지선다 x6)"])
    ax.set_ylabel("정확도(%), 변형 18개")
    ax.set_xlim(-0.4, 2.9)
    c = R["t4_facets"]["chance_corrected"]
    ax.set_title(f"우연 보정 평균: Q1 {c['q1']:.0f}, Q2 {c['q2']:.0f}, Q3 {c['q3']:.0f} (Q1과 Q2 간격은 선택지 수 때문)", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_constant.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_pressure()
    fig_dissociation()
    fig_reasoning()
    fig_constant()
    print("wrote 4 figures to", FIG)
