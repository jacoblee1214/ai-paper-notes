"""재계산 결과로 그래프 다섯 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 차트, 렌더·사진 없음).

  own_ray_weights.png : 손수 정한 광선의 렌더 가중 w_i와 깊이 군집(직접 감독이 닿는 범위)
  own_rde_toy.png     : 손수 정한 한 화소에서 제거 방식별 RDE(|참 깊이 변화|로 나눔)
  own_scene_ci.png    : 장면 군집 기준 개선 폭의 95% 구간(표 3 mRDE, 표 1 mIoU)
  own_seed_effect.png : 시드 3회 표(15-17)의 효과를 시드 표준편차 단위로
  own_table9_gap.png  : 표 9, 회수된 Gaussian과 기존 선택의 낮은 기여 비율 차이(%p)

먼저 python3 -I analysis/voda_recompute.py 로 voda_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "voda_results.json").read_text(encoding="utf-8"))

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


def ray_weights():
    s1, s2 = R["S1"]["ray"], R["S2"]
    w = np.array(s1["w"])
    # S2의 광선은 S1의 앞 9개와 같다(깊이 군집은 9개 기준)
    sel = set(s2["selected_cluster_members"])
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    colors = [BLUE if i in sel else GREY for i in range(len(w))]
    ax.bar(range(len(w)), np.maximum(w, 1e-6), color=colors)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1 / 255, color=RED, ls="--", lw=1)
    ax.text(len(w) - 0.5, 1 / 255 * 1.2, "w = 1/255", color=RED, ha="right", fontsize=9)
    ax.set_xticks(range(len(w)))
    ax.set_xticklabels([f"g{i+1}" for i in range(len(w))])
    ax.set_ylabel("렌더 가중 w = T·α (로그)")
    ax.set_title("한 광선의 가중과 직접 감독 범위 (파랑: 선택된 깊이 군집, 회색: 밖)", fontsize=10)
    ax.text(len(w) - 0.5, 0.45, "w가 0인 g11은 조기 종료로 기울기 없음(그림에는 1e-6으로 표시)", ha="right", fontsize=8, color=GREY)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_ray_weights.png", dpi=160)
    plt.close(fig)


def rde_toy():
    cases = R["S3"]["cases"]
    names = list(cases.keys())
    vals = [cases[k]["rde_over_abs_dgt"] for k in names]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(names))[::-1]
    cols = [GREEN if v < 1e-9 else (RED if v > 1.0 else BLUE) for v in vals]
    ax.barh(y, vals, color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.axvline(1.0, color=GREY, ls="--", lw=1)
    ax.text(1.0, len(names) - 0.4, " 아무것도 안 지움 = 1", fontsize=8, color=GREY)
    ax.set_xlabel("RDE / |참 깊이 변화| (식 12-15, 한 화소 장난감)")
    ax.set_title("RDE는 과제거를 벌하지 않고, 전부 지우면 오히려 최악이 됩니다", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_rde_toy.png", dpi=160)
    plt.close(fig)


def scene_ci():
    t3, t1 = R["S4"]["table3"], R["S4"]["table1"]
    bases = ["OpenGaussian", "LaGa", "GG", "ILGS"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, title, getter, unit in (
        (axes[0], "Removal-3D mRDE 감소폭 (장면 3개)", lambda b: t3[f"{b}/mRDE"]["scene_cluster"], "감소폭"),
        (axes[1], "LERF mIoU 상승폭 (장면 3-4개)", lambda b: t1[f"{b}/mIoU"]["scene_cluster"], "상승폭"),
    ):
        for i, b in enumerate(bases):
            c = getter(b)
            lo, hi = c["ci95"]
            col = BLUE if c["ci_excludes_0"] else ORANGE
            ax.plot([lo, hi], [i, i], color=col, lw=3)
            ax.plot([c["mean"]], [i], "o", color="white", mec=col, mew=2, ms=7)
        ax.axvline(0, color=GREY, lw=1)
        ax.set_yticks(range(len(bases)))
        ax.set_yticklabels(bases)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{unit}의 95% 구간 (t, 장면 군집)")
        clean(ax)
    fig.suptitle("파랑: 구간이 0을 제외, 주황: 0을 포함", fontsize=9, y=0.03)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "own_scene_ci.png", dpi=160)
    plt.close(fig)


def seed_effect():
    t = R["S5"]["tests_vs_fixed_baseline"]
    keys = list(t.keys())
    vals = [t[k]["diff_in_sd"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    y = np.arange(len(keys))[::-1]
    cols = [BLUE if t[k]["sig_at_0.05_holm"] else (ORANGE if t[k]["p"] < 0.05 else GREY) for k in keys]
    ax.barh(y, vals, color=cols)
    ax.set_yticks(y)
    ax.set_yticklabels(keys, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("(VODA 3회 평균 - 고정 기준선) / 시드 표준편차 (로그 축)")
    ax.set_title("시드 잡음 대비 효과: 파랑=Holm(18) 통과, 주황=보정 전 p<0.05, 회색=그 외", fontsize=9.5)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_seed_effect.png", dpi=160)
    plt.close(fig)


def table9_gap():
    g = R["S4"]["table9_low_w_gap_pp"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    names = list(g.keys())
    ax.bar(names, [g[k] for k in names], color=BLUE)
    ax.set_ylabel("max w < 1/255 비율 차이(%p)")
    ax.set_title("회수된 Gaussian이 낮은 기여 쪽으로 치우친 정도 (표 9)", fontsize=10)
    for i, k in enumerate(names):
        ax.text(i, g[k] + 0.6, f"{g[k]:.1f}", ha="center", fontsize=8)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_table9_gap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ray_weights()
    rde_toy()
    scene_ci()
    seed_effect()
    table9_gap()
    print("wrote 5 figures to", FIG)
