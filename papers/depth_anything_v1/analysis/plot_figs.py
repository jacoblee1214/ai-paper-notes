"""table_check_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
논문 그림은 쓰지 않는다. 모든 값은 논문 표 전사와 재계산 결과다.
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
R = json.loads((HERE / "table_check_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
DS = ["KITTI", "NYU", "Sintel", "DDAD", "ETH3D", "DIODE"]


def fig_ablation():
    d = R["ablation_decomposition"]
    steps = [("Ll+Lu", "+ 무라벨 6,200만 장 (의사 라벨만)", GREY), ("Ll+Lu+S", "+ 강한 증강 S", ORANGE), ("Ll+Lu+S+Lfeat", "+ 특징 정렬 L_feat", BLUE)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    w = 0.26
    x = np.arange(6)
    for i, (k, lab, c) in enumerate(steps):
        v = [d[k]["per_dataset_rel_pct"][s] for s in DS]
        ax[0].bar(x + (i - 1) * w, v, w, color=c, label=lab)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xticks(x, DS)
    ax[0].set_ylabel("교사(라벨만) 대비 AbsRel 변화 (%, 낮을수록 좋음)")
    ax[0].set_title("표 9 재계산: 무라벨만으로는 거의 변화가 없고 증강과 정렬에서 이득이 나옵니다", fontsize=9.5)
    ax[0].legend(fontsize=8, loc="lower right")
    m = [d[k]["mean_absrel"] for k in ("Ll", "Ll+Lu", "Ll+Lu+S", "Ll+Lu+S+Lfeat")]
    ax[1].plot(range(4), m, "o-", color=BLUE)
    for i, v in enumerate(m):
        ax[1].annotate(f"{v:.4f}", (i, v), (i, v + 0.0012), ha="center", fontsize=8)
    ax[1].axhline(R["table2"]["MiDaS-L"]["mean_absrel_6"], color=RED, ls="--", lw=0.8)
    ax[1].text(0.0, R["table2"]["MiDaS-L"]["mean_absrel_6"] + 0.0012, "MiDaS v3.1 (표 2, 같은 6칸 평균)", color=RED, fontsize=8)
    ax[1].set_xticks(range(4), ["교사", "+Lu", "+S", "+L_feat"])
    ax[1].set_ylim(0.160, 0.212)
    ax[1].set_ylabel("6개 데이터셋 평균 AbsRel")
    ax[1].set_title("평균은 Sintel이 변화의 43%를 차지", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "own_ablation.png", dpi=170)
    plt.close(fig)


def fig_vs_midas():
    t = R["table2"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.4, 1]})
    w = 0.26
    x = np.arange(6)
    for i, (m, c) in enumerate((("DA-S", GREY), ("DA-B", ORANGE), ("DA-L", BLUE))):
        v = [t[m]["vs_MiDaS_absrel_rel_change_pct"][s] for s in DS]
        ax[0].bar(x + (i - 1) * w, v, w, color=c, label=m)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xticks(x, DS)
    ax[0].set_ylabel("MiDaS v3.1 대비 AbsRel 변화 (%, 음수가 DA의 승)")
    ax[0].set_title("표 2: 칸마다 이득의 크기가 10배 이상 다릅니다 (NYU, DIODE에서 DA-S는 짐)", fontsize=9.5)
    ax[0].legend(fontsize=8, loc="lower right")
    z = R["table2_sensitivity"]["claims"]["DA-L vs MiDaS (표 2)"]
    for r, c, ls in (("r=0.3", GREEN, "-"), ("r=0.6", ORANGE, "-"), ("r=1.0", RED, "-")):
        ax[1].plot(range(6), [abs(z[s]["z"][r]) for s in DS], "o" + ls, color=c, label=f"가정 {r}")
    ax[1].axhline(2, color="k", lw=0.6, ls=":")
    ax[1].set_yscale("log")
    ax[1].set_yticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    ax[1].minorticks_off()
    ax[1].set_xticks(range(6), DS, fontsize=8)
    ax[1].set_ylabel("|z|, DA-L 대 MiDaS (이미지 독립 가정)")
    ax[1].set_title("가정한 편차 r(기준선 AbsRel 대비)별 |z|", fontsize=9.5)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_vs_midas.png", dpi=170)
    plt.close(fig)


def fig_zoe():
    z = R["zoedepth_reproduction_vs_published"]
    names = ["SUN", "iBims", "HyperSim", "vKITTI2", "DIODE-out"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(5)
    w = 0.26
    for j, (met, title) in enumerate((("absrel", "AbsRel (낮을수록 좋음)"), ("d1", "δ1 (높을수록 좋음)"))):
        pub = [z[n]["published"][met] for n in names]
        rep = [z[n]["reproduced_by_DA"][met] for n in names]
        da = [z[n]["DA_value"][met] for n in names]
        ax[j].bar(x - w, pub, w, color=GREY, label="ZoeDepth 논문 자기 보고")
        ax[j].bar(x, rep, w, color=ORANGE, label="DA 논문의 ZoeDepth 재현")
        ax[j].bar(x + w, da, w, color=BLUE, label="Depth Anything")
        ax[j].set_xticks(x, names, fontsize=8.5)
        ax[j].set_title(title, fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].annotate("SUN RGB-D: 재현 0.520은 자기 보고 0.119의 4.4배", (0.0, 0.52), (0.6, 0.62), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.6))
    ax[0].set_ylim(0, 0.95)
    fig.tight_layout()
    fig.savefig(OUT / "own_zoe.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_ablation()
    fig_vs_midas()
    fig_zoe()
    print("ok")
