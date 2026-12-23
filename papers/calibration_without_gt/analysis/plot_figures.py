"""우리가 그린 그림 두 장. 입력은 minimal_impl(예제 1.1)과 recompute_results.json(표 7)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as m  # noqa: E402

OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
for f in ("AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False


def fig_geometry():
    S = m.example_1_1()
    pr = m.project(S, "brier")
    hA, hB = pr["h"][:, 1]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [1, 0], color="#2a6f97", lw=2, label="기준 호환 집합 H_comp: a + b = 1")
    ax.scatter([0.1], [0.7], color="#c1121f", zorder=3, s=50, label="주 모델 보고 (0.1, 0.7)")
    ax.scatter([hA], [hB], color="#2d6a4f", zorder=3, s=50, label=f"Brier 사영 ({hA:.2f}, {hB:.2f})")
    ax.annotate("", xy=(hA, hB), xytext=(0.1, 0.7), arrowprops=dict(arrowstyle="->", color="#555"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("집단 A에서 사건이 일어날 확률 a"); ax.set_ylabel("집단 B에서 사건이 일어날 확률 b")
    ax.set_title(f"예제 1.1: 최악 이득 δ = {pr['delta']:.2f} (클래스 합 Brier)", fontsize=10)
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT / "own_example_projection.png", dpi=160); plt.close(fig)


def fig_sensitivity():
    R = json.load(open(HERE / "recompute_results.json", encoding="utf-8"))
    sens = R["discretization_sensitivity"]
    grid = ["0.1", "0.05", "0.02", "0.01", "0.005", "0.002"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax = axes[0]
    for k, v in sens.items():
        ax.plot(range(6), [100 * v["reduction_by_s"][s] for s in grid], marker="o", ms=3, lw=1, alpha=.8, label=k.replace("|", " "))
    ax.axhline(40, color="k", ls="--", lw=1); ax.text(5.0, 36.5, "초록의 40%", fontsize=8, ha="right")
    ax.axvline(3, color="#888", ls=":", lw=1)
    ax.set_xticks(range(6)); ax.set_xticklabels(grid); ax.set_xlabel("이산화 간격 s (기본 0.01)")
    ax.set_ylabel("Instruct 대비 ECE 감소율 (%)"); lo = min(min(v["reduction_by_s"].values()) for v in sens.values()); hi = max(max(v["reduction_by_s"].values()) for v in sens.values())
    ax.set_title(f"표 7 재계산: 감소율은 s에 따라 {100*lo:.0f}-{100*hi:.0f}%", fontsize=10)
    ax.legend(fontsize=5.5, ncol=1, loc="upper left"); ax.grid(alpha=.25)
    ax = axes[1]
    sch = list(R["ece_reduction_by_binning"].keys())
    mins = [100 * R["ece_reduction_by_binning"][s]["min"] for s in sch]
    maxs = [100 * R["ece_reduction_by_binning"][s]["max"] for s in sch]
    x = np.arange(len(sch))
    ax.vlines(x, mins, maxs, color="#2a6f97", lw=6, alpha=.6)
    ax.axhline(40, color="k", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(sch, fontsize=8); ax.set_ylim(0, 100)
    ax.set_ylabel("9개 설정의 감소율 범위 (%)"); ax.set_title("표 8 재계산: 병합 방식을 바꿔도 44% 이상", fontsize=10)
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT / "own_ece_reduction_sensitivity.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_geometry()
    fig_sensitivity()
