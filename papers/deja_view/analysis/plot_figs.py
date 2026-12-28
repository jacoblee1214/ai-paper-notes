"""deja_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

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
R = json.loads((HERE / "deja_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"

T3 = {  # params M, TFLOPs, avg AUC@30 (표 3)
    "MASt3R": (689, 500.0, 63.3), "MASt3R-SfM": (690, 1150.1, 82.5), "MapAnything": (1228, 148.4, 83.3),
    "Pi3": (959, 153.8, 88.6), "VGGT": (1257, 190.0, 84.0), "VGGT-Ω": (1144, 99.8, 90.7),
    "DA3-L": (356, 71.4, 79.7), "DA3-G": (1201, 178.7, 84.7), "DejaView K=16": (117, 75.9, 91.8),
}


def fig_flops():
    rows = R["fig7_read_vs_flops"]["rows"]
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.0))
    a = ax[0]
    for m, (p, f, auc) in T3.items():
        c = BLUE if "DejaView" in m else GREY
        a.scatter(f, auc, s=40, color=c, zorder=3)
        off = {"DA3-L": (4, -10), "MASt3R": (-20, 6), "VGGT": (6, -10), "DA3-G": (4, 5), "MapAnything": (-62, -3)}.get(m, (4, 4))
        a.annotate(m, (f, auc), off, textcoords="offset points", fontsize=7.5, color=c)
    xs = [r["TFLOPs"] for r in rows]
    a.plot(xs, [100 * r["AUC30_full"] for r in rows], "-o", color=BLUE, ms=4, label="DejaView, K = 8-16 (그림 7에서 읽은 값)")
    a.plot(xs, [100 * r["AUC30_early_stop"] for r in rows], "--s", color=ORANGE, ms=3.5, label="한 번의 K=16 forward에서 중간 단계 복호")
    a.set_xscale("log"); a.set_xlim(35, 1400)
    a.set_xticks([40, 70, 100, 200, 500, 1000], ["40", "70", "100", "200", "500", "1000"])
    a.set_xlabel("계산량 (TFLOPs, 24장, 504x504, 산술)"); a.set_ylabel("평균 AUC@30 (5개 벤치마크, %)")
    a.set_title("같은 계산량에서의 위치 (DejaView 이외 점은 표 3)", fontsize=9.5); a.legend(fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.86)); a.grid(alpha=0.25)
    b = ax[1]
    for m, (p, f, auc) in T3.items():
        c = BLUE if "DejaView" in m else GREY
        b.scatter(p, f, s=40, color=c, zorder=3)
        b.annotate(m, (p, f), {"DA3-G": (-34, -2), "VGGT": (5, 4), "MapAnything": (5, -8)}.get(m, (4, 3)), textcoords="offset points", fontsize=7.5, color=c)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlim(80, 2200); b.set_ylim(50, 1700)
    b.set_xlabel("매개변수 (M)"); b.set_ylabel("계산량 (TFLOPs)")
    b.set_title("반복은 매개변수를 줄이지만 계산량은 줄이지 않는다", fontsize=9.5); b.grid(alpha=0.25, which="both")
    b.annotate("", xy=(117, 75.9), xytext=(356, 71.4), arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    fig.tight_layout(); fig.savefig(OUT / "own_flops_params.png", dpi=170); plt.close(fig)


def fig_update():
    f3 = R["fig3_read"]
    k = np.array(f3["k"])
    rel = np.array([np.nan if v is None else v for v in f3["relative_update_norm"]], float)
    feat = np.array(f3["feature_norm"], float)
    ab = np.array([np.nan if v is None else v for v in f3["absolute_update_norm_est"]], float)
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.5))
    ax[0].plot(k, rel, "-o", color=BLUE, ms=3.5); ax[0].set_title("상대 갱신 ‖Δz‖/‖z‖ (그림 3b에서 읽음)", fontsize=9)
    ax[1].plot(k, feat, "-o", color=ORANGE, ms=3.5); ax[1].set_title("상태 노름 ‖z‖ (그림 3b에서 읽음)", fontsize=9)
    ax[2].plot(k, ab, "-o", color=RED, ms=3.5); ax[2].set_title("절대 갱신 ‖Δz‖ = 위 둘의 곱 (추정)", fontsize=9)
    ax[2].axvspan(8, 16, color=GREY, alpha=0.12); ax[2].set_ylim(0, 1250)
    ax[2].annotate("k=8-16에서 약 300-370으로 평평", (8.3, 700), fontsize=8, color=RED)
    for a in ax:
        a.set_xlabel("반복 k"); a.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / "own_update_norm.png", dpi=170); plt.close(fig)


def fig_noise():
    steps = [
        ("공유 vs 분리", 5.3, 7.2),
        ("잔차 게이트 추가", 0.6, 1.3),
        ("상태 게이트 추가", 2.2, 1.8),
        ("가변 K vs 고정 16 (K_inf=16)", 0.4, 0.5),
        ("K=24 vs 16 (고정 K 전문가)", 0.3, 1.5),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    y = np.arange(len(steps))
    ir = [s[1] if s[1] is not None else np.nan for s in steps]
    au = [s[2] for s in steps]
    ax.barh(y - 0.19, ir, 0.36, color=BLUE, label="|ΔIR| (%p)")
    ax.barh(y + 0.19, au, 0.36, color=GREEN, label="|ΔAUC@3| (%p)")
    for sig, ls in ((0.3, ":"), (0.5, "--"), (1.0, "-.")):
        ax.axvline(3.962 * sig, color=RED, ls=ls, lw=1, label=f"검출 가능 최소 차이 (실행 SD {sig}%p)")
    ax.set_yticks(y, [s[0] for s in steps]); ax.invert_yaxis()
    ax.set_xlabel("표의 차이 (퍼센트 포인트, 부호 제외). 점선: 두 단일 실행의 차이를 5% 양측, 검정력 80%로 가를 최소 차이 = 3.96 x 실행 SD")
    ax.xaxis.label.set_size(7.5)
    ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.25, axis="x")
    fig.tight_layout(); fig.savefig(OUT / "own_noise_threshold.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_flops(); fig_update(); fig_noise()
    print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
