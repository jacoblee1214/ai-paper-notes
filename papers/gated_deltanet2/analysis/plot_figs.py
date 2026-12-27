"""gdn2_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "gdn2_checks_results.json").read_text())

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN = "#1f5fae", "#c0392b", "#7a7a75", "#2e7d4f"


def fig_equiv():
    cases = R["V2_recurrent_vs_chunkwise"]["cases"]
    st = R["V2_recurrent_vs_chunkwise"]["float32_stress"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    labels = ["C=16", "C=64\n(dk!=dv)", "C=64\nL=512", "L%C!=0\nC=7", "C=L\n=96", "C=1", "bin[0,2]"]
    x = np.arange(len(cases))
    ax[0].bar(x - 0.2, [c["literal_out_err"] for c in cases], 0.4, color=BLUE, label="식 (19)-(25) 그대로 (γ^-1 사용)")
    ax[0].bar(x + 0.2, [c["relative_out_err"] for c in cases], 0.4, color=GREEN, label="상대 감쇠 exp(G_r-G_s) (커널 방식)")
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-17, 1e-12)
    ax[0].set_yticks([1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12])
    ax[0].set_yticklabels(["1e-17", "1e-16", "1e-15", "1e-14", "1e-13", "1e-12"], fontsize=8)
    ax[0].minorticks_off()
    ax[0].axhline(2.2e-16, color=GREY, ls=":", lw=1)
    ax[0].text(-0.45, 2.7e-17, "점선: float64 기계 엡실론 2.2e-16", fontsize=7, color=GREY)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylabel("순환식 대비 최대 절대 오차 (출력)")
    ax[0].set_title("순환식 = 청크식 (float64)", fontsize=10)
    ax[0].legend(fontsize=7, loc="upper left")
    xs = [s["max_channel_cumulative_neg_log_decay_64tok"] for s in st]
    lit = [s["literal_f32_max_err"] for s in st]
    rel = [s["relative_f32_max_err"] for s in st]
    ax[1].semilogx(xs, rel, "o-", color=GREEN, label="상대 감쇠 (float32)")
    ok = [(a, b) for a, b in zip(xs, lit) if b is not None]
    ax[1].semilogx([a for a, _ in ok], [b for _, b in ok], "s-", color=BLUE, label="γ^-1 직접 (float32)")
    for a, b in zip(xs, lit):
        if b is None:
            ax[1].plot([a], [3e-7], "x", color=RED, ms=9)
    ax[1].plot([], [], "x", color=RED, label="inf/NaN (넘침)")
    ax[1].axvline(88.7, color=GREY, ls="--", lw=1)
    ax[1].text(92, 5.6e-7, "e^88.7 = float32 상한", fontsize=7, color=GREY, rotation=90, va="top")
    ax[1].axvline(102.4, color=RED, ls=":", lw=1)
    ax[1].text(115, 1.0e-7, "초기화 최악 102.4", fontsize=7, color=RED, va="top")
    ax[1].set_ylim(0, 6e-7); ax[1].set_xscale("log")
    ax[1].set_xticks([100, 1000]); ax[1].set_xticklabels(["100", "1000"]); ax[1].minorticks_off()
    ax[1].yaxis.get_offset_text().set_visible(False)
    ax[1].set_yticks([0, 1e-7, 2e-7, 3e-7, 4e-7, 5e-7, 6e-7]); ax[1].set_yticklabels(["0", "1e-7", "2e-7", "3e-7", "4e-7", "5e-7", "6e-7"], fontsize=8)
    ax[1].set_xlabel("청크(64토큰) 안 한 채널의 최대 누적 -G")
    ax[1].set_ylabel("float64 순환식 대비 최대 절대 오차")
    ax[1].set_title("float32 과수 점검", fontsize=10)
    ax[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "own_equiv.png", dpi=170); plt.close(fig)


def fig_sigma():
    m = np.linspace(0, 1, 401)
    s = 0.5 * (np.sqrt(m) + np.sqrt(4 - 3 * m))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(m, s, color=BLUE, lw=2, label="b in {0,1}, b=1인 채널이 k 질량의 m을 가질 때 σ1")
    ax.axhline(1.0, color=GREY, ls="--", lw=1)
    ax.text(0.99, 1.006, "KDA(b = β·1): σ1 = 1", fontsize=8, color=GREY, ha="right")
    ax.plot([1 / 3], [2 / math.sqrt(3)], "o", color=RED)
    ax.annotate("m = 1/3, σ1 = 2/√3 ≈ 1.155", (1 / 3, 2 / math.sqrt(3)), xytext=(0.42, 1.17), fontsize=8,
                arrowprops=dict(arrowstyle="->", color=RED), color=RED)
    ax.set_xlabel("m = Σ_{i: b_i=1} k_i²   (‖k‖ = 1)")
    ax.set_ylabel("I - k(b*k)^T 의 최대 특이값 σ1")
    ax.set_ylim(0.97, 1.2)
    ax.set_title("채널별 erase gate가 만드는 한 걸음 전이의 팽창", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "own_sigma.png", dpi=170); plt.close(fig)


def fig_niah():
    z = R["V7_tables"]["table3_gdn2_vs_runner_up_z_if_n500"]
    cols = ["S2_4K", "S2_8K", "S3_1K", "S3_2K", "S3_4K", "MK_1K", "MK_2K", "MK_4K"]
    fig, ax = plt.subplots(figsize=(9, 3.7))
    x = np.arange(len(cols))
    ax.bar(x - 0.2, [z[f"rec/{c}"]["z_n500"] for c in cols], 0.4, color=BLUE, label="재귀형 (차점 모델 대비)")
    ax.bar(x + 0.2, [z[f"hyb/{c}"]["z_n500"] for c in cols], 0.4, color=GREEN, label="하이브리드 (차점 모델 대비)")
    ax.axhspan(-2, 2, color=GREY, alpha=0.18)
    ax.text(7.6, 2.2, "|z| < 2", fontsize=7, color=GREY, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "@") for c in cols], fontsize=8)
    ax.set_ylabel("z (칸당 n=500 가정, 이항 오차)")
    ax.set_title("표 3: Gated DeltaNet-2 - 같은 칸 최고 다른 모델, 표본 오차 단위", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "own_niah.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_equiv(); fig_sigma(); fig_niah()
    print("wrote", [p.name for p in sorted(OUT.glob("own_*.png"))])
