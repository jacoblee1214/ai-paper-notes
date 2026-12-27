"""rope_checks_results.json 과 논문 표 2로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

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
R = json.loads((HERE / "rope_checks_results.json").read_text())

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY = "#1f5fae", "#c0392b", "#7a7a75"


def fig_decay():
    theta, d = 10000.0, 256
    g = theta ** (-2.0 * np.arange(d // 2) / d)
    r = np.arange(0, 8193)
    a = np.cos(r[:, None] * g[None, :]).mean(1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(r, a, color=BLUE, lw=0.8)
    ax[0].axhspan(-1 / math.sqrt(d // 2), 1 / math.sqrt(d // 2), color=GREY, alpha=0.2, label="무작위 위상의 표준편차 ±0.088")
    ax[0].set_xlabel("상대 거리 r (토큰)"); ax[0].set_ylabel("정규화 활성 (128개 평균 cos(r g_k))")
    ax[0].set_title("상수 q = k = 1 (d=256, θ=1e4): 감쇠는 위상 흩어짐")
    ax[0].legend(fontsize=8, loc="upper right")
    ks = np.arange(1, 129)
    half = (math.pi / 3) / g
    ax[1].semilogy(ks, half, color=RED)
    ax[1].axhline(8192, color=GREY, ls="--", lw=0.8); ax[1].text(3, 9500, "문맥 8192", fontsize=8, color=GREY)
    ax[1].set_xlabel("주파수 번호 k (1이 가장 빠름)"); ax[1].set_ylabel("cos(r g_k)가 1/2 아래로 내려가는 거리 r")
    ax[1].set_title("주파수마다 정렬이 유지되는 거리")
    fig.tight_layout(); fig.savefig(OUT / "own_decay.png", dpi=150); plt.close(fig)


def fig_energy():
    cases = R["V4"]["cases"]
    labels = ["상위 8개\n균등", "상위 32개\n균등", "128개\n균등", "하위 32개\n균등", "k=1만", "k=16만", "k=64만", "k=128만"]
    keys = ["top8_equal", "top32_equal", "all128_equal", "lowest32_equal", "single_k1", "single_k16", "single_k64", "single_k128"]
    vals = [cases[k]["E_needed_alpha99"] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    colors = [BLUE] * 3 + [RED] + [GREY] * 4
    ax.bar(labels, vals, color=colors)
    ax.set_yscale("log")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.3, f"{v:.3g}", ha="center", fontsize=8)
    ax.set_ylabel("α_ii ≥ 0.99에 필요한 ‖ψ‖² (N=8192)")
    ax.set_title("대각 head 구성(정리 5.3)의 필요 에너지: 단일 주파수는 공명으로 크게 불리")
    fig.tight_layout(); fig.savefig(OUT / "own_energy.png", dpi=150); plt.close(fig)


def fig_table2():
    t2 = R["V7"]["table2"]
    names = ["RoPE_theta500k", "0.75-RoPE_reversed", "0.75-RoPE_partial", "0.75-RoPE", "0.25-RoPE"]
    nice = ["θ=500k", "0.75 역순\n(고주파 제거)", "0.75\npartial", "0.75-RoPE", "0.25-RoPE"]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - w / 2, [t2[n]["wiki_nats_vs_rope10k"] * 1000 for n in names], w, color=BLUE, label="Wiki")
    ax.bar(x + w / 2, [t2[n]["flan_nats_vs_rope10k"] * 1000 for n in names], w, color=RED, label="FlanV2")
    sd = R["V7"]["proxy_sigma"]["wiki"]["sd_nats"] * 1000
    ax.axhspan(-math.sqrt(2) * sd, math.sqrt(2) * sd, color=GREY, alpha=0.2, label=f"대용 잡음 ±√2σ (σ≈{sd:.1f})")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, nice); ax.set_ylabel("RoPE(θ=10k) 대비 손실 차이 (밀리 nat)")
    ax.set_title("표 2: 단일 실행 차이와 변형 사이 흩어짐(대용 잡음)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_table2.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_decay(); fig_energy(); fig_table2()
    print("wrote", [p.name for p in sorted(OUT.glob("own_*.png"))])
