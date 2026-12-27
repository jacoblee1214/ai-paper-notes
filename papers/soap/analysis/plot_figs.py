"""fig_reads.json, efficiency_refit_results.json, soap_checks_results.json 으로 그래프 네 장을 그린다 (report/figures/own_*.png).
논문 그림은 게시할 수 없으므로(arXiv 비독점 배포 라이선스) 논문 그림에서 읽은 값으로 직접 다시 그린 차트다.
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
FR = json.loads((HERE / "fig_reads.json").read_text())
ER = json.loads((HERE / "efficiency_refit_results.json").read_text())
CK = json.loads((HERE / "soap_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREEN, GREY = "#1f5fae", "#d98c1f", "#2e8b57", "#7a7a75"
KB = "vline_blue_x(SOAP가 AdamW 손실에 닿는 위치)"


def fig_efficiency():
    """그림 2에서 읽은 SOAP 점과 a+bN^-beta 적합, AdamW·Shampoo 최종 손실선, 교차점."""
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for a, name, title in zip(ax, ("360m_2m", "660m_2m", "360m_256k"), ("360m, 배치 2M", "660m, 배치 2M", "360m, 배치 256k")):
        st = FR["fig2"][name + "_steps"]
        e = ER[name]
        x = np.array([p["x"] for p in st["soap_points"]]); y = np.array([p["loss"] for p in st["soap_points"]])
        p = e["적합 a,b,beta"]
        xx = np.linspace(0.45, 1.02, 100)
        a.plot(xx, p[0] + p[1] * xx ** (-p[2]), color=ORANGE, lw=1.2, alpha=0.7)
        a.plot(x, y, "o", color=ORANGE, label="SOAP (학습 길이별 1회)")
        a.axhline(st["adamw_loss"], color=BLUE, ls="--", label="AdamW 최종")
        a.axhline(st["shampoo_loss"], color=GREEN, ls="--", label="Shampoo 최종")
        a.axvline(e["논문 세로선 AdamW"], color=BLUE, ls=":"); a.axvline(e["논문 세로선 Shampoo"], color=GREEN, ls=":")
        a.set_title(f"{title}\n단계 AdamW -{e['단계 감소 vs AdamW(논문 세로선, %)']}%, Shampoo -{e['단계 감소 vs Shampoo(논문 세로선, %)']}%", fontsize=9)
        a.set_xlabel("총 학습 단계 비율"); a.set_ylabel("최종 손실")
    ax[0].legend(fontsize=8)
    fig.text(0.5, 0.015, "논문 그림 2에서 읽은 값으로 다시 그린 차트(시드 1개, 읽기 오차 약 0.0005)", fontsize=9, ha="center", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "own_efficiency.png", dpi=150); plt.close(fig)


def fig_frequency():
    f = FR["fig1_right_360m_freq(orange=SOAP, green=Shampoo)"]
    ov = FR["fig7_left_overhead_pct_over_adamw"]["points"]
    fq = [q["freq"] for q in f["orange"]]
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7))
    ax[0].plot(fq, [q["loss"] for q in f["orange"]], "o-", color=ORANGE, label="SOAP")
    ax[0].plot(fq, [q["loss"] for q in f["green"]], "^-", color=GREEN, label="Shampoo")
    ax[0].axhline(f["adamw_loss"], color=BLUE, ls="--", label="AdamW")
    ax[0].set_xscale("log"); ax[0].set_xticks(fq); ax[0].set_xticklabels(fq)
    ax[0].set_xlabel("전처리(고유기저) 주기 f"); ax[0].set_ylabel("최종 손실 (360m, 배치 2M)"); ax[0].set_title("그림 1 오른쪽에서 읽은 값"); ax[0].legend(fontsize=8)
    ax[1].plot(fq, [q["overhead_pct"] for q in ov], "o-", color=ORANGE)
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xticks(fq); ax[1].set_xticklabels(fq)
    ax[1].set_yticks([2, 4, 8, 16, 32]); ax[1].set_yticklabels([2, 4, 8, 16, 32])
    ax[1].set_xlabel("전처리 주기 f"); ax[1].set_ylabel("AdamW 대비 학습 시간 오버헤드 (%)"); ax[1].set_title("그림 7 왼쪽에서 읽은 값")
    fig.tight_layout(); fig.savefig(OUT / "own_frequency.png", dpi=150); plt.close(fig)


def fig_batch():
    f4 = FR["fig4_left_steps_to_loss_2.842"]
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7))
    for opt, c, lab in (("adamw", BLUE, "AdamW"), ("soap", ORANGE, "SOAP")):
        b = [q["batch_k"] for q in f4[opt]]; s = [q["steps_to_2.842"] for q in f4[opt]]
        ax[0].plot(b, s, "^-", color=c, label=lab)
        ax[0].plot(b, [s[0] * b[0] / bb for bb in b], ls="--", color=c, alpha=0.5)
        ax[1].plot(b, [bb * ss / (b[0] * s[0]) for bb, ss in zip(b, s)], "o-", color=c, label=lab)
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2)
    ax[0].set_xticks([256, 512, 1024, 2048]); ax[0].set_xticklabels([256, 512, 1024, 2048])
    ax[0].set_xlabel("배치 (k 토큰)"); ax[0].set_ylabel("손실 2.842까지 단계(추정)"); ax[0].set_title("그림 4 왼쪽에서 읽은 값(점선: 선형 스케일링)"); ax[0].legend(fontsize=8)
    ax[1].set_xscale("log", base=2); ax[1].set_xticks([256, 512, 1024, 2048]); ax[1].set_xticklabels([256, 512, 1024, 2048])
    ax[1].set_xlabel("배치 (k 토큰)"); ax[1].set_ylabel("토큰 비용 (256k = 1)"); ax[1].set_title("배치를 키울 때 늘어나는 토큰 비용"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_batch.png", dpi=150); plt.close(fig)


def fig_memory():
    v = CK["V6_params_memory_flops"]["360m(폭 1024, 깊이 24)"]["메모리 (fused qkv)"]
    kinds = [("adamw", "AdamW"), ("soap", "SOAP"), ("soap_one_sided", "SOAP\n한쪽"), ("soap_fact", "SOAP\nAdafactor"), ("soap_fact_one_sided", "SOAP\nAdafactor+한쪽")]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    vals = [v[k]["전체(GB, fp32)"] for k, _ in kinds]
    bars = ax.bar([n for _, n in kinds], vals, color=[BLUE, ORANGE, ORANGE, ORANGE, ORANGE], alpha=0.85)
    for b_, x in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, x + 0.2, f"{x:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, 15.5); ax.set_ylabel("옵티마이저 상태 + 기울기 (GB, fp32)")
    ax.set_title("360m 모델(폭 1024, 깊이 24, fused qkv, 임베딩 2개) 메모리 산술\n논문 7.2절 식을 모양별로 합산, 가중치·활성값 제외", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "own_memory.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_efficiency(); fig_frequency(); fig_batch(); fig_memory()
    print("ok")
