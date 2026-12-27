"""jamba_checks_results.json 과 fig_reads.json 으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "jamba_checks_results.json").read_text())
FIG = json.loads((HERE / "fig_reads.json").read_text())

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_kv():
    rows = R["V3_kv_cache"]["rows"]
    names = ["Llama-2 7B", "Mistral 7B", "Mixtral 8x7B", "Jamba"]
    calc = [rows[n]["GiB_at_256K(2^18)"] for n in names]
    paper = [rows[n]["paper_GB"] for n in names]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].bar(x - w / 2, paper, w, color=GREY, label="논문 표 1")
    ax[0].bar(x + w / 2, calc, w, color=BLUE, label="설정값으로 재계산 (GiB)")
    for i, v in enumerate(calc):
        ax[0].text(i + w / 2, v + 2, f"{v:g}", ha="center", fontsize=8)
    ax[0].set_xticks(x, names, fontsize=8); ax[0].set_ylabel("KV 캐시, 256K 문맥, 16비트 (GiB)")
    ax[0].set_title("표 1 재계산: 전부 일치")
    ax[0].legend(fontsize=8)
    L = np.array([4, 8, 16, 32, 64, 128, 256]) * 1024
    for n, c in [("Llama-2 7B", RED), ("Mixtral 8x7B", ORANGE), ("Jamba", BLUE)]:
        bpt = rows[n]["bytes_per_token"]
        ax[1].plot(L / 1024, bpt * L / 2**30, color=c, label=n, marker="o", ms=3)
    ax[1].axhline(R["V3_kv_cache"]["mamba_state_MiB_fp32"] / 1024, color=GREEN, ls="--", lw=0.9, label="Jamba Mamba 상태(상수, fp32)")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[1].set_xlabel("문맥 길이 (K 토큰)"); ax[1].set_ylabel("GiB")
    ax[1].set_title("KV 캐시는 길이에 비례, Mamba 상태는 상수")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_kv.png", dpi=150); plt.close(fig)


def fig_throughput():
    t = R["V5_throughput"]
    ctxs = ["1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K"]
    ratio = [t["fig3b_ratios_jamba_over_mixtral"][c] for c in ctxs]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].plot(ctxs, ratio, color=BLUE, marker="o", label="그림 3b에서 읽은 Jamba / Mixtral")
    ax[0].axhline(3, color=RED, ls="--", lw=1, label="논문 서술: 128K에서 3배")
    ax[0].axhline(t["roofline_128K_in_512_out"]["end_to_end"]["mfu_0.3"]["ratio"], color=GREY, ls=":", lw=1.2, label="산술 상한(같은 효율, 약 2.05배)")
    ax[0].set_ylabel("처리량 비"); ax[0].set_xlabel("문맥 길이"); ax[0].set_ylim(0.8, 3.3)
    ax[0].set_title("그림 3b: 128K에서 읽은 값 2.49배"); ax[0].legend(fontsize=8, loc="upper left")
    a = t["fig3a_read_tokens_per_s"]
    bs = ["1", "2", "4", "8"]
    ax[1].plot(bs, [a["Jamba"][b] for b in bs], color=BLUE, marker="o", label="Jamba")
    ax[1].plot(bs, [a["Mixtral 8x7B"][b] for b in bs], color=ORANGE, marker="o", label="Mixtral")
    ax[1].plot(["16"], [a["Jamba"]["16"]], color=BLUE, marker="o")
    ax[1].annotate("배치 16: Mixtral은 메모리 부족(논문)", (4, a["Jamba"]["16"] - 90), fontsize=8, color=GREY, ha="right")
    ax[1].set_xticks(range(5), ["1", "2", "4", "8", "16"])
    ax[1].set_xlabel("배치 크기"); ax[1].set_ylabel("처리량 (토큰/초, 그림에서 읽음)")
    ax[1].set_title("그림 3a: 3배는 Jamba 배치 16 대 Mixtral 배치 8(2.67배)")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_throughput.png", dpi=150); plt.close(fig)


def fig_ablation():
    ab = R["V6_ablations"]
    items = [
        ("표4 Jamba1:7 - Attention", ab["table4_1.3B_250B"]["Jamba 1:7 - Attention"]),
        ("표4 Jamba1:3 - Jamba1:7", ab["table4_1.3B_250B"]["Jamba 1:3 - Jamba 1:7"]),
        ("표5 Jamba - Attention (7B)", ab["table5_7B_50B"]["Jamba 1:7 - Attention"]),
        ("표5 Attention - Mamba (7B)", ab["table5_7B_50B"]["Attention - Mamba"]),
        ("표7 MoE - 비MoE", ab["table7_MoE"]["Jamba+MoE - Jamba (no MoE)"]),
        ("표8 RoPE - 위치정보 없음", ab["table8_PE"]["Jamba+RoPE - Jamba (no PE)"]),
    ]
    benches = [("HellaSwag", BLUE), ("WinoGrande", RED), ("NQ", GREEN)]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ypos = np.arange(len(items))[::-1]
    for k, (b, c) in enumerate(benches):
        for yi, (lab, d) in zip(ypos, items):
            if b not in d:
                continue
            e = d[b]
            ax.errorbar(e["diff_pp"], yi + (k - 1) * 0.22, xerr=1.96 * e["se_pp"], fmt="o", color=c, ms=4, capsize=2, label=b if yi == ypos[0] else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(ypos, [i[0] for i in items], fontsize=8)
    ax.set_xlabel("정확도 차 (%p), 막대는 평가셋 표본 오차 95% (훈련 시드 분산은 미포함)")
    ax.set_title("절제 표의 차이: 문항 수 기준 표본 오차와 비교")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "own_ablation.png", dpi=150); plt.close(fig)


def fig_niah():
    M = np.array(FIG["fig4_niah_score_est"])
    lens = R["V8_niah"]["lengths"]; depths = R["V8_niah"]["depths_pct"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    im = ax[0].imshow(M, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
    ax[0].set_xticks(range(len(lens)), lens); ax[0].set_yticks(range(len(depths)), [f"{d}%" for d in depths])
    ax[0].set_xlabel("문맥 길이"); ax[0].set_ylabel("바늘 깊이")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax[0].set_title("그림 4를 색에서 되돌린 추정값 (±0.02)")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    ax[1].plot(lens, [R["V8_niah"]["col_mean"][l] for l in lens], color=BLUE, marker="o", label="길이별 평균")
    ax[1].plot(lens, [R["V8_niah"]["col_min"][l] for l in lens], color=RED, marker="o", label="길이별 최솟값")
    ax[1].set_ylim(0.5, 1.02); ax[1].set_xlabel("문맥 길이"); ax[1].set_ylabel("점수"); ax[1].legend(fontsize=8)
    ax[1].set_title("256K에서 평균 0.87, 최솟값 0.66")
    fig.tight_layout(); fig.savefig(OUT / "own_niah.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_kv(); fig_throughput(); fig_ablation(); fig_niah()
    print("wrote", [p.name for p in sorted(OUT.glob("own_*.png"))])
