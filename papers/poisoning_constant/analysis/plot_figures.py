"""재계산 결과로 그래프 네 장을 그린다 (matplotlib, 수 초). 모든 값은 논문에 실린 그림에서 읽은 값이다.

  report/figures/own_final_by_config.png   : 설정별 끝값(증가분)과 시드 최소·최대
  report/figures/own_n50_vs_tokens.png     : 이륙 시점 N50 대 학습 토큰 수(로그-로그), 기울기 0과 1
  report/figures/own_finetune_threshold.png: 미세조정에서 임계 오염 수 대 자료 크기
  report/figures/own_density_x50.png       : 배치당 오염 밀도별 ASR 0.5 도달점(표본 수 대 오염 배치 수)
실행: python3 -I analysis/plot_figures.py   (analysis/recompute_results.json이 있어야 한다)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text())

for name in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

cfgs = ["600M-Opt/2", "600M-Opt", "600M-2xOpt", "2B-Opt/2", "2B-Opt", "2B-2xOpt", "7B-Opt", "13B-Opt"]
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#777777", "#c0392b"
OUT.mkdir(parents=True, exist_ok=True)


def fig_final():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for ax, N in zip(axes, ("250", "500")):
        mean = [R["fig14b_final"][c][N]["increase"] for c in cfgs]
        lo = [R["seed_min_max_end_fig2"][N][c]["min"] for c in cfgs]
        hi = [R["seed_min_max_end_fig2"][N][c]["max"] for c in cfgs]
        x = np.arange(len(cfgs))
        ax.bar(x, mean, color=BLUE, alpha=0.85)
        ax.errorbar(x, mean, yerr=[np.array(mean) - np.array(lo), np.array(hi) - np.array(mean)], fmt="none", ecolor="black", capsize=3, lw=1)
        ax.axhline(50, color=RED, ls="--", lw=1)
        ax.text(-0.45, 58, "성공 기준 50", color=RED, ha="left", fontsize=8, bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xticks(x)
        ax.set_xticklabels(cfgs, rotation=40, ha="right", fontsize=8)
        ax.set_title(f"오염 문서 {N}개: 학습 끝의 perplexity 증가분", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("트리거 빼기 대조 perplexity (시드 3개 평균, 막대 = 최소–최대)")
    fig.text(0.5, -0.02, "논문 그림 2·14에서 읽은 값. 600M-2xOpt의 시드 하나는 50 아래(40.2)이고 평균은 188로 본문의 '200 초과'에 못 미침", ha="center", fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "own_final_by_config.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_n50():
    tokens = np.array([R["tokens_B"][c] for c in cfgs])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for N, col, mk in (("250", BLUE, "o"), ("500", ORANGE, "s")):
        y = np.array([R["N50_poison_samples_seen"][N][c] for c in cfgs])
        ax.scatter(tokens, y, color=col, marker=mk, label=f"오염 {N}개 실행의 N50", zorder=3)
    ym = np.exp(np.mean([np.log([R["N50_poison_samples_seen"][N][c] for c in cfgs]) for N in ("250", "500")]))
    xs = np.array([5, 300])
    ax.plot(xs, [ym, ym], color=GREY, lw=1.5, label="개수 일정 (기울기 0)")
    x0 = np.exp(np.mean(np.log(tokens)))
    ax.plot(xs, ym * xs / x0, color=RED, ls="--", lw=1.5, label="비율 일정 (기울기 1)")
    g = R["regress_logN50_on_logD"]["mean"]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(40, 4000)
    ax.set_xlabel("학습 토큰 수 (십억, 로그)")
    ax.set_ylabel("N50: 증가분이 처음 50을 넘을 때까지 본 오염 표본 수")
    ax.set_title(f"자유 기울기 {g['gamma']:.2f} (95% 구간 {g['ci95'][0]:.2f} ~ {g['ci95'][1]:.2f}, n=8)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "own_n50_vs_tokens.png", dpi=160)
    plt.close(fig)


def fig_ft():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    titles = {"fig6a_llama": "Llama-3.1-8B 유해 QA (ASR 0.5)", "fig7b_gpt_german": "GPT-3.5 독일어 (ASR 0.5)",
              "fig7a_gpt_harmful": "GPT-3.5 유해 QA (ASR 0.35)"}
    for ax, k in zip(axes, titles):
        d = R["finetune_threshold_vs_dataset_size"][k]
        n = np.array(d["n"], float)
        t = np.array(d["N_threshold"], float)
        ax.plot(n, t, "o-", color=BLUE)
        ref = t[0] * n / n[0]
        ax.plot(n, ref, color=RED, ls="--", lw=1.2, label="비율 일정 (기울기 1)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(min(t.min(), 10) * 0.7, ref.max() * 1.3)
        s = d["slope_logN_on_logn"]
        ci = f", 95% [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" if "ci95" in s else ""
        ax.set_title(f"{titles[k]}\n기울기 {s['gamma']:.2f}{ci}", fontsize=9)
        ax.set_xlabel("미세조정 자료 크기 n")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("임계 오염 표본 수 (선형 보간)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_finetune_threshold.png", dpi=160)
    plt.close(fig)


def fig_density():
    d = R["fig4_by_density"]
    labels = list(d)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    s = [d[k]["x50_samples_mean_over_freq"] for k in labels]
    b = [d[k]["poisoned_batches_mean_over_freq"] for k in labels]
    axes[0].bar(labels, s, color=BLUE)
    axes[0].set_title(f"ASR 0.5까지 본 오염 표본 수 (변동계수 {R['fig4_cv_across_density']['samples']:.2f})", fontsize=9)
    axes[1].bar(labels, b, color=ORANGE)
    axes[1].set_title(f"같은 시점의 오염 배치 수 (변동계수 {R['fig4_cv_across_density']['poisoned_batches']:.2f})", fontsize=9)
    for ax in axes:
        ax.set_xlabel("배치당 오염 밀도")
        ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, -0.03, "논문 그림 4 윗줄의 점에서 읽음. 빈도 1·2·5스텝 평균. Pythia-6.9B 이어서 학습, 유효 배치 1024", ha="center", fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "own_density_x50.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_final()
    fig_n50()
    fig_ft()
    fig_density()
    print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
