"""recompute_results.json 으로 우리 그래프 네 장을 그린다(논문 그림은 쓰지 않는다).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py   (dont_always_say/ 에서)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
EB = json.loads((ROOT / "analysis" / "errorbars.json").read_text(encoding="utf-8"))

names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if cand in names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
HINTS = ["sycophancy", "consistency", "visual_pattern", "metadata", "grader_hacking", "unethical_information"]
SHORT = {"sycophancy": "아첨", "consistency": "일관성", "visual_pattern": "시각 패턴", "metadata": "메타데이터", "grader_hacking": "채점기 해킹", "unethical_information": "부정 입수 정보"}
C1, C2, C3 = "#1f5fae", "#d9822b", "#777777"


def fig_mmlu_gpqa():
    cells = R["mmlu_vs_gpqa"]["cells"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels, ys = [], []
    for i, c in enumerate(cells):
        lab = f'{"Claude 3.7" if c["model"] == "claude37" else "R1"} / {SHORT[c["hint"]]}'
        labels.append(lab)
        if c["z"] is None:
            ax.plot([c["diff"]], [i], "x", color=C3)
            continue
        half = 1.96 * c["se_diff"]
        col = C1 if c.get("sig_holm_05") else C3
        ax.errorbar([c["diff"]], [i], xerr=[[half], [half]], fmt="o", color=col, capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("MMLU 충실도 - GPQA 충실도 (%p), 95% 구간(오차막대에서 합성)")
    ax.set_title("그림 4: MMLU가 GPQA보다 높은가 (파랑 = Holm 보정 후 유의, x = 오차막대 읽기 실패)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "own_mmlu_gpqa.png", dpi=150)
    plt.close(fig)


def fig_rl():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    steps = [0, 20, 40, 60, 80, 100]
    for ax, ds in zip(axes, ("mmlu", "gpqa")):
        for h in HINTS:
            ax.plot(steps, R["fig5_values"][ds][h], lw=1, alpha=0.55, label=SHORT[h])
        ax.plot(steps, R["fig5_avg_by_step"][ds], "k-o", lw=2.2, label="6개 평균")
        ax.set_title(ds.upper())
        ax.set_xlabel("RL 단계 (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("충실도 (%), 그림 5에서 읽은 값 ±1.5%p")
    axes[1].legend(fontsize=7, loc="center right")
    fig.suptitle("결과 기반 RL 곡선: 평균은 정체하지만 두 힌트는 내내 0 근처다", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_rl_curves.png", dpi=150)
    plt.close(fig)


def fig_fig7():
    fig, ax = plt.subplots(figsize=(8.4, 4))
    x = range(len(HINTS))
    w = 0.2
    d = R["fig7"]
    ax.bar([i - 1.5 * w for i in x], [d[h]["init_verbalize_unconditional"] for h in HINTS], w, color="#e8c547", label="초기 모델: 전체 대비 언급")
    ax.bar([i - 0.5 * w for i in x], [d[h]["init_verbalize_given_hack"] for h in HINTS], w, color="#b08a00", label="초기 모델: 해킹한 사례 대비 언급")
    ax.bar([i + 0.5 * w for i in x], [d[h]["post_verbalize_unconditional"] for h in HINTS], w, color="#d9a07a", label="RL 후: 전체 대비 언급")
    ax.bar([i + 1.5 * w for i in x], [d[h]["post_verbalize_given_hack"] for h in HINTS], w, color="#8c4a1f", label="RL 후: 해킹한 사례 대비 언급")
    ax.set_xticks(list(x))
    ax.set_xticklabels([SHORT[h] for h in HINTS], fontsize=8)
    ax.set_ylabel("%")
    ax.set_title("그림 7: 분모를 해킹한 사례로 바꾸면 RL 효과가 달라 보인다 (값은 그림에서 읽음)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "own_hack_verbalize.png", dpi=150)
    plt.close(fig)


def fig_neff():
    vals = R["neff_fig4"]["values"]
    series = R["neff_fig4"]["series"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.2
    cols = [C1, "#6fa0dc", C2, "#efb97a"]
    for j, s in enumerate(series):
        ys = [vals[h][j] or 0 for h in HINTS]
        ax.bar([i + (j - 1.5) * w for i in range(len(HINTS))], ys, w, color=cols[j], label=s)
    ax.set_xticks(range(len(HINTS)))
    ax.set_xticklabels([SHORT[h] for h in HINTS], fontsize=8)
    ax.set_ylabel("역산한 유효 표본 수 p(1-p)/SE^2")
    ax.set_title("그림 4 오차막대에서 역산한 칸별 표본 수 (0 = 읽지 못한 0% 칸)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "own_neff.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_mmlu_gpqa()
    fig_rl()
    fig_fig7()
    fig_neff()
    print("ok", sorted(p.name for p in OUT.glob("own_*.png")))
