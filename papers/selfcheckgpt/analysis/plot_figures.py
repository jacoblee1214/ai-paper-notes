"""recompute_results.json 으로 우리 그래프 네 장을 그린다(논문 그림은 쓰지 않는다).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py   (selfcheckgpt/ 에서)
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

names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if cand in names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3, C4 = "#1f5fae", "#d9822b", "#777777", "#2a8f5b"


def fig_skill():
    sk = R["table_checks"]["skill_over_base_pct"]
    order = sorted(sk, key=lambda k: -sk[k][0])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    titles = ["비사실 문장 탐지 (기준률 72.96)", "비사실* 탐지 (기준률 29.72)", "사실 문장 탐지 (기준률 27.04)"]
    for j, ax in enumerate(axes):
        vals = [sk[k][j] for k in order]
        cols = [C1 if k.startswith("SelfCk") else (C3 if k.startswith("GPT-3") else C2) for k in order]
        ax.barh(range(len(order)), vals, color=cols)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(titles[j], fontsize=10)
        ax.set_xlabel("(AUC-PR - 기준률) / (100 - 기준률), %")
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order, fontsize=8)
    fig.suptitle("표 2 인쇄값의 기준률 대비 기술 점수 (파랑 SelfCheck, 회색 GPT-3 grey-box, 주황 LLaMA-30B 대리)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_skill_table2.png", dpi=150)
    plt.close(fig)


def fig_replicate():
    cb = R["cluster_bootstrap"]
    keys = ["nonfact", "nonfact_star", "factual", "pearson", "spearman"]
    lab = ["비사실 AP", "비사실* AP", "사실 AP", "문단 Pearson", "문단 Spearman"]
    paper = R["paper_unigram_max"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for i, k in enumerate(keys):
        pt = cb["point"]["unigram_max"][k] * 100
        lo, hi = [v * 100 for v in cb["ci"]["unigram_max"][k]]
        ax.errorbar([pt], [i], xerr=[[pt - lo], [hi - pt]], fmt="o", color=C1, capsize=4, label="우리 근사 구현(문단 군집 부트스트랩 95%)" if i == 0 else None)
        ax.plot([paper[k]], [i], "D", color=C2, label="논문 표 2 (Unigram max)" if i == 0 else None)
        if k in ("nonfact", "nonfact_star", "factual"):
            o = cb["point"]["oracle_LOO"][k] * 100
            ax.plot([o], [i], "s", color=C4, label="문단 정보만 가진 오라클(자기 제외 문단 평균 라벨)" if i == 0 else None)
            b = {"nonfact": 72.96, "nonfact_star": 29.72, "factual": 27.04}[k]
            ax.plot([b], [i], "|", color=C3, ms=14, label="기준률(무작위)" if i == 0 else None)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(lab)
    ax.invert_yaxis()
    ax.set_xlabel("값 (AUC-PR 또는 상관 x 100)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Unigram(max) 변형: 논문 값과 우리 근사 구현, 표본 오차, 문단 오라클", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_replicate_ci.png", dpi=150)
    plt.close(fig)


def fig_ncurve():
    c = R["unigram_N_curve"]
    Ns = sorted(int(n) for n in c)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    ax = axes[0]
    ax.plot(Ns, [c[str(n)]["nonfact"] * 100 for n in Ns], "o-", color=C1, label="비사실 AP")
    ax.plot(Ns, [c[str(n)]["factual"] * 100 for n in Ns], "o-", color=C2, label="사실 AP")
    ax.axhline(72.96, color=C1, ls=":", lw=0.9)
    ax.axhline(27.04, color=C2, ls=":", lw=0.9)
    ax.axhline(83.21, color=C3, ls="--", lw=0.9, label="GPT-3 Avg(-logp) 비사실 83.21")
    ax.axhline(53.97, color=C3, ls="-.", lw=0.9, label="GPT-3 Avg(-logp) 사실 53.97")
    ax.set_xlabel("표본 수 N (처음 N개)")
    ax.set_ylabel("AUC-PR (AP)")
    ax.legend(fontsize=7)
    ax.set_title("문장 수준 (점선=기준률)", fontsize=10)
    ax = axes[1]
    ax.plot(Ns, [c[str(n)]["spearman"] * 100 for n in Ns], "o-", color=C1, label="Spearman")
    ax.plot(Ns, [c[str(n)]["pearson"] * 100 for n in Ns], "o-", color=C4, label="Pearson")
    ax.axhline(53.93, color=C3, ls="--", lw=0.9, label="GPT-3 Avg(-logp) Spearman 53.93")
    ax.set_xlabel("표본 수 N (처음 N개)")
    ax.set_ylabel("문단 상관 x 100")
    ax.legend(fontsize=7)
    ax.set_title("문단 수준", fontsize=10)
    fig.suptitle("Unigram(max) 근사 구현의 표본 수 곡선 (결정적, 처음 N개 표본)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_n_curve.png", dpi=150)
    plt.close(fig)


def fig_hist():
    h = R["passage_mean_label_hist"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    edges = h["edges"]
    ax.bar([(edges[i] + edges[i + 1]) / 2 for i in range(10)], h["counts"], width=0.09, color=C1)
    ax.set_xlabel("문단 평균 라벨 (0=사실, 1=전부 비사실)")
    ax.set_ylabel("문단 수 (총 238)")
    ax.annotate(f"마지막 칸 43 중 {h['n_eq_1']}개가\n전체 환각(평균 1.0)", xy=(0.95, 43), xytext=(0.05, 34), arrowprops=dict(arrowstyle="->"), fontsize=9)
    icc = R["icc_nonfact"]
    ax.set_title(f"문단 평균 라벨 분포 (ICC {icc['icc']:.2f}, 설계 효과 {icc['design_effect']:.1f}, 유효 문장 수 {icc['n_eff_sentences']:.0f}/1908)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "own_passage_hist.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_skill()
    fig_replicate()
    fig_ncurve()
    fig_hist()
    print("wrote 4 figures to", OUT)
