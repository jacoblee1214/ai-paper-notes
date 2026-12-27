"""mcd_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "mcd_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREEN, GREY, RED = "#1f5fae", "#d98c1f", "#2e8b57", "#b9b8b0", "#c0392b"


def fig_criteria():
    e = R["exp3"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
    models = sorted(e["per_model"])
    w = 0.26
    for j, (k, c, lab) in enumerate([("strict", ORANGE, "엄격 일치"), ("num", GREY, "숫자 추출"), ("judge", BLUE, "LLM 판정(GPT-5-mini)")]):
        ax[0].bar([i + (j - 1) * w for i in range(5)], [100 * e["per_model"][m][k] for m in models], w, color=c, label=lab)
    ax[0].set_xticks(range(5)); ax[0].set_xticklabels(models, fontsize=7.5, rotation=15)
    ax[0].set_ylabel("RSR (%)"); ax[0].set_ylim(0, 100); ax[0].legend(fontsize=7.5, frameon=False, loc="upper left", ncol=3)
    ax[0].set_title("같은 2,250개 대화, 채점 기준별 RSR (공개 결과 재계산)", fontsize=9.5)
    # 수정 전후
    labs = ["엄격 일치", "LLM 판정"]
    pre = [100 * e["rsr_strict_old"], 100 * e["rsr_judge_old"]]; post = [100 * e["rsr_strict"], 100 * e["rsr_judge"]]
    xs = [0, 1]
    ax[1].bar([x - 0.18 for x in xs], pre, 0.34, color=GREY, label="수정 전 필드(저자 파일에 남은 값)")
    ax[1].bar([x + 0.18 for x in xs], post, 0.34, color=BLUE, label="수정 후(논문 값)")
    for x, a, b in zip(xs, pre, post):
        ax[1].text(x - 0.18, a + 1.5, f"{a:.1f}", ha="center", fontsize=8); ax[1].text(x + 0.18, b + 1.5, f"{b:.1f}", ha="center", fontsize=8)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labs); ax[1].set_ylim(0, 100)
    ax[1].set_title(f"검증 정답 불일치 수정의 영향\n격차 {e['gap_pp_prefix_stale']:.1f}%p -> {e['gap_pp']:.1f}%p", fontsize=9.5)
    ax[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "own_criteria.png", dpi=170); plt.close(fig)


def fig_wrong():
    W = R["wrong_diagnosis"]
    rows = [("틀린 진단 - 맞는 진단(C2)", W["wrong_vs_gold_C2"]), ("틀린 진단 - 진단 없는 직접 지도(B1)", W["wrong_vs_direct_B1"]),
            ("강조 변형: 틀림 - 맞음", W["wrong_vs_gold_emphasis"])]
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    ax.axvspan(-10, 10, color="#eef3fa", zorder=0); ax.axvspan(-5, 5, color="#d6e4f5", zorder=0)
    for i, (lab, d) in enumerate(rows):
        lo, hi = d["ci90_naive"]
        ax.errorbar(d["diff_pp"], i, xerr=[[d["diff_pp"] - lo], [hi - d["diff_pp"]]], fmt="o", color=BLUE, capsize=4)
        ax.text(14, i, f"p(McNemar)={d['mcnemar_exact_p']:.2f}  TOST5 p={d['tost5_p_naive']:.2f}  TOST10 p={d['tost10_p_naive']:.3f}", va="center", fontsize=7.5)
    ax.axvline(0, color="#7a7a75", lw=0.8)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(-12, 38); ax.set_xlabel("RSR 차이 (%p, 양수는 틀린 진단 쪽이 높음). 막대는 90% 구간. 진한 띠 +-5, 옅은 띠 +-10")
    ax.set_title("오진 대조: 차이가 작은 것은 맞지만 +-5%p 동등성은 원래 대조에서 보이지 않음", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "own_wrong.png", dpi=170); plt.close(fig)


def fig_human():
    H = R["human_eval"]
    names = [("clean_GPT5mini", "깨끗한 집합: GPT-5-mini"), ("clean_strict", "깨끗한 집합: 엄격 일치"), ("borderline_GPT5mini", "경계 집합: GPT-5-mini")]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2))
    for i, (k, lab) in enumerate(names):
        h = H[k]; lo, hi = h["kappa_ci95"]
        ax[0].errorbar(h["kappa"], i, xerr=[[h["kappa"] - lo], [hi - h["kappa"]]], fmt="o", color=BLUE, capsize=4)
    ax[0].set_yticks(range(3)); ax[0].set_yticklabels([n[1] for n in names], fontsize=8); ax[0].invert_yaxis()
    ax[0].set_xlim(0, 1.05); ax[0].set_xlabel("사람 합의 대비 Cohen kappa (95% 구간, n=100)"); ax[0].set_title("판정자와 사람의 일치", fontsize=9.5)
    for i, (k, lab) in enumerate(names):
        h = H[k]
        ax[1].bar(i - 0.18, 100 * h["agree"], 0.34, color=BLUE, label="일치율" if i == 0 else None)
        ax[1].bar(i + 0.18, 100 * h["always_pass_agree"], 0.34, color=GREY, label="항상 통과 판정자의 일치율" if i == 0 else None)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["깨끗/GPT", "깨끗/엄격", "경계/GPT"], fontsize=8); ax[1].set_ylim(0, 105)
    ax[1].set_title("상수 판정자 바닥과 비교", fontsize=9.5); ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "own_human.png", dpi=170); plt.close(fig)


fig_criteria(); fig_wrong(); fig_human()
print("figures written to", OUT)
