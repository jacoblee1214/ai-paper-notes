"""pt_checks_results.json 으로 우리 그래프를 그린다 (report/figures/own_*.png). 논문 그림은 쓰지 않는다.
own_progress 의 점수는 아래 논문들의 본문·표에서 옮긴 값이다(그림에서 읽은 값 아님).
실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (matplotlib)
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
R = json.loads((HERE / "pt_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
AREAS = ["memory", "abstraction", "physics", "semantics"]
REAS = ["descriptive", "explanatory", "predictive", "counterfactual"]
KO = dict(memory="기억", abstraction="추상화", physics="물리", semantics="의미", descriptive="서술", explanatory="설명", predictive="예측", counterfactual="반사실")


def fig_freq():
    labs, vals, h0, hq, ns, nq = [], [], [], [], [], []
    for grp, src in (("영역", R["D_freq_by_area"]), ("추론", R["D_freq_by_reason"])):
        for k, d in src.items():
            labs.append(KO[k]); vals.append(100 * d["acc"]); h0.append(100 * d["halfwidth_naive"])
            hq.append(100 * d["halfwidth_q"] if d["halfwidth_q"] is not None else 0)
            ns.append(d["n"]); nq.append(d["n_unique_q"])
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = range(len(labs))
    ax.bar(x, vals, color=[BLUE] * 4 + [ORANGE] * 4, alpha=0.85)
    ax.errorbar(x, vals, yerr=hq, fmt="none", ecolor="black", capsize=6, lw=1.4, label="질문 단위 군집 95% 반폭(질문 5개 미만은 없음)")
    ax.errorbar(x, vals, yerr=h0, fmt="none", ecolor="white", capsize=3, lw=1.4, label="문항 독립 가정 95% 반폭")
    ax.axhline(100 / 3, ls="--", color=GREY); ax.text(7.45, 100 / 3 + 0.8, "무작위 33.3", ha="right", color=GREY, fontsize=9)
    ax.axhline(R["D_freq_overall"]["acc"] * 100, ls=":", color=RED); ax.text(-0.45, R["D_freq_overall"]["acc"] * 100 + 0.8, "전체 55.1", color=RED, fontsize=9)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{l}\nn={n}, 질문 {q}개" for l, n, q in zip(labs, ns, nq)], fontsize=8)
    ax.set_ylabel("빈도 기준선 정확도 (%)"); ax.set_ylim(0, 75)
    ax.set_title("검증 분할에서 영상을 보지 않는 빈도 기준선(영역·추론별)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "own_freq.png", dpi=150); plt.close(fig)


def fig_units():
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    labs, q, u = [], [], []
    for a in AREAS:
        for r in REAS:
            c = R["B_area_reason_cells"][f"{a}|{r}"]
            if c["q_valid"]:
                labs.append(f"{KO[a]}·{KO[r]}"); q.append(c["q_valid"]); u.append(c["unique_questions"])
    x = range(len(labs))
    ax.bar([i - 0.2 for i in x], q, width=0.4, color=BLUE, label="검증 분할 문항 수")
    ax.bar([i + 0.2 for i in x], u, width=0.4, color=RED, label="고유 질문 수(train+valid)")
    ax.set_yscale("log"); ax.set_xticks(list(x)); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    for i, (a, b) in enumerate(zip(q, u)):
        ax.text(i - 0.2, a * 1.1, str(a), ha="center", fontsize=7); ax.text(i + 0.2, b * 1.1, str(b), ha="center", fontsize=7)
    ax.set_title("영역x추론 칸별 문항 수와 고유 질문 수(독립 단위는 후자에 가깝다)", fontsize=11); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_units.png", dpi=150); plt.close(fig)


def fig_progress():
    # (모델, 점수, 분할/조건) - 논문 본문·표에서 옮긴 값
    pts = [("Flamingo-3B 0-shot\n(2023 논문 표 A6, 검증)", 43.6, BLUE), ("SeViLA 0-shot\n(표 A6, 검증)", 46.2, BLUE),
           ("Gemini 2024\n(2025 요약 보고서 그림 1)", 54.7, GREY), ("빈도 기준선\n(전체 학습)", 55.1, RED),
           ("SeViLA 미세조정\n(표 A6, 검증)", 62.0, BLUE), ("Qwen2-VL-7B\n(2024, 시험)", 62.3, GREEN),
           ("VideoLLaMA3-7B\n(2025, 시험)", 72.8, GREEN), ("Qwen2.5-VL-72B\n(2025, 시험)", 73.2, GREEN),
           ("2024 챌린지 1위\n(미세조정, 시험)", 76.5, ORANGE), ("2025 챌린지 영샷 1위\n(원 시험 분할)", 83.7, ORANGE),
           ("사람(126문항)\n(2023 논문)", 91.4, RED)]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.bar(range(len(pts)), [p[1] for p in pts], color=[p[2] for p in pts])
    for i, p in enumerate(pts): ax.text(i, p[1] + 1, f"{p[1]}", ha="center", fontsize=8)
    ax.axhline(100 / 3, ls="--", color=GREY)
    ax.set_xticks(range(len(pts))); ax.set_xticklabels([p[0] for p in pts], rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 100); ax.set_ylabel("top-1 정확도 (%)")
    ax.set_title("공개 보고값의 흐름(분할과 조건이 달라 같은 줄이 아님)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "own_progress.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_freq(); fig_units(); fig_progress(); print("ok")
