"""video_mme_check_results.json 과 leaderboard_snapshot_2026-12-28.json 으로 우리 그래프를 그린다 (report/figures/own_*.png).
실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
논문 그림은 쓰지 않는다. 모든 값은 공개 메타데이터 재계산 결과이거나 논문 표 전사 값이다."""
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
R = json.loads((HERE / "video_mme_check_results.json").read_text())
LB = json.loads((HERE / "leaderboard_snapshot_2026-12-28.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_mix():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sh = R["task_mix_vs_duration"]["shares"]
    d = ["short", "medium", "long"]
    lab = ["짧은(<2분)", "중간(4–15분)", "긴(30–60분)"]
    bot = np.zeros(3)
    for key, nm, c in (("perception", "지각 과제", BLUE), ("info_synopsis", "정보 요약", GREY), ("reasoning", "추론 과제", ORANGE)):
        v = np.array([sh[u][key] for u in d]) * 100
        ax[0].bar(lab, v, bottom=bot, color=c, label=nm)
        for i, x in enumerate(v):
            ax[0].text(i, bot[i] + x / 2, f"{x:.0f}%", ha="center", va="center", color="white", fontsize=9)
        bot += v
    ax[0].legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    ax[0].set_title("영상 길이별 과제 구성 (구간당 900문항)\n길이와 과제 종류가 함께 변합니다")
    ax[0].set_ylabel("문항 비율 (%)")
    ap = R["answer_position"]
    ax[1].bar(list("ABCD"), ap["counts"], color=BLUE)
    ax[1].axhline(675, color=RED, ls="--", lw=1)
    ax[1].set_ylim(500, 780)
    for i, v in enumerate(ap["counts"]):
        ax[1].text(i, v + 6, str(v), ha="center", fontsize=9)
    ax[1].set_title(f"정답 보기 글자 (2,700문항, 균등이면 675)\nχ²(3)={ap['chi2_df3']:.1f}, p={ap['p']:.4f}")
    fig.tight_layout()
    fig.savefig(OUT / "own_mix_position.png", dpi=150)
    plt.close(fig)


def fig_bias():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h = R["option_surface"]["heuristics_all_2700"]
    names = [("longest_by_words", "가장 긴 보기\n(단어)"), ("longest_by_chars", "가장 긴 보기\n(글자)"), ("always_B", "항상 B"),
             ("shortest_by_chars", "가장 짧은 보기\n(글자)"), ("most_central_jaccard", "가장 중심적\n보기"), ("most_question_overlap", "질문과 가장\n겹치는 보기")]
    v = [h[k]["acc"] * 100 for k, _ in names]
    lo = [h[k]["acc"] * 100 - h[k]["wilson95"][0] * 100 for k, _ in names]
    hi = [h[k]["wilson95"][1] * 100 - h[k]["acc"] * 100 for k, _ in names]
    ax[0].bar(range(len(v)), v, yerr=[lo, hi], color=BLUE, capsize=3)
    ax[0].axhline(25, color=RED, ls="--", lw=1)
    ax[0].set_xticks(range(len(v)), [n for _, n in names], fontsize=7)
    ax[0].set_ylim(18, 34)
    ax[0].set_ylabel("정확도 (%)")
    ax[0].set_title("영상·질문 없이 보기 표면 규칙만으로 (2,700문항)\n무작위 25%, 막대는 Wilson 95%")
    rk = R["option_surface"]["correct_len_rank_counts_(1=longest)"]
    ax[1].bar(["가장 김", "2번째", "3번째", "가장 짧음"], rk, color=[ORANGE, GREY, GREY, GREY])
    ax[1].axhline(675, color=RED, ls="--", lw=1)
    ax[1].set_ylim(500, 800)
    ax[1].set_title("정답 보기의 글자 수 순위(동점은 나눠 셈)\n긴 보기 쪽으로 치우침, 크기는 EgoSchema보다 훨씬 작음")
    fig.tight_layout()
    fig.savefig(OUT / "own_bias.png", dpi=150)
    plt.close(fig)


def fig_duration():
    import re
    src = (HERE / "video_mme_check.py").read_text()
    T4 = eval(src.split("T4 = {", 1)[1].split("\n}\n", 1)[0].join(["{", "}"]))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    x = [0, 1, 2]
    for m, v in T4.items():
        c = ORANGE if m.startswith(("GPT", "Gemini")) else BLUE
        ax[0].plot(x, [v[0], v[2], v[4]], color=c, alpha=0.7, marker="o", ms=3)
    ax[0].set_xticks(x, ["짧은", "중간", "긴"])
    ax[0].set_ylabel("정확도 (%, 자막 없음)")
    ax[0].set_title("논문 표 4: 길이별 점수 (주황=상용, 파랑=오픈)\n16개 모델 모두 하락, 짧은→중간이 중간→긴의 2.5배")
    ax[0].errorbar([2.25], [50], yerr=[3.26], color="k", capsize=4)
    ax[0].text(2.32, 50, "n=900\n±3.3", fontsize=7, va="center")
    ax[0].set_xlim(-0.2, 2.7)
    adj = R["table4_adjacent_pairs_wo_subs"]
    zs = [a["z_unpaired_n2700"] for a in adj]
    ax[1].barh(range(len(zs)), zs, color=[BLUE if z > 1.96 else GREY for z in zs])
    ax[1].axvline(1.96, color=RED, ls="--", lw=1)
    ax[1].set_yticks(range(len(zs)), [f"{a['hi']} > {a['lo']} ({a['diff']:+.1f})" for a in adj], fontsize=6)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("z (비짝지음, n=2,700)")
    ax[1].set_title("점수순 인접 모델 쌍의 구분 가능성 (표 4 전체 점수)\n파랑 = 1.96 초과")
    fig.tight_layout()
    fig.savefig(OUT / "own_duration_rank.png", dpi=150)
    plt.close(fig)


def fig_lb():
    import datetime as dt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    t = [dt.date.fromisoformat(r["date"]) for r in LB]
    for k, nm, c in (("overall_wo", "자막 없음", BLUE), ("overall_w", "자막 있음", ORANGE)):
        ax[0].scatter(t, [r[k] for r in LB], s=14, color=c, label=nm, alpha=0.8)
    ax[0].legend(fontsize=8)
    ax[0].set_ylabel("전체 정확도 (%)")
    ax[0].set_title("공개 리더보드 52행(2026-12-28 스냅샷): 제출일 대 점수\n자기 보고 제출, 최고 79.7/81.6")
    ax[0].tick_params(axis="x", labelsize=7)
    d = np.array([r["overall_w"] - r["overall_wo"] for r in LB])
    ov = np.array([r["overall_wo"] for r in LB])
    ax[1].scatter(ov, d, s=14, color=GREEN)
    ax[1].axhline(0, color=GREY, lw=0.8)
    ax[1].set_xlabel("전체 정확도, 자막 없음 (%)")
    ax[1].set_ylabel("자막 이득 (%p)")
    ax[1].set_title("자막 이득 (점수 70 초과 13개 평균 +4.6)\n점수가 높아도 이득이 큰 모델이 있고, 일부는 +1 이하")
    fig.tight_layout()
    fig.savefig(OUT / "own_leaderboard.png", dpi=150)
    plt.close(fig)


for f in (fig_mix, fig_bias, fig_duration, fig_lb):
    f()
print("ok")
