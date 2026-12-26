"""우리가 만드는 그래프. 입력: recompute_results.json
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
G = R["game24"]
BL, RD, GY, GN, OR = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c", "#ff7f0e"


def wil(k, n=100):
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


# 1. Game of 24: 논문 표 2 대 공개 로그, 구간
fig, ax = plt.subplots(figsize=(8.6, 4.2))
rows = [
    ("IO (평균)", G["IO_avg"], 7.3, GY),
    ("CoT (평균)", G["CoT_avg"], 4.0, GY),
    ("CoT-SC k=100 (다수결)", G["CoT_SC_k100"]["exact"], 9.0, GY),
    ("IO 100개 중 정답이 있으면 (정답 확인 필요)", G["IO_best_of_100"], 33, OR),
    ("CoT 100개 중 정답이 있으면 (정답 확인 필요)", G["CoT_best_of_100"], 49, OR),
    ("ToT: 5개 후보 중 LM 값 1순위", G["ToT_top1"], None, GN),
    ("ToT: 5개 후보 중 정답이 있으면 (정답 확인 필요)", G["ToT_any5"], 74, OR),
]
for i, (lab, v, paper, col) in enumerate(rows[::-1]):
    lo, hi = wil(round(v))
    ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=col, capsize=3, ms=6)
    if paper is not None and abs(paper - v) > 0.3:
        ax.plot(paper, i, marker="D", color="k", mfc="none", ms=7)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5)
ax.set_xlabel("Game of 24 성공률 (%, 100문항, Wilson 95%)")
ax.plot([], [], "D", color="k", mfc="none", label="논문 표 2 인쇄값(공개 로그와 다를 때만)")
ax.plot([], [], "o", color=GN, label="LM만으로 고른 답")
ax.plot([], [], "o", color=OR, label="정답 확인이 들어간 선택")
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(0, 85)
ax.grid(axis="x", alpha=0.3)
ax.set_title("Game of 24: 공개 로그로 다시 센 성공률", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_game24_table2.png"), dpi=170)
plt.close(fig)

# 2. 비용 대 성공률: CoT의 k개 표본(편향 없는 pass@k)과 ToT 한 점
c100 = G["cost"]["CoT100"]["usd_per_game"]
per = c100 / 100
tot_cost = G["cost"]["ToT_b5"]["usd_per_game"]
ks = [1, 2, 5, 10, 20, 50, 100]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.plot([k * per for k in ks], [G["pass_at_k_CoT"][str(k)] for k in ks], "-o", color=OR, label="CoT 100표본에서 편향 없는 pass@k (정답 확인)")
ax.plot([k * (G["cost"]["IO100"]["usd_per_game"] / 100) for k in ks], [G["pass_at_k_IO"][str(k)] for k in ks], "-o", color=BL, label="IO pass@k (정답 확인)")
ax.plot([tot_cost], [G["ToT_top1"]], "s", color=GN, ms=9, label="ToT 로그: LM 1순위 62%")
ax.plot([tot_cost], [G["ToT_any5"]], "s", color=GN, mfc="none", ms=9, label="ToT 로그: 5개 중 정답 69%")
ax.plot([tot_cost], [74], "D", color="k", mfc="none", ms=8, label="논문 표 2: 74% (원 실험, 로그 없음)")
lo, hi = G["pass_at_k_CoT"]["100"], G["CoT_zib_pass_at_equal_cost"]
ax.vlines(tot_cost, lo, hi, color=OR, lw=6, alpha=0.35, label=f"같은 비용 CoT(외삽): {lo:.0f}-{hi:.0f}%")
ax.set_xlabel("게임당 비용 (USD, GPT-4 2023-05 가격표)")
ax.set_ylabel("성공률 (%)")
ax.set_ylim(0, 80)
ax.grid(alpha=0.3)
ax.legend(fontsize=7.5, loc="upper left")
ax.set_title("같은 비용으로 비교하면", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cost_curve.png"), dpi=170)
plt.close(fig)

# 3. 표 7의 토큰(논문 인쇄값 대 공개 로그)
fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.5))
names = ["IO100", "CoT100", "ToT"]
logk = [G["cost"]["IO100"], G["cost"]["CoT100"], G["cost"]["ToT_b5"]]
paper_c = [1.8, 6.7, 5.5]
paper_p = [1.0, 2.2, 1.4]
paper_u = [0.13, 0.47, 0.74]
x = np.arange(3)
for ax, key, pap, ttl, mult in [(axs[0], "completion_per_game", paper_c, "생성 토큰 (k/게임)", 1e-3), (axs[1], "prompt_per_game", paper_p, "프롬프트 토큰 (k/게임)", 1e-3), (axs[2], "usd_per_game", paper_u, "비용 (USD/게임)", 1)]:
    ax.bar(x - 0.18, pap, 0.36, color=GY, label="논문 표 7")
    ax.bar(x + 0.18, [d[key] * mult for d in logk], 0.36, color=GN, label="공개 로그 합계 ÷ 100")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title(ttl, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
axs[1].annotate("ToT 1.4k 대 13.9k\n(10배 차이)", xy=(2.18, 13.9), xytext=(0.2, 11), fontsize=8, arrowprops=dict(arrowstyle="->"))
axs[0].legend(fontsize=8)
fig.suptitle("표 7 점검: 비용 0.74달러는 프롬프트 13.9k 토큰과만 맞습니다", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cost_table7.png"), dpi=170)
plt.close(fig)

# 4. CoT 표본이 처음 막히는 단계 (그림 3b와 비교)
fs = G["CoT_first_fail_step_share"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax = axs[0]
labs = ["1", "2", "3", "끝까지 가능"]
ours = [fs["1"], fs["2"], fs["3"], fs["4"]]
paper = [62, 32, 0.5, 5]   # 그림 3b에서 읽은 대략값(%): 1단계 약 0.62, 2단계 약 0.32, 3단계 약 0, 정답 0.04와 4단계 약 0.01
ax.bar(np.arange(4) - 0.18, paper, 0.36, color=GY, label="논문 그림 3b에서 읽은 값(눈대중)")
ax.bar(np.arange(4) + 0.18, ours, 0.36, color=OR, label="공개 로그 + 정확한 24 풀이기")
ax.set_xticks(range(4))
ax.set_xticklabels(labs)
ax.set_ylabel("CoT 표본 비율 (%)")
ax.set_title("CoT가 처음 24에 닿을 수 없게 되는 단계", fontsize=10)
ax.legend(fontsize=7.5)
ax.grid(axis="y", alpha=0.3)
ax = axs[1]
ev = G["ToT_value_eval_vs_exact_solver"]
vals = [ev["step1"]["AUC"], ev["step2"]["AUC"]]
ax.bar([0, 1], vals, color=GN)
for i, k in enumerate(["step1", "step2"]):
    ax.text(i, vals[i] + 0.003, f'AUC {vals[i]:.3f}\nn={ev[k]["n"]}, 도달 가능 {ev[k]["reachable_share"]}%', ha="center", fontsize=8)
ax.set_ylim(0.9, 1.03)
ax.set_xticks([0, 1])
ax.set_xticklabels(["1단계 후 상태(숫자 3개)", "2단계 후 상태(숫자 2개)"], fontsize=8.5)
ax.set_title("ToT 평가기 값의 AUC (정확한 풀이기 정답)", fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_failstep_eval.png"), dpi=170)
plt.close(fig)

# 5. 미니 크로스워드: 표 3 대 공개 로그, 20게임의 표본 오차
cx = R["crosswords"]
fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.7))
ax = axs[0]
lab = ["IO", "CoT", "ToT", "ToT 정답 확인\n(오라클 최선 상태)", "ToT -가지치기"]
word = [cx["IO"]["word"], cx["CoT"]["word"], cx["ToT_prune_deepest_first"]["word"], cx["ToT_prune_oracle_best_state"]["word"], cx["ToT_no_prune_deepest_first"]["word"]]
paper_w = [14, 15.6, 60, 67.5, 41.5]
x = np.arange(5)
ax.bar(x - 0.18, paper_w, 0.36, color=GY, label="논문 표 3")
ax.bar(x + 0.18, word, 0.36, color=GN, label="공개 로그 재계산")
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=7.5)
ax.set_ylabel("단어 수준 성공률 (%)")
ax.legend(fontsize=8)
ax.set_title("표 3 단어 열: 논문과 재계산이 일치", fontsize=10)
ax.grid(axis="y", alpha=0.3)


def wil2(k, n):
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


ax = axs[1]
games = [("CoT 10표본x20게임", cx["CoT"]["games_solved_of_200"], 200), ("ToT (가장 깊은 상태)", 4, 20), ("ToT 오라클 최선 상태", 7, 20), ("ToT -가지치기", 1, 20)]
for i, (lab_, k, n) in enumerate(games):
    lo, hi = wil2(k, n)
    v = 100 * k / n
    ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=GN, capsize=3)
ax.set_yticks(range(4))
ax.set_yticklabels([g[0] for g in games], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("게임 전체 해결 비율 (%, Wilson 95%)")
ax.set_title("게임 해결: 20게임이라 구간이 넓습니다", fontsize=10)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_crosswords.png"), dpi=170)
plt.close(fig)
print("ok")
