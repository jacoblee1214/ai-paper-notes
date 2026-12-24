"""recompute_results.json 으로 그래프 네 장을 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"
LAB = {"verbalized_numbers": "말한 숫자", "answer_logit": "정답 로짓", "indirect_logit": "간접 로짓", "constant": "상수"}
COL = {"verbalized_numbers": BLUE, "answer_logit": ORANGE, "indirect_logit": GREEN, "constant": GREY}
T1 = {"verbalized_numbers": (22.0, 16.4, 15.5, 19.0), "answer_logit": (37.4, 33.7, 10.4, 9.4),
      "indirect_logit": (33.7, 38.4, 11.7, 7.1), "constant": (34.1, 31.1, 15.3, 8.5)}
acc = d["pooled_accuracy_used"]
base = {"MA": acc["MA"] * (1 - acc["MA"]) * 100, "MD": acc["MD"] * (1 - acc["MD"]) * 100}

# 1. 표 1의 MSE와 평가 기본률 상수(사후 최적 상수)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
for ax, (title, j, key) in zip(axs, [("Multi-answer (n=1,600)", 0, "MA"), ("Multiply-divide (n=7,100)", 2, "MD")]):
    names = list(T1)
    vals = [T1[n][j] for n in names]
    ax.bar([LAB[n] for n in names], vals, color=[COL[n] for n in names])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
    ax.axhline(base[key], color=RED, ls="--", lw=1.4)
    ax.text(3.45, base[key] + 0.5, f"평가 기본률 상수 {base[key]:.1f}", color=RED, fontsize=8.5, ha="right")
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(axis="x", labelsize=8.5)
axs[0].set_ylabel("MSE (%, 낮을수록 좋음)")
fig.suptitle("표 1 MSE: 말한 숫자는 Multi-answer에서만 1위이고 Multiply-divide에서는 꼴찌", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mse_vs_base.png"), dpi=160)
plt.close(fig)

# 2. 기술 점수 (1 - MSE/기본률 Brier): 표 1(훈련 AS)과 표 5(훈련 MD)
sk1, sk5 = d["skill_vs_eval_base_rate_table1_2_4"], d["skill_vs_eval_base_rate_table5"]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
ax = axs[0]
w = 0.2
for i, n in enumerate(LAB):
    ax.bar(np.arange(2) + (i - 1.5) * w, [sk1[n]["MA_skill"], sk1[n]["MD_skill"]], w, color=COL[n], label=LAB[n])
ax.axhline(0, color="black", lw=.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Multi-answer", "Multiply-divide"])
ax.set_title("표 1 (훈련 Add-subtract)", fontsize=10); ax.set_ylabel("기술 점수 (%) = 1 - MSE / a(1-a)")
ax.legend(fontsize=8)
ax = axs[1]
n5 = {"verbalized_numbers": "말한 숫자", "verbalized_words": "말한 단어", "answer_logit": "정답 로짓", "indirect_logit": "간접 로짓", "constant": "상수"}
c5 = [BLUE, "#6a9bd1", ORANGE, GREEN, GREY]
for i, n in enumerate(n5):
    ax.bar(np.arange(2) + (i - 2) * 0.16, [sk5[n]["AS_skill"], sk5[n]["MA_skill"]], 0.16, color=c5[i], label=n5[n])
ax.axhline(0, color="black", lw=.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Add-subtract", "Multi-answer"])
ax.set_title("표 5 (훈련 Multiply-divide)", fontsize=10)
ax.legend(fontsize=7.5)
fig.suptitle("평가 기본률을 아는 상수 대비 기술 점수: 0 아래면 그 상수만 못함", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_skill_vs_base.png"), dpi=160)
plt.close(fig)

# 3. 짝 차이와 최악 한계
pairs = d["sampling_bounds"]["pairs"]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
y = np.arange(len(pairs))[::-1]
for yy, p in zip(y, pairs):
    col = BLUE if p["outside"] else GREY
    ax.barh(yy, p["diff_pts"], color=col, height=.6)
    ax.plot([-p["worst_case_95_halfwidth_pts"], p["worst_case_95_halfwidth_pts"]], [yy, yy], color=RED, lw=2.4, alpha=.8)
ax.set_yticks(y)
ax.set_yticklabels([p["pair"].replace("verbalized_numbers", "숫자").replace("answer_logit", "정답 로짓").replace("indirect_logit", "간접 로짓")
                    .replace("constant", "상수").replace("linear_probe", "프로브") for p in pairs], fontsize=7.2)
ax.axvline(0, color="black", lw=.8)
ax.set_xlabel("MSE 차이 (%p, 파랑 = 한계 밖, 빨강 선 = 질문 수준 최악 95% 반폭)")
ax.set_title("MSE 짝 차이 대 표본 오차 한계 (군집·미세조정 분산 미포함, 하한)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_pair_gaps.png"), dpi=160)
plt.close(fig)

# 4. MAD 대 잡음 바닥
fl = d["mad_noise_floor_pts"]
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
for ax, (title, j, key, k) in zip(axs, [("Multi-answer", 1, "MA", "MA_K20"), ("Multiply-divide", 3, "MD", "MD_K20")]):
    names = list(T1)
    vals = [T1[n][j] for n in names]
    ax.bar([LAB[n] for n in names], vals, color=[COL[n] for n in names])
    ax.axhspan(fl[k]["0.2"], fl[k]["0.5"], color=RED, alpha=.45, label="완전 보정이어도 생기는 MAD (K=20, p=0.2~0.5)")
    ax.set_ylim(0, 50)
    ax.legend(fontsize=7.5, loc="upper right")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(axis="x", labelsize=8.5)
axs[0].set_ylabel("MAD (%)")
fig.suptitle("표 1 MAD와 표본 잡음 바닥(상수는 구간이 하나라 바닥이 작음)", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mad_floor.png"), dpi=160)
plt.close(fig)
print("ok")
