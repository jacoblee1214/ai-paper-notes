"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: recompute_results.json, estimator_check_results.json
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
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
E = json.load(open(os.path.join(HERE, "estimator_check_results.json")))
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7f8c8d", "#2e8b57", "#d98200"

# 1. 프롬프트당 기대 갱신의 스칼라 s(q)
c = E["C_scalar_vs_q_G16"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
q = np.array(c["q"])
ax.plot(q, c["grpo"], "o-", color=RED, label="GRPO (표본 표준편차로 나눔)")
ax.plot(q, c["mean_baseline"], "s-", color=GREY, label="평균 기준선(Dr.GRPO 꼴)")
ax.plot(q, c["w_reinforce"], "^-", color=ORANGE, label="w-Reinforce (lambda=0.1)")
ax.plot(q, c["nopo_linear"], "D-", color=BLUE, label="NOPO (beta→0): (G-1)q/G")
ax.set_xlabel("검증기 통과 확률 q (프롬프트별)")
ax.set_ylabel("기대 갱신 = s(q) x grad Pr(r=1) 의 s")
ax.set_title("G=16, 정확한 이항 기댓값", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_scalar_weights.png"), dpi=150)
plt.close(fig)

# 2. pass@k 격차
g = R["R4_gaps_by_k"]
ks = R["R4_ks"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for ax, b in zip(axs, ["CodeContests", "LCB"]):
    ax.plot(ks, g[b]["NOPO-Base"], "o-", color=BLUE, label="NOPO - Base")
    ax.plot(ks, g[b]["NOPO-wReinforce"], "s-", color=ORANGE, label="NOPO - w-Reinforce")
    ax.plot(ks, g[b]["NOPO-GRPO"], "^-", color=RED, label="NOPO - GRPO")
    ax.plot(ks, g[b]["GRPO-Base"], "v--", color=GREY, label="GRPO - Base")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks], fontsize=8)
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k 차이 (%p)")
    ax.set_title(f"{b} (Qwen3-4B, 표 3, 문제 {239 if b == 'CodeContests' else 175}개)", fontsize=10)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_passk_gaps.png"), dpi=150)
plt.close(fig)

# 3. 검증기 통과율의 분해(표 7, 표 3 k=1)
t = R["R6_table7_identity_CodeContests_4B"]
names = ["Base", "GRPO", "w-Reinforce", "NOPO"]
tp = [t[n]["pass1_oracle"] for n in names]
fp = [t[n]["false_pass_rate"] for n in names]
fig, ax = plt.subplots(figsize=(6.2, 3.7))
x = np.arange(4)
ax.bar(x, tp, color=BLUE, label="진짜 통과 (표본 정답률, 오라클)")
ax.bar(x, fp, bottom=tp, color=RED, label="거짓 통과 = 검증기 통과 - 정답")
for i in range(4):
    ax.text(i, tp[i] + fp[i] + 0.8, f"{tp[i]:.1f} + {fp[i]:.1f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel("표본 비율 (%)")
ax.set_title("CodeContests 4B: 표본 한 개가 검증기를 통과하는 비율", fontsize=10)
ax.legend(fontsize=8, loc="upper left")
ax.set_ylim(0, 60)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_false_pass.png"), dpi=150)
plt.close(fig)

# 4. 표 9: rneg 와 이득
rows = R["R7_table9"]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
for r in rows:
    olymp = r["bench"] == "OlympiadBench"
    ax.scatter(r["rneg"], r["gap"], color=RED if olymp else BLUE, s=40, zorder=3)
    ax.annotate(f"{r['bench'][:4]}-{r['backbone']}", (r["rneg"], r["gap"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("사전 RL 검증기의 음성 재현율 rneg (%)")
ax.set_ylabel("NOPO - GRPO pass@16 (%p)")
sp8 = R["R7_corr"]["spearman_rneg_gap_8code_logic"]
sp10 = R["R7_corr"]["spearman_rneg_gap"]
ax.set_title(f"표 9 10칸 (붉은 점 = OlympiadBench)\nSpearman 10칸 {sp10[0]:.2f} (p={sp10[1]:.3f}), 8칸 {sp8[0]:.2f} (p={sp8[1]:.2f})", fontsize=9)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_rneg_gain.png"), dpi=150)
plt.close(fig)

# 5. 정확한 신호 대 잡음(G=16, 거짓 통과 비율 무관)
rows = [r for r in E["D_moments_G16"] if r["precision_of_pass"] == 0.8]
qv = [r["q"] for r in rows]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for kind, lab, col, mk in [("grpo", "GRPO", RED, "o"), ("mean_baseline", "평균 기준선", GREY, "s"), ("pos_only", "양성 전용 REINFORCE", GREEN, "^"),
                           ("neg_only", "음성 전용 REINFORCE", ORANGE, "v"), ("nopo_linear", "NOPO (beta→0)", BLUE, "D")]:
    ax.plot(qv, [r[kind]["SNR"] for r in rows], marker=mk, color=col, label=lab)
ax.set_yscale("log")
from matplotlib.ticker import FuncFormatter, NullFormatter
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("검증기 통과 확률 q")
ax.set_ylabel("||E[g]||^2 / tr Var[g]  (G=16, 정확)")
ax.set_title("한 프롬프트 기울기 추정량의 신호 대 잡음", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_snr.png"), dpi=150)
plt.close(fig)
print("figures ok")
