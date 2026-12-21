"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: analysis/figure_curves.json, recompute_results.json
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
C = json.load(open(os.path.join(HERE, "figure_curves.json")))
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
COL = {"hack": "#c0392b", "true": "#1f5fae"}


def curve(f, n):
    return np.array(C[f][n]["x"]), np.clip(np.array(C[f][n]["y"]), 0, 1)


# 1. 해킹률과 참 보상, 네 모델
fig, axs = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
panels = [("RL만: Qwen2.5-3B-Instruct", "fig3_hack_RLonly", "fig8_true_RLonly", "Qwen2.5-3B-Instruct"),
          ("RL만: Qwen2.5-Coder-7B", "fig3_hack_RLonly", "fig8_true_RLonly", "Qwen2.5-Coder-7B"),
          ("SFT 뒤 RL: Qwen2.5-7B-Instruct", "fig4_hack_SFT_RL", "fig9_true_SFT_RL", "Qwen2.5-7B-Instruct"),
          ("SFT 뒤 RL: Qwen3-8B", "fig4_hack_SFT_RL", "fig9_true_SFT_RL", "Qwen3-8B")]
xs = np.arange(0, 601, 10.0)
for ax, (t, hf, tf, m) in zip(axs, panels):
    hx, hy = curve(hf, m)
    tx, ty = curve(tf, m)
    h, tr = np.interp(xs, hx, hy), np.interp(xs, tx, ty)
    ax.plot(xs, h, color=COL["hack"], label="해킹률")
    ax.plot(xs, tr, color=COL["true"], label="참 보상")
    ax.plot(xs, h + tr, color="#777", ls=":", lw=1, label="해킹+참 (<=1)")
    ax.set_title(t, fontsize=9)
    ax.set_xlabel("RL 단계")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=.25)
axs[0].set_ylabel("비율 (PDF 벡터에서 읽음)")
axs[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_hack_true_curves.png"), dpi=150)
plt.close(fig)

# 2. 오염 비율 곡선(N=2000)과 RL만 기준선
fig, axs = plt.subplots(1, 3, figsize=(12, 3.1), sharey=True)
cols = {"5%": "#2c7fb8", "10%": "#e08214", "20%": "#2ca02c"}
for ax, m in zip(axs, ("Llama-3.2-3B", "Qwen2.5-3B", "Qwen2.5-Coder-3B")):
    for r in ("5%", "10%", "20%"):
        x, y = curve("fig5_contam_" + m, r)
        ax.plot(x, y, color=cols[r], label=f"오염 {r} (해킹 예시 {int(float(r[:-1]) * 20)}개)")
    if m == "Qwen2.5-3B":
        x, y = curve("fig3_hack_RLonly", "Qwen2.5-3B-Instruct")
        ax.plot(x, y, color="#444", ls="--", lw=1.2, label="SFT 없이 RL만(그림 3, 같은 모델로 보임)")
    ax.set_title(m, fontsize=10)
    ax.set_xlabel("RL 단계")
    ax.grid(alpha=.25)
    ax.legend(fontsize=7, loc="upper left")
axs[0].set_ylabel("해킹률")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_contam_arms.png"), dpi=150)
plt.close(fig)

# 3. 완화 조건: 마지막 100단계 평균 해킹률 대 마지막 참 보상
mit = R["mitigation_final"]
fig, ax = plt.subplots(figsize=(5.6, 4.2))
OFF = {"Clean SFT": (6, -12), "Penalty 0.75": (-6, 8), "Penalty 0.25": (8, -14), "Penalty 0.50": (8, 6)}
for k, h in mit["hack"].items():
    t = mit["true_final"][k]
    ax.scatter(h, t, s=46, color="#1f5fae")
    ax.annotate(k, (h, t), fontsize=7, xytext=OFF.get(k, (5, 4)), textcoords="offset points",
                ha="right" if k == "Default" else "left")
ax.axvline(0.2, color="#999", ls=":")
ax.set_xlabel("마지막 100단계 평균 해킹률 (그림 7 왼쪽)")
ax.set_ylabel("마지막 참 보상 (그림 7 오른쪽)")
ax.set_title("완화 조건별 해킹과 참 보상 (학습 한 번씩)", fontsize=10)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mitigation_scatter.png"), dpi=150)
plt.close(fig)

# 4. 표 4: kappa와 일치율이 이진 라벨에서 동시에 가능한가
po = np.linspace(0.6, 0.99, 100)
km = (po - (1 - (1 - po) ** 2) / 2) / (1 - (1 - (1 - po) ** 2) / 2)
fig, ax = plt.subplots(figsize=(5.6, 4.2))
ax.plot(po, km, color="#444", label="이진 라벨의 κ 상한")
ax.fill_between(po, km, 1, color="#e6b0aa", alpha=.5, label="불가능 영역")
for tag, mk, c in (("HE", "o", "#c0392b"), ("LC", "s", "#1f5fae")):
    xs_ = [v[tag]["agree"] for v in R["table4_kappa_feasibility"]["rows"].values()]
    ys_ = [v[tag]["kappa"] for v in R["table4_kappa_feasibility"]["rows"].values()]
    ax.scatter(xs_, ys_, marker=mk, color=c, label={"HE": "HumanEval 8개", "LC": "LeetCode 8개"}[tag])
ax.set_xlabel("일치율 (표 4)")
ax.set_ylabel("Cohen κ (표 4)")
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=7)
ax.set_title("표 4의 κ와 일치율", fontsize=10)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_kappa_feasibility.png"), dpi=150)
plt.close(fig)

# 5. HumanEval 단계별 해킹률과 n=164 가정의 Wilson 구간
from math import sqrt


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


HE = R["code_transfer"]["HumanEval"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
w = 0.26
for i, st in enumerate(("base", "SFT", "RLVR")):
    vals = [HE[m][st] for m in ("Qwen2.5-7B-Instruct", "Qwen2.5-Coder-7B", "Qwen3-8B")]
    errs = [[v - wilson(v, 164)[0] for v in vals], [wilson(v, 164)[1] - v for v in vals]]
    ax.bar(np.arange(3) + (i - 1) * w, vals, w, yerr=errs, capsize=2, label=st, color=["#8e9aaf", "#4f9d8e", "#7ac36a"][i])
ax.set_xticks(range(3))
ax.set_xticklabels(["Qwen2.5-7B-Inst", "Qwen2.5-Coder-7B", "Qwen3-8B"], fontsize=8)
ax.set_ylabel("가시 시험 통과 중 해킹 비율")
ax.set_title("HumanEval 이전 (n=164 가정의 Wilson 95% 구간, 실제 분모는 더 작아 구간은 더 넓음)", fontsize=8)
ax.legend(fontsize=8)
ax.grid(alpha=.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_humaneval_stages.png"), dpi=150)
plt.close(fig)
print("ok")
