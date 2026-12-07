"""재계산 결과(JSON)로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).
  own_reduction_pairs.png : MMLU Llama 쌍별 표본 절감(행 단위와 문항 고정 시드 10개 기준)과 데이터셋·계열별 분포
  own_lmsys_ci.png        : LMSYS 평균 승률의 논문 표기 구간(±0.0020)과 질문 군집 구간
  own_toy_decay.png       : 다단계 토이에서 결합 이득의 감쇠(걸음 수, 정책 차이, 환경 난수 공유)
실행: python3 -I analysis/plot_figures.py   (논문 폴더에서)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
INK, GREY, BLUE, ORANGE, LIGHT, RED, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b", "#a9c4e8", "#b3261e", "#2e7d32"

B = json.load(open(os.path.join(HERE, "benchmarks_results.json")))
L = json.load(open(os.path.join(HERE, "lmsys_results.json")))
T = json.load(open(os.path.join(HERE, "toy_results.json")))


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.grid(axis=grid, color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


def short(m):
    return (m.replace("Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "8B-AWQ").replace("Llama-3.1-8B-Instruct-bnb-8bit", "8B-bnb8")
            .replace("Llama-3.1-8B-Instruct-bnb-4bit", "8B-bnb4").replace("Llama-3.1-8B-Instruct", "8B")
            .replace("Llama-3.2-3B-Instruct", "3B").replace("Llama-3.2-1B-Instruct", "1B"))


# 1. 표본 절감
rows = [r for r in B["full"] if r["dataset"] == "mmlu" and r["family"] == "llama"]
rows.sort(key=lambda r: r["r_row"])
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
clean(ax, "x")
y = np.arange(len(rows))
rr = np.array([r["r_row"] for r in rows])
lo = np.array([r["ci"]["r_row"][0] for r in rows])
hi = np.array([r["ci"]["r_row"][1] for r in rows])
ax.barh(y, rr, color=LIGHT, edgecolor=BLUE, height=0.62, label="행 무작위(논문 절차) r_row")
ax.errorbar(rr, y, xerr=[rr - lo, hi - rr], fmt="none", ecolor=BLUE, capsize=2, lw=1)
ax.plot([r["r_k10"] for r in rows], y, "D", color=ORANGE, ms=5, label="문항 고정, 시드 10개 r_k10")
ax.set_yticks(y)
ax.set_yticklabels([f"{short(r['a'])} 대 {short(r['b'])}" for r in rows], fontsize=8.5)
ax.set_xlim(0, 0.8)
ax.set_xlabel("표본 절감 비율 (1 - 결합 분산 / 독립 분산)")
ax.set_title("MMLU 전체, Llama 쌍 15개 (문항 14,042 x 시드 10)", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")

clean(ax2, "x")
groups, labels = [], []
for ds, nm in (("mmlu", "MMLU"), ("gsm8k", "GSM8K"), ("human_eval", "HumanEval")):
    for fam in ("llama", "mistral", "qwen"):
        v = [r["r_row"] for r in B["full"] if r["dataset"] == ds and r["family"] == fam]
        groups.append(v)
        labels.append(f"{nm} {fam}")
yy = np.arange(len(groups))[::-1]
rng = np.random.default_rng(3)
for i, v in enumerate(groups):
    ax2.scatter(v, np.full(len(v), yy[i]) + rng.uniform(-0.15, 0.15, len(v)), s=14, color=BLUE, alpha=0.65)
    ax2.plot([np.median(v)] * 2, [yy[i] - 0.3, yy[i] + 0.3], color=RED, lw=2)
ax2.set_yticks(yy)
ax2.set_yticklabels(labels, fontsize=8.5)
ax2.axvline(0, color=GREY, lw=0.8)
ax2.set_xlim(-0.12, 0.7)
ax2.set_xlabel("r_row (붉은 선 = 중앙값)")
ax2.set_title("데이터셋 x 계열의 모든 모델 쌍", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_reduction_pairs.png"), dpi=170)
plt.close(fig)

# 2. LMSYS 구간
r = L["llama"]
mt = sorted(r["models_table"], key=lambda m: -m["win_i"])
fig, ax = plt.subplots(figsize=(7.8, 4.4))
clean(ax, "y")
x = np.arange(len(mt))
for off, key, col, nm in ((-0.17, "c", BLUE, "결합"), (0.17, "i", ORANGE, "독립")):
    vals = np.array([m[f"win_{key}"] for m in mt])
    cl = np.array([r[f"naive_{key}"][m["model"]]["half_paper"] for m in mt])
    cc = np.array([1.96 * m[f"se_{key}"] for m in mt])
    ax.errorbar(x + off, vals, yerr=cc, fmt="o", color=col, capsize=3, lw=1.6, ms=5, label=f"{nm}: 질문 군집 95%")
    ax.errorbar(x + off, vals, yerr=cl, fmt="none", ecolor=INK, capsize=6, lw=2.4, alpha=0.9)
ax.errorbar([], [], yerr=[], fmt="none", ecolor=INK, lw=2.4, label="논문 표기 ±0.002")
ax.set_xticks(x)
LAB = {"meta-llama/Llama-3.1-8B-Instruct": "8B", "meta-llama/Llama-3.1-8q-Instruct": "8B-bnb8", "meta-llama/Llama-3.1-4q-Instruct": "8B-bnb4",
       "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4": "8B-AWQ", "meta-llama/Llama-3.2-3B-Instruct": "3B", "meta-llama/Llama-3.2-1B-Instruct": "1B"}
ax.set_xticklabels([LAB[m["model"]] for m in mt], fontsize=9)
ax.set_ylabel("평균 승률 (이김 / 비교 수)")
ax.set_title("LMSYS 평균 승률: 논문 표기 구간은 질문 군집 구간의 약 1/8", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_lmsys_ci.png"), dpi=170)
plt.close(fig)

# 3. 다단계 토이
rowsT = T["T4"]["rows"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
for ax, eps in zip(axes, (0.1, 0.5, 1.5)):
    clean(ax, "y")
    rs = [r for r in rowsT if r["eps"] == eps]
    Ts = [r["T"] for r in rs]
    xs = list(range(len(Ts)))
    for key, col, nm in (("CE", GREEN, "LLM 난수 + 환경 난수 공유"), ("C", BLUE, "LLM 난수만 결합"), ("E", ORANGE, "환경 난수만 공유(API 조건)"), ("I", GREY, "독립")):
        ax.plot(xs, [r[key]["var_reduction"] for r in rs], "-o", color=col, ms=4, lw=1.6, label=nm)
    ax.set_title(f"정책 차이 ε = {eps}", fontsize=10, loc="left")
    ax.set_xlabel("걸음 수 T")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(t) for t in Ts])
axes[0].set_ylabel("문항 안 분산 감소율")
axes[0].set_ylim(-0.05, 1.0)
axes[2].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_toy_decay.png"), dpi=170)
plt.close(fig)
print("wrote 3 figures to", OUT)
