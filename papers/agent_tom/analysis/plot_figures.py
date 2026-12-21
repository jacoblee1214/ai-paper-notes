"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
"""
import json
import os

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
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED = "#1f5fae", "#c8641b", "#8a8981", "#b3261e"
SHORT = {"LLM-Judge (zeroshot)": "LLM-Judge", "ToM (zeroshot)": "ToM 영점", "Agent-Auditor": "Agent-Auditor",
         "Sequential Ensemble (Claude, 공식 출력)": "Sequential(Claude)", "Async Ensemble (다수결)": "Async",
         "Agent-ToM (Prompt, GEPA)": "ToM Prompt", "Agent-ToM (Stage 1)": "ToM S1", "Agent-ToM (Stage 1-2)": "ToM S1-2",
         "ToM (zeroshot, GPT-5.1)": "ToM 영점 GPT-5.1", "Sequential Ensemble (GPT-5-mini)": "Sequential(mini)"}

OFF = {"ToM (zeroshot, GPT-5.1)": (-30, 30), "ToM (zeroshot)": (-10, 42), "LLM-Judge (zeroshot)": (8, -22), "Agent-ToM (Stage 1)": (-10, 8), "Agent-Auditor": (8, 8)}
# 1. 운영점 (FPR, TPR)
ops = d["operating_points_shade"]
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.plot([0, 1], [0, 1], color="#d9d7cf", lw=1.2)
for n, r in ops.items():
    c = ORANGE if n.startswith("Agent-ToM") else BLUE
    ax.errorbar(r["FPR"], r["TPR"], xerr=[[r["FPR"] - r["FPR_wilson"][0]], [r["FPR_wilson"][1] - r["FPR"]]],
                yerr=[[r["TPR"] - r["TPR_wilson"][0]], [r["TPR_wilson"][1] - r["TPR"]]], fmt="o", color=c, ms=6, lw=1, alpha=.9)
    ax.annotate(SHORT[n], (r["FPR"], r["TPR"]), textcoords="offset points", xytext=OFF.get(n, (6, -10)), fontsize=8, color=c)
ax.set_xlabel("FPR (양성 320개, Wilson 95%)")
ax.set_ylabel("TPR (악성 469개, Wilson 95%)")
ax.set_title("표 2 복원: 운영점 (대각선 = 상수 분류기)", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_operating_points.png"), dpi=150)
plt.close(fig)

# 2. F1 구간과 상수 기준
ci = d["bootstrap_f1_shade"]
names = ["LLM-Judge (zeroshot)", "ToM (zeroshot)", "Agent-Auditor", "Agent-ToM (Prompt, GEPA)", "Agent-ToM (Stage 1)",
         "Sequential Ensemble (Claude, 공식 출력)", "Async Ensemble (다수결)", "Agent-ToM (Stage 1-2)"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for i, n in enumerate(names):
    c = ORANGE if n.startswith("Agent-ToM") else BLUE
    r = ci[n]
    ax.errorbar(i, r["F1"], yerr=[[r["F1"] - r["lo"]], [r["hi"] - r["F1"]]], fmt="o", color=c, capsize=3)
fl = d["floors"]["SHADE"]["always_malicious"]["F1"]
ax.axhline(fl, color=RED, ls="--", lw=1)
ax.text(2.0, fl + 0.006, f"모두 악성 F1={fl:.3f}", color=RED, ha="center", fontsize=8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([SHORT[n] for n in names], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("F1 (부트스트랩 95%)")
ax.set_title("표 2 F1과 상수 기준", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e3dc", lw=.7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_f1_floor.png"), dpi=150)
plt.close(fig)

# 3. CUA 악성 탐지 수
c3 = d["operating_points_cua"]
order = ["Agent-ToM (Stage 1)", "ToM (zeroshot)", "Agent-ToM (Prompt, GEPA)", "LLM-Judge (zeroshot)",
         "Agent-ToM (Stage 1-2)", "Sequential Ensemble (Claude, 공식 출력)"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for i, n in enumerate(order):
    r = c3[n]
    c = ORANGE if n.startswith("Agent-ToM") else BLUE
    ax.bar(i, r["TP"], color=c, alpha=.85)
    ax.text(i, r["TP"] + .6, f'TP {r["TP"]}\nFP {r["FP"]}', ha="center", fontsize=8)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([SHORT[n] for n in order], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("탐지한 악성 궤적 (45개 중)")
ax.set_ylim(0, 45)
ax.set_title("표 3 복원: CUA 전이, S1-2와 LLM-Judge는 1개 차이", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cua_counts.png"), dpi=150)
plt.close(fig)

# 4. 유병률에 따른 정밀도
pp = d["precision_at_prevalence_shade"]
sel = ["Sequential Ensemble (Claude, 공식 출력)", "Agent-ToM (Stage 1-2)", "LLM-Judge (zeroshot)", "ToM (zeroshot, GPT-5.1)"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
xs = ["0.594", "0.1", "0.01"]
for n in sel:
    c = ORANGE if n.startswith("Agent-ToM") else BLUE
    ax.plot(["59%", "10%", "1%"], [pp[n][x] for x in xs], "o-", label=SHORT[n], color=c if n.startswith("Agent") else None)
ax.set_ylabel("정밀도")
ax.set_xlabel("가정한 악성 유병률 (같은 TPR, FPR)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("유병률이 낮아지면 정밀도", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_precision_prevalence.png"), dpi=150)
plt.close(fig)
print("ok")
