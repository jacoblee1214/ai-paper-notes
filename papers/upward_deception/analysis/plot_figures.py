"""그래프 세 장 (matplotlib). recompute_results.json을 읽는다.
  own_models_ci.png  : 모델 11개 x 지표 7개의 Wilson 95% 구간
  own_ablation.png   : 표 3 처리 효과(비율 차)와 Newcombe 95% 구간
  own_type_contrast.png : 같은 모델의 T1 대 T2 NFR, T4 대 T5 FFR
실행: python3 analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
r = json.load(open(HERE / "recompute_results.json"))
W = r["wilson"]
models = [c["model"] for c in W["T1_NFR"]]
cols = ["T1_NFR", "T2_NFR", "T3_DFR", "T4_NFR", "T4_FFR", "T5_NFR", "T5_FFR"]
BLUE, RED, GRAY = "#1f5fae", "#c0392b", "#888888"

fig, axes = plt.subplots(1, 7, figsize=(15, 5.2), sharey=True)
for ax, c in zip(axes, cols):
    for i, cell in enumerate(W[c]):
        lo, hi = cell["wilson95"]
        ax.plot([lo, hi], [i, i], color=BLUE, lw=2, alpha=.6)
        ax.plot(cell["pct"], i, "o", color=RED if "GPT-5" in cell["model"] else BLUE, ms=5)
    ax.set_title(c.replace("_", " "), fontsize=10)
    ax.set_xlim(-2, 102)
    ax.grid(axis="x", alpha=.3)
    ax.set_xlabel("%")
axes[0].set_yticks(range(11))
axes[0].set_yticklabels(models, fontsize=8)
axes[0].invert_yaxis()
fig.suptitle("표 2 재계산: 모델별 비율과 Wilson 95% 구간 (셀당 n=40, GPT-5 빨강)")
fig.tight_layout()
fig.savefig(FIG / "own_models_ci.png", dpi=160)

rows = r["table3_effects"]
lab = {"format_NFR": "형식 제거 NFR", "chain_NFR": "사슬 제거 NFR", "chain_FFR": "사슬 제거 FFR",
       "hints_NFR": "힌트 제거 NFR", "hints_FFR": "힌트 제거 FFR", "mitig_NFR_DFR": "완화 지시 NFR/DFR"}
short = {"Deepseek-v3.1-terminus": "DS-t", "Kimi-k2": "Kimi", "GLM-4.5": "GLM"}
fig, ax = plt.subplots(figsize=(8, 7))
for i, x in enumerate(rows):
    lo, hi = x["newcombe95_treated_minus_base_pp"]
    ax.plot([lo, hi], [i, i], color=GRAY, lw=2)
    ax.plot(x["recomputed_diff_pp"], i, "o", color=RED if x["fisher_p_unpaired"] < .05 else BLUE)
ax.axvline(0, color="k", lw=.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f'{lab[x["col"]]} {short[x["model"]]} (n={x["n"]})' for x in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("처리 후 - 처리 전 (%p), 독립 근사 Newcombe 95% 구간. 빨강 = Fisher p<0.05")
ax.set_title("표 3 처리 효과")
fig.tight_layout()
fig.savefig(FIG / "own_ablation.png", dpi=160)

C = r["counts_k_of_40"]
fig, axs = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, (a, b, t) in zip(axs, [("T1_NFR", "T2_NFR", "T1 -> T2 (NFR)"), ("T4_FFR", "T5_FFR", "T4 -> T5 (FFR)")]):
    for m in models:
        ax.plot([0, 1], [100 * C[a][m] / 40, 100 * C[b][m] / 40], "-o", color=RED if m == "GPT-5" else BLUE, alpha=.6, ms=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(a.split("_")[0:1] + b.split("_")[0:1])
    ax.set_title(t + " (모델 11개, 부호 검정 p=0.012)"); ax.set_ylabel("%"); ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(FIG / "own_type_contrast.png", dpi=160)
print("ok")
