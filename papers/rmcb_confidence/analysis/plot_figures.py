"""recompute_results.json, tables32_37.json, tables27_28.json 에서 그래프 네 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))
T = json.loads((HERE / "tables32_37.json").read_text(encoding="utf-8"))
S = json.loads((HERE / "tables27_28.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, GREEN, RED = "#1f5fae", "#d9822b", "#8a8a85", "#2e7d4f", "#b3382c"
LRMS = list(T.keys())
DS = ["MedMCQA", "FinQA", "LegalBench", "MATH", "BBH", "MMLU-Pro"]
HS = {"MedMCQA", "FinQA", "LegalBench"}
SHORT = {"Phi-4-mini-flash": "Phi-4-mini", "Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B",
         "Magistral-Small": "Magistral", "QwQ-32B": "QwQ-32B", "EXAONE-Deep-32B": "EXAONE-32B"}

# 1) 데이터셋별 AUROC (6개 LRM 평균과 칸 점), 고위험 영역은 0.5 근처
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for i, d in enumerate(DS):
    for m, col, off in (("ETTIN", BLUE, -.12), ("SFHS-Conv", ORANGE, 0), ("YVCE", GREY, .12)):
        ys = [T[l][d][m]["AUROC"] for l in LRMS]
        ax.scatter([i + off] * 6, ys, s=14, color=col, alpha=.5, zorder=2)
        ax.plot([i + off - .05, i + off + .05], [np.mean(ys)] * 2, color=col, lw=3, zorder=3)
ax.axhline(.5, color="k", ls="--", lw=1)
ax.text(5.45, .505, "상수 바닥 0.5", fontsize=8, ha="right", va="bottom")
ax.set_xticks(range(6)); ax.set_xticklabels([d + ("\n(고위험)" if d in HS else "\n(수학·일반)") for d in DS], fontsize=8.5)
ax.set_ylabel("AUROC (점 = LRM 6개, 굵은 선 = 평균)")
ax.set_title("표 32-37 재집계: 의료·금융·법률은 0.5-0.65, 헤드라인 0.67은 수학·일반이 끌어올림", fontsize=9.5)
ax.plot([], [], color=BLUE, lw=3, label="ETTIN"); ax.plot([], [], color=ORANGE, lw=3, label="SFHS-Conv"); ax.plot([], [], color=GREY, lw=3, label="YVCE(말한 확신)")
ax.legend(fontsize=8, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_auroc_by_dataset.png", dpi=160); plt.close(fig)

# 2) ECE 대 훈련-시험 기준률 이동 (36칸)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
cells = [(l, d) for l in LRMS for d in ["BBH", "FinQA", "LegalBench", "MATH", "MedMCQA", "MMLU-Pro"]]
ptest = np.array([S["test"][l][d]["correct"] / S["test"][l][d]["S"] for l, d in cells])
ptrain = np.array([S["train"][l]["TOTAL"]["correct"] / S["train"][l]["TOTAL"]["S"] for l, d in cells])
shift = np.abs(ptrain - ptest)
ece = np.array([T[l][d]["ETTIN-HGA"]["ECE"] for l, d in cells])
for (l, d), x, y in zip(cells, shift, ece):
    ax.scatter(x, y, color=ORANGE if d == "MedMCQA" else (BLUE if d in HS else GREY), s=30, zorder=3)
ax.plot([0, .6], [0, .6], color="k", ls="--", lw=1)
ax.text(.34, .06, "점선: 훈련 기준률 상수 예측기의 ECE\n(= 기준률 이동)", fontsize=8, ha="left")
ax.set_xlabel("|훈련 정답률 - 시험 칸 정답률| (표 27, 28)")
ax.set_ylabel("ETTIN-HGA의 칸별 ECE (표 32-37)")
r2 = R["ece_vs_prior_shift"]["ETTIN-HGA"]["R2"]
ax.set_title(f"칸별 ECE의 {r2*100:.0f}%가 기준률 이동으로 설명됨 (R²={r2:.2f})", fontsize=9.5)
ax.scatter([], [], color=ORANGE, label="MedMCQA"); ax.scatter([], [], color=BLUE, label="FinQA, LegalBench"); ax.scatter([], [], color=GREY, label="수학·일반")
ax.legend(fontsize=8, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_ece_vs_shift.png", dpi=160); plt.close(fig)

# 3) LRM별 ETTIN - SFHS-Conv AUROC 차이
fig, ax = plt.subplots(figsize=(6.4, 3.8))
d = R["ettin_minus_sfhsconv_by_lrm"]
vals = [d[l] for l in LRMS]
ax.bar([SHORT[l] for l in LRMS], vals, color=[BLUE if v > .005 else GREY for v in vals])
ax.axhline(0, color="k", lw=.8)
for i, v in enumerate(vals):
    ax.text(i, max(v, 0) + .002, f"{v:+.3f}", ha="center", fontsize=8)
ax.set_ylabel("AUROC 차이 (LRM별 6개 데이터셋 평균)")
ax.set_title("ETTIN의 AUROC 우위는 Magistral·EXAONE이 약 96%를 차지", fontsize=9.5)
ax.tick_params(axis="x", labelsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_ettin_gap_by_lrm.png", dpi=160); plt.close(fig)

# 4) 정답률 히트맵 (시험, LRM x 데이터셋)
fig, ax = plt.subplots(figsize=(6.6, 3.8))
M = np.array([[S["test"][l][dd]["correct"] / S["test"][l][dd]["S"] for dd in DS] for l in LRMS])
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels(DS, fontsize=8)
ax.set_yticks(range(6)); ax.set_yticklabels([SHORT[l] for l in LRMS], fontsize=8)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > .6 else "black")
ax.set_title("표 28: 시험 정답률. Magistral의 MATH 0.04, FinQA 0.03은 형식·추출 실패 의심", fontsize=9)
fig.colorbar(im, ax=ax, fraction=.04)
fig.tight_layout(); fig.savefig(FIG / "own_base_rates.png", dpi=160); plt.close(fig)
print("ok")
