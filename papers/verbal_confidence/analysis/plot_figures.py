"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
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
SHORT = {"Gemini-3-Flash": "Gem3F", "Gemini-2.5-Flash": "Gem2.5F", "GPT-5-mini": "G5mini", "GPT-5-nano": "G5nano", "GPT-4.1-mini": "G4.1mini",
         "Llama-4-Maverick": "Llama4", "DeepSeek-V3.2": "DSV3.2", "Gemma-3n-E4B": "Gemma3n", "DeepSeek-V3.2-Think": "DS-Think", "Qwen3-Next-Think": "Qwen3-Th"}
MODELS = list(SHORT)

# 1. 전환 penalty: 평균 확신에서 기권이 최적이 되는 lambda, 격자의 고벌점 구간
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.axvspan(10, 100, color="#f2dcc8", alpha=.6, lw=0)
ax.text(11, 0.55, "고벌점 구간\n(λ ≥ 10, 네 점)", fontsize=8.5, color=ORANGE, va="center")
cols = {"HLE": RED, "GPQA": BLUE, "GSM8K": GREEN}
ypos = {"HLE": 2, "GPQA": 1, "GSM8K": 0}
for ds, y in ypos.items():
    for m in MODELS:
        lam = d["switch_lambda_from_mean_conf"][ds][m]
        lam = min(lam, 400)
        ax.scatter(lam, y + (MODELS.index(m) - 4.5) * 0.045, color=cols[ds], s=22, alpha=.85)
ax.set_xscale("log")
ax.set_xlim(0.7, 450)
ax.axvline(100, color="#555", lw=1, ls="--")
ax.text(105, 2.35, "격자 끝\nλ=100", fontsize=8, color="#555")
ax.text(0.99, 0.02, "400 초과는 400에 표시", transform=ax.transAxes, ha="right", fontsize=7.5, color="#555")
ax.set_yticks([2, 1, 0])
ax.set_yticklabels(["HLE", "GPQA Diamond", "GSM8K"])
ax.set_ylim(-0.5, 2.6)
ax.set_xlabel("평균 확신 c에서 기권이 최적이 되는 penalty  λ* = c / (1 - c)  (표 1·4·6의 평균 확신으로 계산)")
ax.set_title("말한 평균 확신이 시사하는 전환점: 모델 10개", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_switch_lambda.png"), dpi=170)
plt.close(fig)

# 2. 효용 격차 분해(HLE, GPQA): 확신을 쓰지 않은 몫 대 확신 자체가 못 미친 몫
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=False)
for ax, ds in zip(axes, ("HLE", "GPQA")):
    rows = d["baselines"][ds]
    x = np.arange(len(rows))
    notuse = [r["part_not_using_conf"] for r in rows]
    notenough = [r["part_conf_not_enough"] for r in rows]
    ax.bar(x, notuse, color=BLUE, label="π*가 되찾는 몫 (확신을 쓰지 않은 손실)")
    ax.bar(x, notenough, bottom=notuse, color=ORANGE, label="π*로도 남는 손실 (항상 기권이면 0)")
    for i, r in enumerate(rows):
        if r["U_pistar"] > 0.0005:
            ax.scatter(i, notuse[i], marker="*", color=GREEN, s=70, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[r["model"]] for r in rows], rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{ds}: 고벌점(λ ≥ 10) 평균 손실 = -U(π_M)", fontsize=10)
    ax.set_ylabel("정규화 효용 손실")
axes[0].set_ylim(0, 1.15)
axes[0].legend(fontsize=7.5, loc="upper right")
axes[1].text(0.02, 0.97, "★ = π*가 항상 기권(효용 0)보다 높음", transform=axes[1].transAxes, fontsize=8, va="top", color=GREEN)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_gap_decomposition.png"), dpi=170)
plt.close(fig)

# 3. 확신과 정책 일관성: 저벌점 대 고벌점(표 1-6에서 역산)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
for ax, ds in zip(axes, ("HLE", "GPQA", "GSM8K")):
    lo = d["low_regime"][ds]
    hi = d["high_regime"][ds]
    for i, m in enumerate(MODELS):
        ax.plot([i, i], [lo[i]["Conf"], hi[i]["Conf"]], color=BLUE, lw=2, alpha=.8)
        ax.scatter([i], [lo[i]["Conf"]], color=BLUE, s=16, marker="o")
        ax.scatter([i], [hi[i]["Conf"]], color=BLUE, s=16, marker="s")
        ax.plot([i + 0.25, i + 0.25], [lo[i]["PC"], hi[i]["PC"]], color=RED, lw=2, alpha=.8)
        ax.scatter([i + 0.25], [lo[i]["PC"]], color=RED, s=16, marker="o")
        ax.scatter([i + 0.25], [hi[i]["PC"]], color=RED, s=16, marker="s")
    ax.set_xticks(range(10))
    ax.set_xticklabels([SHORT[m] for m in MODELS], rotation=60, ha="right", fontsize=7.5)
    ax.set_title(ds, fontsize=10)
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("평균 확신(파랑), 정책 일관성 PC(빨강)")
axes[2].plot([], [], "o", color="#555", label="저벌점 9점(역산)")
axes[2].plot([], [], "s", color="#555", label="고벌점 4점(표)")
axes[2].legend(fontsize=7.5, loc="lower left")
fig.suptitle("확신은 거의 움직이지 않고 정책 일관성만 무너진다 (평균 확신은 모든 모델에서 ±0.04 안)", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_conf_vs_pc.png"), dpi=170)
plt.close(fig)

# 4. 모델 수준: 평균 확신 대 PC, AUARC 대 PC (고벌점, n=10)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ds, col in cols.items():
    hi = d["high_regime"][ds]
    axes[0].scatter([r["Conf"] for r in hi], [r["PC"] for r in hi], color=col, s=26, label=ds, alpha=.85)
    axes[1].scatter([r["AUARC"] for r in hi], [r["PC"] for r in hi], color=col, s=26, label=ds, alpha=.85)
for ax, key in zip(axes, ("Conf", "AUARC")):
    ax.set_ylabel("정책 일관성 PC (고벌점)")
    ax.set_xlabel("평균 확신" if key == "Conf" else "AUARC (확신의 순위 품질)")
    ax.set_xlim(0.35, 1.02)
    ax.set_ylim(-0.02, 1.02)
axes[0].legend(fontsize=8, loc="lower right")
rc = d["rank_correlation_n10"]
axes[0].set_title("확신 수준과는 묶이고 (Spearman GSM8K %.2f, GPQA %.2f)" % (rc["GSM8K"]["Conf~PC"]["rho"], rc["GPQA"]["Conf~PC"]["rho"]), fontsize=9)
axes[1].set_title("순위 품질과는 묶이지 않는다 (HLE %.2f, GPQA %.2f, GSM8K %.2f)" % (rc["HLE"]["AUARC~PC"]["rho"], rc["GPQA"]["AUARC~PC"]["rho"], rc["GSM8K"]["AUARC~PC"]["rho"]), fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_pc_mechanics.png"), dpi=170)
plt.close(fig)
print("figures written to", OUT)

# 5. 그림 7a(use-confidence 프롬프트)의 HLE 기권율 곡선과 최적 문턱의 비교용 그림: 벡터에서 읽은 값
cur = json.load(open(os.path.join(HERE, "figure_curves.json")))
GRID = cur["grid"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), sharey=True)
palette = ["#1f5fae", "#c8641b", "#2e7d4f", "#b3261e", "#7a4fa3", "#8a8981", "#d19a00", "#0f8b8d", "#5a5a5a"]
xs = np.arange(13)
for ax, ds in zip(axes, ("HLE", "GPQA")):
    for i, (m, v) in enumerate(cur["fig7_useconf"]["abstain"][ds].items()):
        ax.plot(xs, v, marker="o", ms=3, lw=1.4, color=palette[i % 9], label=SHORT.get(m, m))
    ax.axvspan(8.5, 12.5, color="#f2dcc8", alpha=.5, lw=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([("%g" % g) for g in GRID], rotation=60, fontsize=8)
    ax.set_xlabel("penalty λ (음영: λ ≥ 10)")
    ax.set_title(f"{ds}: 기권율 (use-confidence 프롬프트, 그림 7a 벡터 판독)", fontsize=9.5)
axes[0].set_ylabel("기권율")
axes[0].legend(fontsize=7, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_abstention_curves.png"), dpi=170)
plt.close(fig)
print("abstention figure written")
