"""우리가 그린 그래프 네 장(논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b"
MODELS = ["GPT-NeoX-20B", "Llama-2-7B", "Falcon-7B", "Mistral-7B", "Mixtral-8x7B"]

# 1. 프롬프트 형식 효과(점)와 비짝 95% 구간
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=False)
for ax, pair, title in zip(axes, ["ARC-C cloze -> ARC-C MMLU-style", "MMLU hybrid -> MMLU MMLU-style"],
                           ["ARC-Challenge: cloze -> MMLU-style", "MMLU: Hybrid -> MMLU-style"]):
    rows = [e for e in rc["format_effect"] if e["pair"] == pair]
    d = np.array([e["delta_pts"] for e in rows])
    h = np.array([1.96 * e["se_unpaired"] for e in rows])
    ax.bar(range(5), d, yerr=h, color=[BLUE if x > 0 else ORG for x in d], capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(20, color=RED, ls="--", lw=0.8)
    ax.axhline(-20, color=RED, ls="--", lw=0.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels([m.replace("-", "\n", 1) for m in MODELS], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("점수 변화 (%p)")
fig.suptitle("표 1의 프롬프트 형식 효과: 방향이 모델마다 다르고 20%p를 넘는 칸은 20칸 중 2칸 (빨간 점선 ±20)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_format_effect.png"), dpi=150)
plt.close(fig)

# 2. ARC-C 두 형식의 점수와 순위 (슬로프)
T = {"cloze": [38.0, 43.5, 40.2, 50.1, 56.7], "MMLU-style": [26.6, 42.8, 25.9, 72.4, 81.3]}
H = {"cloze": [2.78, 2.84, 2.81, 2.86, 2.84], "MMLU-style": [2.53, 2.83, 2.51, 2.56, 2.23]}
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for i, m in enumerate(MODELS):
    ax.errorbar([0, 1], [T["cloze"][i], T["MMLU-style"][i]], yerr=[H["cloze"][i], H["MMLU-style"][i]], marker="o", capsize=3, label=m)
    ax.text(1.04, T["MMLU-style"][i], m, fontsize=8, va="center")
ax.set_xticks([0, 1])
ax.set_xticklabels(["cloze (Brown 2020)", "MMLU-style (문자 답)"])
ax.set_xlim(-0.2, 1.5)
ax.set_ylabel("ARC-Challenge 0-shot acc (%)")
ax.set_title("같은 모델·같은 문항, 프롬프트만 바꾼 점수 (±는 표의 95% 구간)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_arc_slope.png"), dpi=150)
plt.close(fig)

# 3. MMLU ± 가 이항 닫힌 식에서 벗어나는 정도
mm = rc["mmlu_pm_vs_binomial"]
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.scatter([m["p"] for m in mm], [100 * m["within_frac_of_binomial"] for m in mm], color=BLUE)
for m in mm:
    if m["within_frac_of_binomial"] < 0.93:
        ax.annotate(m["model"], (m["p"], 100 * m["within_frac_of_binomial"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.axhline(100, color="k", lw=0.8)
ax.set_xlabel("MMLU 정확도 (%)")
ax.set_ylabel("표 ± 로 구한 분산 / 이항 분산 (%)")
ax.set_title("MMLU ± 가 이항 구간보다 좁은 정도: 정확도가 높을수록 커짐\n(하니스 그룹 표준오차가 과목 평균 사이 분산을 빼는 것과 일치, 추정)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mmlu_se.png"), dpi=150)
plt.close(fig)

# 4. 문항 수별 95% 반폭 (p=0.5)과 열 실행 평균 구간(실행 간 변동만)
ns = np.array([100, 164, 198, 500, 1172, 5000, 14042])
half = 100 * 1.96 * np.sqrt(0.25 / ns)
fig, ax = plt.subplots(figsize=(6.8, 4.4))
ax.plot(ns, half, marker="o", color=BLUE, label="문항 표집 95% 반폭 (p=0.5)")
for n, lab in [(164, "HumanEval"), (198, "GPQA(가정)"), (1172, "ARC-C"), (14042, "MMLU")]:
    ax.annotate(lab, (n, 100 * 1.96 * math.sqrt(0.25 / n)), fontsize=8, xytext=(4, 5), textcoords="offset points")
f2 = rc["figure2_ten_run_ci_vs_item_ci"]
ax.scatter([198, 164], [f2["GPQA n=198 (가정)"]["ten_run_halfwidth_pts_upper"], f2["HumanEval n=164"]["ten_run_halfwidth_pts_upper"]], color=ORG, zorder=3, label="10회 실행 평균 구간(상한, 실행 간 변동만)")
ax.set_xscale("log")
ax.set_xlabel("문항 수 n")
ax.set_ylabel("95% 반폭 (%p)")
ax.legend(fontsize=8)
ax.set_title("작은 벤치마크의 단일 점추정 오차와 그림 2 아래 패널이 재는 것", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_single_run_ci.png"), dpi=150)
plt.close(fig)
print("figures ok")
