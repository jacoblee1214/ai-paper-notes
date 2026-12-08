"""우리가 그린 그래프 세 장(논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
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
COH = ["Gemma", "LLaMA", "MedGemma", "MedLLaMA"]

# 1. 프로브 정확도 대 최빈 클래스 상수(그림 7 혼동 행렬)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
for ax, split in zip(axes, ["Eval", "Hard"]):
    acc = [rc["S1_fig7"][f"{c}/{split}"]["acc"] * 100 for c in COH]
    lo = [rc["S1_fig7"][f"{c}/{split}"]["acc_ci"][0] * 100 for c in COH]
    hi = [rc["S1_fig7"][f"{c}/{split}"]["acc_ci"][1] * 100 for c in COH]
    maj = rc["S1_fig7"][f"Gemma/{split}"]["majority_acc"] * 100
    cols = [BLUE if a - 0.0 > maj else RED for a in acc]
    ax.bar(range(4), acc, color=cols, yerr=[np.array(acc) - lo, np.array(hi) - np.array(acc)], capsize=3)
    ax.axhline(maj, color="k", ls="--", lw=1, label=f"항상-최빈 상수 {maj:.1f}")
    ax.legend(loc="upper left", fontsize=8.5)
    for i, c in enumerate(COH):
        ba = rc["S1_fig7"][f"{c}/{split}"]["ba"] * 100
        ax.text(i, 71.5, f"BAcc {ba:.1f}", ha="center", fontsize=8, color="white")
    ax.set_xticks(range(4))
    ax.set_xticklabels(COH, fontsize=9)
    ax.set_ylim(70, 95)
    ax.set_title(f"HealthBench-{split} 홀드아웃 (n={rc['S1_fig7'][f'Gemma/{split}']['n']:,})", fontsize=10)
axes[0].set_ylabel("정확도 (%)")
fig.suptitle("루브릭만 본 프로브의 정확도와 상수 바닥 (그림 7 혼동 행렬 재계산, 빨강 = 상수 이하)", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_probe_vs_floor.png"), dpi=150)
plt.close(fig)

# 2. 반사실 실험: 관측 뒤집기 비율 대 독립 판정 기대
fig, ax = plt.subplots(figsize=(8, 4.2))
o = rc["S4_output_perturbation"]
rg = rc["S4_rubric_perturbation"]["Gemma"]
rl = rc["S4_rubric_perturbation"]["LLaMA"]
labels = ["응답 섭동\n(Qwen 판정자, n=493)\n기대 뒤집기: 만족→1, 위반→0", "루브릭 섭동\nGemma 응답 (n=1000)", "루브릭 섭동\nLLaMA 응답 (n=999)"]
obs = [o["desired_rate"], rg["a=1to0,b=0to1"]["flip_rate"], rl["a=1to0,b=0to1"]["flip_rate"]]
exp = [o["desired_expected_if_independent"], rg["a=1to0,b=0to1"]["flip_expected_if_independent"], rl["a=1to0,b=0to1"]["flip_expected_if_independent"]]
x = np.arange(3)
ax.bar(x - 0.18, np.array(obs) * 100, 0.36, color=BLUE, label="논문 표 5·6의 관측")
ax.bar(x + 0.18, np.array(exp) * 100, 0.36, color=GREY, label="두 판정이 서로 독립일 때의 기대(우리 계산)")
for i in range(3):
    ax.text(x[i] - 0.18, obs[i] * 100 + 0.8, f"{obs[i]*100:.1f}", ha="center", fontsize=8.5)
    ax.text(x[i] + 0.18, exp[i] * 100 + 0.8, f"{exp[i]*100:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("뒤집기 비율 (%)")
ax.set_ylim(0, 48)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("관측 뒤집기 비율은 독립 판정의 기대값과 0.2-1.8점 차", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_counterfactual_vs_independence.png"), dpi=150)
plt.close(fig)

# 3. 균형 정확도 세 출처: 표 2 대 그림 7(풀링) 대 그림 9(읽은 값)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
t2 = [0.801, 0.817, 0.867, 0.881]
f7 = [rc["S1_fig7"][f"{c}/pooled"]["ba"] for c in COH]
f9 = [rc["S6_fig9_read"][c]["within_eval"] for c in COH]
x = np.arange(4)
ax.bar(x - 0.27, np.array(t2) * 100, 0.27, color=BLUE, label="표 2 (홀드아웃 BAcc)")
ax.bar(x, np.array(f7) * 100, 0.27, color=ORG, label="그림 7 혼동 행렬 풀링(우리 계산)")
ax.bar(x + 0.27, np.array(f9) * 100, 0.27, color=GREY, label="그림 9 Eval 분할 내(막대 읽음, ±1)")
ax.set_xticks(x)
ax.set_xticklabels(COH)
ax.set_ylim(60, 92)
ax.set_ylabel("균형 정확도 (%)")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("같은 프로브의 BAcc가 세 곳에서 다르게 인쇄됨", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_ba_three_sources.png"), dpi=150)
plt.close(fig)
print("wrote 3 figures")
