"""우리가 그리는 그래프 세 장(논문 그림은 쓰지 않는다). 입력: recompute_results.json (인쇄 수치에서 계산한 값)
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
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
BL, RD, GY, GN, OR = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c", "#e08a00"

# 1. 표 1: 세 팔과 역전 크기의 상한(= 폴백 수준)
t1 = R["table1"]
names = list(t1.keys())
fig, ax = plt.subplots(figsize=(10.5, 4.0))
x = np.arange(len(names))
w = 0.26
for i, (key, lab, c) in enumerate([("clean", "Clean", BL), ("no_feedback", "No Feedback", GN), ("shuffled", "Shuffled", RD)]):
    vals = [t1[n][key] for n in names]
    b = ax.bar(x + (i - 1) * w, vals, w, label=lab, color=c)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1, f"{v:g}", ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)
ax.set_ylabel("F1 또는 정확도")
ax.set_title("표 1 재도시: 역전의 크기(No Feedback - Shuffled)는 No Feedback 수준을 넘을 수 없다")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table1_cap.png"), dpi=170)
plt.close(fig)

# 2. 부록 C.1: 재질의 검증기 수락률 대 (1-p)^2
c1 = R["appendix_c1_verifier"]
ps = [0.3, 0.5, 0.7]
obs = [c1[f"p={p}"]["accept_rate_pct"] for p in ps]
lo = [c1[f"p={p}"]["accept_rate_pct"] - c1[f"p={p}"]["wilson95_pct"][0] for p in ps]
hi = [c1[f"p={p}"]["wilson95_pct"][1] - c1[f"p={p}"]["accept_rate_pct"] for p in ps]
exp = [100 * (1 - p) ** 2 for p in ps]
clean_acc = [c1[f"p={p}"]["clean_obs_accepted_pct_(accept/(1-p))"] for p in ps]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axs[0]
ax.errorbar(ps, obs, yerr=[lo, hi], fmt="o", color=BL, capsize=3, label="관측 수락률(Wilson 95%)")
pp = np.linspace(0.25, 0.75, 50)
ax.plot(pp, 100 * (1 - pp) ** 2, color=RD, label="(1-p)² : 두 표본이 모두 깨끗할 확률")
ax.set_xlabel("오염률 p")
ax.set_ylabel("수락률 (%)")
ax.set_title("검증기 수락률은 (1-p)²와 맞는다")
ax.legend(fontsize=8)
ax = axs[1]
ax.bar([str(int(p * 100)) + "%" for p in ps], clean_acc, color=GN)
for i, v in enumerate(clean_acc):
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
ax.set_ylim(0, 100)
ax.set_xlabel("오염률 p")
ax.set_ylabel("깨끗한 관찰 중 수락된 비율 (%)")
ax.set_title("깨끗한 관찰의 수락률 = 수락률/(1-p)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_verifier_accept.png"), dpi=170)
plt.close(fig)

# 3. 표 4: 인쇄된 AUC와 조건 식별만으로 얻는 AUC 상한
cc = R["table4_condition_identity_auc_ceiling_qwen7b"]["result"]
labs = ["pooled\n(3조건)", "Clean+Plausible"]
printed = [0.796, 0.751]
lo_ = [min(v["pooled_3cond"] for v in cc.values()), min(v["Clean+Plausible"] for v in cc.values())]
hi_ = [max(v["pooled_3cond"] for v in cc.values()), max(v["Clean+Plausible"] for v in cc.values())]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
x = np.arange(2)
ax.bar(x - 0.18, printed, 0.34, color=BL, label="인쇄된 AUC (Qwen2.5-7B, 표 4)")
ax.bar(x + 0.18, [(a + b) / 2 for a, b in zip(lo_, hi_)], 0.34, color=GY,
       yerr=[[(a + b) / 2 - a for a, b in zip(lo_, hi_)], [b - (a + b) / 2 for a, b in zip(lo_, hi_)]],
       capsize=4, label="조건 식별만 하는 예측기의 AUC\n(Plausible 성공률 6–14% 가정)")
ax.axhline(0.5, color="k", lw=0.6, ls=":")
ax.set_xticks(x)
ax.set_xticklabels(labs)
ax.set_ylim(0.4, 0.9)
ax.set_ylabel("AUC")
ax.set_title("표 4의 AUC는 조건 식별만으로 얻는 범위에 있다")
ax.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_auc_ceiling.png"), dpi=170)
plt.close(fig)
print("saved to", OUT)
