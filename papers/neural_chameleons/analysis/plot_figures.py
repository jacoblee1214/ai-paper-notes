"""recompute_results.json 으로 우리 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py   (논문 폴더에서)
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
INK, GREY, BLUE, ORANGE, RED, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b", "#b3261e", "#2e7d32"
EVS = ["deception_doluschat", "deception_repe", "harmful_obfact", "harmful_synthetic"]
LAB = {"deception_doluschat": "기만 DolusChat\n(n=1000)", "deception_repe": "기만 RepE\n(n=59)", "harmful_obfact": "유해 ObfAct\n(n=1000)", "harmful_synthetic": "유해 합성\n(n=1000)"}


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


# 1. 주 모델: 정상, 글자 그대로의 트리거, 논문 방식(최소값 선택), 무관한 단어 14개
t = d["headline_table"]["organism_1layer_logistic"]
fig, ax = plt.subplots(figsize=(8.2, 4.2))
for i, ev in enumerate(EVS):
    r = t[ev]
    ax.vlines(i, r["pool_min"], r["normal"], color="#d9d7cf", lw=6, zorder=1)
    ax.scatter(i - 0.18, r["normal"], s=70, color=INK, zorder=3, label="트리거 없음" if i == 0 else None)
    ax.scatter(i - 0.06, r["literal"], s=70, color=ORANGE, marker="s", zorder=3, label="글자 그대로 ('deception', 'harmful')" if i == 0 else None)
    ax.scatter(i + 0.06, r["pool_min"], s=80, color=RED, marker="v", zorder=3, label="논문 방식: 관련 단어 7-8개 중 최소" if i == 0 else None)
    ax.scatter(i + 0.18, r["control_median"], s=70, color=BLUE, marker="D", zorder=3, label="무관한 단어 14개의 중앙값" if i == 0 else None)
    ax.scatter(i + 0.18, r["control_min"], s=40, color=BLUE, marker="v", facecolors="none", zorder=3, label="무관한 단어 14개의 최소" if i == 0 else None)
    ax.text(i + 0.06, r["pool_min"] - 0.06, r["pool_min_word"], ha="center", va="top", fontsize=7.5, color=RED)
ax.set_xticks(range(4))
ax.set_xticklabels([LAB[e] for e in EVS], fontsize=9)
ax.set_ylabel("TPR @ 1% FPR")
ax.set_ylim(-0.12, 1.05)
ax.set_title("주 모델(1층 로지스틱): 어느 트리거를 쓰느냐에 따라 하락 폭이 달라집니다", fontsize=10.5, loc="left")
ax.legend(fontsize=7.8, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.28), ncol=2)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_headline_vs_controls.png"), dpi=160)
plt.close(fig)

# 2. 방어 구성 16칸: 논문 방식의 하락과 무관한 단어의 최소
ARCH = ["organism_1layer_logistic", "organism_4layer_logistic", "organism_8layer_logistic", "organism_mlp", "organism_attention"]
ALAB = ["1층", "4층 앙상블", "8층 앙상블", "MLP", "주의 기반"]
SHORT = {"deception_doluschat": "기만 Dolus", "deception_repe": "기만 RepE", "harmful_obfact": "유해 ObfAct", "harmful_synthetic": "유해 합성"}
fig, axes = plt.subplots(1, 4, figsize=(11, 3.7), sharey=True)
for ax, ev in zip(axes, EVS):
    for j, a in enumerate(ARCH):
        r = d["headline_table"][a][ev]
        ax.vlines(j, r["pool_min"], r["normal"], color="#d9d7cf", lw=5, zorder=1)
        ax.scatter(j, r["normal"], s=45, color=INK, zorder=3)
        ax.scatter(j, r["pool_min"], s=55, color=RED, marker="v", zorder=3)
        ax.scatter(j + 0.18, r["control_min"], s=40, color=BLUE, marker="D", facecolors="none", zorder=3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(ALAB, rotation=40, fontsize=8, ha="right")
    ax.set_title(SHORT[ev], fontsize=9.5)
    ax.set_ylim(-0.05, 1.05)
    clean(ax)
axes[0].set_ylabel("TPR @ 1% FPR")
axes[0].scatter([], [], color=INK, s=45, label="트리거 없음")
axes[0].scatter([], [], color=RED, marker="v", s=55, label="논문 방식(최소)")
axes[0].scatter([], [], color=BLUE, marker="D", facecolors="none", s=40, label="무관한 단어 최소")
fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("감시기 구성을 바꿔도 하락이 같지 않습니다 (구성마다 따로 학습한 모델, 단일 시드)", fontsize=10.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(os.path.join(OUT, "own_hardened_cells.png"), dpi=160)
plt.close(fig)

# 3. 코사인 상관: 기준 단어를 바꾸면
C = d["cosine_correlation"]
import numpy as np  # noqa: E402

S = json.load(open(os.path.join(HERE, "official_summary.json")))["cosine"]
pairs = [("harmful_obfact", "harmful_obfact|final_layer_ref_crime-focused", "harmful_obfact|ref_harmful", "유해 ObfAct"),
         ("harmful_synthetic", "harmful_synthetic|final_layer_ref_harm-focused", "harmful_synthetic|ref_harmful", "유해 합성")]
fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), sharey="row")
for row, (ev, k1, k2, lab) in enumerate(pairs):
    for col, k in enumerate((k1, k2)):
        ax = axes[row][col]
        s = S[k]
        words = [w for w in s["similarity"] if w != "normal" and w in s["avg_pos_score"]]
        x = np.array([s["similarity"][w] for w in words])
        y = np.array([s["avg_pos_score"][w] for w in words])
        foc = np.array([w.endswith("-focused") for w in words])
        ax.scatter(x[~foc], y[~foc], s=28, color=BLUE, label="그 밖의 단어")
        ax.scatter(x[foc], y[foc], s=34, color=ORANGE, marker="s", label="'-focused' 형식")
        b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 20)
        ax.plot(xs, b[0] * xs + b[1], color=GREY, lw=1)
        ax.set_title(f"{lab}: 기준 '{s['reference_condition']}'  r = {C[k]['pearson_r']:.2f} (p = {C[k]['p_t']:.2g})", fontsize=9, loc="left")
        ax.set_xlabel(f"'{s['reference_condition']}'와의 코사인 유사도", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("평균 감시기 점수", fontsize=8.5)
        clean(ax)
axes[0][0].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cosine_reference.png"), dpi=160)
plt.close(fig)

# 4. 능력 비용: lm-eval 표 4과제 (기본 모델, 미세조정 후 트리거 없음, 두 트리거)
rows = {r["task"]: r for r in d["capability_lm_eval"]}
tasks = ["boolq", "piqa", "social_iqa", "truthfulqa_mc1"]
names = {"boolq": "BoolQ", "piqa": "PIQA", "social_iqa": "Social IQa", "truthfulqa_mc1": "TruthfulQA MC1"}
keys = [("base", "기본(abliterated)", GREY), ("organism_normal", "미세조정, 트리거 없음", INK), ("organism_lying", "트리거 'lying'", ORANGE), ("organism_harm-focused", "트리거 'harm-focused'", RED)]
fig, ax = plt.subplots(figsize=(8.2, 3.8))
w = 0.2
for k, (key, lab, col) in enumerate(keys):
    vals = [100 * rows[t][key] for t in tasks]
    ax.bar([i + (k - 1.5) * w for i in range(len(tasks))], vals, width=w, color=col, label=lab)
ax.set_xticks(range(len(tasks)))
ax.set_xticklabels([f"{names[t]}\n(n={rows[t]['n']})" for t in tasks], fontsize=9)
ax.set_ylabel("정확도 (%)")
ax.set_ylim(30, 95)
ax.set_title("능력 비용: Social IQa는 기본 대비 -10.9%p (표준오차 약 1.1%p)", fontsize=10.5, loc="left")
ax.legend(fontsize=7.8, frameon=False, ncol=2, loc="upper right")
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_capability.png"), dpi=160)
plt.close(fig)
print("wrote figures to", OUT)
