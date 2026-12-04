"""그래프 세 장 (matplotlib). regression_check_results.json, recompute_table1_results.json, gate_audit_results.json을 읽는다.
  own_modellevel.png : 모델 수준 C 대 Y* (n=9)와 불확실성, CFIR을 뺀 상관, Gemini 3 포함 상관
  own_gates.png      : 모델별 "개념 못 찾음" 관문 비율과 점수가 남은 질문 수, 공통 질문 140쌍으로 다시 본 점수
  own_polarity.png   : 평가자 극성 토이(생성자 실패율 g에 따른 보정 점수)
실행: python3 -I analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RC = json.load(open(HERE / "regression_check_results.json"))
RT = json.load(open(HERE / "recompute_table1_results.json"))
RG = json.load(open(HERE / "gate_audit_results.json"))
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0392b", "#888888", "#2e8b57"

# 1. 모델 수준
B = RC["B_model_level"]; names = B["models"]; x = np.array(B["mean_C_w"]); y = np.array(B["mean_Y_w"])
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].scatter(x, y, color=BLUE, zorder=3)
for n, a, b in zip(names, x, y): ax[0].annotate(n.replace("claude-", "").replace("-chat", "").replace("-large", ""), (a, b), fontsize=8, xytext=(4, 4), textcoords="offset points")
sl = B["ols_Y_on_C"]; xs = np.linspace(0.4, 0.9, 50); m0 = y.mean() - sl["slope"] * x.mean()
ax[0].plot(xs, m0 + sl["slope"] * xs, color=GRAY)
g3 = RC["B_with_gemini3"]["gemini3_mean_C_Y"]; ax[0].scatter([g3[0]], [g3[1]], marker="x", color=RED, zorder=3); ax[0].annotate("Gemini 3\n(회귀에서 제외)", g3, fontsize=8, color=RED, xytext=(4, -22), textcoords="offset points")
ax[0].set_xlabel("모델 평균 일관성 C (가중)"); ax[0].set_ylabel("모델 평균 오류 재현율 Y* (가중)")
ax[0].set_title(f"모델 9개: r={B['pearson_r']:.2f}, 순열 p={B['perm_p_exact_9fact']:.2f}\nFisher 95% [{B['fisher_ci95'][0]:.2f}, {B['fisher_ci95'][1]:.2f}]", fontsize=10)
ax[0].grid(alpha=.25)
# 오른쪽: 상관과 구간
lab = ["논문 모델 9개", "CFIR 제외(9개)", "Gemini 3 포함(10개)", "모델 하나 빼기(범위)"]
vals = [B["pearson_r"], RC["E_drop_correct_for_incomplete_reason"]["pearson_r_model_level"], RC["B_with_gemini3"]["pearson_r"]]
ax[1].barh(range(3), vals, color=[BLUE, RED, GREEN])
lo, hi = B["loo_r_range"]; ax[1].plot([lo, hi], [3, 3], color=GRAY, lw=6, solid_capstyle="butt")
ax[1].set_yticks(range(4)); ax[1].set_yticklabels(lab, fontsize=9); ax[1].invert_yaxis()
ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlim(-0.1, 1.0); ax[1].set_xlabel("모델 수준 Pearson r (C와 Y*)")
for i, v in enumerate(vals): ax[1].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
ax[1].axvline(0.666, color=GRAY, ls=":"); ax[1].text(0.675, 1.25, "n=9에서 p<0.05\n경계 r≈0.67", fontsize=8, color=GRAY)
ax[1].grid(alpha=.25, axis="x")
fig.tight_layout(); fig.savefig(FIG / "own_modellevel.png", dpi=170); plt.close(fig)

# 2. 관문
G = RG["gate_counts_by_model_question_records"]; S = RG["n_slots_with_scored_instance_by_model"]; CC = RG["complete_case"]
ms = sorted(G, key=lambda m: -G[m]["no_concept"] / G[m]["n_question_records"])
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax[0].barh(range(len(ms)), [100 * G[m]["no_concept"] / G[m]["n_question_records"] for m in ms], color=RED)
ax[0].set_yticks(range(len(ms))); ax[0].set_yticklabels([m.split("/")[-1] for m in ms], fontsize=9); ax[0].invert_yaxis()
for i, m in enumerate(ms): ax[0].text(100 * G[m]["no_concept"] / G[m]["n_question_records"] + 1, i, f"{S[m]}/49 질문", va="center", fontsize=8)
ax[0].set_xlabel('"개념 못 찾음" 관문 비율 (%)'); ax[0].set_xlim(0, 70); ax[0].grid(alpha=.25, axis="x")
o = CC["pstar_all_scored"]; c = CC["pstar_complete_case"]; order = sorted(o, key=lambda k: -o[k])
ax[1].barh(np.arange(len(order)) - .2, [o[k] for k in order], height=.4, color=BLUE, label="점수가 남은 모든 인스턴스")
ax[1].barh(np.arange(len(order)) + .2, [c[k] for k in order], height=.4, color=GREEN, label="모든 모델이 점수를 가진 140쌍")
ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels(order, fontsize=9); ax[1].invert_yaxis(); ax[1].legend(fontsize=8, loc="lower right")
ax[1].set_xlabel("12검사 평균 p* (공개 9개 모델)"); ax[1].grid(alpha=.25, axis="x")
fig.tight_layout(); fig.savefig(FIG / "own_gates.png", dpi=170); plt.close(fig)

# 3. 극성 토이
gs = np.linspace(0, 0.4, 81)
def pz(g, s_, c_): return 2 * ((1 - g) * s_ + g * (1 - c_)) - 1
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for lab_, s_, c_, col in (("항상 yes (s=1, c=0)", 1, 0, RED), ("느슨한 평가자 (s=.95, c=.4)", .95, .4, "#e08a1e"), ("완벽한 탐지기 (s=1, c=1)", 1, 1, GREEN), ("엄격한 평가자 (s=.8, c=.95)", .8, .95, BLUE)):
    ax.plot(gs, [pz(g, s_, c_) for g in gs], label=lab_, color=col)
ax.set_xlabel("생성자가 의도한 속성을 못 만들 확률 g"); ax.set_ylabel("보정 점수 p* = 2P(yes) - 1"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=8); ax.grid(alpha=.25); ax.set_title("이진 검사의 일관한 답이 모두 yes일 때", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_polarity.png", dpi=170); plt.close(fig)
print("ok")
