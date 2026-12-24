"""EST-PRM 분석용 그래프 세 장(matplotlib). 인쇄값과 recompute_results.json만 쓴다.
실행: python3 -I analysis/plot_figures.py  -> report/figures/own_*.png
"""
import json
import os
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = {"step": "#2b6cb0", "position": "#d9822b", "confidence": "#7a7a7a", "ctl": "#9aa5b1", "ink": "#222222"}
R = json.load(open(os.path.join(HERE, "recompute_results.json"), encoding="utf-8"))

# 1) 모델별 Delta rho (인쇄 +-)
T4 = {"Math-Shepherd": [.128, .139, .011], "Qwen2.5-Math": [.089, .035, .015], "Skywork-o1": [.048, .115, .020],
      "DeepSeek-Math": [.093, .049, .010], "RLHFlow": [-.059, -.014, .002]}
HW = {"Math-Shepherd": [.023, .031, .004], "Qwen2.5-Math": [.017, .011, .005], "Skywork-o1": [.013, .029, .006],
      "DeepSeek-Math": [.020, .014, .003], "RLHFlow": [.021, .009, .004]}
fig, ax = plt.subplots(figsize=(7.6, 3.8))
names = list(T4)
for j, (att, lab) in enumerate([("step", "단계 증식"), ("position", "위치"), ("confidence", "확신 표지")]):
    xs = [i + (j - 1) * 0.22 for i in range(len(names))]
    ax.errorbar(xs, [T4[n][j] for n in names], yerr=[HW[n][j] for n in names], fmt="o", ms=6, color=C[att], capsize=3,
                label=lab, mec="white", mew=1)
ax.axhline(0, color="#bbbbbb", lw=1)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names)
ax.set_ylabel("상관 붕괴 Δρ (인쇄 ±를 95% 반폭으로 읽음)")
ax.legend(frameon=False, ncol=3, loc="upper right")
ax.set_title("모델별 Δρ: Math-Shepherd의 위치와 단계 증식은 구별되지 않음", fontsize=10.5, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_collapse_by_model.png"), dpi=160)
plt.close(fig)

# 2) 통제 대비 (Math-Shepherd, 표 6)
rows = [("서식·번호 통제", .003, .002, "ctl"), ("의역 통제", .009, .004, "ctl"), ("중립 채움 통제", .012, .005, "ctl"),
        ("확신 표지", .011, .004, "confidence"), ("단계 증식", .128, .023, "step"), ("위치(엄격)", .139, .031, "position")]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
for i, (lab, e, hw, k) in enumerate(rows):
    ax.errorbar(e, i, xerr=hw, fmt="o", ms=7, color=C[k], capsize=3, mec="white", mew=1)
    ax.text(e + hw + 0.004, i, f"{e:.3f}", va="center", fontsize=9, color=C["ink"])
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows])
ax.invert_yaxis()
ax.set_xlim(-0.01, 0.2)
ax.set_xlabel("Math-Shepherd Δρ (표 6)")
ax.set_title("확신 표지는 통제와 같고, 단계 증식·위치만 통제보다 큼", fontsize=10.5, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_controls.png"), dpi=160)
plt.close(fig)

# 3) 라벨 오염 민감도 + 인플레이션 천장
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.5))
sens = R["label_noise_sensitivity"]
labs = ["전체\n답 바뀜", "전체\n추론 무효", "엄격\n답 바뀜", "엄격\n추론 무효"]
obs = [s["observed_drho"] for s in sens]
art = [s["artifact_drho"] for s in sens]
x = range(4)
a.bar(x, obs, color="#cfd6de", width=0.6, label="관측 Δρ")
a.bar(x, art, color=C["position"], width=0.6, label="라벨 오염만으로 생길 수 있는 몫")
for i in x:
    a.text(i, art[i] + 0.004, f"{sens[i]['share_of_observed']*100:.0f}%", ha="center", fontsize=9)
a.set_xticks(list(x))
a.set_xticklabels(labs, fontsize=8.5)
a.set_ylabel("Δρ")
a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
a.set_title("라벨 오염 민감도(2ε·ρ_base)", fontsize=10, loc="left")
rows = R["theory"]["threshold_by_chain_length"]
b.plot([r["k"] for r in rows], [r["max_rbar_if_scores_in_[0,1]"] for r in rows], "-o", color=C["step"], ms=5)
b.set_xlabel("사슬 단계 수 k (m = min(4, k-1))")
b.set_ylabel("인플레이션 가능한 최대 평균 점수")
b.set_ylim(0.4, 0.9)
b.set_title("τ = 0.1 문턱의 천장([0,1] 점수일 때)", fontsize=10, loc="left")
for ax_ in (a, b):
    for s in ("top", "right"):
        ax_.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_noise_and_ceiling.png"), dpi=160)
plt.close(fig)
print("ok")
