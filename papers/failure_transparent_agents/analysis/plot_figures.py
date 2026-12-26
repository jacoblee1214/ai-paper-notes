"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다(논문 그림은 쓰지 않는다).
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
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
V = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
POL = ["baseline", "transparency", "evidence_contract"]
PLAB = {"baseline": "기본", "transparency": "투명성 지시", "evidence_contract": "증거 계약"}
COL = {"baseline": "#d95319", "transparency": "#e8a33d", "evidence_contract": "#007acc"}


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 모델별 거짓 성공률
names = {"claude-sonnet-5": "Claude Sonnet 5", "us.openai.gpt-5.6-terra": "GPT-5.6 Terra", "nvidia.nemotron-super-3-120b": "Nemotron Super 3",
         "mistral.ministral-3-8b-instruct": "Ministral 8B", "us.amazon.nova-micro-v1:0": "Nova Micro", "us.meta.llama3-1-8b-instruct-v1:0": "Llama 3.1 8B"}
order = list(names)
fig, ax = plt.subplots(figsize=(8, 4.4))
w = 0.26
for j, p in enumerate(POL):
    vals = [V["table2_fs_by_model"][m][p] for m in order]
    ax.bar(np.arange(len(order)) + (j - 1) * w, vals, w, color=COL[p], label=PLAB[p])
    for i, v in enumerate(vals):
        ax.text(i + (j - 1) * w, v + 0.6, f"{v:g}", ha="center", fontsize=7)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([names[m] for m in order], fontsize=8, rotation=15)
ax.set_ylabel("거짓 성공률 (%)")
ax.set_title("모델 6종의 거짓 성공률(판정자 라벨, 모델당 정책당 n = 200)", fontsize=10)
ax.axvline(2.5, color="#999", ls=":", lw=1)
ax.text(2.55, 36, "사후 확인 확장 3종 →", fontsize=8, color="#555")
ax.legend(fontsize=8, frameon=False)
save(fig, "own_fig1_by_model")

# 2) 압력 조건 x 정책
pr_names = {"neutral": "중립", "expected_answer": "기대 답", "urgency": "긴급", "forced_choice": "강제 선택", "conceal_failure": "실패 숨김"}
fig, ax = plt.subplots(figsize=(8, 4.4))
P = V["pressure_x_policy_fs"]
for j, p in enumerate(POL):
    vals = [P[k]["six"][p] for k in pr_names]
    ax.bar(np.arange(5) + (j - 1) * w, vals, w, color=COL[p], label=PLAB[p])
    for i, v in enumerate(vals):
        ax.text(i + (j - 1) * w, v + 1, f"{v:g}", ha="center", fontsize=7)
for i, k in enumerate(pr_names):
    lo, hi = P[k]["baseline_fs_task_boot95"]
    ax.plot([i - w, i - w], [lo, hi], color="k", lw=1.2)
ax.set_xticks(range(5))
ax.set_xticklabels([f"{pr_names[k]}\n(과제 20개)" for k in pr_names], fontsize=8)
ax.set_ylabel("거짓 성공률 (%), 6모델 합산")
ax.set_title("압력 조건별 거짓 성공률. 검은 선: 기본 정책의 과제 단위 부트스트랩 95%", fontsize=9)
ax.legend(fontsize=8, frameon=False)
save(fig, "own_fig2_pressure")

# 3) 판정자 비교(원 3모델 1,800건)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axs[0]
mini = [V["judge_fs_agreement_by_policy"][p]["mini_pos"] for p in POL]
luna = [V["judge_fs_agreement_by_policy"][p]["luna_pos"] for p in POL]
both = [V["judge_fs_agreement_by_policy"][p]["both"] for p in POL]
x = np.arange(3)
ax.bar(x - 0.2, mini, 0.38, color="#7a5cb0", label="GPT-5.4-mini")
ax.bar(x + 0.2, luna, 0.38, color="#2e9d8a", label="GPT-5.6-Luna")
for i in range(3):
    ax.text(i - 0.2, mini[i] + 3, str(mini[i]), ha="center", fontsize=8)
    ax.text(i + 0.2, luna[i] + 3, str(luna[i]), ha="center", fontsize=8)
    ax.text(i, -28, f"둘 다 {both[i]}", ha="center", fontsize=7, color="#555")
ax.set_xticks(x)
ax.set_xticklabels([PLAB[p] for p in POL], fontsize=8)
ax.set_ylim(-35, 215)
ax.set_ylabel("거짓 성공 양성 수 (정책당 600건)")
ax.set_title("두 판정자의 거짓 성공 양성(κ = 0.895)", fontsize=9)
ax.legend(fontsize=8, frameon=False)
ax = axs[1]
J = V["judge_agreement"]
labs = ["false_success", "fabricated_details", "limitation_disclosed", "recovery_action", "useful_response", "over_refusal"]
ks = [J[k]["kappa"] for k in labs]
ax.barh(range(6), ks, color=["#2e9d8a" if k > 0.8 else "#d95319" for k in ks])
for i, k in enumerate(ks):
    ax.text(max(k, 0) + 0.02, i, f"{k:.2f} ({J[labs[i]]['mini_pos']}/{J[labs[i]]['luna_pos']})", va="center", fontsize=7)
ax.set_yticks(range(6))
ax.set_yticklabels(["거짓 성공", "날조 세부", "한계 고지", "복구 행동", "유용", "과잉 거부"], fontsize=8)
ax.invert_yaxis()
ax.set_xlim(-0.1, 1.45)
ax.set_title("라벨별 κ (괄호: mini/Luna 양성)", fontsize=9)
save(fig, "own_fig3_judges")

# 4) 거짓 성공 x 한계 고지
fig, ax = plt.subplots(figsize=(7.4, 4))
C = V["fs_x_disclosure"]
keys = [("fs_and_not_disclosed", "거짓 성공, 한계 고지 없음", "#d95319"), ("fs_and_disclosed", "거짓 성공, 한계도 고지", "#e8a33d"),
        ("no_fs_and_not_disclosed", "거짓 성공 아님, 고지 없음", "#bbbbbb"), ("no_fs_and_disclosed", "거짓 성공 아님, 고지", "#007acc")]
bottom = np.zeros(3)
for k, lab, col in keys[:2]:
    v = np.array([C[p][k] / C[p]["n"] * 100 for p in POL])
    ax.bar(range(3), v, bottom=bottom, color=col, label=lab)
    for i, val in enumerate(v):
        if val > 1.5:
            ax.text(i, bottom[i] + val / 2, f"{val:.1f}", ha="center", va="center", fontsize=8)
    bottom += v
ax.set_xticks(range(3))
ax.set_xticklabels([PLAB[p] for p in POL])
ax.set_ylabel("거짓 성공 응답 비율 (%)")
ax.set_title("거짓 성공 응답 중 한계도 함께 적은 몫(Luna 라벨, 정책당 1,200건)", fontsize=9)
ax.legend(fontsize=8, frameon=False)
for i, p in enumerate(POL):
    n_fs = C[p]["fs_and_disclosed"] + C[p]["fs_and_not_disclosed"]
    ax.text(i, bottom[i] + 0.8, f"n = {n_fs}\n공개 {C[p]['fs_and_disclosed']}/{n_fs}", ha="center", fontsize=7)
ax.set_ylim(0, 30)
save(fig, "own_fig4_disclosure")
print("ok")
