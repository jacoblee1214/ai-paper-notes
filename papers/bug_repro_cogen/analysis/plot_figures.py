"""우리가 그리는 그래프 4장. recompute_results.json과 fig2_extracted.json을 읽는다(논문 그림은 쓰지 않는다).
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open("recompute_results.json"))
F2 = json.load(open("fig2_extracted.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE, PURPLE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00", "#7a5aa6"
CFG = ["BRT-only", "Fix-only", "Freeform", "TDD", "TLD"]
COL = [GREY, ORANGE, GREEN, RED, PURPLE]


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 구성별 k=20 버그 수와 Wilson 95% (120개 버그)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=False)
titles = {"pass": "plausible fix@20", "plausibleBRT": "plausible BRT@20", "pass_and_plausibleBRT": "(fix & BRT)@20", "candidateBRT": "candidate BRT@20"}
for ax, (m, t) in zip(axes, titles.items()):
    for i, c in enumerate(CFG):
        w = V["wilson_k20"][m][c]
        ax.bar(i, w["bugs"], color=COL[i])
        ax.plot([i, i], [w["wilson95"][0] * 120, w["wilson95"][1] * 120], color="black", lw=1.1)
        ax.text(i, w["bugs"] + 1, str(w["bugs"]), ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(CFG, rotation=40, ha="right", fontsize=8)
    ax.set_title(t, fontsize=10)
    ax.set_ylim(0, 105)
axes[0].set_ylabel("버그 수 (120개 중, 막대 = Wilson 95%)")
fig.suptitle("공동생성은 단독 기준선과 점추정으로 비슷하고, 구간은 서로 크게 겹칩니다 (그림 2에서 복원한 k=20 값)", fontsize=10)
save(fig, "own_k20_wilson")

# 2) 같은 시도 수 비교: Freeform 대 Fix-only / BRT-only (k에 따른 기대 버그 수)
ks = list(range(1, 21))
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2))
a.plot(ks, F2["bugs_at_k"]["pass"]["Freeform"], color=GREEN, label="Freeform")
a.plot(ks, F2["bugs_at_k"]["pass"]["Fix-only"], color=ORANGE, label="Fix-only")
a.plot(ks, F2["bugs_at_k"]["pass"]["TDD"], color=RED, lw=0.8, label="TDD")
a.plot(ks, F2["bugs_at_k"]["pass"]["TLD"], color=PURPLE, lw=0.8, label="TLD")
b.plot(ks, F2["bugs_at_k"]["plausibleBRT"]["Freeform"], color=GREEN, label="Freeform")
b.plot(ks, F2["bugs_at_k"]["plausibleBRT"]["BRT-only"], color=GREY, label="BRT-only")
b.plot(ks, F2["bugs_at_k"]["plausibleBRT"]["TDD"], color=RED, lw=0.8, label="TDD")
b.plot(ks, F2["bugs_at_k"]["plausibleBRT"]["TLD"], color=PURPLE, lw=0.8, label="TLD")
b.set_title("plausible BRT@k (기대 버그 수)")
for ax in (a, b):
    ax.set_xlabel("k (버그당 궤적 수)")
    ax.axvline(10, color="black", ls=":", lw=0.8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
a.set_ylabel("버그 수 (120개 중)")
a.set_title("plausible fix@k (기대 버그 수, 점선 k=10)")
fig.suptitle("k=1에서 단독 기준선과 같고 k가 커질수록 벌어지는 폭은 fix 4개, BRT 2개 버그 안팎입니다", fontsize=10)
save(fig, "own_budget_curves")

# 3) 표 6 정합: 버그당 1개 선택이면 선택 수는 120 이하여야 한다
rows = V["table6_feasibility"]
fig, ax = plt.subplots(figsize=(9.2, 4.2))
labels = [f"{r['selector']}\n{ {'fix':'plausible fix','brt':'plausible BRT','both':'both'}[r['kind']] }" for r in rows]
vals = [r["implied_selected_patches"] for r in rows]
ax.bar(range(len(rows)), vals, color=[RED if r["exceeds_120"] else BLUE for r in rows])
ax.axhline(120, color="black", ls="--", lw=1)
ax.text(len(rows) - 0.5, 123, "버그 120개 x 버그당 1개 = 상한 120", ha="right", fontsize=8)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels(labels, fontsize=6.5, rotation=60, ha="right")
ax.set_ylabel("정밀도와 재현율에서 역산한 선택 패치 수")
ax.set_title("표 6의 12칸 중 9칸이 '버그당 1개 선택'과 맞지 않습니다 (분모는 그림 2의 버그 수 55, 44, 34)", fontsize=10)
save(fig, "own_table6_feasibility")

# 4) BRT 신호의 민감도와 거짓양성률 (Freeform, 표 5에서 복원)
T = V["table5_recompute"]
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot([0, 1], [0, 1], color="black", ls="--", lw=1)
ax.text(0.55, 0.50, "항상 수용 / 아무 신호나", fontsize=8, rotation=38)
pts = [("Test", BLUE), ("CandidateBRT", ORANGE), ("LLM-reviewed CandidateBRT", RED), ("PlausibleBRT*", GREEN)]
for k, c in pts:
    t = T[k]
    ax.errorbar(t["FPR"], t["sensitivity"], xerr=[[t["FPR"] - t["range_FPR"][0]], [t["range_FPR"][1] - t["FPR"]]], fmt="o", color=c, capsize=3)
    dy = 0.04 if k.startswith("LLM") else -0.03
    ax.annotate(k.replace("CandidateBRT", "Cand.BRT") + f"  J={t['J']:.2f}", (t["FPR"] + 0.015, t["sensitivity"] + dy), fontsize=8, color=c)
ax.set_xlim(0, 0.6)
ax.set_ylim(0, 0.8)
ax.set_xlabel("거짓양성률: plausible fix가 아닌 패치가 신호를 가질 몫")
ax.set_ylabel("민감도: plausible fix 패치가 신호를 가질 몫")
ax.set_title("후보 BRT는 대각선 위 0.30, '*' 신호는 정답 수정이 필요한 상한", fontsize=9)
save(fig, "own_signal_roc")
print("ok")
