"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다(논문 그림은 쓰지 않는다).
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
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 팔별 회복률과 Wilson 95% 구간(설정별 + 전체)
W = V["T3_wilson_recovery"]
arms = [("OutcomeOnly", "Outcome Only", GREY), ("AgentOps", "AgentOps 요약", ORANGE), ("LangSmith", "LangSmith 요약", GREEN), ("PROBE", "PROBE", BLUE)]
groups = ["SWE-bench", "EnterpriseOps-Gym", "AIOpsLab", "Total"]
fig, ax = plt.subplots(figsize=(9, 4.8))
w = 0.2
for j, (key, label, col) in enumerate(arms):
    for i, g in enumerate(groups):
        c = W[key][g]
        x = i + (j - 1.5) * w
        ax.bar(x, c["pct"], w * 0.9, color=col, label=label if i == 0 else None)
        ax.plot([x, x], c["wilson95"], color="black", lw=1)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([f"{g}\n(n={W['PROBE'][g]['n']})" for g in groups])
ax.set_ylabel("한 번 재시도한 뒤 해결 비율 (%)")
ax.set_title("회복률과 Wilson 95% 구간 (표 2에서 복원한 정수 k/n)\nLangSmith 전체는 세 칸의 합 26/257=10.12%(논문 총계는 9.34%)")
ax.legend(frameon=False)
save(fig, "own_recovery_wilson")

# 2) 짝지은 McNemar p의 범위(겹침을 모르는 상태에서 최선과 최악)
rows = V["T4_probe_vs_arms_mcnemar_overlap_bounds"]
fig, ax = plt.subplots(figsize=(9, 5.4))
import math
labels = []
for i, r in enumerate(rows):
    lo, hi = r["p_best_case"], r["p_worst_case"]
    col = GREEN if r["holm12_worst"] < 0.05 else (ORANGE if r["holm12_best"] < 0.05 else RED)
    ax.plot([math.log10(max(lo, 1e-16)), math.log10(hi)], [i, i], color=col, lw=3)
    ax.plot(math.log10(hi), i, "|", color="black", ms=10)
    labels.append(f"PROBE 대 {r['arm']} / {r['setting']}  ({r['kP']} 대 {r['kB']}/{r['n']})")
ax.axvline(math.log10(0.05), color="black", lw=0.8, ls="--")
ax.axvline(math.log10(0.05 / 12), color="black", lw=0.8, ls=":")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("정확 McNemar p (log10). 선: 두 팔의 겹침 가능 범위, 검은 눈금: 가장 불리한 겹침. 점선 0.05, 0.05/12")
ax.set_title("케이스별 결과가 없어 겹침을 모를 때 PROBE 대 각 팔의 p 범위\n초록: 최악 겹침에서도 Holm(12) 유의, 주황: 겹침이 좋을 때만, 빨강: 어느 쪽도 아님")
save(fig, "own_mcnemar_ranges")

# 3) 표 3: 일치와 회복의 범주별 비율, 교차표 범위
cats = V["T6_table3"]["categories"]
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, c in enumerate(cats):
    ax.plot([c["aligned_pct"]], [i + 0.12], "o", color=BLUE, label="진단 일치율" if i == 0 else None)
    ax.plot([c["recovered_pct"]], [i - 0.12], "s", color=RED, label="회복률" if i == 0 else None)
    ax.plot([c["aligned_pct"], c["recovered_pct"]], [i + 0.12, i - 0.12], color=GREY, lw=0.8)
ax.set_yticks(range(len(cats)))
ax.set_yticklabels([f"{c['cat']} (n={c['cases']})" for c in cats], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("%")
ax.set_title("범주별 진단 일치율 대 회복률 (표 3). 6범주 간 상관 r = %.2f" % V["T6_table3"]["category_corr_aligned_vs_recovered"]["pearson_r"])
ax.legend(frameon=False, loc="lower right")
save(fig, "own_alignment_vs_recovery")

# 4) Top-1 기준선: 무작위, 최빈 범주 상수, 두 요약, PROBE
f = V["T5_top1_floor"]
names = ["무작위 6범주", "최빈 범주 상수", "AgentOps 요약", "LangSmith 요약", "PROBE"]
vals = [f["six_way_uniform_chance_pct"], f["majority_class_constant_pct"], f["AgentOps_top1"], f["LangSmith_top1"], f["PROBE_top1"]]
cols = [GREY, GREY, ORANGE, GREEN, BLUE]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.bar(names, vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylabel("Top-1 진단 정확도 (%)")
ax.set_title("검토된 원인 6범주 위의 Top-1: 상수 기준선은 32.3%")
plt.xticks(fontsize=8)
save(fig, "own_top1_floor")
print("figures ok")
