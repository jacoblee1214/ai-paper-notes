"""우리가 그리는 그래프 3장. recompute_results.json 을 읽는다.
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
O = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, n):
    fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 가장 강한 기준선 대비 EM 차이와 짝 없는 95% 구간(표 4 Test 문항 수)
rows = O["t1_vs_best_baseline_EM"]
fig, ax = plt.subplots(figsize=(7.6, 5.4))
for i, r in enumerate(rows):
    lo, hi = r["unpaired_ci_pts"]
    col = GREEN if r["diff_vs_best"] > 0 else RED
    ax.plot([lo, hi], [i, i], color=GREY, lw=1.6)
    ax.plot(r["diff_vs_best"], i, "o", color=col, ms=6)
ax.axvline(0, color="black", lw=0.7)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f'{r["model"].replace("LLaMA-", "L").replace("Qwen-2.5-7B", "Qwen7B")} {r["dataset"]} (vs {r["best_other"]})' for r in rows], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("SAVeR EM 빼기 가장 강한 기준선 EM (%p), 선은 짝 없는 95% 구간(보수적)")
ax.set_title("표 1의 18칸: 14칸이 앞서지만 18칸 모두 구간이 0을 포함 (우리 계산)", fontsize=10)
save(fig, "own_t1_diff_vs_best")

# 2) 절제: EM은 같고 위반 수만 달라진다 (표 3, 표 8; HotpotQA)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=False)
variants = ["w/o Persona", "w/o k-DPP", "w/o Auditing", "w/o Repair", "SAVeR"]
T3 = {"LLaMA-3.1-8B (표 3)": {"w/o Persona": (43.2, 0.49), "w/o k-DPP": (43.3, 0.64), "w/o Auditing": (43.8, 1.37), "w/o Repair": (44.0, 1.56), "SAVeR": (43.7, 0.37)},
      "Qwen-2.5-7B (표 8)": {"w/o Persona": (43.6, 0.44), "w/o k-DPP": (43.5, 0.56), "w/o Auditing": (44.0, 1.2), "w/o Repair": (44.3, 1.38), "SAVeR": (43.9, 0.32)}}
for ax, (title, d) in zip(axs, T3.items()):
    for v in variants:
        em, av = d[v]
        ax.plot(av, em, "o", color=BLUE if v == "SAVeR" else GREY, ms=8)
        ax.annotate(v, (av, em), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.set_xlabel("Avg Viol (감사자가 센 위반 수, 낮을수록 좋음)")
    ax.set_title(title, fontsize=9)
    ax.set_ylim(42.5, 45.0)
axs[0].set_ylabel("HotpotQA EM")
fig.suptitle("감사·수선을 빼도 EM은 같거나 높고, 위반 수만 늘어난다 (논문 표의 값)", fontsize=10)
save(fig, "own_ablation_em_vs_viol")

# 3) 호출·토큰 예산: 표 6 (LLaMA-3.1-8B, HotpotQA)
c = O["cost_table6"]["LLaMA-3.1-8B"]
fig, ax = plt.subplots(figsize=(6.6, 4.0))
for meth, r in c.items():
    col = BLUE if meth == "SAVER" else GREY
    ax.plot(r["tokens_k"], r["EM_HotpotQA"], "o", color=col, ms=8)
    ax.annotate(f'{meth.replace("SAVER", "SAVeR")} ({r["calls"]}회)', (r["tokens_k"], r["EM_HotpotQA"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
ax.set_xlabel("질의당 평균 토큰 (k)")
ax.set_ylabel("HotpotQA EM")
ax.set_title("같은 토큰 예산 기준선이 없다: 2·4·6·8회 호출 방법이 한 점씩 (논문 표 6, 표 1)", fontsize=9)
save(fig, "own_cost_vs_em")
print("figures ok")
