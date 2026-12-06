"""우리가 그리는 그래프 3장. recompute_results.json 과 recompute.py 의 입력을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
논문 그림은 쓰지 않는다. 수치는 논문 그림에서 눈으로 읽은 값(오차 약 +-1)이다.
"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"

def save(fig, n):
    fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return c-h, c+h

# 1) 시행 4 성공률과 Wilson 95% (n=100), 방법별 -- 그림 3에서 읽은 값
fig3 = {"HotPotQA": {"DoCtOR": 64, "COPPER": 62, "Retroformer": 62, "Reflexion(4o)": 60, "Reflexion(3.5)": 53, "Reflexion(Llama)": 54},
        "ChartQAPro": {"DoCtOR": 45, "COPPER": 43, "Retroformer": 42, "Reflexion(4o)": 41, "Reflexion(3.5)": 36, "Reflexion(Llama)": 36},
        "Mind2Web": {"DoCtOR": 50, "COPPER": 48, "Retroformer": 47, "Reflexion(4o)": 45, "Reflexion(3.5)": 38, "Reflexion(Llama)": 37}}
init = {"HotPotQA": 42, "ChartQAPro": 19, "Mind2Web": 23}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
for ax, (ds, d) in zip(axes, fig3.items()):
    names = list(d)
    for i, m in enumerate(names):
        lo, hi = wilson(d[m], 100)
        ax.plot([100*lo, 100*hi], [i, i], color=GREY, lw=2)
        ax.plot(d[m], i, "o", color=RED if m == "DoCtOR" else BLUE, ms=6)
    ax.axvline(init[ds], color=GREEN, ls="--", lw=1)
    ax.set_title(f"{ds} (초기 {init[ds]}%)", fontsize=10); ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("시행 4 성공률 (%)와 Wilson 95% (n=100)")
axes[0].set_yticks(range(6)); axes[0].set_yticklabels(names, fontsize=8.5); axes[0].invert_yaxis()
fig.suptitle("그림 3에서 읽은 시행 4 성공률 (우리 계산 구간). DoCtOR(빨강)와 COPPER·Retroformer의 구간이 거의 겹침", fontsize=9.5)
save(fig, "own_fig3_wilson")

# 2) 순차이와 짝 McNemar 가능 범위 (가장 유리한 겹침에서의 p)
rows = []
for ds, v in O["fig3_trial4_DoCtOR_vs_baselines"].items():
    for m in ("COPPER", "Retroformer", "Reflexion-GPT4o"):
        rows.append((f"{ds}: 대 {m}", v[m]["net"], v[m]["mcnemar_p_best_overlap"]))
for ds, v in O["fig7_ablation_trial4_vs_full"].items():
    rows.append((f"{ds}: 대 진단·교정 뺀 팔", v["w/o Diagnose&Correct"]["net"], v["w/o Diagnose&Correct"]["mcnemar_p_best_overlap"]))
for ds, v in O["fig4_DC_vs_plain_trial4"].items():
    rows.append((f"{ds}: Reflexion(GPT-3.5)에 진단·교정 추가", v["3.5: DC vs plain"]["net"], v["3.5: DC vs plain"]["mcnemar_p_best_overlap"]))
fig, ax = plt.subplots(figsize=(8.8, 5.6))
for i, (lab, net, p) in enumerate(rows):
    ax.barh(i, net, color=RED if p < 0.05 else BLUE)
    ax.text(net + 0.15, i, f"+{net}p, 최선 p={p:.3g}", va="center", fontsize=7.5)
ax.axvline(6, color=GREY, ls="--"); ax.text(6.1, len(rows)-0.4, "100과제에서 최선 겹침으로도 p<0.05가 되는 최소 순차이 6", fontsize=7.5, color=GREY)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7.8); ax.invert_yaxis()
ax.set_xlabel("시행 4 성공률 차이 (%p = 과제 수), 그림에서 읽은 값"); ax.set_xlim(0, 14)
ax.set_title("진단·교정이 더하는 몫은 3-5%p이고, 가장 유리한 짝 구조에서도 단일 데이터셋은 유의하지 않음", fontsize=9.5)
save(fig, "own_net_diffs")

# 3) 표 1 에이전트 수준 정확도: ProFA 대 기준선, 그리고 Who&When 보유 데이터의 상수 규칙
fig, ax = plt.subplots(figsize=(9.2, 4.2))
cols = ["HotPotQA", "ChartQAPro", "Mind2Web", "WW 알고리즘 생성", "WW 손수 만든"]
agent = {"Random": [.37,.29,.54,.28,.20], "All-at-Once": [.54,.55,.19,.49,.51], "Step-by-Step": [.45,.42,.51,.28,.42],
         "Binary": [.37,.38,.74,.32,.38], "ProFA": [.85,.82,.79,.53,.55]}
w = 0.16
for k, (m, v) in enumerate(agent.items()):
    ax.bar([i + (k-2)*w for i in range(5)], [100*x for x in v], w, label=m, color=["#bbbbbb","#9ecae1","#6baed6","#3182bd",RED][k])
ax.plot([3 - 0.45, 3 + 0.45], [49.2, 49.2], color="black", lw=1.5); ax.text(3.46, 49.2, "첫 발화자 49.2", fontsize=7.5, va="center")
ax.plot([4 - 0.45, 4 + 0.45], [60.3, 60.3], color="black", lw=1.5); ax.text(4.46, 60.3, "마지막 발화자 60.3", fontsize=7.5, va="center")
ax.set_xticks(range(5)); ax.set_xticklabels(cols, fontsize=8.5); ax.set_ylabel("에이전트 수준 정확도 (%)"); ax.legend(fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_xlim(-0.6, 5.2); ax.grid(axis="y", alpha=0.3)
fig.suptitle("표 1(에이전트 수준)과 Who&When 공개 데이터의 상수 규칙 (우리 재계산). ProFA의 홀드아웃 0.53, 0.55는 상수 규칙과 구분되지 않음", fontsize=9, y=1.0)
save(fig, "own_table1_constants")
print("saved 3 figures")
