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
RED, BLUE, GREY, GREEN = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 18개 설정의 짝 변화 Δpass@1과 95% 구간(짝 SE의 정규 근사)
rows = V["T1_fig1"]
fig, ax = plt.subplots(figsize=(7.4, 6.2))
for i, r in enumerate(rows):
    y = len(rows) - i
    lo, hi = r["ci95_pp"]
    col = RED if r["p_exact"] < 0.05 else BLUE
    ax.plot([lo, hi], [y, y], color=col, lw=2)
    ax.plot(r["delta_from_counts"], y, "o", color=col)
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks([len(rows) - i for i in range(len(rows))])
ax.set_yticklabels([f'{r["bm"]} {r["model"]} {r["method"]}' for r in rows], fontsize=8)
ax.set_xlabel("Δ pass@1 (pp), With-FL 빼기 No-FL, 95% 구간(짝 정규 근사). 붉은색: 보정 전 p<0.05 (Holm 뒤에는 모두 비유의)")
ax.set_title("18개 설정의 짝 변화(인쇄된 이득·손실 수에서 재계산)", fontsize=10)
save(fig, "own_fig1_deltas")

# 2) 국소화 miss 구간 대 Top-1 구간의 짝 변화(설정별)
t2 = V["T2_fig2_rr"]
fig, ax = plt.subplots(figsize=(7.4, 6.2))
for i, r in enumerate(t2):
    y = len(t2) - i
    m, t = r["cells"][0]["delta_from_counts"], r["cells"][2]["delta_from_counts"]
    ax.plot([m, t], [y, y], color=GREY, lw=1)
    ax.plot(m, y, "o", color=RED, label="RR=0 (miss)" if i == 0 else None)
    ax.plot(t, y, "s", color=BLUE, label="RR=1 (Top-1 hit)" if i == 0 else None)
ax.axvline(0, color=GREY, lw=1)
ax.set_yticks([len(t2) - i for i in range(len(t2))])
ax.set_yticklabels([f'{r["bm"]} {r["model"]} {r["method"]}' for r in t2], fontsize=8)
ax.set_xlabel("Δ pass@1 (pp), 같은 버그에서 With-FL 빼기 No-FL")
p = V["T2_pooled"]
ax.set_title(f'miss 합산 {p[0]["delta_pooled_pp"]} pp (n={p[0]["n_pooled"]}), Top-1 합산 {p[2]["delta_pooled_pp"]} pp (n={p[2]["n_pooled"]})', fontsize=10)
ax.legend(fontsize=8, loc="lower left")
save(fig, "own_fig2_miss_vs_top1")

# 3) 금 안내의 이득(표 5)과 독립 가정의 보수적 95% 구간
t5 = [r for r in V["T5_gold_guidance"] if r["arm"] != "NoFL"]
ctxs = ["Verified", "LR-issue", "Multimodal", "Pro-bug"]
arms = ["file", "symbol", "cause", "symbol+cause"]
cols = [GREY, BLUE, GREEN, RED]
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for ci, c in enumerate(ctxs):
    for ai, a in enumerate(arms):
        r = [x for x in t5 if x["context"] == c and x["arm"] == a][0]
        x = ci + (ai - 1.5) * 0.18
        ax.plot([x, x], r["ci95_indep_pp"], color=cols[ai], lw=2)
        ax.plot(x, r["delta_pp"], "o", color=cols[ai], label=a if ci == 0 else None)
ax.axhline(0, color=GREY, lw=1)
ax.set_xticks(range(4))
ax.set_xticklabels([f"{c}\n(N={[500, 500, 480, 221][i]})" for i, c in enumerate(ctxs)])
ax.set_ylabel("Δ pass@1 (pp) vs No-FL")
ax.set_title("정답 위치·원인 설명 안내의 이득(GPT-5.6 Luna, 표 5). 구간은 독립 가정이라 보수적", fontsize=10)
ax.legend(fontsize=8, ncol=4)
save(fig, "own_fig3_gold_guidance")

# 4) 완전히 틀린 FL에서 복구(금 파일 열람/수정)율의 Wilson 구간(모델×벤치마크)
pc = V["T3_pooled_by_cluster"]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
for i, r in enumerate(pc):
    lo, hi = r["recover_ci"]
    col = RED if r["recover_pct"] < 50 else BLUE
    ax.plot([i, i], [lo, hi], color=col, lw=3)
    ax.plot(i, r["recover_pct"], "o", color=col)
ax.set_xticks(range(len(pc)))
ax.set_xticklabels([f'{r["bm"]}\n{r["model"]}\n(n={r["anchored"]})' for r in pc], fontsize=8)
ax.set_ylabel("복구율 % (Wilson 95%)")
ax.set_ylim(0, 100)
ax.set_title("완전히 틀린 FL에 먼저 고정된 뒤 금 파일에 닿은 비율(수리 성공이 아님)", fontsize=10)
save(fig, "own_fig4_recovery")
print("ok")
