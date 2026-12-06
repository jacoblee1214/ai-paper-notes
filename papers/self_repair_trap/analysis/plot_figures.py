"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json
import math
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


# 1) 통과율과 Wilson 95% 구간, 짝 비교의 최악 겹침 Holm p
W = V["T3_wilson_pass"]
C = {c["label"]: c for c in V["T4_mcnemar_ranges"]}
fig, ax = plt.subplots(figsize=(9, 4.6))
cols = {"Direct": GREY, "ChatAssert": ORANGE, "DCAware": BLUE}
for i, m in enumerate(["Qwen", "GPT-5-mini"]):
    for j, meth in enumerate(["Direct", "ChatAssert", "DCAware"]):
        c = W[f"{meth}/{m}"]
        x = i + (j - 1) * 0.26
        ax.bar(x, c["pct"], 0.22, color=cols[meth], label=meth if i == 0 else None)
        ax.plot([x, x], [c["lo"], c["hi"]], color="black", lw=1)
        ax.text(x, c["hi"] + 1, f"{c['pct']:.1f}", ha="center", fontsize=9)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Qwen3-Coder-30B", "GPT-5-mini"])
ax.set_ylim(0, 100)
ax.set_ylabel("통과율 (%), n=500, Wilson 95%")
q = C["Qwen: ChatAssert 대 Direct"]
ax.set_title("표 1 통과율: 세 방법 모두 쌍 비교가 모든 겹침에서 유의 (Holm, m=26)\n"
             f"가장 약한 비교 ChatAssert 대 Direct: Qwen 최악 겹침 p={q['p_worst']:.1e}")
ax.legend(frameon=False, loc="lower right")
save(fig, "own_pass_wilson")

# 2) Shared KG 차이가 유의해지려면 문항별 짝 차이의 SD 가 얼마 이하여야 하는가
rows = V["T5_shared_kg"]
fig, ax = plt.subplots(figsize=(9.4, 6.0))
labs, vals, cs = [], [], []
for r in rows:
    labs.append(f"{r['table']}: {r['A']} 대 {r['B']} ({r['delta_pp']:+.2f}%p, n={r['n']})")
    vals.append(r["breakeven_sd_d"])
    cs.append(RED if abs(r["delta_pp"]) >= 5 else (ORANGE if abs(r["delta_pp"]) >= 2 else GREY))
y = list(range(len(rows)))[::-1]
ax.barh(y, vals, color=cs)
ax.set_yticks(y)
ax.set_yticklabels(labs, fontsize=8)
for sd, ls in ((0.1, ":"), (0.2, "--"), (0.3, "-.")):
    ax.axvline(sd, color="black", lw=0.8, ls=ls)
    ax.text(sd, len(rows) - 0.2, f"SD {sd}", fontsize=8, ha="center")
ax.set_xlabel("95% 유의에 필요한 '문항별 KG 짝 차이의 표준편차' 상한 (이보다 크면 유의하지 않음)")
ax.set_title("Shared KG 차이의 손익분기 SD: 막대가 짧을수록 문항별 값 없이는 확정 불가")
save(fig, "own_sharedkg_breakeven")

# 3) KG 이득의 분해: 통과 대 강도
D = V["T6_kg_pass_decomposition"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
for ax, m in zip(axs, ["Qwen", "GPT-5-mini"]):
    meths = ["Direct", "ChatAssert", "DCAware"]
    ratios = [D[f"{x}/{m}"]["KG_over_pass"] for x in meths]
    ax.bar(meths, ratios, color=[GREY, ORANGE, BLUE])
    for i, r in enumerate(ratios):
        ax.text(i, r + 0.004, f"{r:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.75, 0.97)
    ax.set_title(f"{m}: KG / 통과율 (근사 문항당 강도)")
    sub = []
    for x in ("ChatAssert", "DCAware"):
        d = D[f"{x}-Direct/{m}"]
        sub.append(f"{x}: ΔKG {d['dKG']:+.1f}, 통과 증가분이 설명하는 몫 {d['pass_share_of_KG_gain']:.2f}")
    ax.set_xlabel("\n".join(sub), fontsize=8)
fig.suptitle("KG 이득은 통과 이득이 거의 전부를 설명하고 ChatAssert만 문항당 강도가 낮다 (분모 500 대 362 근사)", fontsize=10)
save(fig, "own_kg_decomp")

# 4) 그림 4 다시 그리기: 단계별 새 통과 문항 수
F = V["F4_stage_groups"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
for ax, (m, key) in zip(axs, [("Qwen3-Coder-30B", "Qwen"), ("GPT-5-mini", "GPT")]):
    f = F[key]
    kg = f["newly_kg_read"]
    n = f["approx_problems_mutation_valid"]
    se = f["se_pp_if_sd_0.3"]
    xs = ["단계 1", "단계 2-5", "단계 >5"]
    ax.errorbar(range(3), kg, yerr=[1.96 * s for s in se], fmt="s--", color=ORANGE, capsize=4)
    for i in range(3):
        ax.text(i, kg[i] + 1.96 * se[i] + 2, f"약 {n[i]}개", ha="center", fontsize=9)
    ax.set_xticks(range(3))
    ax.set_xticklabels(xs)
    ax.set_title(m)
    ax.set_ylim(10, 110)
axs[0].set_ylabel("새로 통과한 오라클의 KG (%)")
fig.suptitle("논문 그림 4의 단계별 KG 읽은 값과 변이 유효 문항 수 근사 (오차 막대: 문항별 SD 0.3 가정, 95%)", fontsize=10)
save(fig, "own_stage_groups")
print("ok")
