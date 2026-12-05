"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다.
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


# 1) Lite 300문항 짝지은 비교: Agentless(논문 v2) - 상대, 부트스트랩 95% 구간, Holm(31개) 기준 색
rows = [r for r in V["paired"] if not r["name"].startswith("RAG")]
rows.sort(key=lambda r: r["lite"]["diff_pp"])
fig, ax = plt.subplots(figsize=(8.5, 7.2))
for i, r in enumerate(rows):
    L = r["lite"]
    q = L["p_holm_all_rivals"]
    col = GREEN if (q < 0.05 and L["diff_pp"] > 0) else (RED if (q < 0.05 and L["diff_pp"] < 0) else GREY)
    lo, hi = L["boot95_pp"]
    ax.plot([lo, hi], [i, i], color=col, lw=2)
    ax.plot(L["diff_pp"], i, "o", color=col)
    tag = "gpt-4o " if r["family"] == "gpt4o" else ""
    ax.text(max(hi, L["diff_pp"]) + 1.2, i, f"p_Holm={q:.2f}" if q >= 0.01 else "p_Holm<0.01", va="center", fontsize=7, color=col)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([("[gpt-4o] " if r["family"] == "gpt4o" else "") + r["name"] for r in rows], fontsize=7.5)
ax.set_xlabel("해결 문항 수 차이 (Agentless 96개 - 상대, %p), 같은 300문항 짝지은 부트스트랩 95% 구간")
ax.set_title("SWE-bench Lite: Agentless(논문 v2)와 공개 제출 27개의 짝지은 비교 (RAG 제외)")
ax.set_xlim(-16, 22)
save(fig, "own_lite_paired")

# 2) 절제: 표 3·4의 해결 수와 Wilson 구간, 불일치 임계
fig, ax = plt.subplots(figsize=(8.5, 4.6))
labels = ["다수결만", "+회귀 테스트", "+재현 테스트\n(최종)", "Greedy 위치\n(40 표본)", "다중 표본\n병합(40)", "다중 표본\n4x10(최종)", "40개 중 하나라도\n맞는 문항(상한)"]
ks = [77, 81, 96, 88, 85, 96, 126]
cols = [BLUE, BLUE, BLUE, ORANGE, ORANGE, ORANGE, GREY]
W = V["ablation_wilson"]
for i, (lab, k, c) in enumerate(zip(labels, ks, cols)):
    lo, hi = W.get(str(k), V["sampling_curve"]["wilson95_oracle"])
    ax.bar(i, k, color=c, alpha=0.85)
    ax.errorbar(i, k, yerr=[[k - 3 * lo], [3 * hi - k]], color="black", capsize=4)
    ax.text(i, 3 * hi + 3, f"{k}", ha="center", fontsize=9)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("해결 문항 수 (300문항), Wilson 95%")
ax.set_ylim(0, 160)
ax.set_title("표 3·4 절제: 구간이 겹치고 짝지은 차이는 문항별 자료 없이 못 잰다")
save(fig, "own_ablation")

# 3) Lite-S: 범주별 평균 해결률과 시스템별 제외군 대 잔존군
cr = V["classification"]["category_rates"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
names = ["not_enough_info\n(30)", "misleading\n(15)", "exact_patch\n(13)", "Lite-S 잔존\n(249)"]
keys = ["description_not_enough_info", "solution_misleading", "solution_exact_patch", "kept_249"]
ax = axs[0]
ax.bar(range(4), [cr[k]["mean_rate_pct"] for k in keys], color=[RED, ORANGE, GREEN, BLUE], alpha=0.85)
for i, k in enumerate(keys):
    ax.text(i, cr[k]["mean_rate_pct"] + 2, f"{cr[k]['mean_rate_pct']:.1f}%", ha="center", fontsize=9)
ax.set_xticks(range(4))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("범주별 평균 해결률 (%), 28개 시스템 평균(RAG 제외)")
ax.set_title("제외된 51문항은 쉬운 쪽과 풀 수 없는 쪽 양끝")
ax = axs[1]
rv = [r for r in V["removed_vs_kept"] if r["name"] != "RAG gpt-3.5"]
ax.scatter([r["kept_pct"] for r in rv], [r["removed_pct"] for r in rv], color=BLUE, s=22)
a = [r for r in rv if r["name"].startswith("Agentless")][0]
ax.scatter([a["kept_pct"]], [a["removed_pct"]], color=RED, s=60, label="Agentless")
ax.plot([0, 50], [0, 50], color="black", lw=0.8)
ax.set_xlabel("남은 249문항 해결률 (%)")
ax.set_ylabel("제외된 51문항 해결률 (%)")
ax.set_title("시스템별(31개): 21개가 제외군에서 더 낮음")
ax.legend()
save(fig, "own_lite_s")

# 4) 비용: 표 1의 문항당 비용 대 해결률
cr = V["cost"]["rows"]
fig, ax = plt.subplots(figsize=(8, 4.8))
for r in cr:
    isA = r["name"].startswith("Agentless")
    ax.scatter(r["cost"], r["pct"], color=RED if isA else BLUE, s=70 if isA else 36)
    dy = -1.1 if r["name"] == "SWE-agent gpt-4" else 0.3
    ax.text(r["cost"] * 1.07, r["pct"] + dy, r["name"].replace(" (논문 v2, 1.5)", " v1.5"), fontsize=6.5)
v10 = V["cost"]["v10"]
ax.scatter(v10["cost"], v10["pct"], color=ORANGE, s=60)
ax.text(v10["cost"] * 1.07, v10["pct"] - 1.2, "Agentless v1.0 (논문 v1)", fontsize=6.5)
ax.set_xscale("log")
ax.set_xlabel("문항당 비용 (달러, 로그 눈금)")
ax.set_ylabel("Lite 해결률 (%)")
ax.set_title("표 1의 비용이 보고된 13행: Agentless는 가장 싼 쪽이 아니다")
save(fig, "own_cost")
print("done")
