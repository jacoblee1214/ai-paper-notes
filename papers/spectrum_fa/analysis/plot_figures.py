"""우리가 그리는 그래프 4장. recompute_famas_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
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
O = json.load(open("recompute_famas_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# 1) 재실행 20회 중 통과 횟수
S = O["data_summary"]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
labs = ["손수 만든 58건", "알고리즘 생성 117건", "합계 175건"]
z = [S["hand_crafted"]["tasks_zero_success_replays"], S["algorithm_generated"]["tasks_zero_success_replays"]]
z.append(sum(z)); n = [58, 117, 175]
ax.barh(labs, [100 * a / b for a, b in zip(z, n)], color=RED, label="재실행 20회 중 통과 0회")
ax.barh(labs, [100 * (b - a) / b for a, b in zip(z, n)], left=[100 * a / b for a, b in zip(z, n)], color=BLUE, label="통과 1회 이상")
for i, (a, b) in enumerate(zip(z, n)): ax.text(2, i, f"{a}/{b} = {100*a/b:.1f}%", va="center", color="white", fontsize=9)
ax.set_xlabel("과제 비율 (%)"); ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.invert_yaxis()
save(fig, "own_zero_success")

# 2,3) 단순 기준선 대비 (행동 수준, 에이전트 수준): 점과 Wilson 구간(Famas) 대 기준선 점
T = O["tests"]
def panel(level, names, fname, title):
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), sharex=False)
    for ax, b, lab in zip(axs, ["hand", "algo"], ["손수 만든 58건", "알고리즘 생성 117건"]):
        rows = [r for r in T if r["bench"].startswith(b) and r["level"] == level and r["vs"] in names]
        f = rows[0]
        ys = list(range(len(rows) + 1))
        lo, hi = wilson(f["famas"], f["n"])
        ax.plot([lo, hi], [0, 0], color=BLUE, lw=3); ax.plot(f["famas_pct"], 0, "o", color=BLUE)
        for i, r in enumerate(rows, start=1):
            col = GREEN if r["p_holm"] < 0.05 and r["diff_pp"] > 0 else (RED if r["p_holm"] < 0.05 else GREY)
            ax.plot(r["base_pct"], i, "s", color=GREY); ax.text(r["base_pct"] + 1.2, i, f"{r['base_pct']:.1f} (Holm p={r['p_holm']:.3f})", va="center", fontsize=7, color=col)
        ax.axvline(f["famas_pct"], color=BLUE, ls="--", lw=0.8)
        ax.set_yticks(ys); ax.set_yticklabels(["Famas (Wilson 95%)"] + [r["vs"] for r in rows], fontsize=8); ax.invert_yaxis()
        ax.set_xlim(0, 100 if level == "agent" else 80); ax.set_title(lab, fontsize=9); ax.set_xlabel("정확도 (%)")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); save(fig, fname)
panel("action", ["rand_uniform", "most_freq_in_orig", "coverage_only", "first", "last", "Ochiai(plain)"], "own_action_baselines", "행동(튜플) 수준: Famas 대 단순 기준선 (공개 저장소 175과제, 우리 재계산)")
panel("agent", ["rand_agent", "first_speaker", "last_speaker", "most_freq_speaker", "coverage_top_agent", "Ochiai(plain)"], "own_agent_baselines", "에이전트 수준: Famas 대 단순 기준선 (공개 저장소 175과제, 우리 재계산)")

# 4) 표 2 재현: 손수 만든 58건은 12셀 정확히 일치, 알고리즘 생성은 불일치. 오른쪽: 재실행 수 k
V = O["variants"]; P = O["paper_table2_counts"]
paper_hand = {"Famas": (36, 24), "Famas-Ochiai": (36, 15), "Famas-Tarantula": (5, 4), "Famas-Jaccard": (34, 13), "Famas-Dstar2": (35, 14), "Famas-Kulczynski2": (36, 14)}
paper_alg = {"Famas": (70, 30), "Famas-Ochiai": (64, 25), "Famas-Tarantula": (0, 0), "Famas-Jaccard": (64, 25), "Famas-Dstar2": (63, 24), "Famas-Kulczynski2": (64, 25)}
fig, axs = plt.subplots(1, 3, figsize=(12.2, 3.8))
names = list(paper_hand)
for ax, key, pap, lab in ((axs[0], "hand_crafted", paper_hand, "손수 만든 58건: 행동 수준 맞힌 수"), (axs[1], "algorithm_generated", paper_alg, "알고리즘 생성: 행동 수준 맞힌 수 (논문 126건 대 공개 117건)")):
    xs = range(len(names))
    ax.bar([x - 0.2 for x in xs], [pap[m][1] for m in names], 0.4, color=GREY, label="논문 표 2 (v1)")
    ax.bar([x + 0.2 for x in xs], [V[m][key]["len"] for m in names], 0.4, color=ORANGE if key != "hand_crafted" else GREEN, label="공개 저장소로 재계산")
    ax.set_xticks(list(xs)); ax.set_xticklabels([m.replace("Famas-", "") for m in names], fontsize=8, rotation=20); ax.set_title(lab, fontsize=8.5); ax.legend(fontsize=7)
ax = axs[2]; sub = O["subsample"]; ks = [5, 10, 15, 20]
m = [sub[str(k)]["action_mean"] for k in ks[:3]] + [V["Famas"]["total"]["len"]]; sd = [sub[str(k)]["action_sd"] for k in ks[:3]] + [0]
ax.errorbar(ks, m, yerr=[1.96 * s for s in sd], fmt="o-", color=BLUE, label="행동 수준 (공개 175과제, 100회 부분표집)")
ma = [sub[str(k)]["agent_mean"] for k in ks[:3]] + [V["Famas"]["total"]["lag"]]; sda = [sub[str(k)]["agent_sd"] for k in ks[:3]] + [0]
ax.errorbar(ks, ma, yerr=[1.96 * s for s in sda], fmt="s-", color=ORANGE, label="에이전트 수준")
ax.set_xlabel("재실행 횟수 k"); ax.set_ylabel("맞힌 과제 수"); ax.set_xticks(ks); ax.legend(fontsize=7, loc="center right"); ax.set_title("k를 줄여도 행동 수준이 거의 안 변함 (논문: 46에서 54)", fontsize=8.5)
fig.tight_layout(); save(fig, "own_repro_variants")
print("ok")
