"""우리가 그리는 그래프 4장. recompute_results.json, traj_results.json을 읽는다.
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
T = json.load(open("traj_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 벤치마크별 OpenHands 대 기준선 차이(%p, 95% 구간, 비짝지음)
rows = V["baseline_comparisons"]
fig, ax = plt.subplots(figsize=(8.5, 5))
for i, r in enumerate(rows):
    y = len(rows) - 1 - i
    col = GREEN if r["verdict"].startswith("OH 높음") else (RED if r["verdict"].startswith("OH 낮음") else GREY)
    lo, hi = r["ci95_pp"]
    ax.plot([lo, hi], [y, y], color=col, lw=2)
    ax.plot(r["diff_pp"], y, "o", color=col)
    ax.text(hi + 1.5, y, f"p_Holm={r['p_holm']:.2f}" if r["p_holm"] >= 0.001 else "p_Holm<0.001", va="center", fontsize=7, color=col)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{r['bench']} (n={r['n']})" for r in rows][::-1], fontsize=8)
ax.set_xlabel("OpenHands 최고 행 - 비교한 기준선 행 (%p), 95% 구간(비짝지음)")
ax.set_title("표 3-6: 기준선과의 차이는 Holm 보정 뒤 한 곳(MiniWoB++)만 남는다")
save(fig, "own_baseline_diff")

# 2) 종료 방식별 해결률(Wilson)
bt = T["by_termination"]
labels = ["finish로 끝남", "30회 상한(finish 없음)", "30회 전에 멈춤(finish 없음)"]
keys = ["finished", "cap_hit_30_calls_no_finish", "abnormal_stop_below_cap"]
fig, ax = plt.subplots(figsize=(7, 4))
for i, (lab, k) in enumerate(zip(labels, keys)):
    b = bt[k]
    ax.bar(i, 100 * b["rate"], color=[BLUE, ORANGE, RED][i], alpha=0.85)
    ax.errorbar(i, 100 * b["rate"], yerr=[[100 * b["rate"] - 100 * b["wilson95"][0]], [100 * b["wilson95"][1] - 100 * b["rate"]]], color="black", capsize=4)
    ax.text(i, 100 * b["wilson95"][1] + 1.5, f"{b['resolved']}/{b['n']}", ha="center", fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("해결률 (%), Wilson 95%")
ax.set_title("Lite 300문항 공개 궤적: 종료 방식별 해결률")
save(fig, "own_termination")

# 3) LLM 호출 수 분포(해결 여부별)
rowsT = T["rows"]
fig, ax = plt.subplots(figsize=(8, 4))
bins = list(range(0, 32))
ax.hist([[r["llm_calls"] for r in rowsT if r["resolved"]], [r["llm_calls"] for r in rowsT if not r["resolved"]]], bins=bins, stacked=True, color=[GREEN, GREY], label=["해결", "미해결"])
ax.axvline(30, color=RED, ls="--", lw=1)
ax.text(29.7, ax.get_ylim()[1] * 0.92, "상한 30", color=RED, ha="right", fontsize=9)
ax.set_xlabel("문항당 LLM 호출 수")
ax.set_ylabel("문항 수")
ax.legend()
ax.set_title("호출 수 분포: 84문항이 정확히 30에서 끝난다")
save(fig, "own_calls_hist")

# 4) SWE-bench Lite 짝지은 비교: OpenHands만 푼 문항 대 상대만 푼 문항
P = [r for r in V["lite_paired"] if "2.1" not in r["label"]]
P = sorted(P, key=lambda r: -r["their_resolved"])
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for i, r in enumerate(P):
    y = len(P) - 1 - i
    ax.barh(y, r["oh_only"], color=BLUE, alpha=0.85)
    ax.barh(y, -r["other_only"], color=ORANGE, alpha=0.85)
    ax.text(r["oh_only"] + 0.8, y, f"{r['oh_only']}", va="center", fontsize=8)
    ax.text(-r["other_only"] - 0.8, y, f"{r['other_only']}", va="center", ha="right", fontsize=8)
    q = r["p_holm"]
    ax.text(62, y, f"차 {r['diff_pp']:+.1f}%p, p_Holm={q:.2f}", va="center", fontsize=7)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(P)))
ax.set_yticklabels([f"{r['label'].split(' (')[0]} ({r['their_resolved']})" for r in P][::-1], fontsize=8)
ax.set_xlim(-50, 95)
ax.set_xlabel("← 상대만 푼 문항 | OpenHands v1.8(80개)만 푼 문항 →")
ax.set_title("SWE-bench Lite 300문항 짝지은 비교(정확 McNemar, Holm)")
save(fig, "own_lite_paired")
print("ok")
