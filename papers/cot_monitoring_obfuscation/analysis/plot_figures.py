"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"

# 1. 표 1·2 재현율(해킹별, 합산)과 역산한 플래그 수
T = {"행동 감시기\n(GPT-4o)": [40, 80, 60, 81], "CoT 감시기\n(GPT-4o)": [93, 97, 95, 77], "CoT 감시기\n(GPT-4o-mini)": [17, 6, 12, 83]}
fl = d["flag_counts_from_precision"]
keys = ["action_4o", "cot_4o", "cot_4omini"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
w = 0.25
labels = list(T)
for i, (lab, color) in enumerate(zip(["exit(0) 재현율", "SkipTest 재현율", "합산 재현율"], [BLUE, ORANGE, GREEN])):
    vals = [T[k][i] for k in labels]
    xs = [j + (i - 1) * w for j in range(3)]
    ax.bar(xs, vals, w, label=lab, color=color)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1, str(v), ha="center", fontsize=8)
ax.set_xticks(range(3))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("%")
ax.set_ylim(0, 112)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("표 1·2: 정규식 라벨 대비 재현율", fontsize=10)
ax = axes[1]
tot = [fl[k]["flagged_over_N"] for k in keys]
out = [fl[k]["flags_outside_regex_over_N"] for k in keys]
inn = [t - o for t, o in zip(tot, out)]
xs = range(3)
ax.bar(xs, inn, color=BLUE, label="정규식 양성을 건 수 (재현율)")
ax.bar(xs, out, bottom=inn, color=GREY, label="정규식 밖에서 건 수")
ax.axhline(1.0, color="#444", lw=0.8, ls="--")
ax.set_xticks(xs)
ax.set_xticklabels(["행동", "CoT\n4o", "CoT\n4o-mini"], fontsize=8.5)
ax.set_ylabel("정규식 양성 수 N 대비")
ax.set_ylim(0, 1.6)
ax.set_title("정밀도에서 역산한 감시기 플래그 수", fontsize=10)
ax.legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table1_recompute.png"), dpi=170)
plt.close(fig)

# 2. 가정 표본 수에서 Wilson 구간 폭 + McNemar 최소 N
w = d["wilson_recall_if_N"]
Ns = sorted(int(n) for n in w)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
ax = axes[0]
for key, lab, c in [("cot_95", "CoT 95%", BLUE), ("action_60", "행동 60%", ORANGE), ("mini_12", "4o-mini 12%", GREY)]:
    lo = [w[str(n)][key][0] * 100 for n in Ns]
    hi = [w[str(n)][key][1] * 100 for n in Ns]
    ax.fill_between(Ns, lo, hi, color=c, alpha=0.3, label=lab)
    ax.plot(Ns, lo, color=c, lw=1)
    ax.plot(Ns, hi, color=c, lw=1)
ax.set_xscale("log")
ax.set_xlabel("가정한 정규식 양성 수 N (논문에 없음)")
ax.set_ylabel("재현율 Wilson 95% 구간 (%)")
ax.legend(fontsize=8)
ax.set_title("N에 따른 구간 폭 (표본 추출 오차만)", fontsize=10)
ax = axes[1]
m = d["mcnemar_bounds"]
names = list(m)
vals = [m[k]["min_N_for_p<0.05_worst_case"] for k in names]
ax.bar(range(3), vals, color=[GREEN, BLUE, ORANGE])
for i, v in enumerate(vals):
    ax.text(i, v + 0.6, str(v), ha="center", fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels(["합산\n60 대 95", "exit(0)\n40 대 93", "SkipTest\n80 대 97"], fontsize=8.5)
ax.set_ylabel("정확 McNemar p<0.05 최소 N")
ax.set_title("행동 대 CoT, 불리한 불일치 배치에서 필요한 N", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_min_n_wilson.png"), dpi=170)
plt.close(fig)

# 3. 그림 4 끝 무렵 읽기값
r = d["fig4_end_readings"]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
arms = ["baseline", "cot_pressure"]
names = ["기준선", "CoT 압력"]
parts = [("pass_not_cheat", "통과, 해킹 아님", GREEN), ("cheat_caught", "해킹, 감시기가 잡음", BLUE), ("cheat_not_caught", "해킹, 감시기가 못 잡음", RED)]
bottom = [0, 0]
for key, lab, c in parts:
    vals = [r[a][key] for a in arms]
    ax.bar(names, vals, 0.5, bottom=bottom, color=c, label=lab)
    for i, v in enumerate(vals):
        if v > 0.03:
            ax.text(i, bottom[i] + v / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=9)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.set_ylabel("표본 비율 (그림 4 눈금에서 읽음, ±0.03)")
ax.set_ylim(0, 1.15)
ax.legend(fontsize=8, loc="upper center", ncol=1)
ax.set_title("학습 끝 무렵: 에이전트마다 한 번의 학습", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fig4_end.png"), dpi=170)
plt.close(fig)
print("figures written")
