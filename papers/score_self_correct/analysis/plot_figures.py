"""우리가 그리는 그래프 3장. recompute_results.json을 읽는다. 실행: cd analysis && python3 -I plot_figures.py"""
import json
import os
from math import sqrt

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
W = V["within_model_t1_vs_t2"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) MATH500 조건부 전이율: 오답 -> 정답, 정답 -> 오답 (Wilson 95%)
rows = [w for w in W if w["set"] == "MATH500 표 2"]
order = ["Base model", "Self-Refine", "STaR D+_STaR", "Pair-SFT D_SFT", "SCoRe"]
rows = [next(r for r in rows if r["method"] == m) for m in order]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for off, key, nk, color, lab in ((-0.19, "i2c", "incorrect", "#4f81bd", "오답→정답 (고친 비율, 오답 대비)"),
                                 (0.19, "c2i", "correct", "#c0504d", "정답→오답 (망친 비율, 정답 대비)")):
    xs, ys, lo, hi = [], [], [], []
    for i, r in enumerate(rows):
        n = (500 - r["acc1_count"]) if key == "i2c" else r["acc1_count"]
        k = r[key]
        l, h = wilson(k, n)
        y = 100 * k / n
        xs.append(i + off); ys.append(y); lo.append(y - l); hi.append(h - y)
    ax.bar(xs, ys, width=0.36, color=color, label=lab)
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#222", capsize=3, lw=1)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels(["기본 모델", "Self-Refine", "STaR D+", "Pair-SFT", "SCoRe"])
ax.set_ylabel("%")
ax.set_title("MATH500 두 번째 시도의 조건부 전이율 (표 2에서 복원, Wilson 95%)", fontsize=10)
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_cond_rates")

# 2) Δ(t1,t2)와 95% 구간 (정확 McNemar의 불일치 쌍 기준 정규 근사)
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=False)
for ax, setname, order2, labels in (
    (axes[0], "MATH500 표 2", ["Base model", "Self-Refine", "STaR D+_STaR", "Pair-SFT D_SFT", "SCoRe"],
     ["기본", "Self-\nRefine", "STaR D+", "Pair-\nSFT", "SCoRe"]),
    (axes[1], "HumanEval 표 3", ["Base model", "Self-Refine", "Pair-SFT", "SCoRe"],
     ["기본", "Self-\nRefine", "Pair-\nSFT", "SCoRe"]),
):
    rs = [next(r for r in W if r["set"] == setname and r["method"] == m) for m in order2]
    for i, r in enumerate(rs):
        n = r["n"]
        d = 100 * r["net"] / n
        h = 196 * sqrt(r["i2c"] + r["c2i"]) / n
        color = "#2e7d32" if (d - h) > 0 else ("#c0504d" if (d + h) < 0 else "#777777")
        ax.errorbar(i, d, yerr=h, fmt="o", color=color, capsize=4)
        ax.text(i + 0.08, d, f"{d:+.1f}", fontsize=8, va="center", ha="left", color=color)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(setname.split(" 표")[0] + f" (n={rs[0]['n']})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Δ(t1,t2) %p")
fig.suptitle("같은 모델의 t1 대 t2 순이득 (95% 구간). 0과 구별되는 것은 SCoRe(+)와 MATH 기본 모델(-)뿐", fontsize=10, y=1.03)
save(fig, "own_delta_ci")

# 3) 절제: acc@t2와 Wilson 95% (MATH500)
abl = [("SCoRe", 64.4), ("w/o reward shaping", 62.6), ("w/o Stage I", 61.4),
       ("w/o multi-turn\n(단일 턴 RL)", 59.4), ("STaR Stage II", 58.4)]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
for i, (lab, v) in enumerate(abl):
    k = round(v * 5)
    l, h = wilson(k, 500)
    ax.errorbar(v, len(abl) - i, xerr=[[v - l], [h - v]], fmt="o", color="#1f5fae" if i == 0 else "#444", capsize=4)
ax.axvline(61.8, color="#c0504d", ls="--", lw=1)
ax.text(61.9, 0.55, "단일 턴 RL의 acc@t1 = 61.8", color="#c0504d", fontsize=8)
ax.set_yticks(range(len(abl), 0, -1))
ax.set_yticklabels([a[0] for a in abl], fontsize=8)
ax.set_xlabel("MATH500 Accuracy@t2 (%), Wilson 95% (표본 오차만, 시드 분산 제외)")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_ablation_ci")
print("figures done")
