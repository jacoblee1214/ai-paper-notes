"""우리가 그리는 그래프 3장 -> report/figures/own_*.png. trail_stats_results.json 과 논문 표 1 숫자를 쓴다.
실행: python3 -I analysis/plot_figures.py   (numpy, matplotlib)
"""
import json
import os
from pathlib import Path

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
ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "analysis" / "trail_stats_results.json"))
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY = "#1f5fae", "#d9822b", "#8a8a85"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) GAIA 위치 정확도: 표 1 모델(상한 SE 95% 구간)과 기준선
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, sp, key in ((axes[0], "GAIA", "GAIA/loc"), (axes[1], "SWE Bench", "SWE Bench/loc")):
    d = R["table1_uncertainty"]["se_upper_bound"][key]
    names = list(d)
    vals = [d[m]["value"] for m in names]
    err = [d[m]["ci95_half"] for m in names]
    ax.errorbar(range(len(names)), vals, yerr=err, fmt="o", color=BLUE, capsize=3, label="표 1 모델(95% 구간, 분산 상한)")
    tp = R["trivial_predictors"]
    lines = [
        ("모든 span 나열", tp["all_spans_x_all_21_cats"][sp]["loc"], "#b03030", "-"),
        ("무작위 k개(LLM·TOOL만)", tp["random_loc_expected_LLM_TOOL_spans_only_k=1x_gold_errors"][sp]["loc"], ORANGE, "--"),
        ("무작위 k개(전체 span)", tp["random_loc_expected_k=1x_gold_errors"][sp]["loc"], GREY, ":"),
    ]
    for lab, y, c, ls in lines:
        ax.axhline(y, color=c, ls=ls, lw=1.6, label=lab)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"{sp}: 위치 정확도 대 자명한 기준선")
    ax.set_ylabel("Loc. Acc.")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
save(fig, "own_loc_vs_baselines")

# 2) Cat. F1: 표 1 모델 대 상수 예측기
T1 = {"GAIA": {"Llama-4-Scout": .041, "Llama-4-Maverick": .122, "GPT-4.1": .218, "o1": .138, "o3": .296, "Claude-3.7": .254, "Gemini-2.5-Pro": .389, "Gemini-2.5-Flash": .337},
      "SWE Bench": {"Llama-4-Scout": .050, "Llama-4-Maverick": .191, "GPT-4.1": .166, "Gemini-2.5-Pro": .148, "Gemini-2.5-Flash": .213}}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, sp in zip(axes, ("GAIA", "SWE Bench")):
    ax.bar(range(len(T1[sp])), list(T1[sp].values()), color=BLUE)
    ax.set_xticks(range(len(T1[sp])))
    ax.set_xticklabels(list(T1[sp]), rotation=40, ha="right", fontsize=8)
    tp = R["trivial_predictors"]
    for m, c, ls in ((4, GREY, ":"), (6, ORANGE, "--"), (8, "#b03030", "-")):
        ax.axhline(tp[f"no_location_top{m}_cats"][sp]["cat_f1"], color=c, ls=ls, lw=1.6, label=f"모든 trace에 상위 {m}범주 (위치 없음)")
    ax.set_ylim(0, 0.75)
    ax.set_title(f"{sp}: Cat. F1 대 상수 예측기")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
save(fig, "own_catf1_vs_constant")

# 3) 정답 오류 범주 분포(공식 정규화 후)
g = R["gold"]
cats = {}
for sp in ("GAIA", "SWE Bench"):
    for c, n in g[sp]["normalized_category_counts"].items():
        if c[0].isupper():
            cats.setdefault(c, {"GAIA": 0, "SWE Bench": 0})[sp] += n
order = sorted(cats, key=lambda c: -(cats[c]["GAIA"] + cats[c]["SWE Bench"]))
fig, ax = plt.subplots(figsize=(10, 4.6))
x = range(len(order))
ax.bar(x, [cats[c]["GAIA"] for c in order], color=BLUE, label="GAIA")
ax.bar(x, [cats[c]["SWE Bench"] for c in order], bottom=[cats[c]["GAIA"] for c in order], color=ORANGE, label="SWE Bench")
ax.set_xticks(list(x))
ax.set_xticklabels(order, rotation=55, ha="right", fontsize=8)
ax.set_ylabel("오류 건수")
ax.set_title("공개 정답 주석의 오류 범주 분포(총 836건, 철자 불일치 5건 제외)")
ax.legend()
fig.tight_layout()
save(fig, "own_category_counts")
print("wrote 3 figures to", OUT)
