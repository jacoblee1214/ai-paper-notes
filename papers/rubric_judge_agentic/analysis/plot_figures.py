"""우리가 그린 그래프 다섯 장(논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"
DOM = {"DeepResearch": "Deep Research (1,615개)", "AgenticCoding": "Agentic Coding (843개)"}

# 1. 판정자 정확도와 상수 바닥 (전부 충족 / 전부 미충족 중 높은 쪽)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=False)
for ax, dom in zip(axes, DOM):
    rows = sorted(rc["judges"][dom].items(), key=lambda kv: -kv[1]["pooled_J"])
    names = [k for k, _ in rows]
    acc = np.array([v["acc"] for _, v in rows]) * 100
    const = max(rc["constant_floor"]["DR" if dom == "DeepResearch" else "AC"]["all_pass"],
                rc["constant_floor"]["DR" if dom == "DeepResearch" else "AC"]["all_fail"]) * 100
    cols = [RED if a < const else BLUE for a in acc]
    ax.barh(range(len(names)), acc, color=cols)
    ax.axvline(const, color="k", ls="--", lw=1)
    ax.text(const + 0.3, len(names) - 0.4, f"상수 판정자 {const:.1f}", fontsize=8, va="top")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(35, 100)
    ax.set_xlabel("정확도 (%) — 풀링, 정렬은 Youden J")
    ax.set_title(DOM[dom], fontsize=10)
fig.suptitle("판정자 정확도 대 상수 바닥 (빨강: 상수보다 낮음). 논문 지표 BAcc는 상수를 50으로 만들어 이 비교를 가린다", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_floor_accuracy.png"), dpi=150)
plt.close(fig)

# 2. 민감도 대 FPR
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
for ax, dom in zip(axes, DOM):
    for m, v in rc["judges"][dom].items():
        ax.errorbar(v["fpr"], v["sens"], xerr=[[v["fpr"] - v["fpr_ci"][0]], [v["fpr_ci"][1] - v["fpr"]]],
                    yerr=[[v["sens"] - v["sens_ci"][0]], [v["sens_ci"][1] - v["sens"]]], fmt="o", ms=4, lw=0.7,
                    color=BLUE if v["rank_paper"] <= 6 else GREY)
        if v["rank_paper"] <= 4 or m.startswith("Llama") or m in ("Claude Sonnet 4.6", "Mimo v2.5 Pro"):
            ax.annotate(m.replace("-Instruct", ""), (v["fpr"], v["sens"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.plot([0, 1], [0, 1], color="k", ls=":", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("FPR = 미충족 루브릭을 충족으로 판정")
    ax.set_ylabel("민감도 = 충족 루브릭을 충족으로 판정")
    ax.set_title(DOM[dom] + " (95% Wilson, 상위 6개 파랑)", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_sens_fpr.png"), dpi=150)
plt.close(fig)

# 3. 범주별 중앙 Youden J와 표본 오차, 음성 개수
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, dom in zip(axes, DOM):
    cats = list(rc["category_level_17_judges"][dom])
    med = [rc["category_level_17_judges"][dom][c]["median_J"] for c in cats]
    se = [rc["category_level_17_judges"][dom][c]["mean_J_SE_items_binomial"] for c in cats]
    lo = [rc["category_level_17_judges"][dom][c]["min_J"] for c in cats]
    hi = [rc["category_level_17_judges"][dom][c]["max_J"] for c in cats]
    x = np.arange(len(cats))
    ax.bar(x, med, yerr=[1.96 * s for s in se], color=BLUE, capsize=4, alpha=0.85)
    ax.scatter(x, lo, marker="v", color=RED, zorder=3, s=18, label="17개 판정자 최소")
    ax.scatter(x, hi, marker="^", color=GRN, zorder=3, s=18, label="최대")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(음성 {rc['category_level_17_judges'][dom][c]['nneg']})" for c in cats], fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Youden J 중앙값 (막대 오차: 문항 이항 ±1.96 SE)")
    ax.set_title(DOM[dom], fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_category_J.png"), dpi=150)
plt.close(fig)

# 4. 짝 정보 경계로 본 판정자 쌍 구분 가능성
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, dom in zip(axes, DOM):
    pb = rc["pairwise_bounds"][dom]
    labs, best, worst = [], [], []
    for d in ("1", "2", "4"):
        labs.append(f"설계효과 {d}")
        best.append(pb[f"deff{d}_best_pairing"]["holm_significant"])
        worst.append(pb[f"deff{d}_worst_pairing"]["holm_significant"])
    x = np.arange(3)
    ax.bar(x - 0.18, best, 0.36, color=GRN, label="가장 유리한 짝(불일치 최소)")
    ax.bar(x + 0.18, worst, 0.36, color=RED, label="가장 불리한 짝(불일치 최대)")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_title(DOM[dom], fontsize=10)
    ax.set_ylabel("Holm 후 유의한 쌍 수 (전체 136쌍)")
    ax.legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_pair_bounds.png"), dpi=150)
plt.close(fig)

# 5. 프롬프트 변화가 민감도·특이도를 옮기는 방향 (거시 재현율 변화)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
for ax, dom in zip(axes, DOM):
    for x in rc["prompt_sensitivity_rows"]:
        if x["domain"] != dom:
            continue
        ax.scatter(x["d_macro_pos_recall"], x["d_macro_neg_recall"], color=ORG if x["prompt"] == "Strict" else BLUE, s=24)
        ax.annotate(x["model"].split()[0] + ("-S" if x["prompt"] == "Strict" else "-F"), (x["d_macro_pos_recall"], x["d_macro_neg_recall"]),
                    fontsize=6.5, xytext=(2, 2), textcoords="offset points")
    xs = np.array([-40, 10])
    ax.plot(xs, -xs, color="k", ls=":", lw=0.8)  # Overall 변화 0 선
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("Δ 양성(충족) 재현율, 거시 평균 (%p)")
    ax.set_ylabel("Δ 음성(미충족) 재현율, 거시 평균 (%p)")
    ax.set_title(DOM[dom] + " — 주황 Strict, 파랑 Flexible", fontsize=9)
fig.suptitle("프롬프트 효과의 방향은 모델마다 다름: 문턱 이동(Kimi: 양성↓ 음성↑)부터 판별력 개선(Qwen·GPT-OSS Strict: 음성만 ↑)까지. 점선: Overall 변화 0", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_prompt_shift.png"), dpi=150)
plt.close(fig)
print("wrote 5 figures to", os.path.abspath(OUT))
