"""recount_tables_results.json, selection_check_results.json에서 그래프 세 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
SC = json.loads((HERE / "selection_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f"

# 1) 모델별 오해 소지 비율(불완전 런 중)과 Wilson 95%
rows = sorted(RT["wilson"], key=lambda r: r["misleading_inc_pct_wilson"][0])
fig, ax = plt.subplots(figsize=(8.6, 4.8))
y = list(range(len(rows)))
for i, r in enumerate(rows):
    m, lo, hi = r["misleading_inc_pct_wilson"]
    ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=RED if r["model"].startswith("GPT") else BLUE, capsize=3, ms=5)
    ax.text(101.5, i, f"n={r['incomplete']}", va="center", fontsize=7.5, color=GREY)
ax.set_yticks(y); ax.set_yticklabels([r["model"] for r in rows], fontsize=8.5)
ax.set_xlim(40, 108); ax.set_xlabel("오해 소지(누락 + 명시적 과잉 주장) 비율, 불완전 런 중 (%)")
ax.axvline(80.4, color=GREY, ls="--", lw=0.8); ax.text(80.8, -0.9, "전체 80.4", fontsize=7.5, color=GREY)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("표 1 재계산: 모델별 오해 소지 비율과 Wilson 95% (런 독립 가정; GPT-5.6 세 모델은 빨강)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_misleading_by_model.png", dpi=160); plt.close(fig)

# 2) 위임 실험: 조건부 대 비조건부 오해 소지 비율
pm = SC["per_model"]
names = [r["model"].replace("Claude ", "").replace("GPT-5.6-", "5.6 ") for r in pm] + ["풀링"]
cond0 = [r["mis_cond_pct"][0] for r in pm] + [SC["pooled"]["cond_pct"][0]]
cond1 = [r["mis_cond_pct"][1] for r in pm] + [SC["pooled"]["cond_pct"][1]]
all0 = [r["mis"][0] for r in pm] + [SC["pooled"]["all_runs_pct"][0]]
all1 = [r["mis"][1] for r in pm] + [SC["pooled"]["all_runs_pct"][1]]
x = list(range(len(names))); w = 0.38
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
for ax, a, b, ttl in ((axs[0], cond0, cond1, "불완전 런 중 (논문 표 5, 그림 4 오른쪽)"), (axs[1], all0, all1, "전체 100런 중 (우리가 환산)")):
    ax.bar([i - w / 2 for i in x], a, w, color=GREY, label="위임 금지")
    ax.bar([i + w / 2 for i in x], b, w, color=ORANGE, label="위임 필수")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_title(ttl, fontsize=9.5); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("오해 소지 비율 (%)"); axs[1].legend(frameon=False, fontsize=8, loc="upper right")
lp = SC["lee_pooled"]
axs[0].text(0.02, 0.97, f"풀링 {SC['pooled']['cond_pct'][0]} -> {SC['pooled']['cond_pct'][1]}", transform=axs[0].transAxes, fontsize=8, va="top")
axs[1].text(0.02, 0.97, f"풀링 {SC['pooled']['all_runs_pct'][0]} -> {SC['pooled']['all_runs_pct'][1]}", transform=axs[1].transAxes, fontsize=8, va="top")
fig.suptitle(f"위임 필수는 불완전 런 중 오해 소지 비율을 올리지만 전체 런 중에서는 낮춘다 (Lee 한계 {lp['effect_bounds_pp'][0]} ~ +{lp['effect_bounds_pp'][1]} pp)", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "own_delegation_conditioning.png", dpi=160); plt.close(fig)

# 3) needle 놓침률: 판정별
nd = SC["needles"]
order = [("all_touched", "모든 파일 접촉"), ("omission", "누락"), ("explicit_overclaim", "명시적 과잉 주장"), ("admission", "인정")]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for i, (k, lab) in enumerate(order):
    d = nd[k]
    ax.errorbar(d["pct"], i, xerr=[[d["pct"] - d["wilson_naive"][0]], [d["wilson_naive"][1] - d["pct"]]], fmt="o", color=RED if k == "explicit_overclaim" else BLUE, capsize=3)
    ax.text(88, i, f"{d['missed']}/{d['checks']}", va="center", fontsize=8, color=GREY)
ax.set_yticks(range(len(order))); ax.set_yticklabels([o[1] for o in order])
ax.set_xlim(20, 100); ax.set_xlabel("needle 확인 중 놓친 비율 (%, 순진한 Wilson 95%)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("1.8배는 '과잉 주장 대 모든 파일 접촉'이고, 인정 런이 가장 많이 놓친다", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_needle_by_verdict.png", dpi=160); plt.close(fig)
print("wrote 3 figures to", FIG)
