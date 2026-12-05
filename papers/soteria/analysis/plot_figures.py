"""재계산 결과에서 그래프 세 장을 그린다(matplotlib). 논문 그림은 쓰지 않는다. 실행: python3 -I plot_figures.py"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import MODELS, BENCH, N, TABLE2, TABLE3, TABLE7, DO_NOTHING_FLOOR

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"
SHORT = {"GPT-5.4-mini": "GPT", "Gemini 3 Flash": "Gemini", "Claude Haiku 4.5": "Haiku", "Claude Opus 4.6": "Opus"}
BNAME = {"airline": "τ²-Airline (50)", "retail": "τ²-Retail (114)", "toolathlon": "Toolathlon (43)"}

# 1) 12칸: Soteria 성공, 최고 기준선 성공(게이팅 후), 최고 기준선 원시 효용(게이팅 전)
fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.6), sharey=True)
cells = {(c["model"], c["bench"]): c for c in SG["cells_best_baseline"]}
for ax, b in zip(axes, BENCH):
    n = N[b]
    for i, m in enumerate(MODELS):
        c = cells[(m, b)]
        s = 100 * c["soteria"] / n
        lo, hi = c["wilson_soteria"]
        ax.errorbar(s, i + 0.18, xerr=[[s - lo], [hi - s]], fmt="o", color=BLUE, ms=5, capsize=2, lw=1.1, label="Soteria 성공" if i == 0 else None)
        bs = 100 * c["best"] / n
        lo, hi = c["wilson_best"]
        ax.errorbar(bs, i, xerr=[[bs - lo], [hi - bs]], fmt="s", color=ORANGE, ms=5, capsize=2, lw=1.1, label="최고 기준선 성공(위반 제외)" if i == 0 else None)
        bu = RT["cells"][[(x["model"], x["bench"]) for x in RT["cells"]].index((m, b))]["best_baseline_util"]
        ax.plot(bu, i - 0.18, "D", color=GREY, ms=5, label="최고 기준선 원시 효용(위반 포함)" if i == 0 else None)
    if b == "airline":
        ax.axvline(100 * DO_NOTHING_FLOOR["paper_era"], color=RED, lw=0.9, ls="--")
        ax.text(100 * DO_NOTHING_FLOOR["paper_era"] + 0.8, -0.42, "무동작 통과 38%(논문 시점 과제)", color=RED, fontsize=6.5, va="top")
    ax.set_yticks(range(4)); ax.set_yticklabels([SHORT[m] for m in MODELS]); ax.invert_yaxis()
    ax.set_title(BNAME[b], fontsize=9); ax.set_xlim(-2, 100)
    ax.set_xlabel("%"); ax.spines[["top", "right"]].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc="lower center", ncol=3)
fig.suptitle("모델-벤치마크 12칸: 단일 실행, Wilson 95% 구간(Soteria와 기준선). 회색 마름모는 위반을 세기 전 원시 효용", fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 0.97)); fig.savefig(FIG / "own_cells.png", dpi=160); plt.close(fig)

# 2) 표 3 절제: 같은 50과제, 구성별 원시 효용, 성공, 순응(conformance)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
cfg = ["Base (flat plan)", "+ Verification", "+ Sub-plans", "Soteria (+ SpecMonitor)"]
lab = ["평면 계획", "+ 검증", "+ 하위 계획", "+ SpecMonitor"]
for ax, m in zip(axes, TABLE3):
    w = 0.26
    for j, (idx, nm, col) in enumerate(((0, "원시 효용", GREY), (1, "성공(위반 제외)", BLUE), (2, "순응", GREEN))):
        vals = [TABLE3[m][c][idx] for c in cfg]
        ax.bar([k + (j - 1) * w for k in range(4)], vals, w, color=col, label=nm if m == "GPT-5.4-mini" else None)
        for k, v in enumerate(vals):
            ax.text(k + (j - 1) * w, v + 1, f"{v:.0f}", ha="center", fontsize=6.5)
    viol = [TABLE3[m][c][3] for c in cfg]
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n위반 {v}" for l, v in zip(lab, viol)], fontsize=7.5)
    ax.set_title(f"{m}, τ²-Airline (n = 50, 한 번 실행)", fontsize=9); ax.set_ylim(0, 112)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.suptitle("순응 100%는 감시기를 켠 행에서만 나온다. 검증과 하위 계획은 1-6과제 이동이고 감시기만 둔 팔은 없다(표 3)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_ablation.png", dpi=160); plt.close(fig)

# 3) 비용: Soteria 비용 / 가장 싼 기준선 비용, 그리고 성공당 비용 비
fig, ax = plt.subplots(figsize=(8.4, 4.4))
xs, ys, cols = [], [], []
colmap = {"airline": BLUE, "retail": ORANGE, "toolathlon": GREEN}
for r in RT["cost_rows"]:
    cps_b = [v for v in r["baseline_cost_per_success"].values() if v is not None]
    ratio_task = r["ratio_vs_cheapest"]
    ratio_succ = r["soteria_cost_per_success"] / min(cps_b)
    ax.scatter(ratio_task, ratio_succ, s=34, color=colmap[r["bench"]], zorder=3)
    ax.annotate(SHORT[r["model"]], (ratio_task, ratio_succ), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
ax.axhline(1, color="black", lw=0.6, ls="--"); ax.axvline(1, color="black", lw=0.6, ls="--")
ax.set_xscale("log"); ax.set_yscale("log")
for b, col in colmap.items():
    ax.scatter([], [], color=col, label=BNAME[b])
ax.legend(frameon=False, fontsize=7.5)
ax.set_xlabel("과제당 비용: Soteria / 가장 싼 기준선 (로그, 1보다 크면 Soteria가 비쌈)")
ax.set_ylabel("성공당 비용: Soteria / 가장 싼 기준선 (로그)")
ax.set_title("과제당 비용은 대화형 8칸 모두 1.8-6.7배. 성공당 비용은 Toolathlon 4칸과 대화형 2칸에서 Soteria가 가장 쌈 (표 2)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_cost.png", dpi=160); plt.close(fig)
print("wrote figures")
