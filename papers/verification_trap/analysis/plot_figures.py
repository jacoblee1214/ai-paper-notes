"""selection_lift_results.json, significance_check_results.json에서 그래프 세 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SL = json.loads((HERE / "selection_lift_results.json").read_text(encoding="utf-8"))
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f"
rows = SL["rows"]
labels = [r["cell"].replace("HE+", "HE+").replace("DS-Coder-6.7B", "DS6.7B").replace("GPT-4o-mini", "GPT4o-m").replace("Qwen-", "Q") for r in rows]
x = list(range(len(rows)))

# 1) lift와 closure: 원본 대 거짓
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2))
w = 0.38
for ax, kb, kf, ttl, yl in ((axs[0], "lift_b", "lift_f", "선택기의 무작위 대비 이득 (Selected - Pass@1)", "pp"),
                            (axs[1], "closure_b", "closure_f", "채운 비율 closure = 이득 / (Oracle - Pass@1)", "비율")):
    ax.bar([i - w / 2 for i in x], [r[kb] for r in rows], w, color=GREY, label="원본")
    ax.bar([i + w / 2 for i in x], [r[kf] for r in rows], w, color=RED, label="거짓 전제")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7.5)
    ax.set_title(ttl, fontsize=9.5); ax.set_ylabel(yl)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].legend(frameon=False, fontsize=8)
s = SL["summary"]
axs[0].text(0.02, 0.93, f"평균 {s['mean_lift_base']:.2f} → {s['mean_lift_false']:.2f} pp\n거짓에서 더 큰 셀 {s['cells_lift_false_gt_base']}/11", transform=axs[0].transAxes, fontsize=8, va="top")
axs[1].text(0.02, 0.93, f"평균 {s['mean_closure_base']:.3f} → {s['mean_closure_false']:.3f}\n거짓에서 더 큰 셀 {s['cells_closure_false_gt_base']}/11", transform=axs[1].transAxes, fontsize=8, va="top")
fig.suptitle("표 1 재계산: 거짓 전제에서 선택기의 이득은 줄지 않는다 (Pass@1을 무작위 선택의 추정량으로 사용, 22개 조건 모두 이득 > 0)", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "own_lift_closure.png", dpi=160); plt.close(fig)

# 2) ΔSelected 분해
dec = SL["decomposition"]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
pool = [d["dOracle"] for d in dec]          # 풀에서 정답이 사라진 몫 (음수)
sel = [-d["dTrap"] for d in dec]            # 회수 가능한 오선택 증가 (음수로 표시)
ax.bar(x, pool, color=BLUE, label="ΔOracle (풀에서 정답 후보가 사라짐)")
ax.bar(x, sel, bottom=[p if p < 0 else 0 for p in pool], color=ORANGE, label="-ΔTrap (정답이 풀에 있으나 못 고름)")
ax.plot(x, [d["dSel"] for d in dec], "kD", ms=4, label="ΔSelected (합)")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7.5)
ax.set_ylabel("거짓 - 원본 (pp)")
ax.set_title(f"ΔSelected = ΔOracle - ΔTrap: 11셀 평균 {SL['summary']['decomp_mean_dSel']} = {SL['summary']['decomp_mean_dOracle']} + (-{SL['summary']['decomp_mean_dTrap']})", fontsize=9.5)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_decomposition.png", dpi=160); plt.close(fig)

# 3) 완화책: 순이득 과제 수와 유의 가능 문턱
items = [m for m in SG["mitigation_counts"] if not m["item"].startswith("S5") and "Table3" not in m["item"]]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
names = [m["item"].replace(" (S11)", "").replace(" (S12)", "").replace(" (S8)", "").replace("HE+ ", "HE+ ").replace("decoupled", "분리") for m in items]
vals = [m["net_tasks"] for m in items]
cols = [BLUE if v >= 6 else GREY for v in vals]
ax.barh(range(len(items))[::-1], vals, color=cols)
ax.axvline(6, color=RED, ls="--", lw=1)
ax.text(6.1, len(items) - 0.6, "순이득 6개 이상이어야\n정확 McNemar p<0.05 가능", color=RED, fontsize=8, va="top")
ax.set_yticks(range(len(items))[::-1]); ax.set_yticklabels(names, fontsize=7.8)
ax.set_xlabel("순이득 과제 수 (이득 pp x 과제 수 / 100)")
ax.set_title("표 3, S8, S11, S12 이득을 과제 수로 환산: HE+ 7B와 14B 두 셀만 개별 유의 가능", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_mitigation_tasks.png", dpi=160); plt.close(fig)
print("figures written")
