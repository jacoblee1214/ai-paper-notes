"""재계산 결과에서 그래프 세 장을 그린다(matplotlib). 논문 그림은 쓰지 않는다. 실행: python3 -I plot_figures.py"""
import json, math, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import T1, T3, N_EASY, N_HARD

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PM = json.loads((HERE / "pbench_manifest_results.json").read_text(encoding="utf-8"))
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

def wilson(p, n, z=1.96):
    p = p / 100; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# 1) 상수 정책 바닥 대비 모델 점수(pass@1, Wilson 95%)
models = ["Qwen-2.5-Coder-7B", "Fisher-R1-7B", "Qwen-2.5-Coder-14B", "Fisher-R1-14B", "GPT-5.4", "DeepSeek V4 Pro", "Qwen-3-32B", "GPT-OSS-120B"]
cols = [("Easy Raw", 0, N_EASY), ("Easy Strict", 3, N_EASY), ("Hard Raw", 6, N_HARD), ("Hard Strict", 9, N_HARD)]
floors = {"Easy Raw": 100 * PM["const_raw"]["Easy"]["always_reject"], "Hard Raw": 100 * PM["const_raw"]["Hard"]["always_fail"],
          "Easy Strict": 100 * PM["const_strict_cv"]["Easy"]["mean"], "Hard Strict": 100 * PM["const_strict_cv"]["Hard"]["mean"]}
fig, axes = plt.subplots(1, 4, figsize=(11.6, 4.4), sharey=True)
for ax, (lab, o, n) in zip(axes, cols):
    for i, m in enumerate(models):
        v = T1[m][o]; lo, hi = wilson(v, n)
        c = GREEN if m.startswith("Fisher") else (GREY if m.startswith("Qwen-2.5") else BLUE)
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ms=5, capsize=2, lw=1.1)
    ax.axvline(floors[lab], color=RED, ls="--", lw=1.3)
    ax.set_title(f"{lab} pass@1 (n={n})", fontsize=10)
    ax.set_xlim(0, 100); ax.grid(axis="x", alpha=.25)
    ax.text(floors[lab] + 1, -0.35, f"상수 {floors[lab]:.1f}", color=RED, fontsize=8)
axes[0].set_yticks(range(len(models))); axes[0].set_yticklabels(models, fontsize=9); axes[0].invert_yaxis()
fig.suptitle("모델 점수와 상수 정책 바닥(점선). Raw 바닥은 키의 항상-기각 또는 항상-기각 안 함 비율, Strict 바닥은 절반 분할 교차검증으로 고른 상수", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_floor.png", dpi=160); plt.close(fig)

# 2) Fisher-R1-14B 대 GPT-5.4 칸별 차이와 95% 구간(가정 phi=0.5, iid와 군집 설계 효과 1.63)
cells = ["EasyRaw_p1", "EasyRaw_p3", "EasyStrict_p1", "EasyStrict_p3", "HardRaw_p1", "HardRaw_p3", "HardStrict_p1", "HardStrict_p3"]
cmp_ = SG["comparisons"]["Fisher-R1-14B vs GPT-5.4"]
from scipy.stats import norm
fig, ax = plt.subplots(figsize=(8.4, 4.4))
for j, (scen, col, dy) in enumerate((("iid|phi=0.5", BLUE, -0.12), ("cluster_deff1.63|phi=0.5", ORANGE, 0.12))):
    for i, c in enumerate(cells):
        r = cmp_[scen][c]; d = r["diff"]; p = max(r["p"], 1e-12)
        se = abs(d) / norm.isf(p / 2) if abs(d) > 0 else 0
        ax.errorbar(d, i + dy, xerr=1.96 * se, fmt="o", color=col, ms=5, capsize=2, lw=1.2,
                    label=("가정 phi=0.5, 독립 과제" if j == 0 else "가정 phi=0.5, 군집 설계 효과 1.63") if i == 0 else None)
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(len(cells))); ax.set_yticklabels(cells, fontsize=9); ax.invert_yaxis()
ax.set_xlabel("Fisher-R1-14B 빼기 GPT-5.4 (%p)"); ax.grid(axis="x", alpha=.25); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
ax.set_title("표 1의 칸별 차이와 95% 구간(과제별 결과가 없어 짝 상관을 가정)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_gap.png", dpi=160); plt.close(fig)

# 3) 표 3: 고정 롤아웃의 결과 분해와 표 1 세 실행의 가능한 최댓값
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
base = [124, 185, 50]; fish = [212, 36, 29]
base.append(425 - sum(base)); fish.append(425 - sum(fish))
labs = ["Strict 성공", "운영 실패", "방법 선택 오류", "표에 없는 나머지"]
colors = [GREEN, RED, ORANGE, GREY]
for k, (nm, vals) in enumerate((("Qwen-2.5-Coder-7B", base), ("Fisher-R1-7B", fish))):
    left = 0
    for v, c, l in zip(vals, colors, labs):
        a1.barh(k, v, left=left, color=c, label=l if k == 0 else None)
        if v > 18: a1.text(left + v / 2, k, str(v), ha="center", va="center", color="white", fontsize=9)
        left += v
a1.set_yticks([0, 1]); a1.set_yticklabels(["Qwen-2.5-Coder-7B", "Fisher-R1-7B"]); a1.invert_yaxis()
a1.set_xlabel("과제 수 (425)"); a1.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0)); a1.set_title("표 3 고정 롤아웃", fontsize=10, pad=34)
t3 = RT["table3"]
for k, lab in enumerate(("base", "fisher")):
    m1 = t3["table1_pooled_mean"][lab]; mx_s = t3["max_feasible_run_pooled"][lab]["sample"]; mx_p = t3["max_feasible_run_pooled"][lab]["pop"]
    a2.plot([m1, mx_p], [k, k], color=BLUE, lw=3, solid_capstyle="butt", label="표 1 세 실행 평균에서 가능한 최대까지" if k == 0 else None)
    a2.plot(t3["table3_strict_pct"][lab], k, "D", color=RED, ms=8, label="표 3의 고정 롤아웃" if k == 0 else None)
a2.set_yticks([0, 1]); a2.set_yticklabels(["Qwen-2.5-Coder-7B", "Fisher-R1-7B"]); a2.invert_yaxis()
a2.set_xlabel("425과제 풀링 Strict pass@1 (%)"); a2.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0)); a2.set_title("고정 롤아웃이 표 1의 실행 범위 밖", fontsize=10, pad=34)
a2.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "own_table3.png", dpi=160); plt.close(fig)
print("ok")
