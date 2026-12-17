"""재계산 결과 그래프 세 장을 report/figures/ 에 그린다 (우리가 그린 것, 논문 그림 아님).
own_pareto_ci.png: 벤치마크별 정확도-비용과 Wilson 구간, 프런티어
own_reasoning_pairs.png: 추론 노력 쌍의 정확도 차와 Fisher p
own_docent_precision.png: 표 A2의 정밀도와 Wilson 구간
실행: python3 -I analysis/plot_figures.py"""
import json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8984", "#b3372f"
T = json.load(open(HERE / "hal_tables.json")); R = json.load(open(HERE / "recompute_results.json"))
N = {"AssistantBench": 33, "CORE-Bench Hard": 45, "GAIA": 165, "Online Mind2Web": 300, "SciCode": 65, "ScienceAgentBench": 102,
     "SWE-bench Verified Mini": 50, "TAU-bench Airline": 50, "USACO": 307}

def wilson(p, n, z=1.959964):
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)

# 1. 정확도-비용, Wilson 구간
fig, axs = plt.subplots(3, 3, figsize=(12, 9))
for ax, (b, rs) in zip(axs.flat, T.items()):
    n = N[b]
    for r in rs:
        p = r["acc"] / 100; lo, hi = wilson(p, n)
        col = BLUE if r["pareto_paper"] else GREY
        ax.errorbar(r["cost"], r["acc"], yerr=[[r["acc"] - lo * 100], [hi * 100 - r["acc"]]], fmt="o", ms=3.5, lw=0.8, color=col, alpha=0.9)
    fr = sorted([r for r in rs if r["pareto_paper"]], key=lambda r: r["cost"])
    ax.plot([0] + [r["cost"] for r in fr], [0] + [r["acc"] for r in fr], "--", color=RED, lw=1)
    ax.set_xscale("symlog", linthresh=10); ax.set_title(f"{b} (과제 {n}개)", fontsize=10)
    ax.set_xlabel("비용 (USD, 로그)", fontsize=8); ax.set_ylabel("정확도 (%)", fontsize=8); ax.set_ylim(bottom=0); clean(ax)
fig.suptitle("논문 부록 A13-A21의 점과 Wilson 95% 구간 (파랑: 논문 표의 파레토 표시, 점선: 원점 포함 볼록 껍질)", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "own_pareto_ci.png", dpi=150); plt.close(fig)

# 2. 추론 노력 쌍
D = [x for x in R["D_pairs"] if x["model"] in ("Claude Opus 4.1", "Claude Sonnet 4", "Claude-3.7 Sonnet", "o4-mini")]
D = sorted(D, key=lambda x: x["d"])
fig, ax = plt.subplots(figsize=(8, 9))
for i, x in enumerate(D):
    col = RED if (x["p"] < 0.05) else (BLUE if x["d"] > 0 else (GREY if x["d"] == 0 else ORANGE))
    ax.barh(i, x["d"], color=col, height=0.7)
ax.set_yticks(range(len(D))); ax.set_yticklabels([f"{x['bench']} {x['model']} / {x['scaffold'][:12]}" for x in D], fontsize=6.5)
ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("높은 추론 노력 - 낮음 (정확도 %p)"); clean(ax)
s = R["D_summary_four_models"]
ax.set_title(f"추론 노력 쌍 {s['n']}개: 낮아짐 {s['lower']}, 같음 {s['equal']}, 높아짐 {s['higher']} (붉은색은 Fisher p<0.05, {s['sig_lower']+s['sig_higher']}개)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_reasoning_pairs.png", dpi=150); plt.close(fig)

# 3. Docent 정밀도
fig, ax = plt.subplots(figsize=(7, 3.2))
for i, x in enumerate(R["G_A2_wilson"]):
    lo, hi = x["wilson95"]
    ax.errorbar(x["precision"], i, xerr=[[x["precision"] - lo], [hi - x["precision"]]], fmt="o", color=BLUE, capsize=3)
    ax.text(0.5, i + 0.18, f"{x['bench']} {x['rubric']}  n={x['n']}", fontsize=8)
p = R["G_A2_pooled"]; lo, hi = p["wilson95"]
ax.errorbar(p["k"] / p["n"], 3, xerr=[[p["k"] / p["n"] - lo], [hi - p["k"] / p["n"]]], fmt="s", color=ORANGE, capsize=3)
ax.text(0.5, 3.18, f"합계 n={p['n']}", fontsize=8)
ax.set_yticks([]); ax.set_xlim(0.45, 1.02); ax.set_xlabel("사람 확인 정밀도 (Wilson 95%)"); clean(ax)
ax.set_title("표 A2: 지름길(gaming) 루브릭은 검증 표본이 없다", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_docent_precision.png", dpi=150); plt.close(fig)
print("ok")
