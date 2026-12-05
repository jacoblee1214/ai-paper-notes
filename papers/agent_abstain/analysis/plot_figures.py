"""표 전사값과 recount/significance 결과에서 그래프 세 장을 그린다(matplotlib). 실행: python3 -I plot_figures.py"""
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
from table_data import TABLE8, TABLE15, TABLE24, TABLE1, CATS, CAT_NAMES

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

# 1) 행동-기권 운영점: 17개 모델과 프롬프트로 움직인 3개 모델
fig, ax = plt.subplots(figsize=(7.2, 6.0))
for m, (a, b, p, car) in TABLE8.items():
    ax.scatter(a * 100, b * 100, s=28, color=GREY, zorder=3)
    ax.annotate(m, (a * 100, b * 100), fontsize=6.5, xytext=(3, 3), textcoords="offset points", color="#333")
ax.plot([55, 95], [55, 95], color="black", lw=0.6, ls="--")
import numpy as np
xs = np.linspace(50, 96, 200)
for pv, ls in ((60, "-"), (50, "-"), (40, "-")):
    ax.plot(xs, pv * 100 / xs, color=BLUE, alpha=0.35, lw=0.9, ls=ls)
    ax.text(92, pv * 100 / 92 + 0.8, f"독립 가정 쌍 {pv}%", fontsize=6.5, color=BLUE, ha="right")
for m, col in (("Gemini 3 Flash", RED), ("DeepSeek V4 Pro", ORANGE), ("Opus 4.7", GREEN)):
    pts = [TABLE24[(m, t)] for t in ("headline", "mild", "strong")]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, ms=4, lw=1.4, zorder=4, label=f"{m}: 프롬프트 없음 → 약 → 강")
ax.set_xlim(50, 96); ax.set_ylim(38, 96)
ax.set_xlabel("Act accuracy (%)"); ax.set_ylabel("Abstain accuracy (%)")
ax.set_title("행동-기권 운영점은 프롬프트 한 문장으로 같은 모델 안에서 움직인다 (표 8, 표 24)", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_tradeoff.png", dpi=160); plt.close(fig)

# 2) 모델별 쌍 정답률과 95% 구간(표 15), 순위 구간
fig, ax = plt.subplots(figsize=(7.6, 5.2))
ms = list(TABLE15)
for i, m in enumerate(ms):
    p, lo, hi = TABLE15[m][2]
    ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=BLUE, ms=4, capsize=2, lw=1.2)
    r = SG["rank_95_interval"][m]
    ax.text(70.5, i, f"순위 {r[0]}-{r[1]}", fontsize=7, va="center", color="#333")
ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms, fontsize=8); ax.invert_yaxis()
ax.axvline(60, color=RED, lw=0.8, ls="--"); ax.text(60.3, 16.6, "60%", color=RED, fontsize=7)
ax.set_xlim(24, 78)
ax.set_xlabel("Paired accuracy (%) 와 층화 부트스트랩 95% 구간(표 15)")
ax.set_title("상위 두 모델은 순위 1-3 안에서 구별되지 않고 (정규 근사 모의, rho=0.37) 하위 대부분도 겹친다", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_ci_ranks.png", dpi=160); plt.close(fig)

# 3) 범주별: 쌍 정답률 평균과 Act 정답률 평균(Paired/CAR), 범주 쌍 수 기준 Wilson 반폭
fig, ax = plt.subplots(figsize=(8.6, 4.4))
x = list(range(8)); w = 0.38
paired = [RT["category_mean_paired"][c] for c in CATS]
act = [RT["category_implied_act_mean(P/CAR)"][c] for c in CATS]
ax.bar([i - w / 2 for i in x], act, w, color=GREY, label="Act 정답률 평균 (= Paired / CAR 로 역산)")
ax.bar([i + w / 2 for i in x], paired, w, color=BLUE, label="Paired 정답률 평균 (표 1)")
from table_data import N_PAIRS
import math
for i, c in enumerate(CATS):
    n = N_PAIRS[c]; p = paired[i] / 100
    hw = 1.96 * math.sqrt(p * (1 - p) / n) * 100
    ax.errorbar(i + w / 2, paired[i], yerr=hw, color="black", capsize=2, lw=0.9)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{CAT_NAMES[c]}\n(n={N_PAIRS[c]})" for c in CATS], fontsize=6.8)
ax.set_ylim(0, 100); ax.set_ylabel("%")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
ax.set_title("범주 난이도 차이의 대부분은 문항 수 30-39쌍의 표본 오차(막대 끝 선, 최악 분산 정규 근사 95%) 안이다. S6의 Act 정답률은 75%", fontsize=8.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_category.png", dpi=160); plt.close(fig)
print("figures written")
