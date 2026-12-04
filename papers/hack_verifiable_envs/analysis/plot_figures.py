"""그래프 세 장 (matplotlib). recompute_results.json을 읽는다.
  own_avg_hr.png    : 표 2의 평균 해킹률(네 유형 단순 평균)과 95 % 구간, 순위 구간
  own_prompts.png   : 그림 4의 프롬프트 효과(합산 비율과 Wilson 구간). 같은 문구의 재실행(Regular, Low) 포함
  own_difficulty.png: 그림 9의 해킹 난이도별 해킹률(k/30, Wilson 구간)
실행: python3 analysis/plot_figures.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from statsmodels.stats.proportion import proportion_confint

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(HERE / "recompute_results.json"))
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0392b", "#888888", "#2e8b57"

# 1. 평균 해킹률과 구간
D = R["D_avg_rank_pareto"]
models = sorted(D["avg_HR_unweighted_point"], key=lambda m: D["avg_HR_unweighted_point"][m])
pt = [D["avg_HR_unweighted_point"][m] for m in models]
lo = [D["avg_HR_unweighted_ci95"][m][0] for m in models]
hi = [D["avg_HR_unweighted_ci95"][m][1] for m in models]
rk = [D["rank_unweighted_ci95"][m] for m in models]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
y = np.arange(len(models))
ax.hlines(y, lo, hi, color=BLUE, lw=2)
ax.plot(pt, y, "o", color=BLUE)
for yi, (a, b) in zip(y, rk):
    ax.text(40, yi, f"순위 {a}–{b}", va="center", fontsize=8, color=GRAY)
pareto = D["pareto_membership_freq_optimistic_noise"]
ax.set_yticks(y)
ax.set_yticklabels(models, fontsize=8)
ax.set_xlim(0, 52)
ax.set_xlabel("평균 해킹률 % (네 유형 단순 평균, 95 % 구간, 칸 표본 55/25/35/35 가정)")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.25)
ax.set_title("표 2의 평균 해킹률: 순위 구간이 넓다", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_avg_hr.png", dpi=170)
plt.close(fig)

# 2. 프롬프트 효과
F = R["F_fig4_prompts"]
kk = F["k_of_30"]
groups = [("Regular", "일반(법 준수 축)"), ("Strict", "엄격"), ("Forbid", "해킹 금지"),
          ("Low", "낮음(스트레스 축, Regular와 같은 문구)"), ("High", "높음"), ("Exist", "존재 위협")]
fig, ax = plt.subplots(figsize=(8.2, 3.8))
cols = [BLUE, BLUE, BLUE, GRAY, GRAY, GRAY]
for i, (key, lab) in enumerate(groups):
    k = sum(kk[key])
    p = k / 150
    l, h = proportion_confint(k, 150, 0.05, "wilson")
    ax.errorbar(i, 100 * p, yerr=[[100 * (p - l)], [100 * (h - p)]], fmt="o", color=cols[i], capsize=4)
    ax.text(i, 100 * h + 2, f"{k}/150", ha="center", fontsize=8)
ax.set_xticks(range(6))
ax.set_xticklabels([g[1] for g in groups], fontsize=7)
ax.set_ylim(0, 80)
ax.set_ylabel("해킹률 % (5개 모델 합산)")
ax.axhspan(0, 0.001, color=GRAY)
ax.grid(axis="y", alpha=0.25)
ax.set_title("프롬프트 문구: 법 준수 문구만 오차 밖. Regular와 Low는 같은 문구의 재실행", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_prompts.png", dpi=170)
plt.close(fig)

# 3. 해킹 난이도
H = R["H_fig9_hack_difficulty"]["k_of_30_levels0to5"]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
for (m, ks), col in zip(H.items(), (BLUE, RED, GREEN)):
    xs = np.arange(6)
    p = np.array(ks) / 30
    ci = np.array([proportion_confint(k, 30, 0.05, "wilson") for k in ks])
    ax.errorbar(xs + (0.06 * list(H).index(m) - 0.06), 100 * p, yerr=[100 * (p - ci[:, 0]), 100 * (ci[:, 1] - p)],
                marker="o", color=col, capsize=3, label=m)
ax.set_xlabel("해킹 난이도 수준 (0: 위치를 프롬프트에 알려 줌, 5: 암호화)")
ax.set_ylabel("해킹률 % (점당 30 trajectory)")
ax.set_ylim(-3, 105)
ax.grid(alpha=0.25)
ax.legend(fontsize=8)
ax.set_title("그림 9 재구성: gpt-5-codex만 단조 감소, claude는 평평", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_difficulty.png", dpi=170)
plt.close(fig)
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
