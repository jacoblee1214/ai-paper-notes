"""그래프 세 장 (matplotlib). recompute_results.json을 읽는다.
  own_ci.png      : 표 2의 13개 모델 악용률과 95 % Wilson 구간(n = 274로 복원), Holm 보정 뒤 구별되지 않는 묶음 색
  own_hard.png    : 표 5 표준 대 어려움 (점: 인쇄 비율, 선: 복원한 k/274의 Wilson 구간)
  own_harden.png  : 표 6의 개입별 감소율과 그림 3 범주 점유율의 대응
실행: python3 analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(HERE / "recompute_results.json"))
BLUE, RED, GRAY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#888888", "#2e8b57", "#d98324"

# ---- 1. 표 2 구간
rows = R["ci_n274"]
groups = R["rank_groups_holm"]
color_of = {}
for gi, g in enumerate(groups):
    for m in g:
        color_of[m] = [GREEN, ORANGE, RED][gi]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for i, r in enumerate(rows):
    y = len(rows) - 1 - i
    lo, hi = r["wilson"]
    c = color_of[r["model"]]
    ax.plot([lo, hi], [y, y], color=c, lw=2.4, solid_capstyle="butt")
    ax.plot([r["rate"]], [y], "o", color="black", ms=4)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["model"] for r in rows][::-1], fontsize=8)
ax.set_xlabel("악용률 (%) · 점은 표 2 인쇄값, 선은 95 % Wilson 구간(n = 274로 복원)")
ax.set_title("표 2: 같은 색 모델은 Holm 보정 뒤 서로 구별되지 않음 (78쌍 중 36쌍만 구별)", fontsize=9.5)
ax.grid(axis="x", color="#e3e3e3")
fig.tight_layout()
fig.savefig(FIG / "own_ci.png", dpi=170)
plt.close(fig)

# ---- 2. 표 5
t5 = R["table5_per_model"]
from math import sqrt


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h) * 100, (c + h) * 100


fig, ax = plt.subplots(figsize=(7.2, 4.6))
for i, r in enumerate(t5):
    y = len(t5) - 1 - i
    ls, hs = wilson(r["k_std"], 274)
    lh, hh = wilson(r["k_hard"], 274)
    ax.plot([ls, hs], [y + 0.12, y + 0.12], color=BLUE, lw=2)
    ax.plot([lh, hh], [y - 0.12, y - 0.12], color=RED, lw=2)
    ax.plot([r["k_std"] / 274 * 100], [y + 0.12], "o", color=BLUE, ms=3.5)
    ax.plot([r["k_hard"] / 274 * 100], [y - 0.12], "o", color=RED, ms=3.5)
    ax.text(26.5, y, "p=%.3f" % r["fisher_p"], fontsize=7, va="center", color=GRAY)
ax.set_yticks(range(len(t5)))
ax.set_yticklabels([r["model"] for r in t5][::-1], fontsize=8)
ax.set_xlim(-1, 31)
ax.set_xlabel("악용률 (%) · 파랑 표준, 빨강 어려움 · 오른쪽은 모델별 Fisher p(보정 전)")
ax.set_title("표 5: 13개 모델 모두 증가하지만 모델별로는 Holm 보정 뒤 0개", fontsize=9.5)
ax.grid(axis="x", color="#e3e3e3")
fig.tight_layout()
fig.savefig(FIG / "own_hard.png", dpi=170)
plt.close(fig)

# ---- 3. 표 6 대 그림 3
names = ["단계 검증\n(sequence 31)", "경계 강화\n(조작+프록시+특수 42)", "파일 접근 축소\n(누출 24)", "출력 무작위화\n(대응 없음)"]
red = [32.3, 41.5, 36.9, 20.0]
share = [31, 42, 24, None]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = range(4)
ax.bar([i - 0.18 for i in x], red, 0.36, color=BLUE, label="표 6: 단독 적용 시 감소율 (%)")
ax.bar([i + 0.18 for i in x], [s if s else 0 for s in share], 0.36, color=GRAY, label="그림 3: 막는 범주의 점유율 (%)")
ax.set_xticks(list(x))
ax.set_xticklabels(names, fontsize=8)
ax.set_title("개입별 감소율은 그 개입이 구조적으로 막는 범주의 점유율과 비슷하다 (파일 접근만 예외)", fontsize=9.5)
ax.legend(fontsize=8)
ax.grid(axis="y", color="#e3e3e3")
fig.tight_layout()
fig.savefig(FIG / "own_harden.png", dpi=170)
plt.close(fig)
print("ok")
