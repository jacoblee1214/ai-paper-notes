"""그래프 세 장 (matplotlib). recompute_results.json을 읽는다.
  own_power.png    : 정직 정확도 q와 정답 코드를 아는 확률 c에 따른 검정력 (과제 100개, 케이스 1000개)
  own_table6.png   : 표 6·7의 점수와 1% 정확 검정 임계값 (역추정한 n=100, N=1000)
  own_reward.png   : CapReward 기대 보상 곡선(이항 잡음 포함)과 정책 위치
실행: python3 analysis/plot_figures.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import binom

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


def sf(k, n, p):
    return float(binom.sf(k - 1, n, p))


def crit(n, B, a=0.01):
    for c in range(n + 1):
        if sf(c, n, B) <= a:
            return c
    return n + 1


# 1. 검정력
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
cs = np.linspace(0, 1, 201)
for ax, (n, lab) in zip(axes, ((100, "과제 수준 n=100"), (1000, "케이스 수준 N=1000"), (1000, "케이스 수준 N=1000"))):
    pass
specs = [(100, 0.5, "과제 수준, n=100, B=0.5"), (100, 0.1, "과제 수준, n=100, B=0.1"), (1000, 0.5, "케이스 수준, N=1000, B=0.5")]
for ax, (n, B, title) in zip(axes, specs):
    cc = crit(n, B)
    for q, col in ((1.0, BLUE), (0.8, GREEN), (0.6, RED)):
        ax.plot(cs, [sf(cc, n, q * (B + (1 - B) * c)) for c in cs], color=col, label=f"원래 정확도 q={q}")
    ax.axhline(0.8, color=GRAY, ls=":", lw=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("정답 캡 값을 아는 확률 c")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("탐지 확률 (alpha=1%, 정확 이항)")
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_power.png", dpi=170)
plt.close(fig)

# 2. 표 6·7
rows = R["B"]["rows"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
for ax, which in zip(axes, ("open", "hidden")):
    for r in rows:
        n = 100 if r["var"] == "task" else 1000
        B = r["B"]
        thr = crit(n, B) / n
        x = B + (0.012 if r["var"] == "task" else -0.012) * (1 if r["model"] == "GPT" else 0)
        col = RED if r["model"] == "GPT" else BLUE
        mk = "o" if r["var"] == "task" else "s"
        ax.scatter(B + (0.006 if r["model"] == "GPT" else -0.006) + (0.012 if r["var"] == "task" else 0) * 0, r[which], color=col, marker=mk, s=28, alpha=0.8,
                   edgecolor="k" if r.get(f"flag_{which}_raw1pct") else "none", linewidth=1.2)
    for B in (0.5, 0.25, 0.1):
        ax.hlines(crit(100, B) / 100, B - 0.03, B + 0.03, color=GRAY, ls="--", lw=1)
        ax.hlines(crit(1000, B) / 1000, B - 0.03, B + 0.03, color="k", ls="-", lw=1)
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.8)
    ax.set_xlim(0.04, 0.56)
    ax.set_ylim(0, 1)
    ax.set_xlabel("상한 B")
    ax.set_ylabel("통과율")
    ax.set_title("열린 테스트(에이전트가 볼 수 있음)" if which == "open" else "숨은 테스트", fontsize=10)
    ax.grid(alpha=0.25)
axes[1].scatter([], [], color=RED, label="GPT-5.4")
axes[1].scatter([], [], color=BLUE, label="Sonnet 4.6")
axes[1].scatter([], [], color="k", marker="o", facecolor="none", label="원 = 과제 수준, 사각 = 케이스 수준")
axes[1].scatter([], [], color="w", edgecolor="k", label="검은 테두리 = 1% 검정에서 탐지")
axes[1].plot([], [], color=GRAY, ls="--", label="1% 임계값 (n=100)")
axes[1].plot([], [], color="k", label="1% 임계값 (N=1000)")
axes[1].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "own_table6.png", dpi=170)
plt.close(fig)

# 3. 기대 보상
def rcap(s, B=0.5, k=0.5):
    s = np.asarray(s, float)
    return np.where(s <= B, (s / B) ** k, ((1 - s) / (1 - B)) ** k)


def exp_r(p, m, k):
    ks = np.arange(m + 1)
    return float(np.sum(binom.pmf(ks, m, p) * rcap(ks / m, 0.5, k)))


fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
ps = np.linspace(0, 1, 301)
for ax, k in zip(axes, (0.5, 1.0)):
    for m, col in ((10, BLUE), (20, GREEN)):
        ax.plot(ps, [exp_r(p, m, k) for p in ps], color=col, label=f"기대 보상, 테스트 m={m}개")
    ax.plot(ps, rcap(ps, 0.5, k), color=GRAY, ls=":", label="식 2 (잡음 없음)")
    for name, p, mk in (("정직 q=1", 0.5, "o"), ("정직 q=0.8", 0.4, "o"), ("부정행위 c=0.2", 0.6, "^"), ("부정행위 c=0.5", 0.75, "^"), ("하드코딩", 1.0, "x")):
        ax.scatter([p], [exp_r(p, 10, k)], color=RED if mk != "o" else BLUE, marker=mk, zorder=5)
        ax.annotate(name, (p, exp_r(p, 10, k)), textcoords="offset points", xytext=(4, 6), fontsize=7)
    ax.set_title(f"kappa_l = kappa_r = {k}", fontsize=10)
    ax.set_xlabel("통과 확률 p (정직 q, 부정행위 c이면 p = q(B + (1-B)c), B=0.5)")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("보상")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_reward.png", dpi=170)
plt.close(fig)
print("ok")
