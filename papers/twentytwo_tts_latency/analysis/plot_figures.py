"""우리가 그린 그래프 세 장(블로그 수치에서 재계산한 값만 쓴다). 실행: python3 -I plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic") if f in _have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = {"server": "#1f5fae", "net": "#8fb3dd", "quiet": "#d9a441", "ref": "#555555"}

# 1. 첫 소리까지의 분해 ------------------------------------------------------
d = R["decomp_1123"]
fig, ax = plt.subplots(figsize=(8.2, 3.4))
rows = [("11-23 비교 (TTFA 216)", 10.3, 32.7, 173.0), ("11-16 예시 (TTFA 248)", None, 74.0, 174.0)]
for i, (lab, srv, net, quiet) in enumerate(rows):
    y = 1 - i
    left = 0
    if srv:
        ax.barh(y, srv, left=left, color=C["server"], label="서버 첫 청크 10.3")
        left += srv
    ax.barh(y, net, left=left, color=C["net"], label="네트워크와 나머지 (TTFB까지)" if i == 0 else None)
    left += net
    ax.barh(y, quiet, left=left, color=C["quiet"], label="TTFB와 TTFA 사이 (블로그의 앞 무음)" if i == 0 else None)
ax.axvline(129, color=C["ref"], ls="--", lw=1)
ax.text(131, 1.42, "Murf Falcon 2.1 TTFA 129", fontsize=8, color=C["ref"])
ax.annotate("", xy=(129, 0.66), xytext=(216, 0.66), arrowprops=dict(arrowstyle="<->", color=C["ref"]))
ax.text(172, 0.72, "격차 87", ha="center", fontsize=8, color=C["ref"])
ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlabel("ms (델리에서 측정, 중앙값; 11-16은 '이른 시험의 중앙값')")
ax.set_xlim(0, 270); ax.set_ylim(-0.6, 1.7)
ax.legend(fontsize=7.5, loc="lower right", frameon=False)
ax.set_title("첫 소리까지의 구성: 10 ms는 전체 216 ms의 5%", fontsize=10.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_decomp.png", dpi=170); plt.close(fig)

# 2. 백분위 표본 크기 --------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 3.4))
ns = ["100", "240", "1000", "3000"]
cols = {"0.5": "#1f5fae", "0.95": "#d9a441", "0.99": "#b0413e"}
for j, q in enumerate(("0.5", "0.95", "0.99")):
    for i, n in enumerate(ns):
        lo, hi = R["percentile_ci"][n][q]["level_range_95"]
        x = i + (j - 1) * 0.22
        ax.plot([x, x], [lo, hi], color=cols[q], lw=6, solid_capstyle="butt", label=f"p{int(float(q)*100)}" if i == 0 else None)
        ax.plot([x], [float(q)], marker="_", color="white", ms=10, mew=2)
ax.set_xticks(range(len(ns))); ax.set_xticklabels([f"n={n}" for n in ns])
ax.set_ylabel("표본 분위수가 실제로 가리키는 분위 수준(95%)")
ax.set_ylim(0.35, 1.01)
ax.legend(fontsize=8, frameon=False, loc="center right")
ax.set_title("n=100이면 'p99'는 상위 2개 표본: 실제 수준은 0.946-0.998", fontsize=10.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_percentile_ci.png", dpi=170); plt.close(fig)

# 3. 부하: 해상도와 여유 -----------------------------------------------------
L = R["load"]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.3))
ax = axs[0]
ms = sorted(int(k) for k in L["poisson_tail_P_N_ge_290"])
import math
ax.plot(ms, [math.log10(L["poisson_tail_P_N_ge_290"][str(m)]) for m in ms], "o-", color="#1f5fae")
ax.axvline(100, color=C["ref"], ls="--", lw=1)
ax.text(104, -20, "운영 목표 평균 100", fontsize=7.5, color=C["ref"])
ax.set_xlabel("평균 동시 스트림 (포아송 가정)"); ax.set_ylabel("log10 P(동시 스트림 ≥ 290)")
ax.set_title("290 용량 대비 평균 부하", fontsize=10)
ax = axs[1]
ax.bar(["가벼운 부하\n(약 270)", "임계 기준\n(350)"], [270, 350], color=["#8fb3dd", "#d9a441"])
ax.bar(["11-23 비교\nTTFA (216)"], [216], color="#1f5fae")
ax.set_ylabel("ms"); ax.set_title("부하 시험의 여유는 80 ms (30%)", fontsize=10)
for a in axs:
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_capacity.png", dpi=170); plt.close(fig)
print("ok")
