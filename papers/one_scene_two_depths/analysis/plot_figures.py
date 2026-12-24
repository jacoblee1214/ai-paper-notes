"""recompute_results.json 에서 우리가 그리는 그래프 세 장을 만든다. 실행: python3 -I analysis/plot_figures.py"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#888888", "#b03030"

# 그림 1: 표 2의 Reverse ML-SRA가 표 1에서 나오는 Frechet 범위 안에 있는가
T2 = R["T2_check"]
fig, ax = plt.subplots(figsize=(7.4, 5.6))
ys = list(range(len(T2)))[::-1]
for y, r in zip(ys, T2):
    lo, hi = r["rev_range"]
    ax.plot([lo, hi], [y, y], color="#b9c9e0", lw=6, solid_capstyle="butt", zorder=1)
    ax.plot(r["rev_independent"], y, "|", color=GRAY, ms=10, zorder=2)
    ax.plot(r["ML_rev"], y, "o", color=ORANGE, ms=5, zorder=3)
ax.set_yticks(ys)
ax.set_yticklabels([r["model"] for r in T2], fontsize=8)
ax.set_xlabel("Reverse ML-SRA (%)")
ax.set_title("표 1의 SRA에서 정해지는 ML-SRA 범위(파랑)와 인쇄된 값(주황)\n회색 눈금은 RGB와 LVP 판정이 독립일 때의 값", fontsize=10)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "own_ml_bounds.png", dpi=150)
plt.close(fig)

# 그림 2: 기준선
pairs = R["rgb_rgb_pairs_top5"][0]
items = [
    ("복제 단일 지도의 상한\n(1783/3161)", 56.4, None, GRAY),
    ("DAv2-L RGB+LVP\n(논문 헤드라인)", 75.5, [73.97, 76.97], BLUE),
    ("두 모델 RGB 쌍 하한\nDAv2-L + DAv1-L", R["rgb_rgb_DAv2L_x_DAv1L"]["overall_lb"], None, ORANGE),
    ("두 모델 RGB 쌍 하한\n%s + %s" % (pairs["fg_model"], pairs["bg_model"]), pairs["overall_lb"], None, ORANGE),
    ("마스크 보간(예측 마스크)\n논문 표 3", 75.8, None, GRAY),
    ("마스크 보간(GT 오라클)\n논문 표 3", 82.5, None, GRAY),
]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for i, (lab, v, ci, c) in enumerate(items):
    ax.bar(i, v, color=c, width=0.62)
    ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8)
    if ci:
        ax.plot([i, i], ci, color="k", lw=1.4)
ax.set_xticks(range(len(items)))
ax.set_xticklabels([x[0] for x in items], fontsize=7)
ax.set_ylim(40, 90)
ax.set_ylabel("MD-3k Overall ML-SRA (%)")
ax.set_title("같은 모델의 RGB+LVP 쌍과 단순한 대안의 비교(주황은 표 1에서 나오는 Frechet 하한)", fontsize=9.5)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "own_baselines.png", dpi=150)
plt.close(fig)

# 그림 3: alpha 이동과 95% 신뢰 구간(Reverse, n=1378)
AL = R["alpha_se"]
fig, ax = plt.subplots(figsize=(7.4, 5.6))
ys = list(range(len(AL)))[::-1]
for y, r in zip(ys, AL):
    for tag, mk, c, dy in (("RGB", "o", BLUE, 0.12), ("LVP", "^", RED, -0.12)):
        a, se = r[f"alpha_{tag}"], r[f"se_{tag}"]
        ax.plot([a - 1.96 * se, a + 1.96 * se], [y + dy, y + dy], color=c, lw=1.2, alpha=0.7)
        ax.plot(a, y + dy, mk, color=c, ms=4.5)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(ys)
ax.set_yticklabels([r["model"] for r in AL], fontsize=8)
ax.set_xlabel("깊이층 선호 α = SRA(2) - SRA(1) (%p, Reverse, 95% 구간)  왼쪽 전경, 오른쪽 배경")
ax.set_title("RGB(파랑 원)와 LVP(빨강 삼각형)의 α와 표본 오차\nDAv2-S의 RGB α(-4.0)만 0과 구분되지 않음", fontsize=10)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "own_alpha_ci.png", dpi=150)
plt.close(fig)
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
