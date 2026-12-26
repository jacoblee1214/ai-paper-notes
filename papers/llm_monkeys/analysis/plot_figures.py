"""우리가 그리는 그래프 네 장(논문 그림은 쓰지 않는다). 입력: recompute_results.json
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
BL, RD, GY, GN, OR = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c", "#e08a00"
k = np.logspace(0, 4, 200)


def cov(a, b, kk):
    return np.exp(a * kk ** b)


# 1. 식 3 곡선(인쇄된 a, b)과 인쇄된 점
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axs[0]
for name, a, b, c in [("MATH 8B-Inst (-1.33, -0.43)", -1.33, -0.43, BL), ("MATH 70B-Inst (-0.75, -0.46)", -0.75, -0.46, GN), ("CodeContests 8B-Inst (-3.88, -0.11)", -3.88, -0.11, RD), ("CodeContests 70B-Inst (-2.52, -0.11)", -2.52, -0.11, OR)]:
    ax.plot(k, cov(a, b, k), color=c, label=name)
for kk, v, c in [(100, 0.829, BL), (10000, 0.9844, BL)]:
    ax.scatter([kk], [v], color=c, marker="o", zorder=3, s=22)
ax.set_xscale("log")
ax.set_xlabel("표본 수 k")
ax.set_ylabel("coverage")
ax.set_title("식 3의 인쇄된 (a, b)로 그린 곡선\n(점: 본문에 인쇄된 MATH 8B 수치 82.9, 98.44)", fontsize=9.5)
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(alpha=.3)
ax = axs[1]
rows = R["식 3 대 인쇄 점"]
labels = [f'{r["설정"].split(" (")[0]}\nk={r["k"]}' for r in rows]
d = [r["차이 %p"] for r in rows]
ax.barh(range(len(rows)), d, color=[RD if abs(x) > 1.5 else GY for x in d])
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(labels, fontsize=7)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("식 3 예측 - 인쇄된 coverage (%p)")
ax.set_title("끝점 오차: 같은 곡선도 끝에서 1-2.4%p 어긋남", fontsize=9.5)
ax.grid(alpha=.3, axis="x")
plt.tight_layout()
plt.savefig(f"{OUT}/own_fit_points.png", dpi=150)
plt.close()

# 2. 지수 b 와 미해결 비율 감소 속도(표본 배수)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
bs = np.linspace(0.06, 0.9, 200)
ax.plot(bs, 2 ** (1 / bs), color=BL, label="절반으로 줄이기 2^(1/|b|)")
ax.plot(bs, 10 ** (1 / bs), color=RD, label="10배 줄이기 10^(1/|b|)")
for r in R["b와 표본 배수"]:
    if r["설정"] in ("MATH Llama-3-8B-Inst", "CodeContests Llama-3-8B-Inst", "MiniF2F Llama-3-8B-Inst", "GSM8K Llama-3-8B-Inst"):
        ax.scatter([-r["b"]], [r["미해결 비율을 절반으로 줄이는 표본 배수 2^(1/|b|)"]], color=BL, zorder=3)
        ax.annotate(r["설정"].split(" ")[0], (-r["b"], r["미해결 비율을 절반으로 줄이는 표본 배수 2^(1/|b|)"]), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
ax.set_yscale("log")
ax.set_ylim(1, 1e6)
ax.set_xlabel("|b|")
ax.set_ylabel("필요한 표본 배수")
ax.set_title("지수 b가 정하는 '더 풀기' 비용(식 3, 1-c ≈ k^b 근사)", fontsize=9.5)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(f"{OUT}/own_b_cost.png", dpi=150)
plt.close()

# 3. 검증기 오탐의 증폭 1-(1-f)^k
fig, ax = plt.subplots(figsize=(6.2, 3.8))
kk = np.arange(1, 251)
for f, c in [(0.0005, GY), (0.001, BL), (0.005, GN), (0.01, OR), (0.05, RD)]:
    ax.plot(kk, 1 - (1 - f) ** kk, color=c, label=f"f = {f}")
ax.axvline(250, color="k", lw=.6, ls=":")
ax.set_xscale("log")
ax.set_xlabel("표본 수 k")
ax.set_ylabel("틀린 표본이 하나라도 통과할 확률")
ax.set_title("단일 표본 오탐률 f가 coverage에 들어오는 양\n(독립 가정, 정답 표본이 하나도 없는 문항)", fontsize=9.5)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(f"{OUT}/own_fp_amplify.png", dpi=150)
plt.close()

# 4. 재시도 통제 팔의 기대 이득: p 별 pass@k - p
fig, ax = plt.subplots(figsize=(6.2, 3.8))
p = np.linspace(0, 1, 300)
for kk_, c in [(2, BL), (3, GN), (5, RD)]:
    ax.plot(p, 1 - (1 - p) ** kk_ - p, color=c, label=f"k = {kk_}")
ax.set_xlabel("한 시도의 성공 확률 p (시나리오별)")
ax.set_ylabel("다시 뽑아서 생기는 이득 pass@k - p")
ax.set_title("같은 호출 수 재시도 이득은 중간 p에서 크고\n천장(p=1)과 불가(p=0)에서 0", fontsize=9.5)
ax.legend(fontsize=8)
ax.grid(alpha=.3)
plt.tight_layout()
plt.savefig(f"{OUT}/own_retry_gain.png", dpi=150)
plt.close()
print("ok")
