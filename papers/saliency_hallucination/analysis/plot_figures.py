"""recompute_results.json과 논문 인쇄 표로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다(arXiv 라이선스가 CC BY-NC-SA라 게시 불가).
실행: python3 -I analysis/plot_figures.py
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2a7f4f"


def ci(p1, p2, n, rho):
    v = (p1 * (1 - p1) + p2 * (1 - p2) - 2 * rho * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))) / n
    return 1.96 * math.sqrt(v) * 100


# 1. CHAIR_S 개선과 95% 구간 (표본 수 가정 두 가지, 항목 상관 0과 0.5)
rows = [r for r in d["two_prop_tests"] if r["metric"] == "CHAIR_S"]
keys = []
for r in rows:
    k = (r["model"], r["variant"])
    if k not in keys:
        keys.append(k)
fig, ax = plt.subplots(figsize=(8.6, 5.6))
ypos = np.arange(len(keys))[::-1]
for (k, y) in zip(keys, ypos):
    sel = {(r["n"], r["rho"]): r for r in rows if (r["model"], r["variant"]) == k}
    diff = -sel[(500, 0.0)]["diff_pp"]
    p1, p2 = sel[(500, 0.0)]["base"] / 100, sel[(500, 0.0)]["value"] / 100
    ax.errorbar(diff, y + 0.14, xerr=ci(p1, p2, 500, 0.0), fmt="o", color=RED, capsize=3, label="n=500, 독립(보수적)")
    ax.errorbar(diff, y - 0.14, xerr=ci(p1, p2, 1000, 0.5), fmt="s", color=BLUE, capsize=3, label="n=1000, 짝지음 ρ=0.5")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{m} {v}" for m, v in keys], fontsize=8.5)
ax.set_xlabel("CHAIR_S 감소폭 (%p, 기준선 - 방법) 과 95% 구간")
h, l = ax.get_legend_handles_labels()
ax.legend(h[:2], l[:2], fontsize=8.5, loc="lower right")
ax.set_title("표 2의 CHAIR_S 개선: 구간이 0을 가로지르는 비교가 많음 (n은 논문에 없어 가정)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_chair_ci.png"), dpi=150)
plt.close(fig)

# 2. 표 4의 평균·표준편차로 그린 분포와 최상위 구간 [0.9, 1.0]
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharey=False)
x = np.linspace(-0.2, 1.2, 600)
for ax, (m, v) in zip(axes, d["table4_implied"].items()):
    T4 = {"LLaVA-v1.5-7B": (0.472, 0.136, 0.193, 0.087), "Qwen2-VL-7B": (0.664, 0.158, 0.355, 0.103),
          "InternVL-7B": (0.508, 0.124, 0.224, 0.095)}[m]
    mc, sc, mh, sh = T4
    ax.plot(x, np.exp(-0.5 * ((x - mc) / sc) ** 2) / (sc * math.sqrt(2 * math.pi)), color=BLUE, label="정답 토큰")
    ax.plot(x, np.exp(-0.5 * ((x - mh) / sh) ** 2) / (sh * math.sqrt(2 * math.pi)), color=RED, label="환각 토큰")
    ax.axvspan(0.9, 1.0, color=GREY, alpha=0.25)
    ax.set_xlim(-0.1, 1.1)
    ax.set_title(f"{m}\n정규 가정 AUROC {v['AUROC_if_normal']:.3f}", fontsize=9.5)
    ax.set_xlabel("saliency (회색 = [0.9, 1.0] 구간)")
axes[0].set_ylabel("밀도(정규 근사)")
axes[0].legend(fontsize=8)
fig.suptitle("표 4(평균 ± 표준편차)만으로 그린 분포: 최상위 구간에 환각 토큰이 거의 없는데 그림 8(b)는 그 구간 환각률을 18-28%로 적음", fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(OUT, "own_table4_density.png"), dpi=150)
plt.close(fig)

# 3. 행 L2 정규화 saliency의 J 평균 상한
n = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.plot(n, 1 / np.sqrt(n), color=BLUE, label="상한 1/√|J| (코시-슈바르츠)")
ax.axhline(0.472, color=RED, ls="--", label="표 4 LLaVA 정답 토큰 평균 0.472")
ax.axhline(0.193, color=ORANGE, ls="--", label="표 4 LLaVA 환각 토큰 평균 0.193")
ax.set_xlabel("평균에 들어가는 이전 출력 토큰 수 |J|")
ax.set_ylabel("J 위치 평균 saliency의 최댓값")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8.5)
ax.set_title("식 5-6: 출력이 길어질수록 같은 눈금의 상한이 줄어듦", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_row_l2_bound.png"), dpi=150)
plt.close(fig)

# 4. SGRS 후보 하나의 saliency 계산에 필요한 연산 대 보고된 토큰당 지연
la = d["latency_arithmetic"]
fig, ax = plt.subplots(figsize=(6.8, 4.0))
labels = ["보고된 토큰당 지연\n(30.8 ms)", "A100 이론 하한\n(100% 이용)", "H100 이론 하한\n(100% 이용)"]
vals = [30.8, la["A100_fp16_dense_312TFLOPs"]["ms_at_100pct_peak"], la["H100_fp16_dense_989TFLOPs"]["ms_at_100pct_peak"]]
ax.bar(labels, vals, color=[GREY, RED, ORANGE])
for i, v in enumerate(vals):
    ax.text(i, v + 1, f"{v:.1f} ms", ha="center", fontsize=9)
ax.set_ylabel("토큰당 ms (후보 1개 saliency 계산만)")
ax.set_title(f"공개 코드 경로 가정: 후보 1개당 약 {la['per_candidate_TFLOP']:.0f} TFLOP", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_latency_floor.png"), dpi=150)
plt.close(fig)
print("wrote 4 figures to", OUT)
