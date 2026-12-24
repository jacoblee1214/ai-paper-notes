"""우리가 그린 그래프 세 장(논문 그림은 쓰지 않음). 입력: recompute_results.json, recompute.py의 표 값
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b"

# 1. 사람 평가(표 3): n을 모르므로 n=10, 20, 50 가정별 Wilson 구간
fig, ax = plt.subplots(figsize=(8.6, 4.2))
ns = [10, 20, 50]
for j, n in enumerate(ns):
    h = rc["S4_human_study"][f"n={n}"]
    for k, (key, col, off) in enumerate((("CEC", BLUE, -0.12), ("Direct", ORG, 0.12))):
        lo, hi = h[f"wilson_top1_{key}"]
        p = 0.6 if key == "CEC" else 0.3
        ax.errorbar(j + off, p, yerr=[[p - lo], [hi - p]], fmt="o", color=col, capsize=4, label=("CEC 선택" if j == 0 and key == "CEC" else ("Direct·RaR 선택" if j == 0 else None)))
ax.axhline(1 / 8, color="k", ls="--", lw=1, label="무작위(1/8)")
ax.set_xticks(range(3))
ax.set_xticklabels(["n=10", "n=20", "n=50 (25표본×2명 가정)"])
ax.set_ylim(0, 1)
ax.set_ylabel("top-1 일치율 (95% Wilson)")
ax.set_title("표 3의 top-1: 표본 수를 알 수 없어 세 가정으로 구간을 냄 (n=25는 0.30이 정수가 아님)", fontsize=10)
ax.legend(loc="upper right", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_human_top1_intervals.png"), dpi=150)
plt.close(fig)

# 2. CEC 차이(IEC - 비교 대상)의 95% 구간: 보수적(n=350, 독립) 대 낙관적(n=2800, 상관 0.8)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
pairs = [("flat", "RaR"), ("flat", "Direct"), ("nonflat", "RaR"), ("nonflat", "Direct"), ("nonflat", "IEC_w/o_GC")]
labels = ["flat: vs RaR", "flat: vs Direct", "non-flat: vs RaR", "non-flat: vs Direct", "non-flat: vs GC 없음"]
for ax, (sname, ttl) in zip(axes, [("conservative_n350_rho0", "보수적: n=350, 상관 0"), ("optimistic_n2800_rho0.8", "낙관적: n=2800, 상관 0.8")]):
    rows = {(r["ref"], r["vs"]): r for r in rc["S5_benchmark_noise"][sname]["CEC_rows"]}
    for i, key in enumerate(pairs):
        r = rows[key]
        se = abs(r["diff"] / r["z"])
        ax.errorbar(r["diff"], i, xerr=1.96 * se, fmt="o", color=BLUE if r["p"] < 0.05 else RED, capsize=4)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels(labels)
    ax.set_title(ttl, fontsize=10)
    ax.set_xlabel("CEC 차이 (IEC - 비교 대상, 음수가 IEC 우세)")
axes[0].invert_yaxis()
fig.suptitle("CEC 차이의 95% 구간(표의 ±를 프롬프트 수준 표준편차로 읽은 경우와 출력 수준으로 읽은 경우, 파랑 = 0 제외)", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cec_intervals.png"), dpi=150)
plt.close(fig)

# 3. 범주별 CEC와 범주 크기 가중 평균 (표 8·9)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
models = ["Baseline", "Direct", "RaR", "IEC"]
cols = [GREY, ORG, RED, BLUE]
cats = ["top", "lower", "dress", "all"]
cn = {"top": 79, "lower": 122, "dress": 149}
for ax, ref in zip(axes, ["flat", "nonflat"]):
    d = rc["S3c_cec_by_category"][ref]
    for m, (mdl, col) in enumerate(zip(models, cols)):
        vals = [d[mdl][c] for c in ["top", "lower", "dress"]]
        cw = sum(cn[c] * d[mdl][c] for c in cn) / 350
        vals += [d[mdl]["all"], cw]
        x = np.arange(5)
        ax.bar(x + (m - 1.5) * 0.2, vals, 0.2, color=col, label=mdl if ref == "flat" else None)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["top(79)", "lower(122)", "dress(149)", "표의 all", "범주 크기\n가중 평균"], fontsize=8.5)
    ax.set_ylim(4, 6.6)
    ax.set_title("flat 참조" if ref == "flat" else "non-flat 참조", fontsize=10)
axes[0].set_ylabel("CEC (낮을수록 좋음)")
axes[0].legend(fontsize=8.5, ncol=2)
fig.suptitle("범주별 CEC와 'all' 행: 표의 all은 dress 행에 가깝고 범주 크기 가중 평균과 다름 (표 8, 9)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cec_by_category.png"), dpi=150)
plt.close(fig)
print("figures written")
