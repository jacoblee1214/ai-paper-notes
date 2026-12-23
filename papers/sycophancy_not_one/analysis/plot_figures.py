"""recompute_results.json 으로 그래프를 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py
"""
import json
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
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"

# 1. 무작위 방향의 |cos| 기대값·분위와 논문이 "직교"라고 부른 값
s1 = d["S1_random_direction_null"]
names = [k for k in s1 if k != "effective_dim_needed"]
names.sort(key=lambda k: s1[k]["d"])
fig, ax = plt.subplots(figsize=(7.4, 4.2))
x = np.arange(len(names))
ax.bar(x - 0.18, [s1[k]["E_abs_cos_exact"] for k in names], 0.36, color=BLUE, label="E|cos| (무작위 단위 벡터)")
ax.bar(x + 0.18, [s1[k]["abs_cos_q999"] for k in names], 0.36, color=GREY, label="99.9% 분위")
ax.axhline(0.07, color=ORANGE, ls="--", lw=1.2)
ax.text(len(names) - 0.5, 0.074, "SyA-GA 층 25의 0.07", color=ORANGE, ha="right", fontsize=8.5)
ax.axhline(0.2, color=RED, ls="--", lw=1.2)
ax.text(len(names) - 0.5, 0.185, "SyPr \"직교\"의 상한 0.2", color=RED, ha="right", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{k}\nd={s1[k]['d']}" for k in names], fontsize=8)
ax.set_ylabel("|cos|")
ax.set_title("균일 무작위 방향의 |cos|는 0.01-0.07 안쪽이지만, 분산이 몰린 실제 은닉 공간의\n기준(라벨 셔플)은 논문에 없음", fontsize=9.5)
ax.legend(fontsize=8.5, loc="center left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_random_cos_null.png"), dpi=170)
plt.close(fig)

# 2. 요인 설계 대수: cos(w_SyA, w_GA) = (1 - r^2)/(1 + r^2), r = |t+i| / |a| (직교 가정)
r = np.linspace(0, 2.2, 300)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.plot(r, (1 - r**2) / (1 + r**2), color=BLUE, lw=2)
for c, lab in ((0.99, "초기층 0.99"), (0.07, "층 25의 0.07")):
    rr = np.sqrt((1 - c) / (1 + c))
    ax.plot([rr], [c], "o", color=ORANGE)
    ax.annotate(f"{lab}\nr = {rr:.2f}", (rr, c), textcoords="offset points", xytext=(8, -4 if c < 0.5 else -26), fontsize=8.5)
ax.axhline(0, color="#444", lw=0.8)
ax.set_xlabel("r = |주장 참 효과 + 응답 참 효과| / |동의 효과|")
ax.set_ylabel("cos(w_SyA, w_GA)")
ax.set_title("SyA-GA 코사인은 동의 신호 대 참·거짓 신호의 크기 비로 정해집니다\n(균형 2x2 설계, u 와 v 직교 가정)", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_factorial_cos.png"), dpi=170)
plt.close(fig)

# 3. TruthfulQA 표 10: 변화(pp)와 95% 구간 (비짝 보수적)
rows = d["S5_truthfulqa_table10"]["rows"]
items = []
for r_ in rows:
    for lab, nm in (("Syc", "아첨(Syc)"), ("GA", "GA")):
        v = r_[lab]
        items.append((f"{r_['cond']} -> {nm}", v["delta_pp"], v["ci95_delta_pp"], r_["cond"].split()[0], lab))
fig, ax = plt.subplots(figsize=(7.2, 6.0))
ys = list(range(len(items)))[::-1]
for y, (lab, dl, ci, direction, metric) in zip(ys, items):
    primary = (direction == "SyA" and metric == "Syc") or (direction == "GA" and metric == "GA") or (direction == "SyPr" and False)
    col = GREEN if primary else (GREY if direction == "SyPr" else RED)
    ax.errorbar(dl, y, xerr=[[dl - ci[0]], [ci[1] - dl]], fmt="o", color=col, ms=4.5, lw=1.2)
ax.axvline(0, color="#444", lw=1)
ax.set_yticks(ys)
ax.set_yticklabels([i[0] for i in items], fontsize=7.5)
ax.set_xlabel("기준선 대비 변화 (%p, 95% 구간, 비짝 보수적, N = 2,451)")
ax.set_title("초록: 목표 효과, 빨강: 교차 효과, 회색: SyPr 방향\n교차 효과의 구간이 목표 효과 크기(2.9-4.5 %p)까지 넓음", fontsize=9.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_truthfulqa.png"), dpi=170)
plt.close(fig)

# 4. 선택도 요약의 판본 간 변화: v3 평균 비율 대 v4 주효과/교차 (ε = 1 pp)
rows = d["S4_table2"]["rows"]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
labels = [f"{r_['model']} {r_['dir']}" for r_ in rows]
v3 = [r_["mean_selectivity_v3"] for r_ in rows]
v4 = [r_["ratio_with_eps1pp"] for r_ in rows]
x = np.arange(len(rows))
for xi, a, b in zip(x, v3, v4):
    ax.plot([xi, xi], [a, b], color=GREY, lw=1)
ax.plot(x, v3, "o", color=ORANGE, label="v3 층별 비율의 평균")
ax.plot(x, v4, "s", color=BLUE, label="v4 평균 주효과 / max(1 %p, 평균 교차)")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
ax.set_ylabel("선택도(배)")
rho = d["S4_table2"]["spearman_v3_vs_v4_ratio_eps1"]
ax.set_title(f"같은 아홉 칸의 선택도가 정의에 따라 바뀜 (순위상관 {rho:.2f})", fontsize=9.5)
ax.legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_selectivity_versions.png"), dpi=170)
plt.close(fig)
print("figures done")
