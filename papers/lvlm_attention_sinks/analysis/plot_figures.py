"""공개 결과 CSV와 recompute_results.json으로 우리 그래프 다섯 장을 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다.
실행: python3 -I analysis/plot_figures.py
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
DATA = os.path.join(HERE, "released_data")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2a7f4f"
MM = ["CP", "FG", "IR", "LR", "Math", "ST"]
CV = ["Count", "Relation", "Depth", "Distance"]
GATES = [round(i / 10, 1) for i in range(11)]

grid = {}
for r in csv.DictReader(open(os.path.join(DATA, "llava15_oracle_grid.csv"))):
    grid[(r["subtask"], int(r["layer"]), float(r["s_vit"]))] = float(r["delta_acc"])
learned = {(r["subtask"], int(r["layer"])): float(r["delta_acc"])
           for r in csv.DictReader(open(os.path.join(DATA, "llava15_learned_gate_delta.csv")))}

# 1. 마지막 층 평탄 구간에서 MMStar 하위과제별 11개 게이트 값의 분포 (집계 불일치 진단)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
for s, c in zip(MM, [RED, BLUE, GREEN, ORANGE, GREY, "#6b4fa0"]):
    med = [st.median(grid[(s, L, g)] for g in GATES) for L in range(32)]
    lo = [min(grid[(s, L, g)] for g in GATES) for L in range(32)]
    hi = [max(grid[(s, L, g)] for g in GATES) for L in range(32)]
    ax.plot(range(32), med, color=c, lw=2 if s == "CP" else 1.2, label=s)
    if s == "CP":
        ax.fill_between(range(32), lo, hi, color=c, alpha=.15)
ax.axhline(0, color="#999", lw=.8)
ax.set_xlabel("LLM 층")
ax.set_ylabel("공개 격자의 Δ 정확도 (%p): 11개 게이트 중앙값")
ax.set_title("MMStar 하위과제별 오라클 격자 (CP는 띠로 최소–최대)", fontsize=10)
ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower left")
ax = axes[1]
x = list(range(11))
for s, c in zip(MM, [RED, BLUE, GREEN, ORANGE, GREY, "#6b4fa0"]):
    ax.plot(GATES, [grid[(s, 31, g)] for g in GATES], color=c, lw=2 if s == "CP" else 1.2, marker="o", ms=3, label=s)
ax.axhline(0, color="#999", lw=.8)
ax.set_xlabel("V-sink 키 배율 s (마지막 층 L31)")
ax.set_title("L31: 게이트를 바꿔도 CP는 -4.7~-5.1로 일정", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cp_offset.png"), dpi=160)
plt.close(fig)

# 2. 그림 5(b)(c) 재현: 4층 블록별 최고값, 논문 기준 대 L28-31 중앙값을 뺀 추정
fb = d["fig5_block_best_[paper_basis, offset_corrected]"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
blocks = list(fb["CP"].keys())
for ax, s, title in zip(axes, ["CP", "LR"], ["거친 지각(CP): 논문 그림 5(b)", "논리 추론(LR): 논문 그림 5(c)"]):
    p = [fb[s][b][0] for b in blocks]
    c = [fb[s][b][1] for b in blocks]
    xs = range(len(blocks))
    ax.bar([i - .2 for i in xs], p, .38, color=GREY, label="공개 CSV 그대로 (논문 기준)")
    ax.bar([i + .2 for i in xs], c, .38, color=BLUE, label="L28–31 중앙값을 뺀 추정")
    ax.axhline(0, color="#444", lw=.8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b.replace("L", "") for b in blocks], fontsize=8)
    ax.set_xlabel("층 블록")
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel("블록 안 최고 Δ (%p)")
axes[0].legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fig5_corrected.png"), dpi=160)
plt.close(fig)

# 3. 상수 게이트 통제 (CVBench, 집계 불일치 없음)
ctrl = d["cvbench_control_by_layer"]
Ls = list(range(3, 32))
fig, ax = plt.subplots(figsize=(8.6, 4.2))
ax.plot(Ls, [ctrl[str(L)]["oracle_per_task"] for L in Ls], color=GREY, lw=1.2, ls="--", label="과제별 오라클(11개 중 최대, 시험 선택)")
ax.plot(Ls, [ctrl[str(L)]["best_const"] for L in Ls], color=GREEN, lw=1.6, label="층마다 최적 상수 s (4과제 공통, 시험 선택)")
ax.plot(Ls, [ctrl[str(L)]["const_s0.5"] for L in Ls], color=ORANGE, lw=1.4, label="상수 s=0.5 (학습 게이트의 초기값과 같은 개입)")
ax.plot(Ls, [ctrl[str(L)]["learned"] for L in Ls], color=BLUE, lw=2.2, marker="o", ms=3, label="학습 게이트 LSG (입력 조건부)")
ax.axhline(0, color="#444", lw=.8)
ax.set_ylim(-9, 6)
ax.set_xlabel("LLM 층 (L2 제외: 학습 게이트 -7.3, s=0.5 -7.3)")
ax.set_ylabel("CVBench 4과제 평균 Δ (%p)")
ax.annotate("L10: 학습 +2.14\ns=0.5 +2.42", (10, 2.14), xytext=(12.5, 4.6), fontsize=8,
            arrowprops=dict(arrowstyle="-", color="#777"))
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_const_control.png"), dpi=160)
plt.close(fig)

# 4. 층별 학습 게이트 Δ와 선택 편향
lv = d["learned_per_layer_values"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
for ax, idx, name, se, col in [(axes[0], 0, "MMStar 6과제 평균 Δ", d["paired_se_by_discordance"], BLUE),
                               (axes[1], 1, "CVBench 4과제 평균 Δ", d["paired_se_by_discordance"], ORANGE)]:
    v = [lv[str(L)][idx] for L in range(32)]
    ax.bar(range(32), v, color=[col if L != 10 else RED for L in range(32)])
    key = "MMStar_macro6" if idx == 0 else "CVBench_macro4"
    lo, hi = se["0.02"][key], se["0.1"][key]
    ax.axhspan(-hi, hi, color="#000", alpha=.06)
    ax.axhspan(-lo, lo, color="#000", alpha=.08)
    ax.axhline(0, color="#444", lw=.8)
    ax.set_title(f"{name}: 32층 (빨강 L10)\n회색 띠 = 불일치율 2%·10% 가정의 ±1 SE", fontsize=9)
    ax.set_xlabel("LLM 층")
axes[0].set_ylabel("학습 게이트 Δ (%p)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_layer_selection.png"), dpi=160)
plt.close(fig)

# 5. CLEVR 탐침: 논문의 기준(5토큰 부분표본) 대 전체 일반 토큰
pr = defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, "clevr_probing_per_layer.csv"))):
    if r["value"] != "":
        pr[(r["attribute"], r["group"], int(r["layer"]))].append(float(r["value"]))
fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.5))
for ax, a in zip(axes, ["Count", "Size", "Color", "Shape"]):
    for g, c, lab, ls in [("vit", ORANGE, "V-sink", "-"), ("llm", GREEN, "L-sink", "-"),
                          ("ord_sub", GREY, "일반 5토큰(논문 기준)", "--"), ("ord", BLUE, "일반 전체 평균", "-")]:
        Ls_ = [L for L in range(32) if (a, g, L) in pr]
        ax.plot(Ls_, [st.mean(pr[(a, g, L)]) for L in Ls_], color=c, ls=ls, lw=1.6, label=lab)
    ax.set_title(a, fontsize=10)
    ax.set_xlabel("LLM 층")
axes[0].set_ylabel("탐침 지표(공개 CSV)")
axes[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_probe_ord_full.png"), dpi=160)
plt.close(fig)
print("ok")
