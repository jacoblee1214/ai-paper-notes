"""우리가 그리는 그래프 4장 (논문 그림은 쓰지 않는다). 세 개의 *_results.json을 읽는다.
실행: python3 analysis/plot_figures.py   (matplotlib)   -> report/figures/own_*.png
"""
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#0072b2", "#e69f00", "#7f7f7f", "#d55e00", "#009e73"

T = json.load(open(HERE / "theory_check_results.json"))
P = json.load(open(HERE / "recompute_paths_results.json"))
C = json.load(open(HERE / "table_checks_results.json"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 정리 1: 정확한 기대 평가 횟수 대 n^s* 대 2^n, 그리고 지수의 n 의존
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
rows = T["T1cd"]
x = range(len(rows))
w = 0.26
a.bar([i - w for i in x], [r["two_pow_n"] for r in rows], w, color=GREY, label="2^n (전수 탐색)")
a.bar([i for i in x], [r["exact_expected_evals"] for r in rows], w, color=BLUE, label="모형의 정확한 기대 평가 횟수")
a.bar([i + w for i in x], [r["n_pow_s_star"] for r in rows], w, color=ORANGE, label="논문 상한의 n^floor(s*)")
a.set_yscale("log")
a.set_xticks(list(x))
a.set_xticklabels([f"{r['model']}\nn={r['n']}\np={r['p']}" for r in rows], fontsize=8)
a.set_ylabel("블록 하나의 부분집합 평가 횟수 (로그)")
a.set_title("논문의 (n, p)에서 상한 n^floor(s*)가 2^n보다 큰 경우가 5개 중 4개", fontsize=9)
a.legend(fontsize=7.5, loc="upper right")
for p, col in zip(("0.02", "0.05", "0.2"), (BLUE, ORANGE, GREEN)):
    d = T["T1e_asymptotics"][p]
    ns = sorted(int(k) for k in d["by_n"])
    b.plot(ns, [d["by_n"][str(n)]["log_evals_over_log_n"] for n in ns], "o-", color=col, label=f"p={p}")
    b.axhline(d["s_star_floor"], color=col, ls="--", lw=0.9)
    b.text(ns[-1], d["s_star_floor"] + 0.08, f"floor(s*)={d['s_star_floor']}", color=col, ha="right", fontsize=7.5)
b.set_xscale("log")
b.set_xlabel("n (블록당 경로 노드 수)")
b.set_ylabel("log(기대 평가 횟수) / log n")
b.set_title("p를 고정하고 n을 키우면 지수가 floor(s*)를 넘어 계속 올라간다\n(점선이 논문이 주장한 상수 지수)", fontsize=9)
b.legend(fontsize=8)
save(fig, "own_thm1_growth")

# 2) 정리 2: 식 (4)의 신뢰도 대 관측 적중률, 관측한 합집합 전체 덮개 비율
fig, ax = plt.subplots(figsize=(10.5, 4.3))
keys = list(T["T2"].keys())
hit = {}
for k in keys:
    m, d = k.split("|")
    hit[k] = C["CPT_hit_wilson"][k]["k"] / C["CPT_hit_wilson"][k]["N"]
xs = range(len(keys))
w = 0.27
ax.bar([i - w for i in xs], [T["T2"][k]["reliability_eq4"] for k in keys], w, color=ORANGE, label="식 (4)에 관측 k, s_avg, n, p를 넣은 값")
ax.bar([i for i in xs], [T["T2"][k]["frac_blocks_union_equals_all_nodes_observed"] for k in keys], w, color=GREY, label="합집합이 블록 노드를 전부 덮은 (표본, 블록) 비율")
ax.bar([i + w for i in xs], [hit[k] for k in keys], w, color=BLUE, label="표 A의 CPT 적중률")
ax.set_xticks(list(xs))
ax.set_xticklabels([k.replace("|", "\n") for k in keys], fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_title("관측 적중률은 0.95–0.99인데, 정리 2의 기작(합집합이 블록을 다 덮음)은 (표본, 블록)의 6–28%에서만 일어난다", fontsize=9)
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
save(fig, "own_thm2_observed")

# 3) 표 E: Pythia-1b KNOWNS1000의 적중률과 Wilson 95% 구간 (N=83)
fig, ax = plt.subplots(figsize=(8.6, 4.0))
E = C["tableE"]
names = list(E.keys())
for i, n in enumerate(names):
    r = E[n]["k"] / E[n]["N"]
    lo, hi = E[n]["wilson95"]
    ax.bar(i, r, color=BLUE if n == "CPT" else GREY)
    ax.plot([i, i], [lo, hi], color="black", lw=1.2)
    ax.text(i, min(hi, 0.99) + 0.03, f"{E[n]['k']}/{E[n]['N']}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=8, rotation=20)
ax.set_ylim(0, 1.15)
ax.set_ylabel("적중률 (Wilson 95% 구간)")
ax.set_title("표 E: CPT 79/83과 PT(Top-all) 78/83은 한 표본 차이 (Fisher p = 1.0)", fontsize=9)
save(fig, "own_tableE_ci")

# 4) 그림 3에서 읽은 자기수리 점수 (그림에 적힌 평균과 중앙값. 표준편차 막대는 값이 적혀 있지 않아 옮기지 않았다)
fig_vals = {  # 그림 3에 인쇄된 값 (on-path 평균, on-path 중앙값, off-path 평균, off-path 중앙값)
    "GPT2-xs": (-0.328, -0.081, 0.089, 0.065),
    "Pythia-1b": (-0.208, -0.102, -0.057, -0.012),
    "Pythia-14m": (-0.559, -0.270, -0.251, -0.150),
}
fig, ax = plt.subplots(figsize=(8.6, 4.0))
w = 0.2
for i, (m, v) in enumerate(fig_vals.items()):
    ax.bar(i - 1.5 * w, v[0], w, color=RED, label="경로 위 평균" if i == 0 else None)
    ax.bar(i - 0.5 * w, v[1], w, color="#f2a98c", label="경로 위 중앙값" if i == 0 else None)
    ax.bar(i + 0.5 * w, v[2], w, color=BLUE, label="경로 밖 평균" if i == 0 else None)
    ax.bar(i + 1.5 * w, v[3], w, color="#8fc3e6", label="경로 밖 중앙값" if i == 0 else None)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(list(fig_vals.keys()))
ax.set_ylabel("자기수리 점수 (논문 그림 3에서 읽은 값)")
ax.set_title("경로 위 점수가 더 음수다. 음수는 '덜 보상됨'이 아니라 '직접 효과보다 더 많이 떨어짐'(간접 효과가 양수)을 뜻한다", fontsize=8.5)
ax.legend(fontsize=7.5, ncol=2)
save(fig, "own_selfrepair_read")
print("wrote figures to", OUT)
