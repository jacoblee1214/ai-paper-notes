"""GeoSR 분석 그래프 세 장 (matplotlib). recompute_results.json을 읽는다. 논문 그림은 쓰지 않는다.
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "analysis"))
from table2_data import *  # noqa

for name in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, BLUE, ORANGE, GRID = "#1b1b1a", "#55544f", "#1f5fae", "#c8661a", "#dcdad3"
R = json.load(open(ROOT / "analysis" / "recompute_results.json"))


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# 1. 잡음 바닥: 차이와 95% 반폭(상관 0.5, 0.9)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, key, title, labs in [
    (axes[0], "dynamic_n1450", "DSR-Bench 동적 (n=1450, 평균 = 문항 단위 정확도)", [0, 1, 2, 3]),
    (axes[1], "static_avg_of_8_upper_bound", "VSI-Bench 정적 (n=5130, 8과제 평균, 분산 상한)", [0, 1, 2, 3]),
]:
    rows = [R["B_sampling"][key][i] for i in labs]
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        ax.plot([r["diff_pts"] - r["need_pts_rho0.5"], r["diff_pts"] + r["need_pts_rho0.5"]], [y, y], color="#b9c8de", lw=7, solid_capstyle="butt")
        ax.plot([r["diff_pts"] - r["need_pts_rho0.9"], r["diff_pts"] + r["need_pts_rho0.9"]], [y, y], color=BLUE, lw=3, solid_capstyle="butt")
        ax.plot(r["diff_pts"], y, "o", color=INK, ms=6)
        ax.text(r["diff_pts"], y + 0.28, f'{r["diff_pts"]:+.1f}', ha="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"].replace(" (", "\n(") for r in rows], fontsize=8.5, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=10)
    ax.set_xlabel("정확도 차 (점). 진한 막대 = 95% 반폭(상관 0.9), 연한 막대 = 상관 0.5", fontsize=8.5, color=MUTED)
    clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_noise_floor.png", dpi=150)
plt.close(fig)

# 2. 분해: 제로샷 -> 기하 없는 미세조정 -> GeoSR, 그리고 게재 최고 기준선
D = R["D_decomposition"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
for ax, key, title, ref_name, ref_val in [
    (axes[0], "dynamic", "DSR-Bench (동적)", "GSM(게재)", T2["GSM"][13]),
    (axes[1], "static", "VSI-Bench (정적)", "VG-LLM(게재)", T1["VG-LLM"][8]),
]:
    d = D[key]
    vals = [d["zero_shot_qwen2.5vl_7b"], d["f_no_geo_finetuned"], d["a_full"]]
    names = ["Qwen2.5-VL-7B\n(미세조정 전)", "기하 없는\n미세조정 (f)", "GeoSR (a)"]
    cols = ["#b9b7ae", "#7f9fc9", BLUE]
    ax.bar(range(3), vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=10, color=INK)
    ax.axhline(ref_val, color=ORANGE, lw=1.4, ls="--")
    ax.text(-0.4, ref_val + 1.0, f"{ref_name} {ref_val:.1f}", ha="left", fontsize=8.5, color=ORANGE)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=8.5, color=INK)
    ax.set_ylim(0, max(vals) + 10)
    ax.set_title(f'{title}: 미세조정 +{d["gain_finetune_no_geo"]:.1f}, GeoSR 추가 +{d["gain_geosr_over_no_geo"]:.1f}', fontsize=10, color=INK, loc="left")
    clean(ax)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig(FIG / "own_decomposition.png", dpi=150)
plt.close(fig)

# 3. 표 재계산: 평균 열 불일치
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
t = R["A_recompute"]["table2_weighted_vs_unweighted"]
t4 = R["A_recompute"]["table4_weighted_vs_unweighted"]
own = {k: v["diff_weighted"] for k, v in t4.items()}
others = {k: v["diff_weighted"] for k, v in t.items() if k not in ("GeoSR",)}
items = [(k, v, ORANGE) for k, v in others.items()] + [(k, v, BLUE) for k, v in own.items()]
ys = list(range(len(items)))[::-1]
for y, (k, v, c) in zip(ys, items):
    ax.plot(v, y, "o", color=c, ms=6)
ax.set_yticks(ys)
ax.set_yticklabels([k for k, _, _ in items], fontsize=7.5, color=INK)
ax.axvline(0, color=MUTED, lw=1)
ax.axvspan(-0.1, 0.1, color="#eef3fa", zorder=0)
ax.set_title("표 2·4 평균: 공개 문항 수 가중 재계산 - 인쇄값 (점)\n주황 = 게재 기준선, 파랑 = 저자 변형 6개(회색 띠 = 반올림 허용 ±0.1)", fontsize=9, color=INK, loc="left")
clean(ax)
ax = axes[1]
t1 = R["A_recompute"]["table1_mean_of_8"]
names = list(t1)
ys = list(range(len(names)))[::-1]
for y, k in zip(ys, names):
    ax.plot(t1[k]["diff"], y, "o", color=BLUE if k in ("GeoSR", "VG-LLM") else ORANGE, ms=6)
ax.set_yticks(ys)
ax.set_yticklabels(names, fontsize=8, color=INK)
ax.axvline(0, color=MUTED, lw=1)
ax.axvspan(-0.1, 0.1, color="#eef3fa", zorder=0)
ax.set_title("표 1 평균: 8과제 단순 평균 재계산 - 인쇄값 (점)\n불일치 3행(Qwen2.5-VL 7B·72B, Spatial-MLLM)은 인용된 행", fontsize=9, color=INK, loc="left")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_table_check.png", dpi=150)
plt.close(fig)
print("figures written")
