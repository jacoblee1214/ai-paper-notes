"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: tables.py, recompute_results.json, elo_rounds_*.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tables import *  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
COL = {"8B-Thinking": "#7a8aa0", "8B-unified": "#1f5fae", "14B-Thinking": "#c0392b"}
TARGET = {"ArenaHard": 1, "IFEval": 2, "IFBench": 2, "AIME24": 3, "AIME25": 3, "LCBv5": 4, "LCBv6": 4, "SWE-V": 5}

# 1. 단계별 궤적: 표적 단계 강조
fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.2))
for ax, b in zip(axs.ravel(), ["ArenaHard", "IFEval", "IFBench", "AIME25", "LCBv6", "SWE-V"]):
    t = TARGET[b]
    ax.axvspan(t - 0.5, t + 0.5, color="#f3e9c6", alpha=0.7, lw=0)
    for m in MODELS:
        ax.plot(range(6), VAL[m][b], "-o", ms=4, color=COL[m], label=m)
    ax.set_xticks(range(6))
    ax.set_xticklabels(["SFT", "RLHF", "IF", "Math", "Code", "SWE"], fontsize=8)
    ax.set_title(f"{b} (n={BENCH_N[b][0]}, avg@{BENCH_N[b][1]})", fontsize=10)
    ax.grid(alpha=0.25)
axs[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("단계별 점수(표 2, 4–8). 노란 띠 = 그 벤치마크를 직접 겨냥한 단계", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT, "own_stage_trajectories.png"), dpi=150)
plt.close(fig)

# 2. 변화량 히트맵과 표본 오차 판정 (8B unified, 14B-Thinking)
rows = R["B_delta_rows"]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, m in zip(axs, ["8B-unified", "14B-Thinking"]):
    mat = np.zeros((len(BENCH), 5))
    cl = [[None] * 5 for _ in BENCH]
    for r in rows:
        if r["model"] != m:
            continue
        i = BENCH.index(r["bench"]); j = STAGES.index(r["stage"]) - 1
        mat[i, j] = r["delta"]; cl[i][j] = r["class"]
    im = ax.imshow(mat, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
    for i in range(len(BENCH)):
        for j in range(5):
            c = cl[i][j]
            txt = f"{mat[i, j]:+.1f}"
            mark = {"above": "●", "ambiguous": "◐", "within": "○"}[c]
            ax.text(j, i, f"{txt}\n{mark}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(mat[i, j]) > 8 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(STAGES[1:], fontsize=9)
    ax.set_yticks(range(len(BENCH))); ax.set_yticklabels(BENCH, fontsize=9)
    ax.set_title(m, fontsize=11)
fig.suptitle("직전 단계 대비 변화(점). ● 표본 오차 위  ◐ 가정에 따라 다름  ○ 표본 오차 안 (03 §2의 기준)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(os.path.join(OUT, "own_delta_heatmap.png"), dpi=150)
plt.close(fig)

# 3. Elo: 라운드별 8B 대 14B
e8 = json.load(open(os.path.join(HERE, "elo_rounds_8B.json")))
e14 = {x[0]: x for x in json.load(open(os.path.join(HERE, "elo_rounds_14B.json")))}
import re
fig, ax = plt.subplots(figsize=(5.6, 5.4))
for x in e8:
    icpc = bool(re.search(r"Div\. ?[34]|Educational", x[0]))
    ax.scatter(x[5], e14[x[0]][5], c="#c0392b" if icpc else "#1f5fae", s=22, alpha=0.8,
               marker="s" if icpc else "o")
ax.plot([900, 2700], [900, 2700], "k--", lw=0.8)
ax.scatter([], [], c="#1f5fae", marker="o", label="점수형 라운드 34개")
ax.scatter([], [], c="#c0392b", marker="s", label="ICPC형(Div.3·4, Educational) 17개")
ax.set_xlabel("8B 라운드 Elo (표 21)"); ax.set_ylabel("14B-Thinking 라운드 Elo (표 22)")
f = R["F_elo"]
ax.set_title(f"51개 라운드: 평균 {f['mean_8B']:.0f} 대 {f['mean_14B']:.0f}, 짝 차이 {f['paired_diff_mean']:.0f}\n부트스트랩 95% [{f['paired_diff_boot_CI'][0]:.0f}, {f['paired_diff_boot_CI'][1]:.0f}]", fontsize=9.5)
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_elo_rounds.png"), dpi=150)
plt.close(fig)

# 4. SWE RL 절제(표 12, 13): 점과 SE 범위
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (T, ttl) in zip(axs, [(T12, "표 12: 보상 함수"), (T13, "표 13: 최대 프롬프트 길이")]):
    keys = sorted(T)
    for off, col, lab, c in ((0.0, 1, "정답 위치(GT)", "#1f5fae"), (0.15, 3, "top-4 위치", "#c0392b")):
        y = [T[k][col] for k in keys]
        p = np.mean(y) / 100
        lo = 100 * np.sqrt(p * (1 - p) / (500 * 4)); hi = 100 * np.sqrt(p * (1 - p) / 500)
        ax.errorbar(np.arange(len(keys)) + off, y, yerr=hi, fmt="none", ecolor=c, alpha=0.35, capsize=3)
        ax.errorbar(np.arange(len(keys)) + off, y, yerr=lo, fmt="o", color=c, label=lab + " (가는 막대=SE 하한, 옅은 막대=SE 상한)", capsize=2)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([T[k][0] for k in keys], fontsize=7.5, rotation=18, ha="right")
    ax.set_title(ttl, fontsize=10); ax.grid(alpha=0.25)
axs[0].set_ylabel("SWE-bench Verified avg@4 (%)")
axs[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_swe_ablation.png"), dpi=150)
plt.close(fig)
print("ok")
