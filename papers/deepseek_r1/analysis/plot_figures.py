"""그래프 세 장 (matplotlib). digitize_results.json, benchmark_stats_results.json을 읽는다.
  own_r1zero_curves.png : 그림 1a, 1b를 판독해 다시 그림. 8.2k 단계(최대 길이 32,768 -> 65,536) 표시
  own_wait.png          : 그림 9의 반성 단어와 'wait' 빈도, 평균 길이로 나눈 값
  own_aime_ci.png       : AIME 2024(30문항) 점수와 문항 군집 Wilson 95% 구간, 표 8·16의 비교 대상
실행: python3 -I analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
D = json.load(open(HERE / "digitize_results.json"))
S = json.load(open(HERE / "benchmark_stats_results.json"))
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0392b", "#888888", "#2e8b57"

# ---------------------------------------------------------------- 1
pts = D["fig1a_points"]
st = np.array([p["step"] for p in pts]); p1 = np.array([p["pass1"] for p in pts]); c16 = np.array([p["cons16"] for p in pts])
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(st, p1, "-o", ms=3, color=BLUE, label="pass@1")
ax[0].plot(st, c16, "-o", ms=3, color=RED, label="cons@16 (그림 범례)")
ax[0].axhline(D["fig1a_calibration_checks"]["human_line_pct"], color=GREEN, lw=1, ls="--", label="사람 평균 37.8")
ax[0].axvline(8200, color=GRAY, lw=1, ls=":")
ax[0].text(8150, 12, "8.2k: 최대 길이 32,768 -> 65,536", fontsize=8, color=GRAY, ha="right")
ax[0].set_xlabel("RL 단계"); ax[0].set_ylabel("AIME 2024 (%)"); ax[0].set_ylim(10, 95)
ax[0].set_title("그림 1a 판독: 실행 한 번, 오차 띠 없음", fontsize=10); ax[0].legend(fontsize=8, loc="lower right"); ax[0].grid(alpha=.25)
L = D["fig1b_mean_length_tokens"]
xs = [int(k) for k in L]; ys = [L[k] for k in L]
ax[1].plot(xs, ys, "-o", ms=4, color=BLUE)
ax[1].axvline(8200, color=GRAY, lw=1, ls=":")
ax[1].set_xlabel("RL 단계"); ax[1].set_ylabel("응답 평균 길이 (토큰)")
ax[1].set_title("그림 1b 판독: 평균 길이 (8.2k 뒤 기울기 590 토큰/100단계)", fontsize=10); ax[1].grid(alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "own_r1zero_curves.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 2
a = D["fig9a_reflection_count"]; b = D["fig9b_wait_count"]
sa = np.array([p["step"] for p in a]); va = np.array([p["count"] for p in a])
sb = np.array([p["step"] for p in b]); vb = np.array([p["count"] for p in b])
fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
ax[0].plot(sa, va, "-o", ms=3, color=RED); ax[0].set_title("그림 9a 판독: 반성 단어 빈도", fontsize=10)
ax[1].plot(sb, vb, "-o", ms=3, color=BLUE); ax[1].set_title("그림 9b 판독: 'wait' 빈도", fontsize=10)
w = D["fig9b_wait_per_length_by_window_rel"]
ax[2].bar(list(w.keys()), list(w.values()), color=BLUE)
ax[2].set_title("'wait' 빈도 / 평균 길이 (8200-10400 = 1)", fontsize=10)
for k in (0, 1):
    ax[k].axvline(8200, color=GRAY, lw=1, ls=":"); ax[k].set_xlabel("RL 단계"); ax[k].grid(alpha=.25)
ax[2].set_xlabel("단계 구간"); ax[2].grid(alpha=.25, axis="y")
fig.tight_layout(); fig.savefig(FIG / "own_wait.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 3
A = S["S1_aime2024_cluster_uncertainty"]
names = ["R1", "o1-1217", "R1-Zero", "R1-Dev3", "R1-Dev2", "R1-Dev1", "o1-mini", "Distill-Qwen-32B", "Qwen2.5-32B-Zero", "V3", "GPT-4o"]
fig, ax = plt.subplots(figsize=(8.8, 4.8))
for i, n in enumerate(names):
    v = A[n]["pass1"]; lo, hi = A[n]["wilson95_if_30_independent_questions"]
    ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=BLUE, ecolor=GRAY, capsize=3)
    ax.text(hi + 1.5, i, f"{v:.1f}", va="center", fontsize=8)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel("AIME 2024 pass@1 (%), 막대는 문항 30개 군집 Wilson 95%"); ax.set_xlim(0, 105); ax.grid(alpha=.25, axis="x")
ax.set_title("AIME 2024는 30문항: 60 이상 모델들의 구간이 모두 겹칩니다", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_aime_ci.png", dpi=170); plt.close(fig)
print("wrote", [p.name for p in FIG.glob("own_*.png")])
