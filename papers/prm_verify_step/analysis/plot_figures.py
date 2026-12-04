"""그래프 세 장 (matplotlib). digitize_results.json과 minimal_impl.py를 쓴다.
  own_fig3_bestofn.png : 그림 3의 PRM·ORM·다수결 곡선을 벡터에서 읽어 다시 그림
  own_verifier_tail.png: 검증기 모형별 best-of-N 정답률(같은 분산 / 오답 꼬리가 두꺼운 경우 / 이진 검증기)
  own_active_learning.png: 그림 4a의 균일 라벨링과 능동 학습 곡선, 로그-선형 적합과 같은 정답률의 데이터 배율
실행: python3 -I analysis/plot_figures.py   (matplotlib, numpy, scipy; 같은 폴더의 minimal_impl.py)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as mi

for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
D = json.load(open(HERE / "digitize_results.json"))
BLUE, RED, GRAY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#888888", "#2e8b57", "#d9772b"

# 1
f3 = D["fig3"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for k, c in (("PRM", ORANGE), ("ORM", BLUE), ("다수결", GRAY)):
    ax.plot(f3[k]["N"], f3[k]["pct"], "-o", ms=3, color=c, label=k)
ax.set_xscale("log"); ax.set_xlabel("N (문제당 풀이 수)"); ax.set_ylabel("MATH 500문항 정답률 (%)")
ax.set_title("그림 3 판독: 마지막 점 78.2 / 72.4 / 69.6과 일치", fontsize=10)
ax.grid(alpha=.25); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "own_fig3_bestofn.png", dpi=150); plt.close(fig)

# 2
Ns = np.unique(np.round(np.logspace(0, 4.3, 60)).astype(int))
fig, ax = plt.subplots(figsize=(6.6, 4.2))
a = dict(p=0.1, mu_c=2.0, sd_c=1.0, mu_w=0.0, sd_w=1.0)
b = dict(p=0.1, mu_c=3.0, sd_c=1.0, mu_w=0.0, sd_w=1.5)
ax.plot(Ns, [mi.best_of_n_binormal(n=n, **a) for n in Ns], color=GREEN, label="정규 점수, 같은 분산 (AUC 0.921)")
ax.plot(Ns, [mi.best_of_n_binormal(n=n, **b) for n in Ns], color=RED, label="정규 점수, 오답 sd 1.5 (AUC 0.952)")
ax.plot(Ns, [mi.best_of_n_binary(0.1, 0.9, 0.05, n) for n in Ns], color=BLUE, label="이진 검증기 (재현율 0.9, 오수락 0.05)")
ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("N"); ax.set_ylabel("정답을 고를 확률 (문제 통과율 p = 0.1)")
ax.set_title("검증기가 좋아도 N을 키우면 꼬리가 정한다 (정확 계산)", fontsize=10)
ax.grid(alpha=.25); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "own_verifier_tail.png", dpi=150); plt.close(fig)

# 3
al = D["fig4a"]["PRM + 능동 학습"]; un = D["fig4a"]["PRM (PRM_large 과정 감독)"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for d, c, lab in ((un, BLUE, "균일 라벨링 (PRM_large 과정 감독)"), (al, RED, "능동 학습")):
    x, y = np.array(d["x_per_problem"]), np.array(d["pct"])
    ax.plot(x, y, "o", color=c, label=lab)
    s, i = np.polyfit(np.log10(x), y, 1)
    xx = np.logspace(0, 2.4, 50)
    ax.plot(xx, i + s * np.log10(xx), "-", color=c, lw=1)
ax.set_xscale("log"); ax.set_xlabel("문제당 라벨한 풀이 수"); ax.set_ylabel("best-of-500 정답률 (%)")
ax.set_title("그림 4a 판독: 같은 정답률의 데이터 배율은 2.0-3.0 (정답률에 따라)", fontsize=9)
ax.grid(alpha=.25); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_active_learning.png", dpi=150); plt.close(fig)
print("ok")
