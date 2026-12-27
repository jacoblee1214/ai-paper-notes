"""results.json, 표 6(paper/paper.txt 대신 results.json 의 재계산 결과)과 minimal_impl 로 그래프 세 장을 ../figures/ 에 그린다.
논문 그림은 쓰지 않는다. 모든 그래프는 우리가 계산한 값으로 직접 그렸다."""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
sys.path.insert(0, str(here))
from minimal_impl import adapt_beta  # noqa: E402

fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)
R = json.load(open(here / "results.json"))
plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C1, C2, GR = "#1f6fb4", "#d9660a", "#555555"

# 1. 클립 밖으로 나간 표본의 비율이 클립으로 막히지 않는다 (정확한 기댓값 토이)
paths = R["ratio_unbounded_toy"]["paths"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for a, (lr, p) in zip(ax, paths.items()):
    s = list(range(len(p["r_action0"])))
    a.axhspan(0.8, 1.2, color="#cccccc", alpha=0.5, label="클립 범위 [0.8, 1.2]")
    a.plot(s, p["r_action0"], "o-", color=C1, label="행동 0 (A=+1) 의 r")
    a.plot(s, p["r_action2"], "s-", color=C2, label="행동 2 (A=-1) 의 r")
    a.set_title(f"학습률 {lr}"); a.set_xlabel("갱신 스텝 (최대 10)"); a.set_ylabel("r = π_θ/π_old")
ax[0].legend(fontsize=8, loc="upper left")
fig.suptitle("행동 0은 r>1.2 에서 자기 기울기가 0인데도 행동 2의 기울기로 계속 올라간다", fontsize=10)
fig.tight_layout(); fig.savefig(fig_dir / "own_ratio_unbounded.png", dpi=150); plt.close(fig)

# 2. 적응 β 규칙: d ∝ β^-2 모형에서의 d/d_targ 궤적
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.axhspan(1 / 1.5, 1.5, color="#cccccc", alpha=0.5, label="불감대 [1/1.5, 1.5]")
for rho0, col in ((1.8, C2), (4.0, C1), (7.0, GR)):
    beta, ds = 1.0, []
    for _ in range(12):
        d = rho0 / beta**2
        ds.append(d)
        beta = adapt_beta(beta, d, 1.0)
    ax.plot(range(12), ds, "o-", color=col, label=f"시작 d/d_targ = {rho0}")
ax.set_yscale("log"); ax.set_xlabel("정책 갱신 횟수"); ax.set_ylabel("d / d_targ")
ax.set_title("한 번의 β 조정이 d 를 4배 바꾸면 불감대(2.25배)를 건너뛸 수 있다", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(fig_dir / "own_beta_cycle.png", dpi=150); plt.close(fig)

# 3. 한 배치 Adam 10스텝: 기울기 0 표본 비율
fig, ax = plt.subplots(figsize=(6.4, 4))
for (lr, log), col in zip(R["adam_10_steps_random_batch"]["runs"].items(), (C1, C2, GR)):
    ax.plot([e["step"] for e in log], [100 * e["frac_outside_clip"] for e in log], "o-", color=col, label=f"Adam lr={lr}")
ax.set_xlabel("Adam 스텝 (같은 배치, 최대 10)"); ax.set_ylabel("클립 범위 밖 표본 (%)")
ax.set_title("무작위 이점에서의 메커니즘 확인 (PPO 학습 동작이 아님)", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(fig_dir / "own_adam_clip_fraction.png", dpi=150); plt.close(fig)
print("figures:", sorted(p.name for p in fig_dir.iterdir()))
