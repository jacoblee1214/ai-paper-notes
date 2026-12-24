"""우리가 그린 그림 한 장: 두 상태 MDP\\R의 점유 측도 평면과 보상 방향 원 (부록 D.1의 12 + 12 + 1을 보는 그림).

왼쪽: 결정적 정책 4개의 F를 아핀 평면(2차원)에 투영한 점. 오른쪽: 평면의 보상 방향 u(단위원)마다 J_i = u . x_i 의 순서를
색으로 칠한 호. 호 12개가 강순서 12개, 호 사이 경계 12개가 동점 하나인 순서이다. 입력은 minimal_impl뿐이고 난수가 없다.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as m  # noqa: E402

OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
for f in ("AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

mdp = m.two_state_mdp()
F = m.feature_matrix(mdp, [m.deterministic_pi(c, 2) for c in m.deterministic_choices(mdp)])
names = ["p00", "p01", "p10", "p11"]
Fc = F - F.mean(0)
_, _, Vt = np.linalg.svd(Fc, full_matrices=False)
X = Fc @ Vt[:2].T  # 아핀 평면의 2차원 좌표 (정책 4개는 이 평면 위)

ths = np.linspace(0, 2 * np.pi, 3600, endpoint=False) + 1.234e-4  # 동점 방향이 격자에 정확히 걸리지 않게 조금 어긋나게
orders = [m.weak_order(X @ np.array([np.cos(t), np.sin(t)]), 1e-9) for t in ths]
labels = sorted(set(orders))
cmap = plt.get_cmap("tab20")
color = {o: cmap(i % 20) for i, o in enumerate(labels)}
assert len(labels) == 12 and all(len(set(o)) == 4 for o in labels)

fig = plt.figure(figsize=(9.6, 4.8))
ax = fig.add_subplot(1, 2, 1)
ax.scatter(X[:, 0], X[:, 1], s=60, color="#c1121f", zorder=3)
for i, n in enumerate(names):
    ax.annotate(n, X[i], textcoords="offset points", xytext=(6, 6))
ax.set_aspect("equal")
ax.set_title("정책 4개의 점유 측도 F(π) (아핀 평면, 차원 2)")
ax.grid(alpha=0.3)

ax2 = fig.add_subplot(1, 2, 2, projection="polar")
for o in labels:
    idx = [k for k, x in enumerate(orders) if x == o]
    ax2.bar(ths[idx], 1.0, width=ths[1] - ths[0], color=color[o], edgecolor="none")
# 경계(동점 하나)
tie_angles = [ths[k] for k in range(len(ths)) if orders[k] != orders[k - 1]]
for t in tie_angles:
    ax2.plot([t, t], [0, 1.05], color="black", lw=0.8)
ax2.set_yticks([])
ax2.set_title("보상 방향 u의 순서: 호 12개(강순서), 경계 12개(동점 하나)", pad=14)
fig.tight_layout()
fig.savefig(OUT / "own_two_state_orderings.png", dpi=140)
assert len(tie_angles) == 12
print("경계 수", len(tie_angles), "강순서 수", len(labels))
