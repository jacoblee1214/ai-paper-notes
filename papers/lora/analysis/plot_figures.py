"""우리가 계산한 값으로 그린 그래프 두 장. 논문 그림은 쓰지 않는다."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as M

plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).parent
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
R = json.loads((HERE / "run_checks_results.json").read_text())

# 1. 첫 스텝의 출력 변화 크기 대 랭크 r (r = 8에서 첫 값으로 나눔)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
cols = {"alpha_over_r": "#4c78a8", "alpha_over_sqrt_r": "#54a24b", "const": "#e45756"}
labs = {"alpha_over_r": "s = α/r (LoRA 논문)", "alpha_over_sqrt_r": "s = α/√r (rsLoRA)", "const": "s = α (고정)"}
for ax, kind, title in zip(axes, ("sgd", "adam"), ("SGD 한 스텝", "Adam 첫 스텝(부호 갱신)")):
    for mode in cols:
        d = R["first_step_output_change"][f"{mode}/{kind}"]
        ax.plot(d["ranks"], d["norm_dh"], "o-", color=cols[mode], label=labs[mode])
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("랭크 r"); ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("첫 스텝 출력 변화 ‖Δh‖ (η = 0.01)")
axes[0].legend(fontsize=8)
fig.suptitle("B = 0에서 B만 한 번 갱신했을 때 출력이 변하는 크기 (d_in = 256, 한 번 뽑은 A)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_first_step_scaling.png", dpi=150); plt.close(fig)

# 2. 식 (4)의 φ: 무작위 A(r=8)와 A(r=64), 그리고 A(r=8)이 A(r=64)의 앞 8행인 경우 (d = 256)
g = __import__("torch").Generator().manual_seed(5)
T = __import__("torch")
A64 = T.randn(64, 256, generator=g, dtype=M.DT); A8 = T.randn(8, 256, generator=g, dtype=M.DT)
P_rand = M.phi_matrix(M.right_singular(A8), M.right_singular(A64)).numpy()
P_nest = M.phi_matrix(M.right_singular(A64[:8].clone()), M.right_singular(A64)).numpy()
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
for ax, P, t in zip(axes, (P_rand, P_nest), ("서로 독립인 무작위 A", "A(r=8)의 행 공간이 A(r=64)에 포함")):
    im = ax.imshow(P, vmin=0, vmax=1, aspect="auto", cmap="viridis", origin="lower", extent=(0.5, 64.5, 0.5, 8.5))
    ax.set_xlabel("j (A_{r=64}의 상위 j개 방향)"); ax.set_ylabel("i (A_{r=8}의 상위 i개 방향)"); ax.set_title(t, fontsize=10)
fig.colorbar(im, ax=axes, label="φ(i, j)")
fig.suptitle("식 (4) 부분공간 유사도 φ, d = 256 (독립 무작위의 기대값은 max(i, j)/256)", fontsize=10, y=1.04)
fig.savefig(OUT / "own_phi_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("ok")
