"""우리가 그린 그래프 두 장 (figures/own_*.png). 논문 그림은 쓰지 않는다. 실행: python3 plot_figures.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as M  # noqa: E402

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "AppleGothic", "Apple SD Gothic Neo"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#7f7f7f"]

# ---- 그림 1: 장거리 감쇠
rel = torch.arange(0, 2049)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for d, c in zip((64, 128, 256), C):
    ax[0].plot(rel[:256], M.decay_bound(d, rel)[:256], color=c, lw=1.2, label=f"d={d}")
ax[0].set(title="(a) 논문 Fig. 2의 양: (1/(d/2)) Σ|S$_i$|, 거리 0–255", xlabel="상대 거리 m-n", ylabel="상한의 평균 크기")
ax[0].legend()

for base, c in zip((1e4, 1e5, 1e6), C):
    ax[1].plot(rel, M.decay_bound(128, rel, base), color=c, lw=1.0, label=f"base={int(base):,}")
ax[1].set(title="(b) 같은 양, d=128, 거리 0–2048, base 변경", xlabel="상대 거리 m-n")
ax[1].legend()

g = torch.Generator().manual_seed(0)
q = torch.randn(300, 128, generator=g, dtype=torch.float64)
k = torch.randn(300, 128, generator=g, dtype=torch.float64)
r_list = list(range(0, 2049, 8))
mean_abs = []
for r in r_list:
    # q 는 위치 r, k 는 위치 0: 점수는 상대 거리 r 만 의존
    a = M.rope_interleaved(q, torch.full((300,), r)); b = M.rope_interleaved(k, torch.zeros(300))
    mean_abs.append((a * b).sum(-1).abs().mean().item())
ones = torch.ones(1, 128, dtype=torch.float64)
same = [(M.rope_interleaved(ones, torch.tensor([r])) * ones).sum().item() for r in r_list]
ax[2].plot(r_list, mean_abs, color=C[0], label="무작위 q, k 300쌍의 |점수| 평균")
ax[2].plot(r_list, same, color=C[1], lw=1.0, label="q = k = 모두 1 (점수 = Σ cos(r·θ$_i$))")
ax[2].axhline(0, color="k", lw=0.5)
ax[2].set(title="(c) 상한이 아니라 실제 점수 (d=128)", xlabel="상대 거리 m-n", ylabel="q·k")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_decay.png"), dpi=130)

# ---- 그림 2: 길이 확장 방법이 각도를 바꾸는 방식
d, L, s = 128, 4096, 8.0
th = M.thetas(d)
meth = {"원래(외삽)": th, "PI": th / s, "NTK-aware": M.ntk_aware_theta(d, s),
        "NTK-by-parts (α=1, β=32)": M.ntk_by_parts_theta(d, s, L)}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
idx = torch.arange(d // 2)
for (name, t), c in zip(meth.items(), C):
    ax[0].plot(idx, t / th, color=c, label=name, lw=1.6)
ax[0].axvline(44.5, color="k", ls=":", lw=0.8)
ax[0].text(45.5, 0.72, "이 오른쪽 18차원은\nL=4096 안에서\n한 바퀴를 못 돈다", fontsize=8)
ax[0].set(title="(a) 차원별 θ' / θ (d=128, s=8)", xlabel="차원 쌍 i", ylabel="θ' / θ")
ax[0].legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.45))
seen = torch.clamp(th * L, max=2 * torch.pi)
for (name, t), c in zip(meth.items(), C):
    ax[1].plot(idx, torch.clamp(t * L * s, max=2 * torch.pi), color=c, lw=1.6, label=name)
ax[1].plot(idx, seen, color="k", ls="--", lw=1.0, label="학습 때 본 범위 (θ·L, 2π에서 자름)")
ax[1].set(title="(b) L'=32768 에서 도는 각도 min(θ'·L', 2π)", xlabel="차원 쌍 i", ylabel="rad")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_extension_angles.png"), dpi=130)
print("saved")
