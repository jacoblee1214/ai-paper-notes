"""우리가 그린 그래프 두 장 (figures/own_*.png). 논문 그림은 쓰지 않는다. 실행: python3 plot_figures.py (run_checks.py 뒤)."""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minimal_impl as M  # noqa: E402

FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "AppleGothic", "Apple SD Gothic Neo"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = ["#1f77b4", "#d62728", "#2ca02c"]
R = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))

# ---- 그림 1: softmax 포화와 기울기 (식 1의 1/sqrt(d_k))
rows = R["saturation"]["rows"]
dk = [r["d_k"] for r in rows]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for key, c, lab in (("unscaled", C[1], "스케일 없음"), ("scaled", C[0], "1/√d_k")):
    ax[0].plot(dk, [r[key]["mean_entropy_nats"] for r in rows], "o-", color=c, label=lab)
    ax[1].plot(dk, [r[key]["mean_grad_wrt_logits_norm"] for r in rows], "o-", color=c, label=lab)
    ax[2].plot(dk, [r[key]["mean_grad_wrt_q_norm"] for r in rows], "o-", color=c, label=lab)
ax[0].axhline(R["saturation"]["uniform_entropy"], color="gray", ls=":", label="균일 (ln 64)")
ax[0].set(title="(a) attention 엔트로피 (n=64 키)", xlabel="d_k", ylabel="nats", xscale="log")
ax[1].set(title="(b) 로짓에 대한 기울기 노름", xlabel="d_k", xscale="log")
ax[2].set(title="(c) q에 대한 기울기 노름", xlabel="d_k", xscale="log")
for a in ax:
    a.axvline(64, color="k", lw=0.5, alpha=0.4)
    a.legend()
fig.suptitle("무작위 q, k ~ N(0, I)에서 스케일의 효과 (세로선: 논문의 d_k = 64)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_saturation.png"), dpi=130)
plt.close(fig)

# ---- 그림 2: 사인 PE의 내적 프로파일과 쌍선형 형식의 p 의존성
d, L = 512, 2048
w = M.pe_frequencies(d)
ks = torch.arange(0, L)
prof = torch.cos(ks[:, None] * w[None, :]).sum(1) / (d / 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks[1:], prof[1:], color=C[0], lw=1.0)
ax[0].set(xscale="log", title="(a) PE(p)·PE(p+k)/(d/2) = (2/d) Σ cos(w_i k), d=512", xlabel="거리 k", ylabel="정규화 내적")
g = torch.Generator().manual_seed(0)
dd, LL, k = 64, 400, 6
pe = M.sinusoidal_pe(LL, dd, torch.float64)
A = torch.randn(dd, dd, dtype=torch.float64, generator=g) / math.sqrt(dd)
A2 = torch.zeros(dd, dd, dtype=torch.float64)
a, b = torch.randn(dd // 2, dtype=torch.float64, generator=g), torch.randn(dd // 2, dtype=torch.float64, generator=g)
for i in range(dd // 2):
    A2[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[a[i], b[i]], [-b[i], a[i]]])
p = torch.arange(LL - k)
ax[1].plot(p, ((pe[: LL - k] @ A) * pe[k:]).sum(-1), color=C[1], lw=0.9, label="임의의 A")
ax[1].plot(p, ((pe[: LL - k] @ A2) * pe[k:]).sum(-1), color=C[0], lw=1.6, label="쌍별 aI + bJ 꼴 A")
ax[1].set(title=f"(b) PE(p)$^T$ A PE(p+{k}) 의 위치 p 의존성 (d=64)", xlabel="p")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_pe.png"), dpi=130)
plt.close(fig)
print("saved figures")
