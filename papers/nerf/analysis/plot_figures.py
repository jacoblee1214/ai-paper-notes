"""우리가 계산한 값으로 그래프 두 장을 그린다(논문 그림은 쓰지 않음). figures/own_*.png, plot_results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from minimal_impl import composite, exact_integral, hierarchical_samples, interval_lengths, render_weights

torch.set_num_threads(1)
D = torch.float64
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
for f in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
res = {}

# 그림 1: 구적 오차의 차수
sig = lambda x: 2 + torch.sin(3 * x)
col = lambda x: torch.stack([0.5 + 0.5 * torch.cos(2 * x), x / 4, torch.ones_like(x) * 0.3], -1)
ref = exact_integral(sig, col, 0.0, 2.0)
Ns = [8, 16, 32, 64, 128, 256, 512]
e_left, e_mid = [], []
for N in Ns:
    t = torch.linspace(0, 2, N + 1, dtype=D)
    d = interval_lengths(t)
    e_left.append((composite(sig(t[:-1]), col(t[:-1]), d)[0] - ref).abs().max().item())
    mid = 0.5 * (t[1:] + t[:-1])
    e_mid.append((composite(sig(mid), col(mid), d)[0] - ref).abs().max().item())
res["N"] = Ns
res["err_left_endpoint_eq3"] = e_left
res["err_midpoint"] = e_mid
res["order_left"] = [torch.log2(torch.tensor(e_left[i] / e_left[i + 1])).item() for i in range(len(Ns) - 1)]
res["order_mid"] = [torch.log2(torch.tensor(e_mid[i] / e_mid[i + 1])).item() for i in range(len(Ns) - 1)]
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.loglog(Ns, e_left, "o-", label="식 3 (구간 시작점 값)")
ax.loglog(Ns, e_mid, "s-", label="구간 중점 값")
ax.loglog(Ns, [e_left[0] * Ns[0] / n for n in Ns], "k:", lw=1, label="1/N")
ax.loglog(Ns, [e_mid[0] * (Ns[0] / n) ** 2 for n in Ns], "k--", lw=1, label="1/N²")
ax.set_xlabel("표본 수 N")
ax.set_ylabel("식 1 참값과의 최대 오차")
ax.set_title("σ(t)=2+sin 3t 에서 구적 오차의 차수")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_quadrature_order.png", dpi=150)

# 그림 2: 계층 샘플링의 표본 위치
Nc, Nf = 64, 128
t = torch.linspace(2.0, 6.0, Nc + 1, dtype=D)[:-1]
sigma_fn = lambda x: 80.0 * torch.exp(-0.5 * ((x - 4.0) / 0.05) ** 2) + 3.0 * torch.exp(-0.5 * ((x - 5.0) / 0.3) ** 2)
w, _ = render_weights(sigma_fn(t), interval_lengths(t, last=1e10))
u = (torch.arange(Nf, dtype=D) + 0.5) / Nf
_, fine = hierarchical_samples(t, w, Nf, u=u)
res["frac_fine_within_0.25_of_4.0"] = ((fine - 4.0).abs() < 0.25).double().mean().item()
res["frac_uniform_within_0.25_of_4.0"] = 0.125
fig, ax = plt.subplots(figsize=(5.2, 3.6))
tt = torch.linspace(2, 6, 2000, dtype=D)
ax.plot(tt, sigma_fn(tt) / sigma_fn(tt).max(), lw=1, color="gray", label="σ(t) (정규화)")
ax.vlines(t, 0, 0.06, color="C0", lw=1, label=f"거친 표본 {Nc}개")
ax.vlines(fine, -0.07, -0.01, color="C3", lw=0.7, label=f"정밀 표본 {Nf}개 (역 CDF, 결정적 격자)")
ax.set_xlabel("광선 위 거리 t")
ax.set_yticks([])
ax.set_title("거친 가중치에서 뽑은 정밀 표본의 위치")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "own_hierarchical_samples.png", dpi=150)
Path("plot_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
