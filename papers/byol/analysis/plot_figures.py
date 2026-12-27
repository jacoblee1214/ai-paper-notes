"""run_checks_results.json 과 minimal_impl 로 그래프를 ../figures/ 에 그린다.
논문 그림은 쓰지 않는다. 모든 그래프는 우리가 계산한 값(또는 논문 표에서 옮긴 값에 출처를 단 것)으로 직접 그렸다."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

here = Path(__file__).parent
sys.path.insert(0, str(here))
import minimal_impl as M  # noqa: E402

fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)
R = json.load(open(here / "run_checks_results.json"))
plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C1, C2, GR = "#1f6fb4", "#d9660a", "#555555"

# 1. stop-gradient 기울기와 전체 기울기의 코사인: 예측기 없음(정확히 1)과 있음 (20 시드)
cos = {}
for key, use_pred in (("no_predictor", False), ("predictor", True)):
    c = []
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        v1, v2 = torch.randn(4, 16, generator=g, dtype=M.DT), torch.randn(4, 16, generator=g, dtype=M.DT)
        net = M.make_net(seed, use_predictor=use_pred)
        gs = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "no_grad"), net)
        gf = M.grad_of(lambda: M.byol_loss(net, net, v1, v2, "none"), net)
        c.append((gs @ gf / (gs.norm() * gf.norm())).item())
    cos[key] = c
fig, ax = plt.subplots(figsize=(6.6, 4))
ax.plot(range(20), cos["no_predictor"], "o-", color=C1, label="예측기 없음 (항상 1, 노름 비 0.5)")
ax.plot(range(20), cos["predictor"], "s-", color=C2, label="예측기 있음")
ax.set_ylim(0.6, 1.03); ax.set_xlabel("무작위 초기화 시드"); ax.set_ylabel("cos(stop-gradient 기울기, 전체 기울기)")
ax.set_title("ξ = θ에서 stop-gradient가 방향을 바꾸는가 (배치 4, 토이)", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(fig_dir / "own_sg_gradient_cos.png", dpi=150); plt.close(fig)

# 2. τ 코사인 일정과 EMA 유효 평균 길이 (1000에폭, 배치 4096)
K = R["ema_arithmetic"]["total_steps_1000ep"]
ks = np.linspace(0, K, 400)
tau = np.array([M.tau_schedule(int(k), K, 0.996) for k in ks])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].plot(ks / (K / 1000), tau, color=C1)
ax[0].set_xlabel("에폭"); ax[0].set_ylabel("τ"); ax[0].set_title("τ = 1 − (1−0.996)(cos(πk/K)+1)/2")
m = (1 - tau) > 2e-5  # 끝에서 τ → 1이면 길이가 발산하므로 마지막 구간은 그리지 않는다
ax[1].plot((ks / (K / 1000))[m], 1 / (1 - tau[m]), color=C2)
ax[1].set_yscale("log"); ax[1].set_xlabel("에폭"); ax[1].set_ylabel("유효 평균 길이 1/(1−τ) (스텝)")
ax[1].axhline(K / 1000, color=GR, ls="--", lw=1); ax[1].text(5, K / 1000 * 1.15, "1에폭 = 313스텝", fontsize=8, color=GR)
ax[1].set_title("평균 길이는 0.8에폭에서 시작해 늘어난다")
fig.tight_layout(); fig.savefig(fig_dir / "own_tau_schedule.png", dpi=150); plt.close(fig)

# 3. 표 19(β=1)에서 읽은 값으로 다시 그린 분해: stop-gradient와 EMA 각각의 효과
d = R["table19_decomposition_beta1"]
labels = ["예측기 없음", "예측기 있음"]
sg = [d["no_predictor"]["sg_effect"], d["predictor"]["sg_effect"]]
ema = [d["no_predictor"]["ema_effect"], d["predictor"]["ema_effect"]]
x = np.arange(2)
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(x - 0.18, sg, 0.36, color=C1, label="stop-gradient만 (θ → sg(θ))")
ax.bar(x + 0.18, ema, 0.36, color=C2, label="EMA까지 (sg(θ) → ξ)")
ax.axhspan(-0.25, 0.25, color="#cccccc", alpha=0.5, label="3시드 반범위 ≤ 0.25 (± 생략 기준)")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("top-1 변화 (%p)")
ax.set_title("타깃을 바꿀 때의 효과 분해 (논문 표 19, β=1에서 읽은 값)", fontsize=10)
ax.set_ylim(-0.4, 2.1)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(fig_dir / "own_table19_decomposition.png", dpi=150); plt.close(fig)
print("ok")
