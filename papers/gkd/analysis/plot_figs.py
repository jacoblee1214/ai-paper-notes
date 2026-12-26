"""문맥을 보지 못하는 학생(곱 분포)이 이봉 교사를 어떻게 근사하는지 3x3 결합 확률 히트맵으로 그린다(우리가 그린 차트).
저장: ../figures/gkd_blind_student_modes.png. 학습 없음(닫힌 식 고정점)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import minimal_impl as M

torch.set_default_dtype(torch.float64)
sp = M.Space(3, 2)
th1 = torch.tensor([[0.0, 0.0, -3.0]])
th2 = torch.tensor([[3.0, 0.0, -3.0], [0.0, 3.0, -3.0], [0.0, 0.0, 0.0]])
rows = sp.logp_rows([th1, th2])
joint = (rows[0][0][:, None] + rows[1]).detach()
pj = joint.exp()
marg = torch.stack([pj.sum(1), pj.sum(0)])
q1, q2 = M.gkd_reverse_blind_fixed_point(sp, rows)
a, b = M.meanfield_fixed_point(joint, torch.tensor([0.8, 0.1, 0.1]), torch.tensor([0.8, 0.1, 0.1]))
panels = [
    ("teacher p_T(y1,y2)", pj),
    ("forward-KL optimum\n(product of marginals)", marg[0][:, None] * marg[1][None, :]),
    ("sequence reverse-KL\none-mode local min", a[:, None] * b[None, :]),
    ("GKD on-policy reverse-KL\nfixed point (token level)", q1[:, None] * q2[None, :]),
]
fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.7))
for ax, (t, m) in zip(axes, panels):
    im = ax.imshow(m.numpy(), vmin=0, vmax=0.5, cmap="viridis")
    ax.set_title(t, fontsize=8.5)
    ax.set_xlabel("y2")
    ax.set_ylabel("y1")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{m[i, j].item():.3f}", ha="center", va="center", fontsize=7, color="w" if m[i, j] < 0.25 else "k")
fig.suptitle("V=3, L=2, student cannot see the prefix: joint probability of each sequence (exact, no sampling)", fontsize=9)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "gkd_blind_student_modes.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=140)
print(out)
