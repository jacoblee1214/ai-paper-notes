"""우리가 그린 그래프 한 장(두 패널). 논문 그림은 쓰지 않는다.

  (a) 고정 시드 토이 잔차 신경망의 한 헤드에서 INT(s)/s: 매개 활성을 s만큼만 옮겼을 때(그림 2의 토이판)
  (b) AND와 OR 게이트에서 성분 하나의 NIE, PIE, INT (정확 값): 두 추정량이 각각 한 쪽 구조를 놓친다

실행: python3 analysis/plot_figures.py  -> figures/own_interaction_and_gates.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import minimal_impl as m

from matplotlib import font_manager

for _fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):  # Linux, macOS 순서
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)

net = m.ResidualNet(seed=0)
g = torch.Generator().manual_seed(123)
xa = torch.randn(net.d, generator=g, dtype=m.DT)
xap = torch.randn(net.d, generator=g, dtype=m.DT)
pp = m.PatchPair(net, xa, xap)
zp, dM, dB, psi = pp.mediator_bypass(pp.heads()[-1])
s = np.linspace(0.0, 1.0, 41)
ints = [float(m.int_interpolated(psi, zp, dM, dB, float(v))) for v in s]

fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
ax[0].plot(s, ints, color="#1b6ca8", lw=2)
ax[0].plot(s, s * ints[1] / s[1], "--", color="#888888", lw=1, label="접선(작은 s의 기울기)")
ax[0].axhline(0, color="#cccccc", lw=0.8)
ax[0].set_xlabel("매개 활성의 이동 비율 s (0 = corrupt 값, 1 = clean 값)")
ax[0].set_ylabel("INT")
ax[0].set_title("(a) 토이 잔차 신경망 한 헤드의 INT", fontsize=10)
ax[0].legend(frameon=False, fontsize=8)

w = 0.25
names = ["NIE", "PIE", "INT"]
vals = {}
for gname, gate in (("AND", m.and_gate()), ("OR", m.or_gate())):
    _, per = m.effects_table(gate)
    vals[gname] = [float(per[0][k.lower()]) for k in names]
x = np.arange(3)
ax[1].bar(x - w / 2, vals["AND"], w, label="AND (둘 다 필요)", color="#1b6ca8")
ax[1].bar(x + w / 2, vals["OR"], w, label="OR (하나면 충분)", color="#d9822b")
ax[1].set_xticks(x)
ax[1].set_xticklabels(names)
ax[1].axhline(0, color="#cccccc", lw=0.8)
ax[1].set_title("(b) 게이트에서 성분 하나의 효과 (총효과 TE = 1)", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)
for a in ax:
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)

fig.tight_layout()
fig.savefig(OUT / "own_interaction_and_gates.png", dpi=150)
print("saved", OUT / "own_interaction_and_gates.png")
