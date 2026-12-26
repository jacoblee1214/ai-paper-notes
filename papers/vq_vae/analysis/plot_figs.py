"""우리가 그리는 차트 (논문 그림 아님). 왼쪽: EMA 초기 과도항(식 6-8에 공식 초기화를 적용한 닫힌 식, 구현 값과 겹침).
오른쪽: 잠재 격자 비트율과 압축비 (4.2절). 실행: python plot_figs.py -> ../figures/vq_vae_ema_transient_rate.png"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import FuncFormatter

from minimal_impl import DTYPE, ema_init_sonnet, ema_update_sonnet

for name in ("AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = name
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

g = 0.99
e0 = torch.tensor([[1.0, 1.0], [11.0, 1.0], [1.0, 11.0]], dtype=DTYPE)
z = torch.tensor([[0.5, 0.2], [-0.3, 0.4], [0.1, -0.2], [10.4, 0.3], [9.4, -0.6], [0.2, 10.5]], dtype=DTYPE)
n = torch.tensor([3.0, 2.0, 1.0], dtype=DTYPE)
means = torch.stack([z[:3].mean(0), z[3:5].mean(0), z[5:].mean(0)])

ts = list(range(1, 301))
impl = {i: [] for i in range(3)}
s = ema_init_sonnet(e0)
for t in ts:
    s2 = ema_update_sonnet(s, z, g, eps=0.0)
    for i in range(3):
        impl[i].append(float((s2.m[i] / s2.N[i] - means[i]).norm()))
    s = type(s2)(s2.N, s2.m, e0)          # 배정을 e0 기준으로 고정(닫힌 식의 전제), m과 N은 누적
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
tt = torch.tensor(ts, dtype=DTYPE)
for i, c in zip(range(3), ("#1f77b4", "#d95f02", "#1b9e77")):
    closed = (g ** tt / (1 - g ** tt) * e0[i].norm() / n[i]).tolist()
    ax[0].plot(ts, closed, color=c, lw=2, label=f"닫힌 식, n={int(n[i])}")
    ax[0].plot(ts[::15], impl[i][::15], "o", color=c, ms=4)
ax[0].set_yscale("log")
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[0].axhline(1.0, color="gray", ls=":", lw=1)
ax[0].set_xlabel("스텝 t (고정 배치, γ=0.99)")
ax[0].set_ylabel("|e_t 와 군집 평균의 거리|  (초기 임베딩 노름 1.41)")
ax[0].set_title("공식 구현 v1 브랜치(N0=0, m0=e0)의 과도항\n점: 구현 값, 선: g^t/(1-g^t)·|e0|/n", fontsize=10)
ax[0].legend(fontsize=8)

Ks = [2 ** k for k in range(4, 15)]
ax[1].plot([math.log2(k) for k in Ks], [128 * 128 * 3 * 8 / (32 * 32 * math.log2(k)) for k in Ks], "o-", color="#7570b3")
ax[1].axvline(9, color="gray", ls=":")
ax[1].annotate("K=512: 42.67배\n(논문 표기 42.6)", (9, 128 * 128 * 3 * 8 / (32 * 32 * 9)), xytext=(10.0, 60), fontsize=9,
               arrowprops=dict(arrowstyle="->", color="gray"))
ax[1].set_yscale("log")
ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax[1].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax[1].set_yticks([30, 40, 60, 100])
ax[1].set_xlabel("log2 K (32x32 격자, 128x128x3x8비트 입력)")
ax[1].set_ylabel("압축비")
ax[1].set_title("격자 하나당 log2 K 비트의 압축비", fontsize=10)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "vq_vae_ema_transient_rate.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=140)
print(out)
