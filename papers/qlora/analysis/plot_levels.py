"""값표 위치, 블록 64 absmax 정규화 뒤의 항목별 확률, 블록 크기별 평균제곱오차를 그린다(모두 닫힌 식·구적, 표본 평균 없음).
실행: python3 plot_levels.py  -> ../figures/qlora_levels_masses_mse.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minimal_impl import (block_cell_masses, constant_bits_per_param, create_normal_map, fp4_e2m1_table, int4_table,
                          lloyd_max_block, mse_block_absmax)

for fam in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False)
        plt.rcParams["font.family"] = fam
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

tables = {"NF4": create_normal_map(), "INT4": int4_table(), "FP4 (E2M1)": fp4_e2m1_table(), "MSE 최적(양끝 고정)": lloyd_max_block(64)}
colors = {"NF4": "#1f77b4", "INT4": "#d62728", "FP4 (E2M1)": "#2ca02c", "MSE 최적(양끝 고정)": "#7f7f7f"}

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.05, 1.1, 0.95]})

a = ax[0]
for i, (n, t) in enumerate(tables.items()):
    a.scatter(t.numpy(), np.full(len(t), -i), s=36, color=colors[n], zorder=3)
    a.text(1.06, -i, f"{len(t)}개", va="center", fontsize=9)
a.set_yticks([-i for i in range(len(tables))])
a.set_yticklabels(list(tables))
a.axvline(0, color="#bbbbbb", lw=0.8)
a.set_xlim(-1.08, 1.25)
a.set_xlabel("정규화된 값 (블록 absmax = 1)")
a.set_title("(a) 4비트 값표의 위치")

b = ax[1]
w = 0.27
for k, n in enumerate(["NF4", "INT4", "FP4 (E2M1)"]):
    m = block_cell_masses(tables[n], 64)
    b.bar(np.arange(len(m)) + (k - 1) * w, m, w, color=colors[n], label=n)
b.axhline(1 / 16, color="k", lw=0.8, ls="--")
b.text(15.5, 1 / 16 + 0.002, "1/16", ha="right", fontsize=8)
b.set_xlabel("값표 인덱스 (작은 값부터)")
b.set_ylabel("블록 64 정규화 뒤 해당 값으로 가는 확률")
b.set_title("(b) NF4도 균등 확률이 아니다")
b.legend(fontsize=8)

c = ax[2]
Bs = [16, 32, 64, 128, 256, 1024]
for n in ["NF4", "INT4", "FP4 (E2M1)"]:
    c.plot(Bs, [mse_block_absmax(tables[n], B) * 1e3 for B in Bs], "o-", color=colors[n], label=n)
c.set_xscale("log", base=2)
c.set_xticks(Bs)
c.set_xticklabels([str(x) for x in Bs])
c.set_xlabel("블록 크기 B")
c.set_ylabel("원소당 평균제곱오차 x 1000 (N(0,1) 가중치)")
c.set_title("(c) 블록이 크면 오차는 늘고 상수는 준다")
for B in (64, 256):
    c.annotate(f"상수 {constant_bits_per_param(B):.3f} 비트\n(이중 양자화)", (B, mse_block_absmax(tables['NF4'], B) * 1e3), textcoords="offset points",
               xytext=(36, -28 if B == 64 else -50), fontsize=7, ha="center", arrowprops=dict(arrowstyle="-", lw=0.5))
c.legend(fontsize=8)

fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "qlora_levels_masses_mse.png"
fig.savefig(out, dpi=140)
print("saved", out)
