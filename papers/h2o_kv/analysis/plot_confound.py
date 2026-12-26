"""표 3의 처리량 비와 배치 비, 그리고 희소성 정의의 최악 꼬리 질량 차트(우리가 그림).
실행: python plot_confound.py (matplotlib 필요, recompute_results.json이 있어야 함)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as M

here = Path(__file__).resolve().parent
R = json.loads((here / "recompute_results.json").read_text())
rows = R["batch_confound_T3"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
x = np.arange(len(rows))
ax[0].bar(x - 0.2, [r["throughput_ratio"] for r in rows], 0.4, label="throughput ratio (H2O / FlexGen)")
ax[0].bar(x + 0.2, [r["batch_ratio"] for r in rows], 0.4, label="batch-size ratio (H2O / FlexGen)")
ax[0].set_xticks(x)
ax[0].set_xticklabels([r["col"].replace(" ", "\n", 1) for r in rows], fontsize=7)
ax[0].set(ylabel="ratio", title="Paper Table 3 (T4): speedup vs batch ratio")
ax[0].set_ylim(0, 7)
ax[0].legend(fontsize=7, loc="upper left")
n = np.array([64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384])
ax[1].plot(n, [M.sparsity_worst_tail_mass(int(k)) for k in n], marker="o")
ax[1].set_xscale("log", base=2)
ax[1].set(xlabel="row length n (tokens)", ylabel="max mass outside the top 5%",
          title='"95% sparse" (below 1% of row max): worst case')
for a in ax:
    a.grid(alpha=.3)
fig.tight_layout()
out = here.parent / "figures" / "confound_and_sparsity.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print(out)
