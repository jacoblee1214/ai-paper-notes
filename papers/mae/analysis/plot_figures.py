"""results.json의 마스킹 비율 곡선을 그린다(우리가 계산한 값만 쓴다, 논문 그림 없음).
실행: python plot_figures.py   (CPU, 수 초)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
R = json.loads((here / "results.json").read_text())
c = R["mask_ratio_curve_vitl"]
x = [d["mask_ratio"] * 100 for d in c]
fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(x, [d["encoder_speedup_vs_all"] for d in c], "o-", label="encoder only (with attention n^2 term)")
ax.plot(x, [d["linear_token_ratio"] for d in c], "--", color="gray", label="token-count ratio 197/(n_visible+1)")
ax.plot(x, [d["total_speedup_vs_all"] for d in c], "s-", label="encoder + decoder (8 blocks x 512)")
ax.axvline(75, color="k", lw=0.6, ls=":")
ax.set_xlabel("masking ratio (%)")
ax.set_ylabel("MAC ratio vs. encoder on all 196 patches")
ax.set_title("ViT-L/16 MAE: forward cost saving vs. masking ratio")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
out = here.parent / "figures" / "own_mask_ratio_macs.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=140)
print(out)
