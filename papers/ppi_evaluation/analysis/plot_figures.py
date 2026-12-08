"""우리가 그린 그래프: 데이터셋별 지표의 PPSR 분포(논문 부록 표 8-19의 값). 논문 그림은 쓰지 않는다.

실행: python3 analysis/plot_figures.py   -> figures/own_ppsr_distribution.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
tables = json.loads((HERE / "table_ppsr.json").read_text(encoding="utf-8"))

fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
rng = np.random.default_rng(0)  # 점이 겹치지 않게 좌우로 흩뿌리는 데만 사용(표본 추출이 아님)
for i, (name, t) in enumerate(tables.items()):
    p = np.array([r["ppsr"] for r in t["rows"]])
    ax.scatter(i + rng.uniform(-0.18, 0.18, p.size), p, s=14, color="#4c72b0", alpha=0.7, linewidths=0)
    ax.plot([i - 0.3, i + 0.3], [p.max()] * 2, color="#c44e52", lw=2)
ax.axhline(0.4, color="#555555", ls="--", lw=1)
ax.text(5.45, 0.41, "paper's example: PPSR 0.4", ha="right", va="bottom", fontsize=8, color="#555555")
ax.set_xticks(range(len(tables)))
ax.set_xticklabels([n.replace("WMT", "WMT ") for n in tables], rotation=20, fontsize=8)
ax.set_ylabel("PPSR (= fraction of human labels saved, U -> inf)")
ax.set_ylim(0, 0.45)
ax.set_title("PPSR of every automatic metric (dots) and the best one (red bar)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = HERE.parent / "figures" / "own_ppsr_distribution.png"
fig.savefig(out)
print(out)
