"""run_checks_results.json의 G 절(논문 시간 표에서 옮긴 값을 재계산한 것)과 minimal_impl의 연산 수로 그래프를 ../figures/에 그린다.
논문 그림은 쓰지 않는다. 모든 그래프는 직접 그렸고, 표의 값은 캡션에 출처 표 번호를 단다."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).parent
fig_dir = here.parent / "figures"
fig_dir.mkdir(exist_ok=True)
R = json.load(open(here / "run_checks_results.json"))
plt.rcParams.update({"font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"], "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C1, C2, GR = "#1f6fb4", "#d9660a", "#555555"

G = R["G_paper_time_tables"]
rows = [n for n, e in G.items() if "overhead_removed_frac" in e["RMS"]]
labels = [n.replace("표 ", "표 ") for n in rows]
rms = [100 * G[n]["RMS"]["overhead_removed_frac"] for n in rows]
prms = [100 * G[n]["pRMS"]["overhead_removed_frac"] for n in rows]
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.bar(x - 0.2, rms, 0.4, color=C1, label="RMSNorm")
ax.bar(x + 0.2, prms, 0.4, color=C2, label="pRMSNorm (6.25% 또는 12.5%)")
f = R["F_op_counts"]["1024"]
ax.axhline(100 * f["RMS_saving_vs_LN(g)"], color=C1, ls="--", lw=1.2, label="연산 수 산술: RMSNorm 33%")
ax.axhline(100 * f["pRMS_saving_vs_LN(g)"], color=C2, ls="--", lw=1.2, label="연산 수 산술: pRMSNorm(6.25%) 65%")
ax.set_xticks(x); ax.set_xticklabels([n.split(" ", 2)[0] + " " + n.split(" ", 2)[1] + "\n" + n.split(" ", 2)[2] for n in rows], fontsize=8.5)
ax.set_ylabel("LayerNorm이 더한 시간 중 없앤 비율 (%)"); ax.set_ylim(0, 112)
ax.set_title("정규화가 더한 시간을 얼마나 없앴나: 논문 시간 표 재계산 (모델별 단일 구현)", fontsize=10)
ax.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=8.5, ncol=2)
fig.tight_layout(); fig.savefig(fig_dir / "own_overhead_removed.png", dpi=150); plt.close(fig)
print("saved", fig_dir / "own_overhead_removed.png")
