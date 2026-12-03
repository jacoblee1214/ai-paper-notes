"""results.json에서 우리가 그린 그래프 한 장(figures/own_temperature_scale.png). 논문 그림은 쓰지 않는다."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
R = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))

rows = R["gradient"]["by_tau"]
taus = sorted(float(k.split("=")[1]) for k in rows)
eff = [rows[f"tau={t}"]["effective_negatives"] for t in taus]
share = [rows[f"tau={t}"]["share_of_neg_weight_in_top1pct"] for t in taus]
ax[0].plot(taus, eff, "o-", color="#1f77b4", label="effective negatives")
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlabel("temperature tau")
ax[0].set_ylabel("effective number of negatives (1/sum q^2)", color="#1f77b4")
a2 = ax[0].twinx()
a2.plot(taus, share, "s--", color="#d62728", label="weight share of top 1% negatives")
a2.set_ylabel("share of negative weight in top 1%", color="#d62728")
ax[0].set_title("Random 128-d toy, 4094 negatives (table 2 weights)", fontsize=9)

sc = R["loss"]["scale_effect_N=16_tau=10"]
lam = [float(k) for k in sc["no_norm"]]
ax[1].plot(lam, list(sc["no_norm"].values()), "o-", label="no L2 norm (dot product)")
ax[1].plot(lam, list(sc["norm"].values()), "s--", label="L2 norm (cosine)")
ax[1].set_xscale("log")
ax[1].set_xlabel("embedding scale lambda")
ax[1].set_ylabel("NT-Xent loss (N=16, tau=10)")
ax[1].legend(fontsize=8)
ax[1].set_title("Scale can drive the unnormalized loss to 0", fontsize=9)
fig.tight_layout()
fig.savefig(HERE.parent / "figures" / "own_temperature_scale.png", dpi=130)
