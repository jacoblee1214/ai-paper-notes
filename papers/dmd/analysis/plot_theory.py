"""theory_results.json 으로 차트를 그린다(우리가 그린 것). 실행: python plot_theory.py  ->  ../figures/dm_checks.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = json.load(open("theory_results.json"))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
for t, ys in o["mixture_grad_curves"].items():
    ax[0].plot(o["mixture_grid"], ys, label=f"t={t}")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel("generator mean mu"); ax[0].set_ylabel("distribution matching gradient g_mu")
ax[0].set_title("Real = 0.5N(-2,.5^2)+0.5N(2,.5^2), fake N(mu,.5^2)", fontsize=9); ax[0].legend(fontsize=7)

for sr, ls in ((0.01, "-"), (1.0, "--")):
    rows = [r for r in o["weights"] if r["s_r"] == sr]
    ts = [r["t"] for r in rows]
    for k, c in (("none", "k"), ("sigma/alpha", "C0"), ("sigma^2/alpha", "C2"), ("sigma^3/alpha", "C3")):
        ax[1].loglog(ts, [r[k] for r in rows], ls, color=c, label=f"{k}, s_r={sr}" if True else None)
ax[1].set_xlabel("t (noise level)"); ax[1].set_ylabel("|g_mu| per noise level (|mu-m|=1)")
ax[1].set_title("Weighting: sharp (solid) vs wide (dashed) real", fontsize=9); ax[1].legend(fontsize=6)

rows = [r for r in o["stale_fake_bias"] if r["t"] == 0.4]
ax[2].bar([str(r["mu_old"]) for r in rows], [r["bias"] for r in rows], color="C1")
ax[2].set_xlabel("mu of the stale fake score (current mu = 0.7)"); ax[2].set_ylabel("bias in g_mu (t=0.4)")
ax[2].set_title("Stale fake score biases the gradient", fontsize=9)
fig.tight_layout(); fig.savefig("../figures/dm_checks.png", dpi=130)
