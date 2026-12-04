"""우리가 그린 그래프(논문 그림이 아님). analysis/kaplan_points.csv와 *_results.json을 읽어 report/figures/에 저장한다.
실행: python3 analysis/make_figures.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as mi

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "report", "figures")
os.makedirs(out, exist_ok=True)
rows = mi.load_points(os.path.join(here, "kaplan_points.csv"))
R = json.load(open(os.path.join(here, "minimal_impl_results.json")))
D = json.load(open(os.path.join(here, "derivation_check_results.json")))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
# (a) L(N, D) 점과 적합
sel, _ = mi.series(rows, "fig9_left", "L(N,D)")
N = np.array([float(r["x"]) for r in sel]); L = np.array([float(r["y"]) for r in sel]); Dd = np.array([float(r["note"][2:]) for r in sel])
fit = R["L(N,D)"]["drop_D=21M"]["fit"]
Ng = np.geomspace(3e5, 1e9, 100)
cm = plt.get_cmap("viridis")
for i, d in enumerate(sorted(set(Dd))):
    m = Dd == d
    ax[0].plot(N[m], L[m], "o", color=cm(i / 7), ms=4, label=f"D={d:.2g}")
    ax[0].plot(Ng, mi.l_nd(Ng, d, fit["alpha_N"], fit["alpha_D"], fit["N_c"], fit["D_c"]), "-", color=cm(i / 7), lw=0.8)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("non-embedding params N"); ax[0].set_ylabel("test loss")
ax[0].set_title("(a) Eq 1.5 refit (D=21M row excluded)\npoints read from Fig 9 left", fontsize=9); ax[0].legend(fontsize=6, ncol=2)
# (b) L(Cmin)
_, xy = mi.series(rows, "fig13", "L(Cmin) frontier")
ax[1].plot(xy[:, 0], xy[:, 1], "k-", lw=0.8, label="Fig 13 frontier (read)")
Cg = np.geomspace(1e-8, 10, 100)
for lo, c in ((1e-5, "tab:blue"), (0.0, "tab:red")):
    w = R["L(Cmin)"]["windows"][f"C>{lo:g}"]
    ax[1].plot(Cg, mi.l_power(Cg, w["xc"], w["alpha"]), "--", color=c, lw=1, label=f"fit C>{lo:g}: a={w['alpha']:.4f}, Cc={w['xc']:.2g}")
ax[1].plot(Cg, mi.l_power(Cg, 3.1e8, 0.050), ":", color="tab:green", lw=1.2, label="Table 5: a=0.050, Cc=3.1e8")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(2, 7.5); ax[1].set_xlabel("Cmin (PF-days)"); ax[1].set_ylabel("test loss")
ax[1].set_title("(b) L(Cmin): exponent stable, Cc depends on window", fontsize=9); ax[1].legend(fontsize=6)
# (c) N(Cmin)
_, xy = mi.series(rows, "fig14_left", "N(Cmin)")
al = R["allocation"]["N(Cmin)"]
ax[2].plot(xy[:, 0], xy[:, 1], "o", ms=4, color="tab:blue", label="Fig 14 left (read)")
cg = np.geomspace(xy[:, 0].min(), xy[:, 0].max(), 50)
ax[2].plot(cg, al["scale"] * cg ** al["exponent"], "-", color="tab:blue", lw=1, label=f"fit: {al['scale']:.2g} C^{al['exponent']:.3f}")
ax[2].plot(cg, 1.3e9 * cg ** 0.73, "--", color="gray", lw=1, label="paper: 1.3e9 C^0.73")
ax[2].plot(cg, 1.3e9 * cg ** 0.684 * (cg[0] ** (0.73 - 0.684)), ":", color="tab:red", lw=1.2, label="slope 0.684 (App. B derivation)")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("Cmin (PF-days)"); ax[2].set_ylabel("optimal N")
ax[2].set_title("(c) N(Cmin): measured 0.728 vs derived 0.684", fontsize=9); ax[2].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_refits.png"), dpi=140)

# (d) 장난감: 정의를 바꾸면 지수
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
rows2 = D["D2_embed_exclusion"]
ax[0].plot([r["N_nonembed"] for r in rows2], [r["flops_full_over_kaplan"] for r in rows2], "o-", label="FLOPs incl. de-embed / 6N rule")
ax[0].plot([r["N_nonembed"] for r in rows2], [r["total_over_nonembed"] for r in rows2], "s-", label="total params / non-embedding N")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("non-embedding N (aspect d/n = 40, vocab 50257)"); ax[0].legend(fontsize=7)
ax[0].set_title("(d) what the Kaplan definitions leave out", fontsize=9)
Ns = np.geomspace(2e4, 1e8, 60)
from derivation_check import aspect_shape
import math
lc, ln = [], []
for n_ in Ns:
    n, d = aspect_shape(n_)
    kap = 2 * n_ + 2 * n * 1024 * d
    lc.append(math.log(n_) / 0.73 + math.log((kap + 4 * d + 2 * d * 50257) / kap)); ln.append(math.log(n_ + (50257 + 1024) * d))
loc = np.gradient(np.array(ln), np.array(lc))
ax[1].plot(Ns, loc, "-", label="N_total vs full C (local exponent)")
ax[1].axhline(0.73, color="gray", ls="--", label="0.73 (non-embedding, 6ND)"); ax[1].axhline(0.5, color="tab:green", ls=":", label="0.50 (Chinchilla)")
ax[1].set_xscale("log"); ax[1].set_xlabel("non-embedding N"); ax[1].set_ylabel("local exponent"); ax[1].legend(fontsize=7)
ax[1].set_title("(e) toy: same points, redefined axes", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_definition_toy.png"), dpi=140)
print("saved")
