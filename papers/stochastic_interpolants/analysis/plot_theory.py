"""theory_results.json 으로 차트 두 장을 그린다(우리가 그린 것). 실행: python plot_theory.py  ->  ../figures/theory_checks.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = json.load(open("theory_results.json"))
e = o["eps_star"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax[0].loglog(e["grid"], e["KL"], "k-o", ms=3, label="exact KL(rho1 || rho_hat(1))")
ax[0].loglog(e["grid"], e["printed"], "r--", label="printed bound (2.45)")
ax[0].loglog(e["grid"], e["derived"], "b-", label="bound implied by (B.44)")
ax[0].axvline(e["eps_star_2.49"], color="gray", ls=":", label="eps* from (2.49)")
ax[0].set_xlabel("diffusion coefficient eps"); ax[0].set_ylabel("KL or bound")
ax[0].set_title("Gaussian toy, both b and s perturbed (kappa=0.1)", fontsize=9); ax[0].legend(fontsize=7)
for name, st in o["theorem45_scheme"].items():
    Ns = sorted(int(k) for k in st["err"])
    ax[1].loglog(Ns, [st["err"][str(n)] for n in Ns], "o-", label=name)
ax[1].loglog([20, 640], [0.1, 0.1 * 20 / 640], "k:", label="slope -1")
ax[1].set_xlabel("steps N of scheme (5.14)"); ax[1].set_ylabel("max |mean err| + max |cov err| at t=1")
ax[1].set_title("DDIM-form scheme with exact denoiser", fontsize=9); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("../figures/theory_checks.png", dpi=130)
