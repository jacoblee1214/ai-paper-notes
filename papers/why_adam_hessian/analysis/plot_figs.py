"""직접 그린 그래프 3장 (hessian_checks_results.json 의 값으로 그림). 논문 그림이 아니다.
실행: MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python -I analysis/plot_figs.py  (matplotlib, 수 초)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(HERE, "hessian_checks_results.json")))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=140, bbox_inches="tight")
    plt.close(fig)


# 1) 고정 시작점 6개에서 Case 3 / Case 4의 반복 수 (손실 1e-6배까지)
c = R["cases_theorem1"]
x = np.arange(6)
gd = c["case3"]["GD_iters_to_1e-6"]
a3 = [a["iters_to_1e-6_best_eta"] for a in c["case3"]["adam_beta2_1"]]
a4 = [a["iters_to_1e-6_best_eta"] for a in c["case4"]["adam_beta2_1"]]
b3 = [a["thm1_iters_to_1e-6_bound"] for a in c["case3"]["adam_beta2_1"]]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.axhline(gd, color="#1f5fae", lw=2, label=f"GD, best step size (same for Case 3 and 4): {gd:,.0f}")
ax.plot(x, a3, "o-", color="#2e8b57", label="Adam(beta2=1), Case 3 (heterogeneous), best step size")
ax.plot(x, a4, "s-", color="#d9822b", label="Adam(beta2=1), Case 4 (homogeneous), best step size")
ax.plot(x, b3, "^--", color="#7a4fa3", label="Theorem 1 bound, Case 3")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"w0 #{i+1}" for i in x])
ax.set_ylabel("iterations until loss gap x1e-6"); ax.set_title("kappa=5000 quadratics, six fixed starting points", fontsize=9)
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
save(fig, "own_case_iters.png")

# 2) JS 거리의 가우스 평활 폭 의존성
js = R["js_sigma_sensitivity"]
sig = [0.3, 1.0, 3.0, 10.0, 30.0]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.plot(sig, [js[f"sigma_{s}"]["case3"] for s in sig], "o-", color="#2e8b57", label="Case 3 spectra (blocks {1,2,3}, {99,100,101}, {4998..5000})")
ax.plot(sig, [js[f"sigma_{s}"]["case4"] for s in sig], "s-", color="#d9822b", label="Case 4 spectra (blocks {1,99,4998}, {2,100,4999}, {3,101,5000})")
ax.axhline(js["sqrt_ln2_upper_bound"], color="gray", ls=":", label="upper bound sqrt(ln 2) = 0.833")
ax.set_xscale("log"); ax.set_xlabel("Gaussian smoothing width sigma"); ax.set_ylabel("mean pairwise JS distance")
ax.set_title("JS distance depends on the smoothing width", fontsize=9); ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.8))
save(fig, "own_js_sigma.png")

# 3) 표 1의 JS0 (로그 눈금)
t1 = R["tables"]["table1"]
names = list(t1)
vals = [t1[n] for n in names]
cols = ["#1f5fae" if n in ("ResNet18", "VGG16") else "#c0392b" for n in names]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(range(7), vals, color=cols)
ax.set_yscale("log"); ax.set_xticks(range(7)); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7)
ax.axhline(R["tables"]["max_standard_js_distance_natural_log"], color="gray", ls=":")
ax.text(-0.4, 0.62, "standard JS distance <= 0.833", ha="left", fontsize=7, color="gray")
for i, v in enumerate(vals):
    ax.text(i, v * 1.15, f"{v:g}", ha="center", fontsize=7)
ax.set_ylabel("JS^0 (paper Table 1)"); ax.set_title("Table 1: five of seven values exceed the bound of a JS distance", fontsize=9)
save(fig, "own_table1_js0.png")
print("ok")
