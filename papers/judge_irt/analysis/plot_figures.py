"""우리가 그린 그래프 한 장(두 패널). 논문 그림은 쓰지 않는다.

 (a) 변형이 하나일 때 같은 자료 분포를 내는 (alpha, beta) 능선 위에서 주변 신뢰도 rho와 theta_range가 달라진다 (toy_results.json과 같은 계산).
 (b) 논문 표 1의 rho와 표 8의 사람-LLM Pearson 상관(140칸): VIEScore는 rho가 높고 상관이 0 근처다.
실행: python3 analysis/plot_figures.py   -> figures/own_rho_ridge_and_validity.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as m

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "tables.json").read_text(encoding="utf-8"))

fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=150)

tgt = m.marginal_category_probs(1.0, [-1.0, 0.0, 1.0])
alphas = np.linspace(0.4, 5.0, 24)
rho, rng = [], []
for al in alphas:
    be = m.match_betas(al, tgt)
    e = m.posterior_mean_by_rating(al, be)
    rho.append(m.marginal_reliability([al], [be])[0])
    rng.append(e[-1] - e[0])
a.plot(alphas, rho, color="#4c72b0", lw=2, label="marginal reliability rho")
a.plot(alphas, np.array(rng) / max(rng), color="#c44e52", lw=2, ls="--", label="theta_range (scaled to max 1)")
a.set_xlabel("alpha (single prompt variant; thresholds re-solved so P(Y=k) stays fixed)")
a.set_ylabel("value")
a.set_title("(a) Same rating distribution, different alpha", fontsize=10)
a.legend(fontsize=8, frameon=False)
a.spines[["top", "right"]].set_visible(False)

judges = list(next(iter(T["T1_CV_rho"].values())))
for name, col, mk in (("NLP", "#4c72b0", "o"), ("VIEScore", "#c44e52", "s")):
    keys = [k for k in T["T1_CV_rho"] if (k.startswith("VIEScore")) == (name == "VIEScore")]
    x = [T["T8_pearson"][k][j] for k in keys for j in judges]
    y = [T["T1_CV_rho"][k][j][1] for k in keys for j in judges]
    b.scatter(x, y, s=16, color=col, marker=mk, alpha=0.75, linewidths=0, label=name)
b.axhline(0.7, color="#555555", ls=":", lw=1)
b.set_xlabel("Pearson r with human ratings (paper Table 8)")
b.set_ylabel("marginal reliability rho (paper Table 1)")
b.set_title("(b) 140 judge-criterion cells", fontsize=10)
b.legend(fontsize=8, frameon=False, loc="lower right")
b.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = HERE.parent / "figures" / "own_rho_ridge_and_validity.png"
fig.savefig(out)
print(out)
