"""우리가 그린 그래프 세 장. 입력은 results.json과 fig_bars.json. 논문 그림은 쓰지 않는다.

실행(저장소 루트에서): .venv/bin/python dedup/analysis/plot_figures.py
출력: dedup/figures/own_lsh_scurve.png, own_exact_recall.png, own_perplexity_seed.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as m

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
R = json.loads((HERE / "results.json").read_text())

# 1. LSH S곡선과 실험 및 논문 예시 쌍
fig, ax = plt.subplots(figsize=(6.6, 4.6))
s = np.linspace(0.3, 1.0, 400)
ax.plot(s, m.lsh_prob(s, 20, 450), color="#1f77b4", label="paper main config: 1-(1-s^20)^450 (9,000 hashes)")
ax.plot(s, m.lsh_prob(s, 20, 40), color="#ff7f0e", ls="--", label="paper alt config: 1-(1-s^20)^40 (800 hashes)")
ax.axvline(0.8, color="#888", lw=0.8, ls=":")
ax.axvline(m.lsh_threshold(20, 450), color="#1f77b4", lw=0.8, ls=":")
ax.text(0.803, 0.05, "Jaccard 0.8\n(miss 0.54%)", fontsize=7, color="#555")
ax.text(0.668, 0.05, "(1/450)^(1/20)\n= 0.737", fontsize=7, color="#1f77b4")
rows = R["s6_near"]["planted_pairs"]
edges = [0.45, 0.6, 0.7, 0.75, 0.8, 0.9, 1.01]
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = [r for r in rows if lo <= r["jaccard"] < hi]
    if not sel:
        continue
    x = np.mean([r["jaccard"] for r in sel])
    y = np.mean([r["candidate"] for r in sel])
    ax.plot([x], [y], "o", color="#d62728", ms=6, zorder=5)
ax.plot([], [], "o", color="#d62728", label="our toy: observed candidate fraction (104 planted pairs, binned)")
for name, v in R["s4_paper_pairs"].items():
    ax.plot([v["jaccard_5gram"]], [-0.04], "|", color="#2ca02c", ms=10)
ax.plot([], [], "|", color="#2ca02c", label="paper Table 1 and 8 example pairs (Jaccard of 5-grams)")
ax.set_xlim(0.3, 1.0)
ax.set_ylim(-0.08, 1.05)
ax.set_xlabel("Jaccard similarity of 5-gram sets, s")
ax.set_ylabel("P(pair becomes an LSH candidate)")
ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.62))
ax.grid(alpha=0.3, lw=0.4)
fig.tight_layout()
fig.savefig(OUT / "own_lsh_scurve.png", dpi=150)
plt.close(fig)

# 2. ExactSubstr: 흩어진 치환 비율에 따른 근접 중복 복사본의 회수율
cats = R["s6_exact"]["by_category"]
ps = [0.005, 0.01, 0.02, 0.04, 0.08]
obs = [cats[f"near{p}"]["recall_all"] for p in ps]
fin = [cats[f"near{p}"]["formula_cover_finite_doc"] for p in ps]
iid = [cats[f"near{p}"]["formula_cover_iid"] for p in ps]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(ps, iid, "s--", color="#999", label="formula q^k(1+(k-1)p), infinite doc")
ax.plot(ps, fin, "^-", color="#1f77b4", label="formula with finite doc length")
ax.plot(ps, obs, "o", color="#d62728", ms=7, label="measured (60 copies per level, k=50)")
ax.set_xscale("log")
ax.set_xlabel("substitution rate p of the near-duplicate copy")
ax.set_ylabel("fraction of copy tokens removed by ExactSubstr")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=7)
ax.grid(alpha=0.3, lw=0.4, which="both")
fig.tight_layout()
fig.savefig(OUT / "own_exact_recall.png", dpi=150)
plt.close(fig)

# 3. 퍼플렉시티: 기본 모델(110M) 시드 3개의 범위와 중앙값
fb = json.loads((HERE / "fig_bars.json").read_text())
med, rng_ = fb["fig7a_base_median"], fb["fig7a_base_seed_range"]
sets = ["C4 Original", "C4 Unique", "LM1B", "Wiki40B"]
trs = ["Original", "NearDup", "ExactSubstr"]
cols = {"Original": "#c44e52", "NearDup": "#55a868", "ExactSubstr": "#4c4cb0"}
fig, axes = plt.subplots(1, len(sets), figsize=(9.4, 3.6))
for ax, ds in zip(axes, sets):
    for i, tr in enumerate(trs):
        lo, hi = rng_[ds][tr]
        ax.plot([i, i], [lo, hi], color=cols[tr], lw=5, alpha=0.45, solid_capstyle="butt")
        ax.plot([i], [med[ds][tr]], "o", color=cols[tr], ms=6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Orig", "NearDup", "ExactSub"], fontsize=7)
    ax.set_title(ds, fontsize=9)
    ax.grid(alpha=0.3, lw=0.4)
axes[0].set_ylabel("perplexity (110M: seed range, median)", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "own_perplexity_seed.png", dpi=150)
plt.close(fig)
print("saved", sorted(p.name for p in OUT.iterdir()))
