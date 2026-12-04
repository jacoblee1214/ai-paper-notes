"""우리가 그린 그래프 세 장. 입력은 results.json과 fig31_points.json. 논문 그림은 쓰지 않는다.

실행: python3 plot_figures.py results.json fig31_points.json ../figures
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open(sys.argv[1]))
F = json.load(open(sys.argv[2]))
out = Path(sys.argv[3])
out.mkdir(exist_ok=True)

# 1. 그림 3.1 하한 곡선 재적합
env = F["envelope"]
lc, ll = np.array(env["logC"]), np.array(env["logL_center"])
fit = R["V4_fig31"]["envelope_fits"][0]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot(10 ** lc, 10 ** ll, ".", ms=2.5, color="#555", label="lower envelope read from Fig. 3.1 raster")
x = np.logspace(-6, 4, 100)
ax.plot(x, 2.57 * x ** -0.048, "--", color="#d62728", label="paper line: 2.57 C^-0.048")
a, b = fit["ls"]["a"], fit["ls"]["b"]
ax.plot(x, a * x ** -b, "-", color="#1f77b4", label=f"our fit (1e-5..250, frontier only): {a:.2f} C^-{b:.4f}\n95% block-bootstrap b in [{fit['b_ci95_ls'][0]:.4f}, {fit['b_ci95_ls'][1]:.4f}]")
e = R["V4_fig31"]["end_175B"]
ax.plot([e["C_read"]], [e["L_read"]], "o", color="#2ca02c", label=f"175B end: L={e['L_read']:.2f} (+{e['above_line_pct']}% over paper line)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("compute C (PetaFLOP/s-days)"); ax.set_ylabel("validation loss L")
ax.set_yticks([1.5, 2, 3, 4, 5]); ax.set_yticklabels(["1.5", "2", "3", "4", "5"])
ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.3, which="both", lw=.4)
fig.tight_layout(); fig.savefig(out / "own_fig31_refit.png", dpi=150); plt.close(fig)

# 2. SuperGLUE 평균: few-zero 격차, WiC 0.00 보정 전후
adj = R["V8_h1_anomalies"]["superglue_zero_wic_adjusted"]
sizes = list(adj)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(sizes, [adj[s]["gap_reported"] for s in sizes], "o-", color="#1f77b4", label="few - zero, as reported (WiC zero-shot = 0.00)")
ax.plot(sizes, [adj[s]["gap_wic_at_chance"] for s in sizes], "s--", color="#ff7f0e", label="few - zero, WiC zero-shot set to 50 (chance)")
ax.set_ylabel("SuperGLUE average gap (points)"); ax.set_xlabel("model size")
ax.legend(fontsize=8); ax.grid(alpha=.3, lw=.4)
fig.tight_layout(); fig.savefig(out / "own_superglue_gap.png", dpi=150); plt.close(fig)

# 3. 오염: 깨끗한 부분집합 - 전체 점수 (95% 구간), 자연 과제와 합성 과제 구분
rows = [x for x in R["V9_contamination_rows"] if "z" in x and x["se_pts"] >= 0.1]
rows.sort(key=lambda x: x["dirty_frac"])
fig, ax = plt.subplots(figsize=(6.6, 7))
y = np.arange(len(rows))
d = np.array([x["diff_pts"] for x in rows]); s = np.array([x["se_pts"] for x in rows])
ax.errorbar(d, y, xerr=1.96 * s, fmt="o", ms=3.5, color="#1f77b4", ecolor="#9ab", capsize=2)
ax.axvline(0, color="k", lw=.7)
ax.set_yticks(y); ax.set_yticklabels([f"{x['task']} ({x['dirty_frac']*100:.0f}% dirty, n_clean={x['n_clean']})" for x in rows], fontsize=7)
ax.set_xlabel("clean - full score (points), 95% CI (random-subset SE)", fontsize=8)
ax.set_xlim(-12, 14); ax.grid(alpha=.3, lw=.4)
fig.tight_layout(); fig.savefig(out / "own_contamination.png", dpi=150); plt.close(fig)
print("saved 3 figures")
