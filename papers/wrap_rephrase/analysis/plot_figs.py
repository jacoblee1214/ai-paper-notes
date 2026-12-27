"""우리가 그린 그래프 세 장. 입력은 fig_reads.json과 wrap_checks_results.json. 논문 그림은 쓰지 않는다(값은 그림에서 읽은 것).

실행(폴더 안): python3 analysis/plot_figs.py
출력: report/figures/own_speedup.png, own_table1_diff.png, own_cost.png
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "fig_reads.json").read_text(encoding="utf-8"))
C = json.loads((ROOT / "analysis" / "wrap_checks_results.json").read_text(encoding="utf-8"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# 1. 그림 1b에서 읽은 곡선과 로그 적합, 기준 점선과 도달 토큰
fig, ax = plt.subplots(figsize=(6.4, 4.2))
cols = {"WRAP-85B": "#1f5fae", "C4-85B": "#d9822b", "C4-170B": "#3a9a5b", "RW-300B": "#b83a3a"}
for k, v in R["fig1b_tokens_acc"].items():
    v = np.array(v)
    ax.plot(v[:, 0], v[:, 1], "o-", ms=3, lw=1.2, color=cols[k], label=k + " (read)")
    f = C["fig1b_log_fit"][k]
    xs = np.linspace(50, 300, 60)
    ax.plot(xs, f["a"] + f["b"] * np.log(xs), "--", lw=0.8, color=cols[k], alpha=0.7)
lvl = R["fig1b_tokens_acc"]["C4-85B"][-1][1]
ax.axhline(lvl, color="#444", lw=0.8, ls=":")
sp = C["fig1b_speedup"]
t = sp["C4-85B 마지막 점=45.75"]["WRAP이 도달한 토큰(B)"]
ax.annotate(f"WRAP reaches {lvl:.2f} at {t:.0f}B\n= {300 / t:.2f}x (paper: ~3x)", xy=(t, lvl), xytext=(150, 41.6), arrowprops={"arrowstyle": "->"}, fontsize=8)
ax.set_xlabel("tokens seen (B)")
ax.set_ylabel("avg zero-shot accuracy (13 tasks)")
ax.set_title("Fig. 1b values read from vector paths; dashed = log fit (t >= 50B)", fontsize=9)
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "own_speedup.png", dpi=170)
plt.close(fig)

# 2. 표 1 과제별 차이와 문항 표준오차 (Synthetic+C4 - Half C4, - Full C4), Anthology 판
tasks = list(C["table1_compare"]["AC: Synthetic+C4 - Half C4 (85B)"]["per_task"].keys())
fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(tasks))
for j, (key, lab, col) in enumerate((("AC: Synthetic+C4 - Half C4 (85B)", "vs Half C4 (85B)", "#1f5fae"), ("AC: Synthetic+C4 - Full C4 (170B)", "vs Full C4 (170B)", "#d9822b"))):
    pt = C["table1_compare"][key]["per_task"]
    d = [pt[t]["diff"] for t in tasks]
    se = [1.96 * pt[t]["se"] for t in tasks]
    ax.errorbar(x + (j - 0.5) * 0.25, d, yerr=se, fmt="o", ms=4, capsize=2, color=col, label=lab)
ax.axhline(0, color="#444", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(tasks, rotation=40, ha="right")
ax.set_ylabel("Synthetic+C4 minus baseline (points)")
ax.set_title("Table 1 differences, item-level 95% (assumed test-set sizes, unpaired, no seed variance)", fontsize=8.5)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "own_table1_diff.png", dpi=170)
plt.close(fig)

# 3. 1.3B 총 GPU시간 비교 (기준선 대 WRAP 시나리오)
cost = C["cost_1p3B"]
labels = ["baseline\n300B tokens", "WRAP\ngen 25k\n(paper)", "WRAP\ngen 28.3k\n(recomputed)", "WRAP\nQwen-1.8B\n(gen/3)", "WRAP\nQwen + spec.\ndecoding (gen/12)"]
key_t = "학습 10.7k(자체 계산)"
key_p = "학습 6k(논문)"
bl_p, bl_s = cost[f"1.3B 총비용 생성 25k(논문) + {key_p}/3"]["기준선"], cost[f"1.3B 총비용 생성 25k(논문) + {key_t}/3"]["기준선"]
gens = ["생성 25k(논문)", "생성 28.3k(자체 계산)", "Qwen-1.8B 3배 빠름 8.3k", "Qwen+추측적 디코딩 3-5배 추가 1.7k-2.8k"]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
w = 0.38
xp = np.arange(5)
vals_p = [bl_p] + [cost[f"1.3B 총비용 {g} + {key_p}/3"]["WRAP"] for g in gens]
vals_s = [bl_s] + [cost[f"1.3B 총비용 {g} + {key_t}/3"]["WRAP"] for g in gens]
ax.bar(xp - w / 2, vals_p, w, color="#3a9a5b", label="training cost as written in paper (6.1k GPU-h)")
ax.bar(xp + w / 2, vals_s, w, color="#1f5fae", label="training cost from paper's own throughput (10.7k GPU-h)")
for xi, v in zip(xp - w / 2, vals_p):
    ax.text(xi, v + 300, f"{v / 1000:.1f}k", ha="center", fontsize=7)
for xi, v in zip(xp + w / 2, vals_s):
    ax.text(xi, v + 300, f"{v / 1000:.1f}k", ha="center", fontsize=7)
ax.set_xticks(xp)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("A100 GPU-hours (1.3B model)")
ax.set_title("WRAP total = generation + training/3 (3x speedup assumed to hold)", fontsize=9)
ax.set_ylim(0, 42000)
ax.legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "own_cost.png", dpi=170)
plt.close(fig)
print("ok")
