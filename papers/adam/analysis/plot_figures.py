"""우리가 그린 그래프 두 장. 실행: python3 plot_figures.py (수 초)"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(__file__))
from minimal_impl import one_spike_ratio, reddi_run, worst_case_limit, worst_case_ratio  # noqa: E402

for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")

# 그림 1: 스텝 크기 상한
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (b1, b2) in zip(axes, [(0.9, 0.999), (0.9, 0.99)]):
    ts = list(range(1, 3001, 5))
    ax.plot(ts, [one_spike_ratio(b1, b2, t) for t in ts], label="한 번 튀는 수열 (논문 2.1절)")
    ax.plot(ts, [worst_case_ratio(b1, b2, t)[0] for t in ts], label="모든 수열의 sup (Cauchy-Schwarz)")
    ax.axhline(max((1 - b1) / (1 - b2) ** 0.5, 1.0), color="gray", ls="--", lw=1, label="논문의 상한")
    ax.axhline(worst_case_limit(b1, b2), color="C1", ls=":", lw=1, label="sup의 t→∞ 극한")
    ax.set_title(f"β1={b1}, β2={b2}")
    ax.set_xlabel("t")
    ax.set_ylabel("|m_hat / sqrt(v_hat)| 의 최댓값 (=|Δ|/α, ε=0)")
    ax.set_xscale("log")
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_step_bound.png"), dpi=140)

# 그림 2: Reddi 반례
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
T = 300
for meth, c in (("adam", "C3"), ("amsgrad", "C0")):
    xs, _ = reddi_run(C=3.0, T=T, alpha=0.9, method=meth)
    axes[0].plot(range(1, T + 2), xs, color=c, label={"adam": "Adam (β2=1/(1+C²)=0.1)", "amsgrad": "AMSGrad"}[meth], lw=1)
xs, _ = reddi_run(C=3.0, T=T, alpha=0.9, beta2=0.999, method="adam_debias")
axes[0].plot(range(1, T + 2), xs, color="C2", lw=1, label="Adam, β2=0.999")
axes[0].axhline(-1, color="gray", ls="--", lw=0.8)
axes[0].set_title("Reddi 외 반례 (C=3, β1=0, 최적 x=-1)")
axes[0].set_xlabel("t"); axes[0].set_ylabel("x_t"); axes[0].legend(fontsize=7)
b2s = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999]
for C, ls in ((3.0, "-"), (10.0, "--")):
    ys = [reddi_run(C=C, T=6000, alpha=0.9, beta2=b, method="adam")[1][-1] / 6000 for b in b2s]
    axes[1].plot(b2s, ys, ls, marker="o", ms=3, label=f"Adam C={C:g}")
from matplotlib.ticker import FuncFormatter
axes[1].set_xscale("log"); axes[1].set_yscale("log")
for a in (axes[1].xaxis, axes[1].yaxis):
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axes[1].set_xlabel("β2"); axes[1].set_ylabel("T=6000의 평균 regret")
axes[1].set_title("같은 수열에서 β2를 바꾸면 (β1=0)")
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_reddi.png"), dpi=140)
print("ok")
