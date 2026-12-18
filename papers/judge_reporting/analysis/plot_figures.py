"""우리가 그린 그래프 한 장(두 패널). 논문 그림은 쓰지 않는다.

  (a) 구간 (6)의 정확 포함률(몬테카를로 아님): 논문 설계 n = 1000, m0 = m1 = 100, (q0, q1) = (0.7, 0.9)
  (b) 그림 3 재계산: p-hat = 0.3, n -> inf에서 구간 길이 대 보정 표본 크기

실행: python3 analysis/plot_figures.py   -> figures/own_exact_coverage_and_length.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as m

HERE = Path(__file__).resolve().parent
th = np.round(np.linspace(0, 1, 21), 2)
c_shift = m.exact_coverage(th, 0.7, 0.9, 1000, 100, 100, shift=True)
c_noshift = m.exact_coverage(th, 0.7, 0.9, 1000, 100, 100, shift=False)
c_naive = m.exact_coverage_naive(th, 0.7, 0.9, 1000)

ms = np.arange(100, 1001, 10)
eq, ad = [], []
for mm in ms:
    c = m.ci_adjusted(0.3, 0.7, 0.9, 10**9, mm // 2, mm // 2)
    eq.append(float(c["hi"] - c["lo"]))
    a0, a1 = m.allocate_algorithm1(int(mm), 0.3, 0.7, 0.9, 0)
    c = m.ci_adjusted(0.3, 0.7, 0.9, 10**9, a0, a1)
    ad.append(float(c["hi"] - c["lo"]))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
ax = axes[0]
ax.plot(th, c_naive, "o-", color="#c44e52", ms=4, label="raw rate interval")
ax.plot(th, c_noshift, "s-", color="#8c8c8c", ms=4, label="interval (6) without center shift")
ax.plot(th, c_shift, "o-", color="#222222", ms=4, label="interval (6) as published")
ax.axhline(0.95, color="#555555", ls="--", lw=1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("true accuracy theta")
ax.set_ylabel("exact coverage probability")
ax.set_title("(a) n=1000, m0=m1=100, (q0, q1)=(0.7, 0.9)", fontsize=9)
ax.legend(fontsize=7, loc="center left")
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
ax.plot(ms, eq, "--", color="#8c8c8c", label="equal split m0=m1")
ax.plot(ms, ad, "-", color="#222222", label="Algorithm 1 split")
ax.axhline(0.1, color="#555555", ls=":", lw=1)
ax.axvline(200, color="#c44e52", ls="--", lw=1)
ax.text(205, 0.165, "text: m ~ 200", color="#c44e52", fontsize=8)
first = next(int(mm) for mm, v in zip(ms, eq) if v < 0.1)
ax.axvline(first, color="#4c72b0", ls="--", lw=1)
ax.text(first + 5, 0.142, f"recomputed: m = {first}", color="#4c72b0", fontsize=8)
ax.set_xlabel("calibration size m = m0 + m1")
ax.set_ylabel("interval length")
ax.set_title("(b) p-hat=0.3, (q0, q1)=(0.7, 0.9), n -> inf", fontsize=9)
ax.legend(fontsize=7, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = HERE.parent / "figures" / "own_exact_coverage_and_length.png"
fig.savefig(out)
print(out)
