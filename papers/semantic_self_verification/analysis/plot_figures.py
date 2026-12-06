"""ssv_toy_results.json 에서 그래프를 그린다: report/figures/own_scaling.png

실행: python3 -I plot_figures.py   (matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

d = json.loads((HERE / "ssv_toy_results.json").read_text(encoding="utf-8"))
grid = d["D_scaling"]["grid"]

fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=150)
colors = {2.0: "#7fb069", 3.0: "#4c8bbd", 4.26: "#c0392b", 6.0: "#8e7cc3"}
for alpha in (2.0, 3.0, 4.26, 6.0):
    rows = sorted((g for g in grid if g["alpha"] == alpha), key=lambda g: g["n"])
    ax.plot([g["n"] for g in rows], [g["median_decisions"] for g in rows], "o-", color=colors[alpha], label=f"절/변수 비 {alpha}")
ax.set_yscale("log")
ax.set_ylim(3, 3e5)
ax.set_xlabel("변수(용어) 수 n")
ax.set_ylabel("DPLL 분기 수의 중앙값 (로그 눈금)")
ax.set_title("무작위 3-SAT 형식의 SSV 사례: 같은 NP-난해 문제도 사례에 따라 비용이 다름", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.text(0.01, 0.005, "우리 토이(analysis/ssv_toy.py), n≤60은 20개, n≥80은 10개 사례, 분기 상한 5만(도달 0건). 전수 탐색 2^n은 n=60에서 1e18이라 그리지 않음", fontsize=6.5, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(FIG / "own_scaling.png")
print("wrote", FIG / "own_scaling.png")
