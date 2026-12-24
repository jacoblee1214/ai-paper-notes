"""NV-CoT 분석의 자체 그림 두 장을 그린다(논문 그림 아님). report/figures/ 에 저장.

  own_discordance_budget.png : 표 1의 27개 쌍 비교에서, z>=1.96이 되려면 두 모델이 갈리는 문항이 전체의 몇 % 이하여야 하는가
  own_vstar_wilson.png       : V* 전체(191문항) 정확도의 Wilson 95% 구간(주요 행)

실행: python3 -I analysis/plot_figures.py   (analysis/recompute_results.json 필요)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recompute import T1, COLS, grim_ks, wilson  # noqa: E402

OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GREY, BLUE, ORANGE, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e", "#3a8a5a"

# ---- 그림 1: 갈림 예산
pairs = res["paired_net_and_mcnemar_bounds"]
labels = {"V_all": "V* 전체", "H4_all": "HR4K 전체", "H8_all": "HR8K 전체"}
colors = {"Vis-CoT-7B -> NV-CoT-SFT": BLUE, "DeepEyes-7B -> NV-CoT-RL": ORANGE, "DeepEyes-7B-multi -> NV-CoT-RL-multi": GREEN}
names = {"Vis-CoT-7B -> NV-CoT-SFT": "SFT (Vis-CoT 대비)", "DeepEyes-7B -> NV-CoT-RL": "RL 단일 호출 (DeepEyes 대비)",
         "DeepEyes-7B-multi -> NV-CoT-RL-multi": "RL 다중 호출"}
fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=200)
w = 0.26
for j, (pair, rows) in enumerate(pairs.items()):
    xs, ys, ns = [], [], []
    for i, col in enumerate(["V_all", "H4_all", "H8_all"]):
        r = next(x for x in rows if x["col"] == col)
        frac = 100 * r["max_discordant_for_z_1.96"] / r["n"]
        ax.bar(i + (j - 1) * w, frac, w * 0.92, color=colors[pair], label=names[pair] if i == 0 else None)
        ax.text(i + (j - 1) * w, frac + 0.12, f'+{r["net"]}', ha="center", fontsize=8, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels([f'{labels[c]} (n={next(x for x in pairs["DeepEyes-7B -> NV-CoT-RL"] if x["col"] == c)["n"]})' for c in ["V_all", "H4_all", "H8_all"]], fontsize=9)
ax.set_ylabel("z≥1.96이 되려면 두 모델이 갈리는\n문항의 상한 (% of n)", fontsize=9)
ax.set_title("순증가 문항이 유의하려면 두 모델이 거의 같은 문항을 맞혀야 한다 (막대 위 숫자는 순증가 문항 수)", fontsize=9, color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "own_discordance_budget.png")
plt.close(fig)

# ---- 그림 2: V* Wilson
rows = ["Qwen2.5-VL-7B", "Vis-CoT-7B", "NV-CoT-SFT", "LVR-7B", "DeepEyes-7B", "Qwen2.5-VL-32B", "NV-CoT-RL", "ZoomEye-7B",
        "DeepEyes-7B-multi", "NV-CoT-RL-multi"]
show = {"NV-CoT-SFT": "NV-CoT (SFT)", "NV-CoT-RL": "NV-CoT (RL)", "DeepEyes-7B-multi": "DeepEyes-7B (다중 호출)",
        "NV-CoT-RL-multi": "NV-CoT (RL, 다중 호출)"}
fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
n = 191
for y, name in enumerate(rows):
    p = T1[name][COLS.index("V_all")]
    k = grim_ks(p, n)[0] if grim_ks(p, n) else round(p * n / 100)
    lo, hi = wilson(k, n)
    is_nv = name.startswith("NV-CoT")
    ax.plot([100 * lo, 100 * hi], [y, y], color=ORANGE if is_nv else BLUE, lw=2.2)
    ax.plot([p], [y], "o", color=ORANGE if is_nv else BLUE, ms=5)
    ax.text(101.2, y, f"{p:.1f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([show.get(r, r) for r in rows], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(60, 106)
ax.set_xlabel("V* Bench 전체 정확도 (%), Wilson 95% 구간, n=191", fontsize=9)
ax.axvspan(100 * wilson(170, n)[0], 100 * wilson(170, n)[1], color=ORANGE, alpha=0.10)
ax.set_title("NV-CoT(RL)의 구간(음영)이 DeepEyes, 32B, ZoomEye와 겹친다", fontsize=9.5, color=INK)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_vstar_wilson.png")
plt.close(fig)
print("wrote figures")
