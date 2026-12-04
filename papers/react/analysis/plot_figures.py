"""우리가 그리는 그래프 4장 -> report/figures/own_*.png. verify_tables_results.json 과 논문 표 숫자를 쓴다.
실행: python3 -I analysis/plot_figures.py   (numpy, matplotlib)
"""
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
ROOT = Path(__file__).resolve().parents[1]
V = json.load(open(ROOT / "analysis" / "verify_tables_results.json"))
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 표 1 값과 문항 수 가정별 95% 구간
T1 = {"HotpotQA EM": ({"Standard": 28.7, "CoT": 29.4, "Act": 25.7, "ReAct": 27.4, "CoT-SC": 33.4, "CoT-SC→ReAct": 34.2, "ReAct→CoT-SC": 35.1}, 500, 7405),
      "FEVER 정확도": ({"Standard": 57.1, "CoT": 56.3, "Act": 58.9, "ReAct": 60.9, "CoT-SC": 60.4, "CoT-SC→ReAct": 64.6, "ReAct→CoT-SC": 62.0}, 500, 9999)}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
for ax, (title, (rows, n1, n2)) in zip(axes, T1.items()):
    names = list(rows)
    for i, nm in enumerate(names):
        p = rows[nm]
        lo, hi = wilson(p / 100, n1)
        ax.plot([lo, hi], [i + 0.12] * 2, color="#c0504d", lw=3, solid_capstyle="butt", label=f"n={n1} 가정" if i == 0 else None)
        lo, hi = wilson(p / 100, n2)
        ax.plot([lo, hi], [i - 0.12] * 2, color="#4f81bd", lw=3, solid_capstyle="butt", label=f"n={n2:,} (전체 dev)" if i == 0 else None)
        ax.scatter([p], [i], color="black", s=18, zorder=3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=.3)
axes[0].legend(fontsize=7, loc="upper right")
fig.suptitle("표 1(PaLM-540B)의 점 추정과 95% Wilson 구간. 논문은 평가 문항 수를 적지 않아 두 가정을 함께 그림", fontsize=9)
save(fig, "own_table1_intervals")

# 2) 짝지은 z 대 불일치 비율 (n=500 가정)
cmp_ = [("HotpotQA ReAct - CoT (-2.0%p)", -0.020, 500), ("HotpotQA ReAct→CoT-SC - CoT-SC (+1.7)", 0.017, 500),
        ("HotpotQA CoT-SC→ReAct - CoT-SC (+0.8)", 0.008, 500), ("FEVER ReAct - CoT (+4.6)", 0.046, 500), ("FEVER ReAct - CoT, 그림 2의 CoT 59.3 (+1.6)", 0.016, 500)]
fig, ax = plt.subplots(figsize=(6.4, 4.1))
for name, d, n in cmp_:
    qs = [x / 200 for x in range(max(2, int(abs(d) * 200) + 1), 100)]
    ax.plot(qs, [abs(d) * math.sqrt(n / q) for q in qs], label=name, lw=1.6)
ax.axhline(1.96, color="black", ls="--", lw=1)
ax.axvspan(0.12, 0.31, color="#999999", alpha=.18)
ax.text(0.215, 0.12, "상관 0.7–0.3에 해당하는\n불일치 비율(가정)", ha="center", fontsize=7)
ax.set_xlabel("불일치 비율 (두 방법의 정오가 다른 문항 비율)")
ax.set_ylabel("|z| (McNemar 근사, n=500 가정)")
ax.set_ylim(0, 5.5)
ax.legend(fontsize=7)
ax.grid(alpha=.3)
save(fig, "own_paired_z")

# 3) 표 2 (각 50개 사람 분류)의 비율과 95% 구간
items = [("성공: 거짓 양성 ReAct", 3), ("성공: 거짓 양성 CoT", 7), ("실패: 환각 CoT", 28), ("실패: 환각 ReAct", 0),
         ("실패: 추론 오류 CoT", 8), ("실패: 라벨 모호 CoT", 14)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, (nm, k) in enumerate(items):
    lo, hi = wilson(k / 50, 50)
    ax.plot([lo, hi], [i, i], color="#4f81bd", lw=3, solid_capstyle="butt")
    ax.scatter([100 * k / 50], [i], color="black", s=18, zorder=3)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([x[0] for x in items], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("%  (n=50, 95% Wilson)")
ax.set_title("표 2의 50개 단위 칸. ReAct 실패 칸(47/23/0/29%)은 50개로 환산되지 않아 뺌", fontsize=9)
ax.grid(axis="x", alpha=.3)
save(fig, "own_table2_intervals")

# 4) ALFWorld: 표의 All 열(과제 134개)과 유형 열에서 가중 평균한 값
R = V["table3"]["weighted_all_from_types"]
rows = ["Act(best6)", "ReAct(avg)", "ReAct(best6)", "ReAct-IM(avg)", "ReAct-IM(best6)", "BUTLER(best8)"]
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for i, r in enumerate(rows):
    rep = R[r]["reported_all"]
    lo, hi = wilson(rep / 100, 134)
    ax.plot([lo, hi], [i, i], color="#4f81bd", lw=3, solid_capstyle="butt", label="All 열(보고값) 95% Wilson, n=134" if i == 0 else None)
    ax.scatter([rep], [i], color="black", s=18, zorder=3, label="All 열" if i == 0 else None)
    ax.scatter([R[r]["weighted_from_type_cols"]], [i], facecolors="none", edgecolors="#c0504d", s=40, zorder=3, label="유형 열을 과제 수로 가중한 값" if i == 0 else None)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("성공률 %")
ax.set_title("표 3: 'best' 줄의 유형 열은 칸마다 최댓값이라 All 열보다 높음", fontsize=9)
ax.legend(fontsize=7, loc="lower right")
ax.grid(axis="x", alpha=.3)
save(fig, "own_alfworld_all_vs_types")
print("figures:", sorted(p.name for p in OUT.glob("own_*.png")))
