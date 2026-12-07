"""recompute_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py   (논문 폴더에서)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
INK, GREY, BLUE, ORANGE, LIGHT, RED, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b", "#a9c4e8", "#b3261e", "#2e7d32"


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.grid(axis=grid, color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


# 1. 그림 8 라벨: 모델별 네 집합의 정확도와 Wilson 95% (표본 수 500/200/217/245)
b = d["B_fig8_tests"]
vo, vf, ve = b["overall_Verified_vs_Outside"], b["overall_Verified_vs_Full"], b["overall_Verified_vs_Extra"]
eo = b["overall_Extra_vs_Outside"]
models = [r["model"] for r in vo]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
clean(ax, "x")
series = [("Verified 500", [r["Verified"] for r in vo], [r["ci_a"] for r in vo], BLUE, -0.27),
          ("Full 200", [r["Full"] for r in vf], [r["ci_b"] for r in vf], LIGHT, -0.09),
          ("Extra 217", [r["Extra"] for r in ve], [r["ci_b"] for r in ve], ORANGE, 0.09),
          ("Outside 245", [r["Outside"] for r in vo], [r["ci_b"] for r in vo], RED, 0.27)]
for lab, v, ci, c, off in series:
    ys = [i + off for i in range(len(models))]
    ax.errorbar(v, ys, xerr=[[x - l[0] for x, l in zip(v, ci)], [l[1] - x for x, l in zip(v, ci)]], fmt="o", ms=3.6, color=c,
                ecolor=c, elinewidth=1.1, capsize=0, label=lab)
ax.set_yticks(range(len(models)))
ax.set_yticklabels(models, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("파일 경로 식별 정확도 (%), 선은 Wilson 95% (그림 8 정수 라벨 기준)", color=INK, fontsize=9)
ax.set_xlim(30, 85)
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.set_title("Verified와 Full은 구별되지 않고, Extra와 Outside도 구별되지 않습니다", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fig8_groups.png"), dpi=170)
plt.close(fig)

# 2. 저장소 군집 설계 효과 민감도: Holm 유의 모델 수(10개 중) 대 저장소 내 상관 rho
rows = d["C_cluster"]["deff_sensitivity_V_vs_O"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
clean(ax, "y")
curves = [("verified_fixed", "equal_7x35", "Verified 고정, Outside 균등 7x35", BLUE, "-"),
          ("verified_fixed", "skewed_pandas_heavy", "Verified 고정, Outside 치우침", BLUE, "--"),
          ("verified_random", "equal_7x35", "양쪽 군집, Outside 균등", ORANGE, "-"),
          ("verified_random", "skewed_pandas_heavy", "양쪽 군집, Outside 치우침", ORANGE, "--")]
for vm, sc, lab, c, ls in curves:
    pts = [(r["rho"], r["n_models_holm_lt_0.05"]) for r in rows if r["verified_mode"] == vm and r["outside_scenario"] == sc]
    pts.sort()
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker="o", color=c, label=lab, lw=1.6, ms=4)
ax.axvspan(0.047, 0.095, color="#f0e6c8", alpha=0.7, lw=0)
ax.text(0.071, 10.6, "제3자 자료의\nICC 추정 0.05-0.10", ha="center", fontsize=7.5, color=INK)
ax.set_xscale("log")
ax.set_xticks([0.02, 0.05, 0.1, 0.2])
ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2"])
ax.set_ylim(-0.5, 12.2)
ax.set_xlabel("저장소 내 상관 rho (log)", color=INK)
ax.set_ylabel("Holm 유의 모델 수 (10개 중)", color=INK)
ax.legend(fontsize=7.5, frameon=False, loc="center right")
ax.set_title("Verified 대 Outside 차이(12-22%p)는 저장소 군집을 넣으면 rho 0.05-0.1에서 흔들립니다", fontsize=9.3, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cluster_sensitivity.png"), dpi=170)
plt.close(fig)

# 3. 5-gram 분해: 겹침(GT) = 겹침(버기) + Delta5, Claude 4종, Verified 대 Outside
dec = d["E_fig10_11"]["claude_decomposition"]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
clean(ax, "y")
w = 0.36
for i, r in enumerate(dec):
    for k, (key_b, key_d, c_b, off, lab) in enumerate([("overlap_buggy_Verified", "delta5_Verified", BLUE, -w / 2 - 0.02, "Verified"),
                                                       ("overlap_buggy_Outside", "delta5_Outside", RED, w / 2 + 0.02, "Outside")]):
        ax.bar(i + off, r[key_b], w, color=c_b, alpha=0.55, label=(f"{lab}: 버기 코드와의 겹침" if i == 0 else None))
        ax.bar(i + off, r[key_d], w, bottom=r[key_b], color=c_b, label=(f"{lab}: 수정 때문에 늘어난 몫(Delta5)" if i == 0 else None))
        ax.text(i + off, r[key_b] + r[key_d] + 0.5, f"{r[key_b] + r[key_d]:.1f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(range(4))
ax.set_xticklabels([r["model"] for r in dec], fontsize=8.5)
ax.set_ylabel("5-gram 겹침 (%)", color=INK)
ax.legend(fontsize=7.3, frameon=False, loc="upper left")
ax.set_title("정답 함수와의 겹침의 80% 이상은 버기(수정 전) 함수와도 겹칩니다", fontsize=9.8, color=INK, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fivegram_decomp.png"), dpi=170)
plt.close(fig)
print("saved figures")
