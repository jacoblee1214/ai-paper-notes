"""table_data.py, stats_results.json으로 그래프 세 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from table_data import MODELS, T6, T9, WEB_ARMS  # noqa: E402

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ST = json.loads((HERE / "stats_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"
ROW = {(r[0], r[1]): r for r in T6}
SHORT = {"GPT-4.1-mini": "4.1-mini", "GPT-4o-mini": "4o-mini", "Qwen3-14B": "Q3-14B", "Llama3-70B": "L3-70B", "Qwen3-235B": "Q3-235B"}

# 1) 항해: 같은 형식끼리 맞는 안내 대 틀린 안내(표 6), 안내 없음
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
for ax, (fmt, wrong, title) in zip(axes, [("tile-based", "wrong tiles", "타일 수 형식"), ("turn-based", "wrong turns", "회전 형식")]):
    w = 0.26
    for k, (lab, key, col) in enumerate([("맞는 안내", ("Nav", fmt), BLUE), ("틀린 안내(±1)", ("Nav", wrong), RED), ("안내 없음", ("Nav", "None"), GREY)]):
        xs = [i + (k - 1) * w for i in range(5)]
        v = [ROW[key][3][j][0] for j in range(5)]
        e = [ROW[key][3][j][1] for j in range(5)]
        ax.bar(xs, v, w, yerr=e, color=col, label=lab, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(5)); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_ylim(0, 108); ax.grid(axis="y", lw=0.3)
axes[0].set_ylabel("성공률 % (100과제, 막대 = 시드 간 SE)", fontsize=8.5)
axes[1].legend(fontsize=8, loc="upper right", frameon=False)
fig.suptitle("항해: 같은 형식끼리 맞춰 보면 틀린 안내의 하락은 타일 수 형식에 몰려 있습니다 (표 6)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "own_nav_format_matched.png", dpi=170); plt.close(fig)

# 2) 안내 대 안내 없음: 행별 (안내 − 없음) 점, 모델별, Holm 유의 채움
cells = ST["F2_cells"]
rows = []
for c in cells:
    k = (c["env"], c["guidance"], c["G"])
    if k not in rows: rows.append(k)
GCOL = {"P": BLUE, "IN": RED, "IC": ORANGE, "U": ORANGE, "M": GREEN}
GLAB = {"P": "맞음", "IN": "틀림", "IC": "불완전", "U": "모호", "M": "어긋남(환경)"}
order = {"P": 0, "IN": 1, "IC": 2, "U": 3, "M": 4}
rows.sort(key=lambda k: (k[0].split("-")[0], order[k[2]], k[0], k[1]))
fig, ax = plt.subplots(figsize=(8.8, 7.4))
for yi, k in enumerate(rows):
    for j, m in enumerate(MODELS):
        c = next(c for c in cells if (c["env"], c["guidance"], c["G"]) == k and c["model"] == m)
        ax.scatter(c["diff"], yi + (j - 2) * 0.13, s=22, facecolors=GCOL[k[2]] if c["p_holm"] < 0.05 else "white", edgecolors=GCOL[k[2]], lw=1.0, zorder=3)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{r[0]} {r[1]} ({GLAB[r[2]]})" for r in rows], fontsize=7)
ax.invert_yaxis(); ax.grid(axis="x", lw=0.3)
ax.set_xlabel("(안내 있음 - 안내 없음) 성공률 %p, 점 5개 = 모델 5개, 채운 점 = Holm 보정 후 p<0.05", fontsize=8.5)
ax.set_title("안내 있음이 '항상 무시'(안내 없음)보다 낮은 점은 95셀 중 15개, Holm 유의는 2개입니다 (표 6)", fontsize=9.6)
fig.tight_layout(); fig.savefig(FIG / "own_guided_minus_none.png", dpi=170); plt.close(fig)

# 3) 웹: 도메인별 Wilson 95% 구간(복원한 k/n)
fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.6), sharey=True)
colors = {"맞음": BLUE, "불완전": ORANGE, "모호": ORANGE, "틀림(UI 이름)": RED, "어긋남(환경)": GREEN, "없음": GREY}
for ax, dom in zip(axes, T9):
    cs = [c for c in ST["web_cells"] if c["domain"] == dom]
    for i, c in enumerate(cs):
        col = colors[c["type"]]
        ax.errorbar(c["p_from_k"], i, xerr=[[c["p_from_k"] - c["wilson_lo"]], [c["wilson_hi"] - c["p_from_k"]]], fmt="o", color=col, capsize=2, ms=4, lw=1.1)
    ax.set_yticks(range(7)); ax.set_yticklabels([c["arm"] for c in cs], fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.grid(axis="x", lw=0.3); ax.set_title(f"{dom} (n={cs[0]['n']})", fontsize=9)
    ax.set_xlabel("성공률 % (Wilson 95%)", fontsize=8)
fig.suptitle("웹: 모든 안내 변형이 맞는 안내보다 낮고, 안내 없음과는 도메인에 따라 구간이 겹칩니다 (표 9)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(FIG / "own_web_wilson.png", dpi=170); plt.close(fig)
print("wrote 3 figures")
