"""분석 그림 3장 (직접 그림). 입력은 analysis/table_checks_results.json. 그림은 report/figures/own_*.png"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, RED, GREEN = "#1f5fae", "#d9822b", "#7a7a7a", "#c0392b", "#2e7d32"
R = json.load(open(ROOT / "analysis" / "table_checks_results.json"))

# 1. 표 4 정확도 + 80문항 Wilson 구간 + 상수 바닥
rows = [r for r in R["table4"] if r["evaluator"] != "Human avg" and "HITLC" not in r["method"]]
fig, ax = plt.subplots(figsize=(8.6, 5.2))
floor = R["human_final"]["constant_floor_acc"] * 100
labels = []
for i, r in enumerate(rows):
    y = len(rows) - 1 - i
    col = ORANGE if r["evaluator"] == "ChatGPT" else (BLUE if r["evaluator"] == "GPT-4" else GRAY)
    lo, hi = r["wilson"]
    ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=2)
    ax.plot(r["acc_pct"], y, "o", color=col)
    labels.append(f'{r["evaluator"]} {r["method"]}' if r["method"] != "-" else r["evaluator"])
ax.axvline(floor, color=RED, ls="--", lw=1.2)
ax.text(floor - 0.4, 1.5, f"항상 '{R['human_final']['constant_floor_class']}' 답하기 {floor:.2f}%", color=RED, fontsize=8, ha="right")
ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels[::-1], fontsize=8)
ax.set_xlabel("사람 다수결 라벨과의 정확도 (%) 와 Wilson 95% 구간 (n=80)")
ax.set_title("표 4: 구간이 서로 크게 겹치고 상수 바닥(51.25%)이 대부분 구간 안에 있음", fontsize=9)
ax.set_xlim(30, 90); ax.grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "own_table4_ci.png", dpi=150); plt.close(fig)

# 2. 사람 세 명의 일치 구조: x(1:1:1 분열 문항 수)에 따른 만장일치 수와 Fleiss kappa
hs = R["human_structure"]["table"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
xs = [t["x_three_way_split"] for t in hs]
ax[0].stackplot(xs, [t["unanimous"] for t in hs], [t["split_2_1"] for t in hs], xs,
                colors=[GREEN, ORANGE, RED], labels=["만장일치", "2:1 분열", "1:1:1 분열"])
ax[0].set_xlabel("1:1:1 분열 문항 수 x"); ax[0].set_ylabel("문항 수 (합 80)"); ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
ax[0].set_title("사람별 정확도 55·61·56개에서 역산한 문항 구조", fontsize=9)
ax[1].plot(xs, [t["fleiss_kappa"] for t in hs], color=BLUE)
ax[1].axhline(0.54, color=RED, ls="--"); ax[1].text(1, 0.55, "논문 표 4 평균 κ 0.54 (다수결에 자기 표 포함)", color=RED, fontsize=7.5)
ax[1].set_ylim(0, 0.7); ax[1].set_xlabel("1:1:1 분열 문항 수 x"); ax[1].set_ylabel("Fleiss κ (범주 비율은 최종 라벨 분포로 근사)")
ax[1].set_title("세 사람끼리의 일치도는 κ 0.07–0.30", fontsize=9); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "own_human_structure.png", dpi=150); plt.close(fig)

# 3. 표 2: 위치별 승률과 80문항 구간
t2 = R["table2"]
fig, ax = plt.subplots(figsize=(8.2, 3.8))
names = list(t2.keys())
for i, n in enumerate(names):
    r = t2[n]
    for j, (key, ci, col) in enumerate((("a1_k", "a1_ci", BLUE), ("a2_k", "a2_ci", ORANGE))):
        x = i + (j - 0.5) * 0.3
        ax.errorbar(x, r[key] / 80 * 100, yerr=[[r[key] / 80 * 100 - r[ci][0] * 100], [r[ci][1] * 100 - r[key] / 80 * 100]], fmt="o", color=col, capsize=3)
ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" / ", "\n") for n in names], fontsize=7.5)
ax.plot([], [], "o", color=BLUE, label="Vicuna가 Assistant 1 자리"); ax.plot([], [], "o", color=ORANGE, label="Vicuna가 Assistant 2 자리")
ax.set_ylabel("Vicuna-13B 승률 (%)"); ax.set_title("표 2: 순서만 바꾼 승률과 Wilson 95% 구간 (n=80)", fontsize=9); ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "own_position_win.png", dpi=150); plt.close(fig)
print("ok")
