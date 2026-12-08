"""그래프 네 장(우리가 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json, recompute.py의 표 2 전사값
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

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
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"
JUDGES = ["OSS20", "QwQ32", "OSS120", "ClS4", "Gem", "GPT5"]
GENS = ["Sm3B", "Ll8B", "Qw32B", "Ll70B", "GPT5g"]
GNAME = {"Sm3B": "SmolLM3-3B", "Ll8B": "Llama-3.1-8B", "Qw32B": "Qwen3-32B", "Ll70B": "Llama-3.3-70B", "GPT5g": "GPT-5.4(생성기)"}
JNAME = {"OSS20": "GPT-OSS-20B", "QwQ32": "QwQ-32B", "OSS120": "GPT-OSS-120B", "ClS4": "Claude 4.5", "Gem": "Gemini-2.5-Pro", "GPT5": "GPT-5.4"}
detail = rc["floor_detail"]
TIERS = ["easy", "medium", "hard"]

# 1. 생성기별: 항상 1.0 판정자(바닥)와 판정자 여섯의 범위
fig, axes = plt.subplots(1, 5, figsize=(11.5, 3.6), sharey=True)
for ax, g in zip(axes, GENS):
    floor = [detail[f"{g}|{t}|GT"]["floor"] for t in TIERS]
    for cond, col, lab in (("noGT", BLUE, "GT 없음"), ("GT", GRN, "GT 있음")):
        lo, hi, mid = [], [], []
        for t in TIERS:
            e = detail[f"{g}|{t}|{cond}"]
            v = [e["floor"] + x for x in e["excess"].values()]
            lo.append(min(v)); hi.append(max(v)); mid.append(sum(v) / len(v))
        ax.fill_between(range(3), lo, hi, color=col, alpha=0.18)
        ax.plot(range(3), mid, color=col, marker="o", ms=3.5, lw=1.5, label=f"판정자 6명 평균, {lab}")
    ax.plot(range(3), floor, color="#222", ls="--", lw=1.5, marker="s", ms=3.5, label="항상 1.0 판정자(표 11)")
    ax.set_xticks(range(3)); ax.set_xticklabels(["쉬움", "중간", "어려움"], fontsize=8)
    ax.set_title(GNAME[g], fontsize=9)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("프로그램 판정자와의 정렬도 (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.suptitle("판정자 정렬도는 '항상 통과' 상수 판정자의 정렬도(= 생성기 정확도)를 따라 내려간다 (표 2, 11)", fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 0.94)); fig.savefig(os.path.join(OUT, "own_floor_vs_judges.png"), dpi=170); plt.close(fig)

# 2. 바닥 대비 초과 이득: 난이도별(막대)과 판정자별
fl = rc["floor_always_pass"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.7))
x = range(3)
a1.bar([i - 0.2 for i in x], [fl["mean_excess_GT_by_tier"][t] for t in TIERS], width=0.38, color=GRN, label="GT 있음")
a1.bar([i + 0.2 for i in x], [fl["mean_excess_noGT_by_tier"][t] for t in TIERS], width=0.38, color=BLUE, label="GT 없음")
for i, t in enumerate(TIERS):
    a1.text(i - 0.2, fl["mean_excess_GT_by_tier"][t] + 0.15, f'{fl["mean_excess_GT_by_tier"][t]:+.1f}', ha="center", fontsize=8)
    a1.text(i + 0.2, fl["mean_excess_noGT_by_tier"][t] + 0.15, f'{fl["mean_excess_noGT_by_tier"][t]:+.1f}', ha="center", fontsize=8)
a1.axhline(0, color="#222", lw=1)
a1.set_xticks(list(x)); a1.set_xticklabels(["쉬움", "중간", "어려움"])
a1.set_ylabel("정렬도 - 항상 1.0 바닥 (%p, 30칸 평균)"); a1.set_title("난이도별 평균 초과 이득", fontsize=9); a1.legend(fontsize=8, frameon=False)
xs = range(len(JUDGES))
a2.bar([i - 0.2 for i in xs], [fl["mean_excess_GT_by_judge"][j] for j in JUDGES], width=0.38, color=GRN, label="GT 있음")
a2.bar([i + 0.2 for i in xs], [fl["mean_excess_noGT_by_judge"][j] for j in JUDGES], width=0.38, color=BLUE, label="GT 없음")
a2.axhline(0, color="#222", lw=1)
a2.set_xticks(list(xs)); a2.set_xticklabels([JNAME[j] for j in JUDGES], rotation=25, fontsize=7.5)
a2.set_title("판정자별 평균 초과 이득(15칸 평균)", fontsize=9)
fig.suptitle("쉬운 질의에서 판정자는 상수 판정자와 같고(+0.0 / +1.6), Gemini는 GT를 보면 바닥보다 낮다", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "own_excess_floor.png"), dpi=170); plt.close(fig)

# 3. 어려움·GT 없음: 판정자 범위 대 생성기 범위
fig, ax = plt.subplots(figsize=(7.4, 3.8))
order = sorted(GENS, key=lambda g: detail[f"{g}|hard|noGT"]["floor"])
for i, g in enumerate(order):
    e = detail[f"{g}|hard|noGT"]
    v = [e["floor"] + x for x in e["excess"].values()]
    ax.scatter([i] * 6, v, color=BLUE, s=18, zorder=3, label="판정자 6명" if i == 0 else None)
    ax.scatter([i], [e["floor"]], color="#222", marker="s", s=34, zorder=4, label="항상 1.0 바닥" if i == 0 else None)
ax.axhspan(77, 82, color=ORG, alpha=0.18); ax.text(0.55, 82.4, "논문의 '77-82% 천장'", ha="left", fontsize=8, color=ORG)
ax.set_xticks(range(5)); ax.set_xticklabels([GNAME[g] for g in order], fontsize=8)
ax.set_ylabel("어려움·GT 없음 정렬도 (%)"); ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("판정자 간 차이는 생성기 간 차이(13.6%p)에 비해 작다(1.8%p). 높이는 생성기 정확도가 정한다", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_hard_nogt_ceiling.png"), dpi=170); plt.close(fig)

# 4. 사람 검증 120건: 프로그램 기준 대 사람 기준 순위
hv = rc["human_validation"]
T13 = {"QwQ-32B": (82.9, 74.3), "GPT-OSS-120B": (82.2, 79.4), "GPT-OSS-20B": (79.0, 70.2), "GPT-5.4": (78.7, 71.2), "Gemini-2.5-Pro": (78.3, 68.0), "Claude 4.5": (78.1, 74.5)}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ypos_l = {"QwQ-32B": 82.9, "GPT-OSS-120B": 82.0, "GPT-OSS-20B": 79.6, "GPT-5.4": 78.7, "Gemini-2.5-Pro": 77.8, "Claude 4.5": 76.9}
ypos_r = {"GPT-OSS-120B": 79.4, "Claude 4.5": 75.0, "QwQ-32B": 73.9, "GPT-5.4": 71.2, "GPT-OSS-20B": 70.2, "Gemini-2.5-Pro": 68.0}
for name, (p, h) in T13.items():
    col = RED if name == "QwQ-32B" else (GRN if name == "GPT-OSS-120B" else GREY)
    ax.plot([0, 1], [p, h], color=col, marker="o", lw=1.8)
    ax.text(-0.04, ypos_l[name], f"{name} {p}", ha="right", va="center", fontsize=7.5)
    ax.text(1.04, ypos_r[name], f"{h} {name}", ha="left", va="center", fontsize=7.5)
ax.set_xlim(-0.65, 1.65); ax.set_xticks([0, 1]); ax.set_xticklabels(["프로그램 기준", "사람 기준(단일 라벨러)"])
ax.set_ylabel("GT 있음 정렬도 (%), 어려움 120건"); ax.grid(alpha=0.2)
ax.set_title("표 13: 프로그램 기준 2위 이내 간격은 0.7%p, 순위 상관 0.26(p=0.62)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_human_rank.png"), dpi=170); plt.close(fig)
print("ok")
