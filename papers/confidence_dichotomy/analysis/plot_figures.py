"""recompute_results.json 에서 그래프 네 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY = "#1f5fae", "#d9822b", "#8a8a85"

# 1) MCIP: 설정별 (3B)
T1 = {"NQ": (.879, .901, .948), "HotpotQA": (.859, .911, .967), "AIME2024": (.968, .915, .868), "AIME2025": (.968, .904, .879), "MATH-500": (.971, .913, .890)}
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for d, v in T1.items():
    col = BLUE if d in ("NQ", "HotpotQA") else ORANGE
    ax.plot(["직접 프롬프트", "프롬프트 도구", "RL 도구"], v, marker="o", color=col, lw=1.8, alpha=.9)
    ax.annotate(d, (2.04, v[2]), fontsize=8, va="center", color=col)
ax.set_ylabel("오답의 평균 확신(MCIP), 낮을수록 좋음")
ax.set_xlim(-.15, 2.6)
ax.set_title("표 1 (Qwen2.5-3B): 프롬프트 도구 사용에서는 다섯 데이터셋이 0.90-0.915로 모인다", fontsize=9.5)
ax.plot([], [], color=BLUE, label="검색(근거 도구)"); ax.plot([], [], color=ORANGE, label="코드 인터프리터(검증 도구)")
ax.legend(fontsize=8, loc="lower center"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_mcip.png", dpi=160); plt.close(fig)

# 2) 바닐라 행: ECE 대 정확도
rows = [r for r in R["level_gap_rows"] if r["method"] == "vanilla"]
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for r in rows:
    code = r["table"] == "4/11"
    ax.scatter(r["acc"], r["ece"], color=ORANGE if code else BLUE, s=36, marker="s" if code else "o", zorder=3)
xs = [i / 100 for i in range(0, 101)]
fit = R["vanilla_ece_vs_acc_regression"]
ax.plot(xs, [fit["intercept"] + fit["slope"] * x for x in xs], color=GREY, lw=1.2, ls="--")
ax.text(.45, .73, f"ECE = {fit['intercept']:.2f} {fit['slope']:+.2f} x 정확도\nR2 = {fit['r2']:.2f} (n={fit['n']})", fontsize=8.5, color="#333")
ax.scatter([], [], color=BLUE, label="검색 에이전트(표 2)"); ax.scatter([], [], color=ORANGE, marker="s", label="코드 에이전트(표 4, 11)")
ax.set_xlabel("정확도"); ax.set_ylabel("ECE (10구간)"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("바닐라 에이전트의 ECE는 정확도로 거의 정해진다 (도구 유형 더미 계수 %+.3f)" % R["vanilla_ece_vs_acc_with_tooltype_dummy"]["beta_code_dummy"], fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_ece_vs_acc.png", dpi=160); plt.close(fig)

# 3) Brier 기술 점수(정확도만 말하는 기준 예측기 대비)
van = {f"{r['model']}:{r['data']}": r["bss_vs_base_rate"] for r in R["level_gap_rows"] if r["method"] == "vanilla"}
msc = {f"{r['model']}:{r['data']}": r["bss_vs_base_rate"] for r in R["level_gap_rows"] if r["method"] == "mscr"}
keys = list(msc.keys())
fig, ax = plt.subplots(figsize=(7.6, 5.6))
for i, k in enumerate(keys):
    ax.plot([max(van[k], -2.2), max(msc[k], -2.2)], [i, i], color="#cfcfca", lw=1.2, zorder=1)
ax.scatter([max(van[k], -2.2) for k in keys], range(len(keys)), color=GREY, s=34, label="바닐라", zorder=3)
ax.scatter([max(msc[k], -2.2) for k in keys], range(len(keys)), color=BLUE, s=34, label="CAR (MSCR)", zorder=3)
ax.axvline(0, color="#333", lw=1)
ax.set_yticks(range(len(keys))); ax.set_yticklabels([k.replace("Qwen2.5-", "Q2.5-").replace("verified", "v") for k in keys], fontsize=7.5)
ax.invert_yaxis(); ax.set_xlim(-2.3, 0.7)
ax.set_xlabel("Brier 기술 점수 = 1 - Brier / (정확도 x (1-정확도)).  0보다 왼쪽이면 '정확도만 말하는 기준 예측기'보다 나쁨 (-2.2에서 잘라 표시)", fontsize=7.5)
ax.legend(fontsize=8, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("MSCR도 18행 중 10행에서 기준 예측기보다 Brier가 나쁘다", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_bss.png", dpi=160); plt.close(fig)

# 4) 표 8: HotpotQA 정확도 산포
labels = ["바닐라", "Brier\nlam=1", "Brier\nlam=1/3", "MSCR\n(.5,.5)\n본문", "(.5,1)", "(1,.5)", "(.75,.25)", "(.25,.75)"]
vals = [27.4, 24.3, 28.5, 29.2, 36.5, 33.7, 32.3, 38.5]
cols = [GREY, "#c26a5a", GREY, BLUE, BLUE, BLUE, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.bar(range(len(vals)), vals, color=cols, width=.62)
for i, v in enumerate(vals):
    ax.text(i, v + .5, f"{v}", ha="center", fontsize=8)
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("HotpotQA 정확도 (3B)"); ax.set_ylim(0, 44)
ax.set_title("표 8: MSCR 계수만 바꿔도 정확도가 29.2-38.5로 흩어진다 (본문 설정이 MSCR 5개 중 최저)", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_t8_spread.png", dpi=160); plt.close(fig)
print("figures ok")
