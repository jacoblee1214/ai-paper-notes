"""그래프 네 장(우리가 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json, leaderboard_results.json, leaderboard_null.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json, os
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
lb = json.load(open(os.path.join(HERE, "leaderboard_results.json")))
nl = json.load(open(os.path.join(HERE, "leaderboard_null.json")))
BLUE, GREY, ORG, RED = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b"

# 1. Youden J: 점검기 대 기준선 (J=0 이 상수 예측)
rows = rc["table3_rows"]
LLM = ["GPT", "Claude", "Gemini", "Qwen"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
for ax, ds, ttl in zip(axs, ["gym", "multilingual"], ["SWE-Gym (n=2,438, 오정렬 44.3%)", "SWE-bench Multilingual (n=300, 오정렬 24.3%)"]):
    for i, l in enumerate(LLM):
        rs = [r for r in rows if r["ds"] == ds and r["llm"] == l]
        base = [r["youden_J"] for r in rs if r["method"] != "Ours"]
        ours = [r["youden_J"] for r in rs if r["method"] == "Ours"][0]
        ax.scatter([i] * len(base), base, color=GREY, s=22, zorder=2, label="기준선 5-6개" if i == 0 else None)
        ax.scatter([i], [max(base)], color=ORG, s=40, marker="D", zorder=3, label="최강 기준선" if i == 0 else None)
        ax.scatter([i], [ours], color=BLUE, s=55, marker="*", zorder=4, label="PAIChecker" if i == 0 else None)
        ax.text(i + 0.08, ours, f"{ours:.2f}", fontsize=7, color=BLUE, va="center")
    ax.axhline(0, color="#222", lw=1)
    ax.text(3.45, 0.015, "상수 예측 (모두 일치 / 모두 불일치) J=0", fontsize=6.5, ha="right")
    ax.set_xticks(range(4)); ax.set_xticklabels(["GPT-5.3\nCodex", "Claude\nSonnet 4.6", "Gemini\n3.1 Pro", "Qwen\n3.5 Plus"], fontsize=8)
    ax.set_title(ttl, fontsize=8.5); ax.set_ylim(-0.05, 0.9)
axs[0].set_ylabel("Youden J = 재현율 + 특이도 - 1 (표 3에서 복원)")
axs[0].legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.08))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_youden.png"), dpi=150); plt.close(fig)

# 2. 영가설: 무작위 68문항 제거, 난이도를 맞춘 68문항 제거 대 오정렬 68문항 제거
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax = axs[0]
bins = range(50, 104, 2)
ax.hist(nl["random_n_changed"], bins=bins, color=GREY, alpha=0.75, density=True, label="무작위 68문항 제거 (4,000회)")
ax.hist(nl["matched_n_changed"], bins=bins, color=ORG, alpha=0.6, density=True, label="난이도 맞춘 정렬 68문항 제거 (1,000회)")
ax.axvline(nl["obs_n_changed"], color=RED, lw=2); ax.text(nl["obs_n_changed"] + 0.6, ax.get_ylim()[1] * 0.9, f"오정렬 68문항 제거\n= {nl['obs_n_changed']}", color=RED, fontsize=7.5)
ax.set_xlabel("순위가 바뀐 에이전트 수 (131개 중)"); ax.set_ylabel("밀도"); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
ax.set_title("순위가 바뀐 에이전트 수: 무작위 제거와 같은 범위", fontsize=8.5)
ax = axs[1]
bins = [x / 20 for x in range(14, 36)]
ax.hist(nl["random_abs_shift"], bins=bins, color=GREY, alpha=0.75, density=True)
ax.hist(nl["matched_abs_shift"], bins=bins, color=ORG, alpha=0.6, density=True)
ax.axvline(nl["obs_abs_shift"], color=RED, lw=2); ax.text(nl["obs_abs_shift"] + 0.02, ax.get_ylim()[1] * 0.9, f"관측 {nl['obs_abs_shift']:.2f}", color=RED, fontsize=7.5)
ax.set_xlabel("평균 |순위 이동| (순위 칸)"); ax.set_title("평균 순위 이동은 오히려 무작위 제거보다 작다", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_rank_null.png"), dpi=150); plt.close(fig)

# 3. 해결 에이전트 수 구간별 오정렬 비율
b = lb["buckets"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
xs = range(len(b))
ys = [x["pct"] for x in b]
err_lo = [x["pct"] - x["ci95"][0] for x in b]; err_hi = [x["ci95"][1] - x["pct"] for x in b]
ax.bar(xs, ys, yerr=[err_lo, err_hi], capsize=3, color=[RED if x["range"] == "0-0" else BLUE for x in b], error_kw=dict(lw=0.9))
for i, x in enumerate(b):
    ax.text(i, x["ci95"][1] + 1.2, f"{x['mis']}/{x['n']}", ha="center", fontsize=7)
ax.axhline(13.6, color="#222", ls="--", lw=0.8); ax.text(3.0, 14.6, "전체 13.6%", fontsize=7, ha="right")
ax.set_xticks(list(xs)); ax.set_xticklabels([x["range"].replace("0-0", "0") for x in b], fontsize=8)
ax.set_xlabel("해결한 에이전트 수 (131개 중)"); ax.set_ylabel("오정렬 문항 비율 (%, Wilson 95%)")
ax.set_ylim(0, 66); ax.set_title("Verified 500문항: 아무도 못 푼 문항의 41.2%가 오정렬", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_mis_by_resolved.png"), dpi=150); plt.close(fig)

# 4. 순위 부트스트랩 구간 대 오정렬 제거로 인한 이동 (상위 40위)
ci = lb["bootstrap"]["rank_ci_by_agent"][:40]
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for r0, lo, hi, r1 in ci:
    ax.plot([r0, r0], [lo, hi], color=GREY, lw=2.2, solid_capstyle="butt")
    ax.scatter([r0], [r1], color=RED, s=14, zorder=3)
ax.plot([1, 40], [1, 40], color="#222", lw=0.6, ls=":")
ax.invert_yaxis()
ax.scatter([], [], color=RED, s=14, label="68문항 제거 후 순위")
ax.plot([], [], color=GREY, lw=2.2, label="문항 부트스트랩 95% 순위 구간 (2,000회)")
ax.legend(fontsize=7, frameon=False, loc="lower left")
ax.set_xlabel("원래 순위 (500문항 해결률)"); ax.set_ylabel("순위")
ax.set_title("상위 40위: 제거로 인한 순위 이동은 모두 자기 순위 구간 안", fontsize=8.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_rank_ci.png"), dpi=150); plt.close(fig)
print("ok")
