"""recompute_results.json, paired_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).
실행: python3 -I analysis/plot_figures.py   (논문 폴더에서)
"""
import json, os, math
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
rec = json.load(open(os.path.join(HERE, "recompute_results.json")))
pr = json.load(open(os.path.join(HERE, "paired_results.json")))
INK, GREY, BLUE, ORANGE = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641b"


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#e5e3dc", lw=0.7)
    ax.set_axisbelow(True)


# 1. 이웃 순위 쌍: 불일치 수 대 순이득, 유의 곡선
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=False)
for ax, sp, ttl in zip(axs, ("lite", "verified"), ("SWE-Bench Lite (300문항)", "SWE-Bench Verified (500문항)")):
    clean(ax, "both")
    adj = pr[sp]["adjacent_detail"]
    for a in adj:
        d = a["b"] + a["c"]
        ax.scatter(d, a["net"], s=28, color=BLUE if a["p"] < 0.05 else GREY, zorder=3)
    xs = list(range(1, 135))
    ax.plot(xs, [1.96 * math.sqrt(x) for x in xs], color=ORANGE, lw=1.4)
    ax.text(72, 26, "순이득 = 1.96 x sqrt(불일치)\n(근사 유의선)", fontsize=8, color=ORANGE)
    ax.set_xlabel("이웃 두 에이전트의 불일치 문항 수 (b + c)", color=INK, fontsize=9)
    ax.set_ylabel("해결 수 차이 (순이득)", color=INK, fontsize=9)
    ax.set_title(ttl, fontsize=9.5, loc="left", color=INK)
    ax.set_xlim(0, 135); ax.set_ylim(-1, 42)
fig.suptitle("원래 리더보드의 이웃 순위 쌍(점)은 대부분 유의선 아래에 있습니다 (파란 점: 짝지은 McNemar p<0.05)", fontsize=9.5, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(OUT, "own_adjacent_pairs.png"), dpi=170)
plt.close(fig)

# 2. 조건부 대 모집단 거짓 통과율
lb = rec["leaderboard"]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
clean(ax, "y")
labs = ["Lite\n보강 인스턴스의\n통과 패치(논문)", "Lite\n전체 통과 패치\n(표 1 합)", "Verified\n보강 인스턴스의\n통과 패치(논문)", "Verified\n전체 통과 패치\n(표 2 합)"]
vals = [28.38, lb["lite"]["pop_false_pass_rate_pct"], 15.75, lb["verified"]["pop_false_pass_rate_pct"]]
cols = [ORANGE, BLUE, ORANGE, BLUE]
for i, (v, c, t) in enumerate(zip(vals, cols, ["28.4", "4.6", "15.7", "2.1"])):
    ax.bar(i, v, 0.55, color=c)
    ax.text(i, v + 0.8, f"{t}%", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8)
ax.set_ylabel("잘못 통과로 판정된 패치 비율 (%)", color=INK, fontsize=9)
ax.set_ylim(0, 34)
ax.set_title("머리말의 28.4%와 15.7%는 보강 대상 인스턴스에 한정한 값이고, 전체 통과 패치 기준은 4.6%와 2.1%입니다", fontsize=9, loc="left", color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_conditional_vs_population.png"), dpi=170)
plt.close(fig)

# 3. 원래 순위의 부트스트랩 95% 구간 (상위 15)
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.2))
for ax, sp, ttl in zip(axs, ("lite", "verified"), ("Lite", "Verified")):
    clean(ax, "x")
    ci = pr[sp]["rank_ci"][:15]
    for i, c in enumerate(ci):
        ax.plot([c["lo"], c["hi"]], [i, i], color=BLUE, lw=3, solid_capstyle="round")
        
        ax.scatter(i + 1 if True else 0, i, s=22, color=ORANGE, zorder=3)
    ax.set_yticks(range(len(ci))); ax.set_yticklabels([f'{c["o_rank"]}. {c["name"][:22]}' for c in ci], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("순위 (인스턴스 부트스트랩 95%, B=2000)", color=INK, fontsize=9)
    ax.set_title(f"{ttl} 원래 순위 1-15위", fontsize=9.5, loc="left", color=INK)
fig.suptitle("주황 점: 표의 순위, 파란 막대: 부트스트랩 구간(해결 행렬은 공개 experiments 저장소)", fontsize=9, x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(OUT, "own_rank_intervals.png"), dpi=170)
plt.close(fig)
print("ok")
