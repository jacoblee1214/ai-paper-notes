"""recompute_results.json에서 그래프 5장을 그려 report/figures/에 저장한다 (논문 그림은 쓰지 않음).
실행: python3 -I analysis/plot_figures.py  (matplotlib 필요)"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
d = json.load(open(os.path.join(HERE, "recompute_results.json")))

for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0392b", "#8a8a85", "#2e7d32"

LAB = {"US_all": "미국 전체", "SAE_all": "SAE 전체", "AAVE_all": "AAVE 전체",
       "SAE_18-34": "SAE 18-34", "SAE_35-54": "SAE 35-54", "SAE_55+": "SAE 55+",
       "AAVE_18-34": "AAVE 18-34", "AAVE_35-54": "AAVE 35-54", "AAVE_55+": "AAVE 55+",
       "India_18-34": "인도 18-34", "Kenya_18-34": "케냐 18-34", "Nigeria_18-34": "나이지리아 18-34"}
ORDER = ["US_all", "SAE_all", "AAVE_all", "SAE_18-34", "SAE_35-54", "SAE_55+", "AAVE_18-34", "AAVE_35-54", "AAVE_55+",
         "India_18-34", "Kenya_18-34", "Nigeria_18-34"]

# 1. 구간별 사람 성공률 대 시뮬레이터, 선택(평균으로의 회귀) 영점
fig, ax = plt.subplots(figsize=(6.2, 4.4))
b = d["us_bins"]
x = [r["sim"] for r in b]
y = [r["human"] for r in b]
lo = [r["human"] - r["wilson"][0] for r in b]
hi = [r["wilson"][1] - r["human"] for r in b]
ax.plot([0, 100], [0, 100], ls="--", color=GRAY, lw=1, label="사람 = 시뮬레이터")
ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", color=BLUE, capsize=3, label="사람(미국 합산, Wilson 95%)")
nl = d["selection_null"]["US_all"]
ax.plot(x, nl["bin_expected_human_fitted"], "s-", color=RED, ms=5, lw=1.2, label="영가설 기댓값: 사람 = 시뮬레이터 모집단\n(5회 구간 선택만으로 회귀, 적합 사전)")
ax.plot(x, nl["bin_expected_human_kappa4_mu0.678"], "^:", color=GREEN, ms=5, lw=1.1, label="같은 영가설, 과제 이질성이 더 작은 사전(κ=4)")
ax.set_xlabel("시뮬레이터 5회 실행 성공률로 정한 구간 (%)")
ax.set_ylabel("사람 사용자 성공률 (%)")
ax.set_xlim(-5, 105); ax.set_ylim(-5, 105)
ax.legend(fontsize=7.2, loc="upper left", frameon=False)
ax.set_title("구간별 사람 성공률은 평균으로의 회귀와 어디서 어긋나는가", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_bins_null.png"), dpi=170); plt.close(fig)

# 2. ECE 관측 대 선택 영점
fig, ax = plt.subplots(figsize=(6.4, 5.0))
rows = [g for g in ORDER]
ys = list(range(len(rows)))[::-1]
for yy, g in zip(ys, rows):
    r = d["groups"][g]
    ax.errorbar(r["ECE"], yy, xerr=[[r["ECE"] - r["ECE_boot_ci95"][0]], [r["ECE_boot_ci95"][1] - r["ECE"]]], fmt="o", color=BLUE, capsize=3)
    n = d["selection_null"][g]
    ax.plot(n["ECE_null_fitted"], yy, "s", color=RED, ms=6)
    ax.plot(n["ECE_null_kappa4_mu0.678"], yy, "^", color=GREEN, ms=6)
    ax.plot(n["floor_binomial_p_eq_s"], yy, "x", color=GRAY, ms=6)
ax.set_yticks(ys); ax.set_yticklabels([LAB[g] for g in rows], fontsize=8)
ax.set_xlabel("ECE(사람-시뮬레이터), %p")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="", label="관측 (부트스트랩 95%)"),
                   Line2D([], [], marker="s", color=RED, ls="", label="영점: 선택+표집 (적합 사전)"),
                   Line2D([], [], marker="^", color=GREEN, ls="", label="영점: κ=4 사전"),
                   Line2D([], [], marker="x", color=GRAY, ls="", label="바닥: 표집 잡음만 (p=s)")],
          fontsize=7.5, frameon=False, loc="lower right")
ax.set_xlim(0, 32); ax.grid(axis="x", alpha=0.25)
ax.set_title("사람이 시뮬레이터와 같아도 ECE는 0이 아니다", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_ece_null.png"), dpi=170); plt.close(fig)

# 3. 집단별 성공률(구간 평균)과 시뮬레이터 50.0, 영점 51.6
fig, ax = plt.subplots(figsize=(6.4, 5.0))
for yy, g in zip(ys, rows):
    r = d["groups"][g]
    ax.errorbar(r["macro_success"], yy, xerr=[[r["macro_success"] - r["macro_success_ci95_naive"][0]], [r["macro_success_ci95_naive"][1] - r["macro_success"]]],
                fmt="o", color=BLUE, capsize=3)
ax.axvline(50.0, color=GRAY, ls="--", lw=1, label="시뮬레이터 50.0 (구간 정의상 고정)")
ax.axvline(d["selection_null_expected_macro_success"]["fitted"], color=RED, ls=":", lw=1.2, label="영가설 기댓값 51.6")
ax.set_yticks(ys); ax.set_yticklabels([LAB[g] for g in rows], fontsize=8)
ax.set_xlabel("사람 사용자 성공률(여섯 구간 단순 평균), % — 95% 구간은 참가자 군집 미반영")
ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.grid(axis="x", alpha=0.25)
ax.set_title("시뮬레이터가 과대평가하는 집단은 AAVE뿐이다", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_success_groups.png"), dpi=170); plt.close(fig)

# 4. 대화 행동 차이: 시뮬레이터 - 사람(SAE 전체)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
labs = [("question_in_user_turns", "사용자 턴의 질문"), ("politeness_in_user_turns", "사용자 턴의 공손 표지"),
        ("question_in_agent_turns", "에이전트 턴의 질문"), ("politeness_in_agent_turns", "에이전트 턴의 공손 표지")]
for i, (k, t) in enumerate(labs[::-1]):
    r = d["behavior"][k]["SAE_all"]
    ax.errorbar(r["diff_pts"], i + 0.12, xerr=[[r["diff_pts"] - r["ci95_turn_level_naive"][0]], [r["ci95_turn_level_naive"][1] - r["diff_pts"]]], fmt="o", color=BLUE, capsize=3,
                label="턴 단위 이항 (군집 무시)" if i == 0 else None)
    ax.errorbar(r["diff_pts"], i - 0.12, xerr=[[r["diff_pts"] - r["ci95_conversation_level_worst"][0]], [r["ci95_conversation_level_worst"][1] - r["diff_pts"]]], fmt="s", color=RED, capsize=3,
                label="대화 단위 최악(ρ=1)" if i == 0 else None)
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(4)); ax.set_yticklabels([t for _, t in labs[::-1]], fontsize=8)
ax.set_xlabel("시뮬레이터 - 미국 SAE 사람, %p (95% 구간)")
ax.legend(fontsize=7.5, frameon=False, loc="center right"); ax.grid(axis="x", alpha=0.25)
ax.set_title("사용자 턴의 공손 표지 차이만 최악 가정에서도 0을 벗어난다", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_behavior.png"), dpi=170); plt.close(fig)

# 5. 표 1: 시뮬레이터 모델 쌍 차이와 Holm
fig, ax = plt.subplots(figsize=(6.4, 3.4))
t = d["table1_pairs"]
for i, r in enumerate(t[::-1]):
    ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["ci95"][0]], [r["ci95"][1] - r["diff"]]], fmt="o", color=BLUE, capsize=3)
    ax.text(21, i, f"Holm p={r['p_holm']:.2f}", va="center", fontsize=7.5)
ax.axvline(0, color=GRAY, lw=1)
ax.set_yticks(range(len(t))); ax.set_yticklabels([r["pair"] for r in t[::-1]], fontsize=7.5)
ax.set_xlim(-20, 28)
ax.set_xlabel("성공률 차이 %p (Welch 95%, 사용자 모델당 3회 실행)")
ax.grid(axis="x", alpha=0.25)
ax.set_title("사용자 LLM을 바꾼 최대 9%p 차이는 3회 실행으로는 Holm 뒤 유의하지 않다", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_table1.png"), dpi=170); plt.close(fig)
print("figures ok")
