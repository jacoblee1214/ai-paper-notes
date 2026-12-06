"""우리가 그리는 그래프 4장. recompute_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib; 먼저 recompute.py 실행)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#9a9a9a", "#3a8a3a", "#e69f00"
SYM = {"S1": "S1 프로젝트 오진", "S2": "S2 의도 오독", "S3": "S3 제약 위반", "S4": "S4 과잉 행동", "S5": "S5 구현 결함", "S6": "S6 실행 오류", "S7": "S7 부정확한 자기 보고"}
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 1) 증상 점유율: Wilson(에피소드 독립 가정) 대 저장소 군집 부트스트랩
fig, ax = plt.subplots(figsize=(7.4, 4.2))
labs = list(SYM)
for i, l in enumerate(labs):
    c = O["share_CIs"][l]
    ax.plot(c["wilson"], [i + 0.13] * 2, color=GREY, lw=4, solid_capstyle="butt")
    ax.plot(c["cluster_boot"], [i - 0.13] * 2, color=RED, lw=4, solid_capstyle="butt")
    ax.plot(c["p"], i, "k|", ms=14)
    ax.text(max(c["cluster_boot"][1], c["wilson"][1]) + 0.8, i, f"{c['p']:.1f}% (구간 폭 x{c['width_ratio']})", va="center", fontsize=8)
ax.set_yticks(range(len(labs))); ax.set_yticklabels([SYM[l] for l in labs]); ax.invert_yaxis()
ax.set_xlabel("전체 에피소드 16,118건 중 점유율(%)"); ax.set_xlim(0, 62)
ax.plot([], [], color=GREY, lw=4, label="Wilson (에피소드가 독립이라고 가정)"); ax.plot([], [], color=RED, lw=4, label="저장소 군집 부트스트랩 (1,232개 저장소)")
ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3, axis="x")
ax.set_title("증상 점유율의 95% 구간: 저장소로 묶으면 1.7-6배 넓어집니다", fontsize=10)
save(fig, "own_share_cis")

# 2) IDE 대 CLI 차이(CLI - IDE, 퍼센트포인트) 군집 부트스트랩 구간
fig, ax = plt.subplots(figsize=(7.4, 4.6))
order = ["S3", "C6", "S7", "S6", "S2", "S1", "S4", "C2", "C1", "C7", "S5"]
names = {"S3": "S3 제약 위반", "C6": "C6 지시 불이행", "S7": "S7 자기 보고", "S6": "S6 실행 오류", "S2": "S2 의도 오독", "S1": "S1 오진", "S4": "S4 과잉 행동", "C2": "C2 범위 과잉", "C1": "C1 불명확 지시", "C7": "C7 원인 판정 불가", "S5": "S5 구현 결함"}
for i, l in enumerate(order):
    c = O["ide_vs_cli"][l]
    sig = c["holm_sig_0.05"]
    ax.plot(c["cluster_boot_CI_pp"], [i, i], color=(BLUE if sig else GREY), lw=3, solid_capstyle="butt")
    ax.plot(c["CLI_minus_IDE_pp"], i, "ko", ms=4)
    if l in O["within_specstory"]:
        w = O["within_specstory"][l]
        ax.plot(w["specstory_CLI_minus_IDE_pp"], i + 0.28, marker="D", color=ORANGE, ms=4, ls="")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([names[l] for l in order]); ax.invert_yaxis()
ax.set_xlabel("CLI 점유율 - IDE 점유율 (퍼센트포인트), 95% 저장소 군집 부트스트랩 구간")
ax.plot([], [], color=BLUE, lw=3, label="Holm 보정 뒤 0과 구별"); ax.plot([], [], color=GREY, lw=3, label="구별 안 됨")
ax.plot([], [], "D", color=ORANGE, label="SpecStory 안의 IDE 대 CLI (논문의 검증 설정, 점추정)")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3, axis="x")
ax.set_title("모달리티 차이: S7의 부호는 SpecStory 안에서 반대로 나옵니다", fontsize=10)
save(fig, "own_ide_cli")

# 3) 월별 에피소드/사용자 턴과 CLI 비중
M = O["monthly_by_modality"]; T = O["monthly_trend_months_over_400"]
months = sorted(M)
fig, ax = plt.subplots(figsize=(8, 4.3))
for t, c in (("IDE", BLUE), ("CLI", RED)):
    xs = [m for m in months if t in M[m]]
    ax.plot(xs, [M[m][t]["episodes_per_user_turn"] for m in xs], color=c, marker="o", lw=1.6, label=f"{t} 에피소드/사용자 턴")
ax.set_ylabel("에피소드 / 사용자 턴"); ax.tick_params(axis="x", rotation=60)
ax2 = ax.twinx()
ms = sorted(T)
ax2.bar(ms, [T[m]["CLI_share_of_episodes"] for m in ms], color=GREY, alpha=0.25, label="전체 에피소드 중 CLI 비중")
ax2.set_ylim(0, 1); ax2.set_ylabel("CLI 비중")
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.set_ylim(0.0, 0.21); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", ncol=3)
ax.set_title("전체 비율의 하락은 IDE에서 CLI로 표본이 옮겨 간 효과와 섞여 있습니다 (SWE-chat은 2026-01 이후)", fontsize=9)
save(fig, "own_trend_mix")

# 4) 세션 길이: 에피소드가 있는 세션 비율, S7 세션 비율, 지속성 격차
L = O["by_session_length"]; S7 = O["S7_by_session_length"]
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9))
x = [r["user_turns"] for r in L]
axs[0].bar(np.arange(len(x)) - 0.2, [r["share_with_episode"] for r in L], 0.4, color=BLUE, label="에피소드가 하나 이상인 세션")
axs[0].bar(np.arange(len(x)) + 0.2, [S7[k]["share"] for k in x], 0.4, color=RED, label="S7이 하나 이상인 세션")
axs[0].set_xticks(range(len(x))); axs[0].set_xticklabels(x); axs[0].set_xlabel("세션의 사용자 턴 수"); axs[0].set_ylim(0, 1)
axs[0].set_title("세션 비율은 길이에 거의 단조롭게 오릅니다", fontsize=9); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3, axis="y")
P = O["persistence_by_next_session_length"]; keys = ["0-1", "2-3", "4-7", "8-15", "16-inf"]
axs[1].plot(keys, [P[k]["P(next|cur)"] for k in keys], "o-", color=RED, label="앞 세션에 에피소드 있음")
axs[1].plot(keys, [P[k]["P(next|not cur)"] for k in keys], "o-", color=GREY, label="앞 세션에 에피소드 없음")
axs[1].set_xlabel("다음 세션의 사용자 턴 수"); axs[1].set_ylabel("다음 세션에 에피소드가 있을 확률"); axs[1].set_ylim(0, 1)
sh = O["persistence_shuffle_within_repo"]
axs[1].set_title(f"지속성 격차 {sh['observed_gap']:.3f}, 저장소 안 순서를 섞으면 {sh['shuffled_gap_mean']:.3f}", fontsize=9)
axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
save(fig, "own_length_persistence")
print("ok")
