"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다(논문 그림은 쓰지 않는다).
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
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
V = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


CELLS = ["30B/SA", "30B/OH", "Next/SA", "Next/OH", "80B/SA", "80B/OH", "MiniMax/SA", "MiniMax/OH", "480B/SA", "480B/OH"]
BASE = [44.7, 49.4, 45.2, 44.6, 38.8, 38.6, 74.4, 72.2, 63.0, 61.6]
T14 = [(9.6, 5.4, 13.8), (3.6, -0.4, 7.6), (8.0, 3.8, 12.2), (8.6, 4.2, 13.0), (10.6, 6.4, 14.8), (11.8, 7.8, 16.0),
       (-4.0, -7.6, -0.4), (-5.0, -8.2, -1.8), (0.0, -3.4, 3.4), (1.0, -2.6, 4.6)]
rows = V["T3_paired_reconstruction"]["rows"]
T2 = V["T2_deltas"]

# 1) 셀별 짝지은 차이(SHERLOC 대 기준선)와 QF, 섞은 진단. 표 14의 구간, Holm 기준 색.
fig, ax = plt.subplots(figsize=(8.5, 5.4))
for i, (c, (dl, lo, hi), r) in enumerate(zip(CELLS, T14, rows)):
    sig = r["reported_p_holm"] < 0.05
    col = (GREEN if dl > 0 else RED) if sig else GREY
    ax.plot([lo, hi], [i, i], color=col, lw=2)
    ax.plot(dl, i, "o", color=col)
    ax.plot(T2["qf"][i], i + 0.22, "^", color=BLUE, ms=5)
    ax.plot(T2["shuffled"][i], i - 0.22, "s", color=ORANGE, ms=4)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(len(CELLS)))
ax.set_yticklabels(CELLS)
ax.invert_yaxis()
ax.set_xlabel("해결률 차이 (%p, Verified 500문항). 선: SHERLOC 대 기준선 95% 구간(표 14)")
ax.set_title("SHERLOC 주입의 셀별 차이: 초록 유의 상승, 빨강 유의 하락(Holm 10셀), 회색 구분 안 됨")
ax.plot([], [], "^", color=BLUE, label="QF SHERLOC(사후 선별, 구간 없음)")
ax.plot([], [], "s", color=ORANGE, label="섞은 진단(다른 문항의 진단)")
ax.legend(loc="lower right", fontsize=8)
save(fig, "own_paired_delta")

# 2) 기준선 해결률 대 이득: 약한 수리 모델일수록 이득
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for i, c in enumerate(CELLS):
    ax.scatter(BASE[i], T2["sherloc"][i], color=BLUE, s=34)
    ax.annotate(c, (BASE[i], T2["sherloc"][i]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.scatter(BASE[i], T2["oracle"][i], color=GREY, marker="x", s=30)
ax.axhline(0, color="black", lw=0.8)
ax.scatter([], [], color=BLUE, label="SHERLOC(주입 - 기준선)")
ax.scatter([], [], color=GREY, marker="x", label="Oracle GPT-5.2(정답 패치 기반 진단)")
sp = V["T3_heterogeneity"]["spearman_delta_vs_baseline_resolve"][0]
ax.set_xlabel("기준선 해결률 (%)")
ax.set_ylabel("주입으로 인한 변화 (%p)")
ax.set_title(f"기준선이 낮을수록 이득이 큼(셀 10개, Spearman {sp:.2f}, 셀이 독립은 아님)")
ax.legend(fontsize=8)
save(fig, "own_gain_vs_baseline")

# 3) 진단 품질 위/아래: 기준선과 SHERLOC (4.7절, 480B/OpenHands 셀)
S = V["T4_quality_buckets"]["sec47_split"]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
labs = ["품질 4.0 이상\n(n=317)", "품질 4.0 미만\n(n=182)"]
base = [74.8, 38.5]
sher = [80.4, 31.3]
x = [0, 1]
ax.bar([i - 0.18 for i in x], base, 0.34, color=GREY, label="기준선(주입 없음)")
ax.bar([i + 0.18 for i in x], sher, 0.34, color=BLUE, label="SHERLOC 주입")
for i in x:
    ax.text(i - 0.18, base[i] + 1.2, f"{base[i]}", ha="center", fontsize=9)
    ax.text(i + 0.18, sher[i] + 1.2, f"{sher[i]}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labs)
ax.set_ylabel("해결률 (%)")
ax.set_ylim(0, 95)
ax.set_title(f"같은 구간의 기준선 격차 {S['baseline_gap_above_minus_below_pp']}%p가 이미 있다.\n진단 몫의 차이의 차이는 {S['diff_in_diff_pp']}%p (Qwen3-Coder-480B/OpenHands)")
ax.legend(fontsize=8, loc="upper right")
save(fig, "own_quality_split")

# 4) 비용: 토큰 절감률과 GPU 시간 비교
loc = [35.4, 35.2, 33.7, 36.6, 61.9, 26.3, 9.2, 31.5, 65.8, 31.3]
full = [30.3, 20.3, 7.3, -1.4, 48.4, 33.0, 22.5, 12.3, 48.4, 9.9]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
xs = range(len(CELLS))
a1.bar([i - 0.2 for i in xs], loc, 0.4, color=BLUE, label="위치 찾기 구간 토큰 절감(%)")
a1.bar([i + 0.2 for i in xs], full, 0.4, color=GREEN, label="전체 파이프라인 토큰 절감(%)(위치 찾기 비용 포함)")
a1.axhline(0, color="black", lw=0.8)
a1.set_ylim(-5, 82)
a1.set_xticks(list(xs))
a1.set_xticklabels(CELLS, rotation=45, ha="right", fontsize=8)
a1.set_title("토큰 절감률(논문 표 15, 평균 36.7% / 23.1%)")
a1.legend(fontsize=7, loc="upper left")
C = V["T6_cost"]
a2.bar(["위치 찾기\n(500문항)", "수리 실행 1회\n평균(50회 기준)", "수리 실행 1회\n평균(60회 기준)"],
       [C["localizer_gpu_hours_per_500"], 7900 / 50, 7900 / 60], color=[ORANGE, GREY, GREY])
for i, v in enumerate([C["localizer_gpu_hours_per_500"], 158, 131.7]):
    a2.text(i, v + 3, f"{v:.0f}", ha="center", fontsize=9)
a2.set_ylabel("GPU 시간(H100·A100, 논문 보고)")
a2.set_title("GPU 시간으로 보면")
a2.tick_params(axis="x", labelsize=7)
save(fig, "own_cost")
print("ok")
