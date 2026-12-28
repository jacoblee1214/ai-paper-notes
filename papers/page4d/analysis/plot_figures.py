"""우리가 그리는 그래프 3장. page4d_checks_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py
값은 논문 표(표 1, 5)와 π³ 논문 표 4, 그리고 공개 학습 설정에서 읽은 값이고, 논문 그림은 쓰지 않았다."""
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
R = json.load(open("page4d_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GRAY, GREEN, GOLD = "#1f5fae", "#c0504d", "#7f7f7f", "#3a8a4f", "#d9a441"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1. 기준선 측정 차이: 영상 깊이 scale 정렬 Abs Rel (Sintel, Bonn)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.8))
labs = ["VGGT\n(PAGE-4D 표 1)", "VGGT\n(π³ 표 4)", "VGGT* 중간층\n(표 5)", "VGGT* 전체\n(표 5)", "PAGE-4D\n(표 1)"]
cols = [GRAY, GOLD, "#9bb7d4", "#9bb7d4", BLUE]
vals = {"Sintel": [0.484, 0.299, 0.409, 0.405, 0.357], "Bonn": [0.107, 0.057, 0.099, 0.101, 0.092]}
for ax, (k, v) in zip(axs, vals.items()):
    ax.bar(range(5), v, color=cols)
    for i, x in enumerate(v):
        ax.text(i, x + max(v) * 0.015, f"{x:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_title(f"{k} 영상 깊이 Abs Rel (scale 정렬, 낮을수록 좋음)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "own_vggt_baseline_gap")

# 2. 이득의 출처: 미세조정만 대 마스크 (표 5, scale 정렬 영상 깊이)
d5 = R["5e_table5_decomposition"]
cells = ["Sintel Abs", "Sintel d1", "Bonn Abs", "DyCheck Abs", "DyCheck d1"]
ft = [abs(d5[c]["from_finetune_only"]) for c in cells]
mk = [abs(d5[c]["from_mask"]) for c in cells]
fs = [d5[c]["finetune_share"] * 100 for c in cells]
ms = [d5[c]["mask_share"] * 100 for c in cells]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.barh(range(5), fs, color=GRAY, label="미세조정만으로 얻은 몫 (VGGT 대비 VGGT* 중간층)")
ax.barh(range(5), ms, left=fs, color=BLUE, label="마스크가 더한 몫 (VGGT* 중간층 대비 PAGE-4D)")
for i, (a, b) in enumerate(zip(fs, ms)):
    ax.text(a / 2, i, f"{a:.0f}%", ha="center", va="center", color="white", fontsize=8)
    ax.text(a + b / 2, i, f"{b:.0f}%", ha="center", va="center", color="white", fontsize=8)
ax.set_yticks(range(5))
ax.set_yticklabels(["Sintel Abs Rel", "Sintel δ<1.25", "Bonn Abs Rel", "DyCheck Abs Rel", "DyCheck δ<1.25"], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("VGGT 대비 전체 개선 중 비율 (%)")
ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_gain_decomposition")

# 3. 마스크 스케줄: 공개 학습 설정 (hold 6000, end 10000, 호출 64000)
import math
hold, end, tot = 6000, 10000, R["3_mask_schedule"]["forward_calls_if_each_chunk_is_one_call"]
xs = list(range(0, tot + 1, 250))
al = [1.0 if s < hold else (0.0 if s >= end else 0.5 * (1 + math.cos(math.pi * (s - hold) / (end - hold)))) for s in xs]
fig, ax = plt.subplots(figsize=(7.4, 3.4))
ax.plot(xs, [64 * a for a in al], color=BLUE, lw=2)
ax.axvspan(0, end, color="#dbe6f4", alpha=0.6)
ax.text(end / 2, 40, "마스크 켜짐\n(앞 15.6%)", ha="center", fontsize=8)
ax.text((end + tot) / 2, 30, "마스크 꺼짐, 마스크 머리 고정\n(나머지 84.4%)", ha="center", fontsize=8)
ax.set_xlabel("마스크 머리의 전방 호출 수 (에폭 1600 × 배치 20 × 누적 2 = 64,000, 공개 설정에서 계산)")
ax.set_ylabel("카메라·레지스터 질의의 편향 배율 64·α")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_mask_schedule")
print("saved")
