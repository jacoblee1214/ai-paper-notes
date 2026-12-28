"""우리가 그리는 그래프 3장. monst3r_checks_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py
값은 논문 표(표 2, 4)와 우리 검산 결과이고, 논문 그림은 쓰지 않았다."""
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
R = json.load(open("monst3r_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GRAY, GREEN, GOLD = "#1f5fae", "#c0504d", "#7f7f7f", "#3a8a4f", "#d9a441"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1. 표 2: MonST3R Abs Rel과 DepthCrafter 두 판의 Abs Rel (scale & shift 정렬)
ds = ["Sintel", "Bonn", "KITTI"]
mon = [0.335, 0.063, 0.104]
dc1 = [0.292, 0.075, 0.110]
dc2 = [0.270, 0.071, 0.104]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
w = 0.26
for i, (lab, vals, c) in enumerate([("MonST3R (논문 표 2)", mon, BLUE), ("DepthCrafter 2024-09 (표 2가 쓴 값)", dc1, GRAY), ("DepthCrafter 최신판 v2", dc2, GOLD)]):
    xs = [j + (i - 1) * w for j in range(3)]
    ax.bar(xs, vals, w, color=c, label=lab)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.006, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(range(3))
ax.set_xticklabels(ds)
ax.set_ylabel("Abs Rel (낮을수록 좋음), 시퀀스별 scale & shift 정렬")
ax.legend(fontsize=8)
ax.set_title("DepthCrafter 어느 판을 쓰느냐에 따라 Bonn·KITTI 우위가 줄어듭니다 (우리가 옮겨 그림)", fontsize=9.2)
save(fig, "own_depthcrafter_versions")

# 2. 표 4: MonST3R의 칸별 승패(9칸 또는 해당 칸 수)
cells = R["5_tables"]["table4_MonST3R_cellwise_vs_each"]
names = list(cells.keys())
wins = [cells[n]["win"] for n in names]
loss = [cells[n]["loss"] for n in names]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.barh(range(len(names)), wins, color=BLUE, label="MonST3R가 나음")
ax.barh(range(len(names)), loss, left=wins, color=RED, label="MonST3R가 같거나 나쁨")
for i, (a, b) in enumerate(zip(wins, loss)):
    ax.text(a + b + 0.15, i, f"{a}승 {b}패", va="center", fontsize=8)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 11)
ax.set_xlabel("표 4에서 값이 있는 (데이터셋 × 3지표) 칸")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("표 4: 기준선별 칸별 승패 (우리가 다시 셈, * 는 정답 내부 파라미터 사용)", fontsize=9.2)
save(fig, "own_pose_cell_winloss")

# 3. 재측정 간극: π³ 논문이 MonST3R를 다시 잰 값 대 MonST3R 자기 보고 (Abs Rel 상대 차이 %)
t5 = R["5_tables"]
vd = t5["pi3_remeasure_MonST3R_video_depth_vs_self_scale_only_absrel_pct"]
sf = t5["pi3_remeasure_singleframe_MonST3R_vs_MonST3Rpaper_absrel_pct"]
labels = ["비디오 깊이 Sintel", "비디오 깊이 Bonn", "비디오 깊이 KITTI", "단일 프레임 Sintel", "단일 프레임 Bonn", "단일 프레임 KITTI", "단일 프레임 NYU"]
vals = [vd["Sintel"], vd["Bonn"], vd["KITTI"], sf["Sintel"], sf["Bonn"], sf["KITTI"], sf["NYU"]]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.bar(range(len(vals)), vals, color=[BLUE if v >= 0 else GREEN for v in vals])
for i, v in enumerate(vals):
    ax.text(i, v + (0.8 if v >= 0 else -1.6), f"{v:+.1f}%", ha="center", fontsize=8)
ax.axhline(0, color="black", lw=0.6)
ax.set_ylim(-13, 20)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
ax.set_ylabel("재측정 Abs Rel이 자기 보고보다 큰 비율 (%)")
ax.set_title("같은 모델 MonST3R를 다른 논문(π³)이 다시 잰 값과 자기 보고의 간극", fontsize=9.2)
save(fig, "own_remeasure_gap")
print("ok")
