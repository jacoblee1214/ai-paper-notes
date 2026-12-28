"""우리가 그리는 그래프 3개. tapir_checks_results.json 을 읽는다(모델 호출 없음, matplotlib만 사용).
실행(analysis/에서): python3 plot_figures.py   -> ../report/figures/own_*.png, ../publish/blog/images/own_*.png"""
import json
import math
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
R = json.load(open("tapir_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GREY, ORANGE, GREEN = "#2b5aa8", "#c0392b", "#7f8c8d", "#e59866", "#2e8b57"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 질의 수 Q 에 따른 프레임당 계산량: 백본(고정)과 질의 쪽(정제 4회 + 초기화)
C = R["compute"]
bb = C["backbone_MAC_per_frame_256 (질의 수와 무관)"] / 1e9
per_q = (C["refine_MAC_per_query_frame_4iters"] + C["init_cost_volume_MAC_per_query_frame"] + C["init_heads_MAC_per_query_frame"]) / 1e9
Qs = [int(10 ** (0.1 * i)) for i in range(0, 38)]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
ax.plot(Qs, [bb + q * per_q for q in Qs], color=BLUE, lw=2, label="프레임당 전체")
ax.plot(Qs, [bb] * len(Qs), color=GREY, ls="--", label=f"백본 {bb:.1f} GMAC (질의 수와 무관)")
ax.plot(Qs, [q * per_q for q in Qs], color=RED, label=f"질의 쪽 {per_q * 1e3:.0f} MMAC x Q")
be = C["breakeven_queries_backbone_equals_refine"]
ax.axvline(be, color=ORANGE, lw=1)
ax.text(be * 1.08, 0.6, f"Q≈{be:.0f}에서\n질의 쪽 = 백본", fontsize=7.5, color=ORANGE)
ax.axvspan(10, 50, color="#dbe6f5", alpha=.6)
ax.text(11, 0.35, "표 9의 점 수\n10–50", fontsize=7.5, color=BLUE)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_ylim(0.2, 2000)
ax.set_xlabel("질의 점 수 Q")
ax.set_ylabel("프레임당 GMAC (256x256, 공개 ResNet 구조 가정)")
ax.set_title("표 9의 점 수 구간에서는 백본이 지배한다", fontsize=9.5)
ax.legend(fontsize=7.5, loc="upper left")
ax.grid(alpha=.3)
save(fig, "own_cost_by_Q")

# 2) PIPs 대비 격차의 분해 (표 5, 같은 데이터 Panning MOVi-E로 학습한 줄은 PIPs를 뺀 세 단계)
models = ["PIPs\n(자체 데이터)", "Chain-free PIPs\n(TAPIR 백본·데이터)", "Simple\nCombination", "TAPIR"]
T5 = {"Kinetics": [35.3, 47.2, 52.9, 57.2], "DAVIS": [42.0, 43.3, 50.0, 61.3], "RGB-Stacking": [37.3, 61.3, 62.7, 62.7]}
fig, ax = plt.subplots(figsize=(7.2, 3.8))
w = 0.26
for k, (name, v) in enumerate(T5.items()):
    xs = [i + (k - 1) * w for i in range(4)]
    ax.bar(xs, v, w, color=[BLUE, GREEN, RED][k], label=name)
    for x, y in zip(xs, v):
        ax.text(x, y + .6, f"{y:.1f}", ha="center", fontsize=6.5)
ax.set_xticks(range(4))
ax.set_xticklabels(models, fontsize=7.5)
ax.set_ylabel("AJ (strided)")
ax.set_ylim(0, 72)
ax.set_title("DAVIS +19.3: 데이터·백본·사슬 제거 +1.3, TAP-Net 초기화 결합 +6.7, 나머지 +11.3", fontsize=8.8)
ax.legend(fontsize=7.5, ncol=3, loc="upper left")
ax.grid(axis="y", alpha=.3)
save(fig, "own_gap_decomposition")

# 3) 표 6 절제 효과 대 최소 검출 차이
E = R["T6_effect_over_noise_floor"]["effects"]
mdd = R["min_detectable_diff_AJ (양측 5%, 검정력 80%, 2.8*sigma_d/sqrt(n))"]
names = {"No Depthwise": "깊이별 conv 제거", "No Uncertainty": "불확실성 제거", "No HiRes feat": "stride-4 특징 제거", "No TAP-Net init": "TAP-Net 초기화 제거"}
cols = [("DAVIS", "DAVIS (30영상)", BLUE), ("RGB-S", "RGB-Stacking (50영상)", RED), ("Kinetics", "Kinetics (1,189영상)", GREEN)]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
w = 0.26
for k, (key, lab, c) in enumerate(cols):
    xs = [i + (k - 1) * w for i in range(len(names))]
    ys = [abs(E[n][key]["delta"]) for n in names]
    ax.bar(xs, ys, w, color=c, label=lab)
    m = mdd["RGB-S" if key == "RGB-S" else key]["12"]
    for x in xs:
        ax.plot([x - w / 2, x + w / 2], [m, m], color=c, lw=2.2, ls=":")
    for x, y in zip(xs, ys):
        ax.text(x, y + .15, f"{y:.1f}", ha="center", fontsize=6.5)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(list(names.values()), fontsize=8)
ax.set_ylabel("|ΔAJ| (표 6, strided)")
ax.set_title("점선 = σ_d 12 가정의 데이터셋별 최소 검출 차이 (DAVIS 6.1, RGB-S 4.8, Kinetics 1.0)", fontsize=8.8)
ax.legend(fontsize=7.5)
ax.grid(axis="y", alpha=.3)
save(fig, "own_effect_vs_mdd")
print("ok")
