"""우리가 그리는 그래프 3개. internvideo2_checks_results.json 을 읽는다(모델 호출 없음, matplotlib만 사용).
실행(analysis/에서): python3 plot_figures.py   -> ../report/figures/own_*.png, ../publish/blog/images/own_*.png"""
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
R = json.load(open("internvideo2_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GREY, ORANGE, GREEN = "#2b5aa8", "#c0392b", "#7f8c8d", "#e59866", "#2e8b57"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 3단계의 GPU 시간과 1단계 계산량 구성
G = R["gpu_hours"]
S1 = R["stage1"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
vals = [G["stage1"], G["stage2"], G["stage3"]]
bars = a1.bar(["1단계\n(복원, 256 A100 18일)", "2단계\n(대조, 256 A100 14일)", "3단계\n(다음 토큰, 64 A100 3일)"], [v / 1e3 for v in vals],
              color=[BLUE, GREEN, ORANGE])
for b, v in zip(bars, vals):
    a1.text(b.get_x() + b.get_width() / 2, v / 1e3 + 2, f"{v:,}\n({v / G['total'] * 100:.0f}%)", ha="center", fontsize=8)
a1.set_ylabel("A100 GPU 시간 (천)")
a1.set_ylim(0, 135)
a1.set_title(f"총 {G['total']:,} A100 시간 (논문 §5 서술에서 계산)", fontsize=9)
a1.tick_params(axis="x", labelsize=7.5)
parts = [S1["student_train_flops_per_sample"], S1["clip_teacher_flops_per_sample"], S1["mae_teacher_flops_per_sample"]]
tot = sum(parts)
a2.pie(parts, labels=[f"학생 6B 학습\n{parts[0] / tot * 100:.0f}%", f"교사 InternViT-6B\n{parts[1] / tot * 100:.0f}%", f"교사 VideoMAEv2-g\n{parts[2] / tot * 100:.0f}%"],
       colors=[BLUE, RED, GREY], startangle=90, textprops={"fontsize": 8})
a2.set_title(f"1단계 표본당 {tot / 1e12:.0f} TFLOP: 교사가 {S1['teacher_share'] * 100:.0f}%\n(암시 MFU {S1['implied_mfu_vs_312T'] * 100:.0f}%, 에폭 301 가정)", fontsize=9)
save(fig, "own_stage_compute")

# 2) 1B 대 6B 영상-텍스트 검색 이득과 표본 오차 (표 9, T2V R@1)
Z = [z for z in R["z_rows"] if z["cmp"].startswith("표9") and "T2V" in z["cmp"]]
names = [z["cmp"].split()[1].replace("_1kA", "").replace("_val1", "") for z in Z]
d = [z["diff_pt"] for z in Z]
se = [1.96 * z["se_unpaired_pt"] for z in Z]
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.barh(names, d, xerr=se, color=BLUE, ecolor=GREY, capsize=3)
ax.axvline(0, color="k", lw=0.8)
P = R["t2v_6b_vs_1b_pooled"]
ax.axvline(P["mean"], color=ORANGE, ls="--", lw=1.2)
ax.text(P["mean"] + 0.15, 0.6, f"평균 +{P['mean']:.2f}\n(z {P['z']:.1f}, 독립 가정)", fontsize=7.5, color=ORANGE)
ax.invert_yaxis()
ax.set_xlabel("T2V R@1 이득, 6B 대 1B (점). 막대 = 독립 표본 가정 95% 구간")
ax.set_title("6B 이득은 개별 자료에서 대부분 구분되지 않고, 자료 양(25.5M 대 400M)이 함께 바뀜", fontsize=8.5)
ax.grid(axis="x", alpha=.3)
save(fig, "own_retrieval_gain_vs_noise")

# 3) 본문 표 66칸의 우위 폭
rows = sorted(R["sota_ledger"]["rows"], key=lambda r: r["margin"])
m = [r["margin"] for r in rows]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
cols = [RED if x < 0 else (ORANGE if x <= 0.5 else BLUE) for x in m]
ax.bar(range(len(m)), m, color=cols)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(0.5, color=GREY, ls="--", lw=0.8)
ax.set_ylim(-19, 21)
ax.set_xlabel("본문 표 66칸을 우위 폭 순으로 정렬")
ax.set_ylabel("최고 비교값 대비 점수 차 (점)")
L = R["sota_ledger"]
ax.set_title(f"우위 {L['wins']}칸, 열세 {L['losses']}칸, 0.5점 이하 우위 {L['wins_margin_le_0_5']}칸 (중앙값 +{L['median_win_margin']})", fontsize=9)
ax.text(8, -16, "열세 6칸: 표9 MSR-VTT V2T -17.3, 표14 EgoSchema -12.2, 표25 LSMDC MC -5.9, 표3 SSv2 -4.5, 표6 K400 -3.7, 표3 K700 -0.1", fontsize=7)
ax.grid(axis="y", alpha=.3)
save(fig, "own_margin_ledger")
print("ok")
