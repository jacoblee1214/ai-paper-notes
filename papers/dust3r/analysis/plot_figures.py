"""우리가 그리는 그래프 5장. verify_tables_results.json, loss_ga_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open("verify_tables_results.json"))
L = json.load(open("loss_ga_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)


def fmt(fig):
    # 로그 축의 지수 표기에서 U+2212 가 깨지므로 숫자를 그대로 적는다
    for a in fig.axes:
        for axis, sc in ((a.xaxis, a.get_xscale()), (a.yaxis, a.get_yscale())):
            if sc == "log":
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def save(fig, name):
    fmt(fig)
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


BLUE, RED, GRAY = "#1f5fae", "#c0504d", "#7f7f7f"

# 1) 쌍 수와 비용: DUSt3R 쌍 forward 시간 대 VGGT 표 9
Ns = [2, 4, 8, 10, 20, 50, 100, 200]
vt = {2: 0.05, 4: 0.07, 8: 0.11, 10: 0.14, 20: 0.31, 50: 1.04, 100: 3.12, 200: 8.75}
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
ax[0].plot(Ns, [n * (n - 1) / 2 * 0.04 for n in Ns], "o-", color=BLUE, label="DUSt3R 쌍 forward만 (N(N-1)/2쌍 x 40 ms)")
ax[0].plot(Ns, [n * (n - 1) * 0.04 for n in Ns], "s--", color=BLUE, alpha=0.6, label="같은 것, 순서 있는 쌍 (공식 기본값 N(N-1))")
ax[0].plot(Ns, [vt[n] for n in Ns], "^-", color=RED, label="VGGT 표 9 (백본만)")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("이미지 수 N"); ax[0].set_ylabel("초 (H100)")
ax[0].set_title("쌍 forward 시간 (전역 정렬 제외)", fontsize=8)
ax[0].legend(fontsize=6)
rows = L["pairs_and_ga_size_512x384"]
ax[1].plot([r["N"] for r in rows if r["N"] <= 200], [r["stored_prediction_GB_lower_bound"] for r in rows if r["N"] <= 200], "o-", color=BLUE)
ax[1].axhline(80, color=GRAY, ls=":", lw=1); ax[1].text(2.2, 95, "80 GB", fontsize=7, color=GRAY)
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlabel("이미지 수 N (512x384, 완전 그래프)"); ax[1].set_ylabel("GB")
ax[1].set_title("전역 정렬이 들고 있는 예측 저장량의 하한 (정적 계산)", fontsize=8)
fig.tight_layout()
save(fig, "own_pair_scaling")

# 2) 신뢰도 가중 손실의 최적 신뢰도와 유효 손실 (alpha = 0.2)
a = 0.2
xs = [10 ** (-3 + 3 * i / 300) for i in range(301)]
fig, ax = plt.subplots(1, 2, figsize=(8.0, 3.2))
ax[0].plot(xs, [max(1.0, a / x) for x in xs], color=BLUE)
ax[0].axhline(3, color=GRAY, ls=":", lw=1); ax[0].axvline(a / 3, color=GRAY, ls=":", lw=1)
ax[0].text(a / 3 * 1.1, 60, "C=3 (데모 문턱)\n오차 6.7%", fontsize=7, color=GRAY)
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("정규화 오차 l (평균 장면 거리 = 1)"); ax[0].set_ylabel("최적 신뢰도 C* = max(1, alpha/l)")
ax[0].set_title("alpha = 0.2 에서 최적 신뢰도", fontsize=8)
ax[1].plot(xs, [x if x >= a else a * (1 + math.log(x / a)) for x in xs], color=RED, label="신뢰도를 최적화한 뒤의 손실")
ax[1].plot(xs, xs, color=GRAY, ls="--", label="신뢰도 없는 손실 l")
ax[1].set_xscale("log"); ax[1].set_ylim(-0.5, 1.0)
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("정규화 오차 l"); ax[1].set_ylabel("화소 손실 (음수 가능: -alpha log C 항)")
ax[1].set_title("l < alpha 에서는 alpha log l (기울기 alpha/l)", fontsize=8)
ax[1].legend(fontsize=6.5)
fig.tight_layout()
save(fig, "own_conf_loss")

# 3) 표 3: 평균 rel, 정렬 설정에 따라
rows = {r["name"]: r for r in V["table3_average_recompute"]}
sel = [("COLMAP", "(a) 고전, 정답 자세"), ("Vis-MVSSNet", "(b) 정답 자세+범위"), ("Robust MVD Baseline", "(c) 정답 자세, 정렬 없음"),
       ("DeepV2D ScanNet", "(b) DeepV2D ScanNet, 정답 자세"), ("DeepV2D ScanNet (no pose, med)", "(d) 같은 계열, 자세 없음, 중앙값 정렬"),
       ("DUSt3R 224", "(d) DUSt3R 224"), ("DUSt3R 512", "(d) DUSt3R 512")]
fig, ax = plt.subplots(figsize=(6.4, 3.3))
vals = [rows[n]["paper_rel"] for n, _ in sel]
cols = [GRAY, GRAY, GRAY, GRAY, BLUE, RED, RED]
ax.barh(range(len(sel))[::-1], vals, color=cols)
ax.set_yticks(range(len(sel))[::-1]); ax.set_yticklabels([l for _, l in sel], fontsize=7)
for i, v in enumerate(vals):
    ax.text(v + 0.3, len(sel) - 1 - i, f"{v:g}", va="center", fontsize=7)
ax.set_xlabel("표 3 평균 rel (%, 작을수록 좋음)")
ax.set_title("같은 DeepV2D 계열도 정렬 방식만으로 25.4 -> 8.6 (2.95배)", fontsize=8)
save(fig, "own_table3_alignment")

# 4) 표 2 오른쪽, 표 5: 프레임 수별 mAA, PoseDiffusion 기준선
ns = [3, 5, 10]
dust_co3d = [77.5, 76.5, 76.7]; dust_re10k = [69.5, 67.4, 67.7]
pd_co3d = [61, 63, 66.5]; pd_re_co3d_train = [None, None, 48.0]; pd_re_re_train = [77, 78, 80]
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2))
ax[0].plot(ns, dust_co3d, "o-", color=RED, label="DUSt3R 512 (GA)")
ax[0].plot(ns, pd_co3d, "s-", color=BLUE, label="PoseDiffusion (CO3Dv2 학습)")
ax[0].set_title("CO3Dv2 mAA(30)", fontsize=8); ax[0].set_ylim(40, 90)
ax[1].plot(ns, dust_re10k, "o-", color=RED, label="DUSt3R 512 (GA, Re10K 학습 없음)")
ax[1].plot([10], [48.0], "s", color=BLUE, label="PoseDiffusion (CO3Dv2 학습, 표 2)")
ax[1].plot(ns, pd_re_re_train, "s--", color=BLUE, alpha=0.6, label="PoseDiffusion (Re10K 학습, 부록 표 5 괄호, 근사)")
ax[1].set_title("RealEstate10K mAA(30)", fontsize=8); ax[1].set_ylim(40, 90)
for x in ax:
    x.set_xlabel("입력 프레임 수"); x.set_xticks(ns); x.legend(fontsize=6)
fig.tight_layout()
save(fig, "own_pose_baselines")

# 5) 표 2 왼쪽: 단안 깊이, 최고 감독 학습 기준선 대비 DUSt3R 의 Rel
m = V["table2_left_monocular"]
names = [d for d in m if "rel_vs_best_supervised_pct" in m[d]]
fig, ax = plt.subplots(figsize=(5.4, 3.0))
w = 0.38
x = range(len(names))
ax.bar([i - w / 2 for i in x], [m[d]["rel_vs_best_supervised_pct"] for d in names], w, color=GRAY, label="대 최고 감독 학습 (D)")
tn = [d for d in names if "rel_vs_best_transfer_pct" in m[d]]
ax.bar([names.index(d) + w / 2 for d in tn], [m[d]["rel_vs_best_transfer_pct"] for d in tn], w, color=BLUE, label="대 최고 전이(T) 기준선")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(list(x)); ax.set_xticklabels(names)
ax.set_ylabel("DUSt3R 512 의 Rel 차이 (%, 양수 = 더 나쁨)")
ax.set_title("표 2 왼쪽: 감독 학습보다 20–98% 나쁘고 전이 기준선보다 낫거나 비슷", fontsize=8)
ax.legend(fontsize=6.5)
save(fig, "own_mono_gap")
print("ok")
