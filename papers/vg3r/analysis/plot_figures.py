"""재계산 결과로 그래프 다섯 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 차트, 사진·렌더·깊이 맵 없음).

  own_shift_distortion.png : 쓴 이동 c 와 참 이동 c* 의 상대 깊이 왜곡(식 3)과 복도 한 줄 사례의 로그 깊이 오차
  own_speed_ratio.png      : 표 2 속도비와 초록의 "4배, 14배", VG3R 순전파 중복 배수
  own_seq_ci.png           : 공개된 시퀀스별 값으로 본 VG3R 평균의 95% 군집 부트스트랩 구간 대 표 1의 다른 방법 값
  own_flops_vs_time.png    : DVD 대비 FLOPs 비와 보고된 시간 비
  own_ablation_noise.png   : 표 10, 카메라 머리 변형의 RPE-r 변화 대 중간 블록 제거 효과

먼저 python3 -I analysis/vg3r_recompute.py 로 vg3r_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "vg3r_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


# 1. 이동 왜곡 -------------------------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
ax = axs[0]
x = np.linspace(0.0, 1.0, 200)
cstar = 0.137                                           # d_near/d_far = 0.1 인 장면의 참 이동
for c_used, lab, col in [(0.02, "c = 0.02 (거의 이동 없음)", RED), (0.5, "c = 0.5 (상수)", ORANGE), (1.0, "c = 1.0 (상수)", GREY), (cstar, "c = c* = 0.137", BLUE)]:
    ax.plot(x, (x + cstar) / (x + c_used), color=col, lw=2, label=lab)
ax.set_yscale("log")
ax.axhline(1.0, color="k", lw=0.8)
ax.set_xlabel("복호된 역깊이 x (0 = 가장 먼 면, 1 = 가장 가까운 면)")
ax.set_ylabel("상대 깊이 (x + c*) / (x + c)  (1이면 참)")
ax.set_title("쓴 이동 c가 틀리면 먼 면부터 깊이가 어긋난다 (d_near/d_far = 0.1)", fontsize=10)
ax.legend(fontsize=8, frameon=False)
clean(ax)
ax = axs[1]
labels, naive, c05, cex = [], [], [], []
for k, v in R["corridor_decoding"].items():
    labels.append(f"{v['d_near/d_far']:.3g}")
    naive.append(v["c=0 (이동 없음, 1/x 그대로)"]["max_ratio"])
    c05.append(v["c=0.5 상수"]["max_ratio"])
    cex.append(v["참 c* (2%·98% 백분위)"]["max_ratio"])
xx = np.arange(len(labels))
w = 0.27
ax.bar(xx - w, naive, w, color=RED, label="c = 0 (1/x 그대로)")
ax.bar(xx, c05, w, color=ORANGE, label="c = 0.5 상수")
ax.bar(xx + w, cex, w, color=BLUE, label="참 c*")
ax.set_yscale("log")
ax.set_xticks(xx)
ax.set_xticklabels(labels)
ax.set_xlabel("장면의 d_near / d_far (오른쪽일수록 깊이 범위가 큼)")
ax.set_ylabel("중앙값 맞춤 뒤 최대 깊이 배율 (max/min)")
ax.set_title("복도 한 줄(200점)에서 장면 척도 맞춤 뒤 남는 왜곡", fontsize=10)
ax.legend(fontsize=8, frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_shift_distortion.png", dpi=150)
plt.close(fig)

# 2. 속도비 -----------------------------------------------------------------------------------------------------
t2 = R["table2_speed"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axs[0]
cats = ["표 2 그대로", "VG3R에 +15 ms", "VG3R에 +23 ms"]
aeth = [t2["Aether/VG3R ScanNet (표 그대로)"], t2["Aether/VG3R ScanNet (VG3R에 프레임 읽기 15 ms 더함)"], t2["Aether/VG3R ScanNet (VG3R에 프레임 읽기 23 ms 더함)"]]
geo = [t2["Geo4D/VG3R ScanNet (표 그대로)"], t2["Geo4D/VG3R ScanNet (VG3R에 프레임 읽기 15 ms 더함)"], t2["Geo4D/VG3R ScanNet (VG3R에 프레임 읽기 23 ms 더함)"]]
xx = np.arange(3)
ax.bar(xx - 0.2, aeth, 0.4, color=BLUE, label="Aether / VG3R")
ax.bar(xx + 0.2, geo, 0.4, color=ORANGE, label="Geo4D / VG3R")
ax.axhline(4, color=BLUE, lw=0.9, ls="--")
ax.axhline(14, color=ORANGE, lw=0.9, ls="--")
ax.text(2.45, 4.2, "초록 4배", color=BLUE, fontsize=8, ha="right")
ax.text(2.45, 14.2, "초록 14배", color=ORANGE, fontsize=8, ha="right")
for i, (a, g) in enumerate(zip(aeth, geo)):
    ax.text(i - 0.2, a + 0.3, f"{a:.1f}", ha="center", fontsize=8)
    ax.text(i + 0.2, g + 0.3, f"{g:.1f}", ha="center", fontsize=8)
ax.set_xticks(xx)
ax.set_xticklabels(cats, fontsize=9)
ax.set_ylabel("ScanNet 시간비")
ax.set_title("'4배, 14배'는 VG3R 쪽에 프레임 읽기 15 ms를 더해야 나온다", fontsize=10)
ax.legend(fontsize=8, frameon=False)
clean(ax)
ax = axs[1]
names = ["Sintel", "Bonn", "KITTI", "ScanNet"]
mult = [R["vg3r_cost_by_dataset"][n]["프레임당 순전파 중복 배수"] for n in names]
msf = [R["vg3r_cost_by_dataset"][n]["보고 ms/프레임"] for n in names]
mspass = [R["vg3r_cost_by_dataset"][n]["ms per 순전파 프레임"] for n in names]
xx = np.arange(4)
ax.bar(xx - 0.2, msf, 0.4, color=GREY, label="보고 ms/프레임")
ax.bar(xx + 0.2, mspass, 0.4, color=BLUE, label="순전파 프레임당 ms (중복 배수로 나눔)")
for i in range(4):
    ax.text(i - 0.2, msf[i] + 1, f"{msf[i]}", ha="center", fontsize=8)
    ax.text(i + 0.2, mspass[i] + 1, f"{mspass[i]:.0f}", ha="center", fontsize=8)
    ax.text(i, 3, f"x{mult[i]:.2f}", ha="center", fontsize=8, color="white")
ax.set_xticks(xx)
ax.set_xticklabels(names)
ax.set_ylabel("ms")
ax.set_title("프레임당 시간의 약 2.5배는 전체 + 창 순전파의 중복", fontsize=10)
ax.set_ylim(0, 112)
ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_speed_ratio.png", dpi=150)
plt.close(fig)

# 3. 시퀀스별 구간 -------------------------------------------------------------------------------------------------
S = R["per_seq_stats"]
sel = ["Sintel ATE", "TUM ATE", "ScanNet ATE", "7S Acc", "NRGBD Acc", "Bonn AbsRel", "KITTI AbsRel", "ScanNet TAE"]
T1 = {k: v for k, v in R["table1_rank"].items()}
fig, ax = plt.subplots(figsize=(8.4, 4.6))
for i, c in enumerate(sel):
    s = S[c]
    m = s["재계산 평균"]
    lo, hi = s["95% 부트스트랩 구간"]
    y = len(sel) - 1 - i
    ax.plot([lo / m, hi / m], [y, y], color=BLUE, lw=5, alpha=0.5, solid_capstyle="butt")
    ax.plot([1.0], [y], "o", color=BLUE, ms=6)
    ax.plot([s["영상생성 기반 최고(표 1)"] / m], [y], "s", color=ORANGE, ms=7)
    ax.plot([s["기초 모델 최고(표 1)"][1] / m], [y], "D", color=GREEN, ms=7)
ax.axvline(1.0, color="k", lw=0.6)
ax.set_yticks(range(len(sel)))
ax.set_yticklabels([f"{c} (n={S[c]['군집 수(부트스트랩 단위)']})" for c in sel[::-1]])
ax.set_xlim(0, 4)
ax.set_xlabel("VG3R 평균을 1로 한 값 (낮을수록 좋은 지표들)")
ax.set_title("VG3R 평균의 95% 구간(군집 부트스트랩)과 다른 방법의 표 1 값", fontsize=10)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], color=BLUE, lw=5, alpha=0.5, label="VG3R 95% 구간"), Line2D([0], [0], marker="s", color=ORANGE, lw=0, label="영상생성 기반 최고"),
                   Line2D([0], [0], marker="D", color=GREEN, lw=0, label="기초 모델 5개 중 최고")], fontsize=8, frameon=False, loc="lower right")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_seq_ci.png", dpi=150)
plt.close(fig)

# 4. FLOPs 대 시간 -----------------------------------------------------------------------------------------------
D = R["dvd_flops_vs_time"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
names = list(D.keys())
xx = np.arange(len(names))
ax.bar(xx - 0.2, [D[n]["FLOPs 비 DVD/VG3R"] for n in names], 0.4, color=ORANGE, label="FLOPs 비 (우리 산술, VAE 제외)")
ax.bar(xx + 0.2, [D[n]["보고 시간 비 DVD/VG3R"] for n in names], 0.4, color=BLUE, label="보고 시간 비 (표 2)")
ax.axhline(1.0, color="k", lw=0.8)
for i, n in enumerate(names):
    ax.text(i - 0.2, D[n]["FLOPs 비 DVD/VG3R"] + 0.1, f"{D[n]['FLOPs 비 DVD/VG3R']:.1f}", ha="center", fontsize=8)
    ax.text(i + 0.2, D[n]["보고 시간 비 DVD/VG3R"] + 0.1, f"{D[n]['보고 시간 비 DVD/VG3R']:.2f}", ha="center", fontsize=8)
ax.set_xticks(xx)
ax.set_xticklabels(names)
ax.set_ylabel("DVD / VG3R")
ax.set_title("같은 DiT인 DVD와 VG3R: FLOPs 비와 시간 비가 어긋난다", fontsize=10)
ax.legend(fontsize=8, frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_flops_vs_time.png", dpi=150)
plt.close(fig)

# 5. 표 10 잡음 바닥 ------------------------------------------------------------------------------------------------
T10 = {"Final tokens only": (7.80, 7.78), "No pooling": (2.75, 2.40), "Tokens of each RGB frame": (4.37, 3.44), "Also previous latent frame": (2.99, 2.85),
       "Camera and register tokens": (3.19, 2.31), "Weight x2": (3.12, 2.91), "Pairwise pose loss": (2.76, 2.94), "32-bit": (4.12, 3.52), "32-bit, pairwise pose loss": (3.34, 3.16)}
base = (3.79, 3.41)
fig, ax = plt.subplots(figsize=(8.0, 4.0))
names = list(T10.keys())
yy = np.arange(len(names))[::-1]
for y, n in zip(yy, names):
    d = [T10[n][0] - base[0], T10[n][1] - base[1]]
    col = RED if n == "Final tokens only" else GREY
    ax.plot(d, [y, y], color=col, lw=1.2)
    ax.plot([d[0]], [y], "o", color=col)
    ax.plot([d[1]], [y], "s", color=col)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy)
ax.set_yticklabels(names, fontsize=8)
ax.set_xlabel("기본 설정 대비 RPE-r 변화 (도). 원 = eval20, 네모 = ARKit43. 음수가 좋음")
ax.set_title("표 10: 중간 블록을 빼면 +4도이고 다른 변형은 -1.1~+0.6도 (시드 1개, 10k 걸음)", fontsize=10)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_ablation_noise.png", dpi=150)
plt.close(fig)
print("wrote 5 figures to", FIG)
