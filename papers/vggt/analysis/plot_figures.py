"""우리가 그리는 그래프 5장. verify_tables_results.json, arch_cost_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py"""
import json, os, math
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
V = json.load(open("verify_tables_results.json"))
A = json.load(open("arch_cost_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 파라미터 구성
P = A["params"]
names = list(P)
vals = [P[n] / 1e6 for n in names]
fig, ax = plt.subplots(figsize=(6.2, 3.6))
cols = ["#1f5fae"] * 4 + ["#c0504d"] * 5
ax.barh(range(len(names))[::-1], vals, color=cols)
ax.set_yticks(range(len(names))[::-1]); ax.set_yticklabels([n.split(" (")[0] for n in names], fontsize=7)
for i, v in enumerate(vals):
    ax.text(v + 4, len(names) - 1 - i, f"{v:.0f}M", va="center", fontsize=7)
ax.set_xlabel("파라미터 수 (M). 파랑 = aggregator, 빨강 = 헤드")
ax.set_title(f"닫힌 식 합 {A['params_summary']['total_B']:.4f}B (체크포인트 크기/4와 {A['params_summary']['상대 차이 %']}% 차이)", fontsize=8)
save(fig, "own_params")

# 2) N 에 따른 MAC 구성 (336x518)
Ns = [1, 2, 4, 8, 10, 20, 50, 100, 200]
M = A["macs_336x518"]
lin = [M[str(n)]["선형층 비율"] for n in Ns]
fa = [M[str(n)]["프레임·DINO 어텐션 비율"] for n in Ns]
ga = [M[str(n)]["전역 어텐션 MAC 비율"] for n in Ns]
fig, ax = plt.subplots(figsize=(5.6, 3.3))
x = range(len(Ns))
ax.bar(x, lin, label="선형층 (qkv, proj, MLP)", color="#9bb7d8")
ax.bar(x, fa, bottom=lin, label="프레임·DINO 어텐션", color="#4f81bd")
ax.bar(x, ga, bottom=[a + b for a, b in zip(lin, fa)], label="전역 어텐션", color="#c0504d")
ax.set_xticks(list(x)); ax.set_xticklabels(Ns)
ax.axvline(5.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("입력 프레임 수 N (336x518, 프레임당 토큰 893)"); ax.set_ylabel("MAC 비율")
ax.set_title("전역 어텐션 MAC이 선형층 MAC과 같아지는 N=20.6 (점선)", fontsize=8)
ax.legend(fontsize=6.5, loc="lower left")
save(fig, "own_mac_share")

# 3) 표 9 시간·메모리
T9_N = [1, 2, 4, 8, 10, 20, 50, 100, 200]
T9_T = [0.04, 0.05, 0.07, 0.11, 0.14, 0.31, 1.04, 3.12, 8.75]
T9_M = [1.88, 2.07, 2.45, 3.23, 3.63, 5.58, 11.41, 21.15, 40.63]
tf = A["table9_time_fit"]["rows"]
mf = A["table9_memory_fit"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
a1.loglog(T9_N, T9_T, "o-", color="#1f5fae", label="표 9 측정")
a1.loglog(T9_N, [r["모형_s"] for r in tf], "s--", color="#c0504d", ms=3, label="MAC 2항 모형")
a1.axhline(1.0, color="k", lw=0.5, ls=":")
a1.set_yticks([0.03, 0.1, 0.3, 1, 3, 10]); a1.set_yticklabels(["0.03", "0.1", "0.3", "1", "3", "10"]); a1.minorticks_off()
a1.set_xticks([1, 10, 100]); a1.set_xticklabels(["1", "10", "100"])
a1.set_xlabel("프레임 수 N"); a1.set_ylabel("백본 시간 (s, H100)"); a1.legend(fontsize=7)
a1.set_title("시간: 1초는 약 48프레임", fontsize=8)
a2.plot(T9_N, T9_M, "o", color="#1f5fae", label="표 9 측정")
xs = [0, 200]
a2.plot(xs, [mf["intercept_GB"] + mf["slope_GB_per_frame"] * v for v in xs], "--", color="#c0504d",
        label=f"직선 {mf['slope_GB_per_frame']*1000:.0f} MB/프레임 + {mf['intercept_GB']:.2f} GB")
a2.set_xlabel("프레임 수 N"); a2.set_ylabel("피크 GPU 메모리 (GB)"); a2.legend(fontsize=7)
a2.set_title("메모리: 정확히 선형", fontsize=8)
save(fig, "own_table9_fit")

# 4) IMC (표 10): 피드포워드는 엄격한 임계값에서 진다
IMC = {"VGGT (FF)": (39.23, 52.74, 71.26), "VGGT + BA": (66.37, 75.16, 84.91), "VGGSfMv2": (59.32, 67.78, 76.82),
       "VGGSfM": (45.23, 58.89, 73.92), "MASt3R": (30.25, 46.79, 57.42)}
fig, ax = plt.subplots(figsize=(6.0, 3.2))
w = 0.16
cl = ["#1f5fae", "#0b2e59", "#c0504d", "#e0a0a0", "#999999"]
for i, (k, v) in enumerate(IMC.items()):
    ax.bar([j + (i - 2) * w for j in range(3)], v, w, label=k, color=cl[i])
ax.set_xticks(range(3)); ax.set_xticklabels(["AUC@3°", "AUC@5°", "AUC@10°"])
ax.set_ylabel("IMC 카메라 자세 AUC"); ax.legend(fontsize=6.5, ncol=2)
ax.set_title("표 10: 피드포워드는 AUC@3에서 VGGSfMv2보다 20.1점 낮고 BA를 붙이면 7.1점 높음", fontsize=7.5)
save(fig, "own_imc_ff_vs_ba")

# 5) 표 8: CoTracker -> CoTracker+Ours 의 AJ 이득과 2SE (σ_d 가정)
G = V["table8_gain_vs_CoTracker"]
NV = {"Kinetics": 1189, "RGB-S": 50, "DAVIS": 30}
fig, ax = plt.subplots(figsize=(5.4, 3.2))
for i, ds in enumerate(NV):
    g = G[ds]["AJ"]
    ax.bar(i, g, color="#4f81bd", width=0.5)
    for s, c, off in ((10, "#c0504d", -0.12), (20, "#7a2b29", 0.12)):
        se2 = 2 * s / math.sqrt(NV[ds])
        ax.errorbar(i + off, g, yerr=se2, color=c, capsize=3, lw=1.2, label=f"2SE (σ_d={s})" if i == 0 else None)
    ax.text(i, g + 0.2, f"+{g}", ha="center", fontsize=7)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{d}\n(영상 {n}, 외부 지식)" for d, n in NV.items()], fontsize=7)
ax.set_ylabel("AJ 이득 (CoTracker+Ours - CoTracker)")
ax.legend(fontsize=7)
ax.set_title("표 8: 이득의 표본 오차 (σ_d 가정 10, 20)", fontsize=8)
save(fig, "own_table8_se")
print("ok")
