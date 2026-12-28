"""직접 그리는 그래프 3개. verify_tables_results.json, fig1_fit_results.json 을 읽는다.
실행(analysis/에서): python3 -I plot_figures.py   (모델 호출 없음, matplotlib만 사용)"""
import json, os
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
F = json.load(open("fig1_fit_results.json"))
os.makedirs("../publish/blog/images", exist_ok=True)
os.makedirs("../report/figures", exist_ok=True)
def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

COL = {"CoTracker3 offline": "#c2379d", "CoTracker3 online": "#4a4ac9", "LocoTrack": "#9aa51a", "CoTracker": "#d64545"}

# 1) 그림 1에서 읽은 값 + 표 10(반복 수만 바꾼 15k 영상)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
import math
for name, d in F["read_values"].items():
    xs = [100, 1000, 5000, 15000, 30000, 100000]
    ys = [d[str(x)] for x in xs]
    ax[0].plot([30] + xs, [d["0"]] + ys, "-^", color=COL[name], ms=4, lw=1.2, label=name)
ax[0].axhline(F["points"]["BootsTAPIR (15M)"], color="#14a7b8", ls="--", lw=1)
ax[0].text(32, F["points"]["BootsTAPIR (15M)"] + .12, "BootsTAPIR (영상 15M)", fontsize=7, color="#14a7b8")
ax[0].set_xscale("log"); ax[0].set_xticks([30, 100, 1000, 10000, 100000]); ax[0].set_xticklabels(["0", "0.1k", "1k", "10k", "100k"])
ax[0].set_xlabel("실영상 수 (반복 수 = 영상 수)"); ax[0].set_ylabel("TAP-Vid 평균 정확도 (그림에서 읽은 값)")
ax[0].set_ylim(71.5, 78.5); ax[0].legend(fontsize=7, loc="lower right"); ax[0].grid(alpha=.3)
ax[0].set_title("그림 1 왼쪽, 읽은 값 (오차 약 0.15)", fontsize=9)
T10 = F["steps_vs_videos_confound"]["table10 (15k videos, steps varied) d"]
off = F["steps_vs_videos_confound"]["fig1 offline (videos = steps) d, read"]
ax[1].plot([int(k) for k in off], list(off.values()), "-^", color=COL["CoTracker3 offline"], label="그림 1 offline: 영상 수 = 반복 수")
ax[1].plot([int(k) for k in T10], list(T10.values()), "-s", color="#222", label="표 10: 영상 15k 고정, 반복 수만 변경")
ax[1].set_xscale("log"); ax[1].set_xlabel("반복 수"); ax[1].set_ylabel("4개 데이터셋 평균 δ"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7, loc="lower right")
ax[1].set_title("같은 1k 반복에서 영상 1k(76.0) 대 15k(75.6)", fontsize=9)
save(fig, "own_scaling_reads")

# 2) 15k 의사 라벨의 이득(데이터셋별)과 BootsTAPIR 대비
G = V["C_gain_from_15k_pseudo_labels (Kub -> Kub+15k)"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
ds = ["Kinetics", "RGB-S", "DAVIS", "RoboTAP"]
w = .38
for i, (k, c) in enumerate((("online", "#4a4ac9"), ("offline", "#c2379d"))):
    vals = [G[k][d]["d"] for d in ds]
    xs = [j + (i - .5) * w for j in range(4)]
    ax[0].bar(xs, vals, w, color=c, label=f"CoTracker3 {k}")
    for x, v in zip(xs, vals):
        ax[0].text(x, v + (.1 if v >= 0 else -.45), f"{v:+.1f}", ha="center", fontsize=7)
ax[0].axhline(0, color="k", lw=.7); ax[0].set_ylim(-1.0, 5.7); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(ds)
ax[0].set_ylabel("δ 변화: Kubric만 → +15k (점)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3, axis="y")
ax[0].set_title("의사 라벨의 이득은 RoboTAP에 몰려 있다 (표 1, 2 재계산)", fontsize=9)
D = V["D_decomposition_vs_BootsTAPIR"]
rows = ["CT3 online Kub", "CT3 offline Kub", "CT3 online Kub+15k", "CT3 offline Kub+15k"]
lab = ["online\nKubric", "offline\nKubric", "online\n+15k", "offline\n+15k"]
for i, (key, c, t) in enumerate((("minus_Boots_3set", "#7a9cc6", "3개 평균(표 1)"), ("minus_Boots_4set", "#c06c3e", "4개 평균(RoboTAP 포함)"))):
    xs = [j + (i - .5) * w for j in range(4)]
    vals = [D[r][key] for r in rows]
    ax[1].bar(xs, vals, w, color=c, label=t)
    for x, v in zip(xs, vals):
        ax[1].text(x, v + (.05 if v >= 0 else -.2), f"{v:+.1f}", ha="center", fontsize=7)
ax[1].axhline(0, color="k", lw=.7); ax[1].set_ylim(-2.1, 2.0); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(lab, fontsize=7)
ax[1].set_ylabel("평균 δ: CoTracker3 - BootsTAPIR"); ax[1].legend(fontsize=6.5, loc="upper left"); ax[1].grid(alpha=.3, axis="y")
ax[1].set_title("어느 평균을 쓰느냐에 따라 바뀐다", fontsize=9)
save(fig, "own_gain_by_dataset")

# 3) 절제 효과 크기 대 최소 검출 차이
H = V["H_sampling_error_sensitivity"]
eff = [("표 4 self-training", 1.2), ("표 5 교사 모두 대 self-training", 1.1), ("표 7 head 동결 AJ", 0.8), ("표 8 random 대 averaging", 0.8),
       ("표 5 교사 1개 추가(평균)", 0.7), ("표 6 샘플링 방식 범위", 0.4), ("표 5 전체 대 3개 교사", 0.3), ("표 7 head 동결 δ", 0.2), ("표 9 2차 의사 라벨", 0.1)]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ys = list(range(len(eff)))[::-1]
ax.barh(ys, [e[1] for e in eff], color="#4a4ac9", height=.6)
for sg, c, ls in ((3, "#2e8b57", ":"), (5, "#c9302c", "--"), (8, "#8a5a00", "-.")):
    m = H["se_equal_weight_mean"][f"sigma_d={sg}"]["mde_4set (2.8*se)"]
    ax.axvline(m, color=c, ls=ls, lw=1.2, label=f"최소 검출 차이 σ_d={sg}: {m:.2f}")
ax.set_yticks(ys); ax.set_yticklabels([e[0] for e in eff], fontsize=8); ax.set_xlabel("논문이 보고한 차이 (평균 점수)")
ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=.3, axis="x")
ax.set_title("4개 평균의 영상 표본 오차: 작은 절제 차이는 분리되지 않는다", fontsize=9)
save(fig, "own_effect_vs_mde")
print("ok")
