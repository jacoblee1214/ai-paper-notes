"""MolmoMotion 분석용 그래프 세 장(matplotlib). recompute_results.json, davis_baselines_results.json, clip_stats_results.json만 쓴다.
실행: python3 -I analysis/plot_figures.py  -> report/figures/own_*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json"), encoding="utf-8"))
D = json.load(open(os.path.join(HERE, "davis_baselines_results.json"), encoding="utf-8"))
C = json.load(open(os.path.join(HERE, "clip_stats_results.json"), encoding="utf-8"))
INK, BLUE, ORANGE, GREY, RED = "#222222", "#2b6cb0", "#d9822b", "#9aa5b1", "#c0392b"

# 1) 언어 제거 모델 대 자명한 기준선 (ADE를 Static=1로 정규화)
L = R["language_ablation_vs_trivial"]
splits = ["HOT3D", "WorldTrack", "DAVIS"]
series = [("Extrapolate(3프레임)", "Extrapolate3_ADE", GREY), ("언어 제거 AR(3프레임)", "no_language_ADE", ORANGE), ("전체 AR(3프레임)", "full_ADE", BLUE)]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
w = 0.26
for j, (lab, key, col) in enumerate(series):
    xs = [i + (j - 1) * w for i in range(3)]
    ys = [L[s][key] / L[s]["Static_ADE"] for s in splits]
    ax.bar(xs, ys, w, color=col, label=lab)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=8, color=INK)
ax.axhline(1.0, color=INK, lw=1, ls="--")
ax.text(2.45, 1.02, "Static = 1", ha="right", fontsize=8, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels(splits)
ax.set_ylabel("ADE / Static의 ADE (낮을수록 좋음)")
ax.set_title("언어를 지우면 WorldTrack에서 Static보다 나빠지고, HOT3D에서는 Extrapolate와 같음", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax.set_ylim(0, 1.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_language_vs_trivial.png"), dpi=160)
plt.close(fig)

# 2) DAVIS Static 기준선의 시퀀스별 ADE (꼬리)
pc = list(D["per_clip_static_H1_ADE"].items())
vals = [v for _, v in pc]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.bar(range(len(vals)), vals, color=[RED if i < 5 else BLUE for i in range(len(vals))], width=0.85)
ax.set_yscale("log")
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.minorticks_off()
ax.axhline(D["static_H1"]["clip_median_ADE"], color=INK, lw=1, ls=":")
ax.text(len(vals) - 1, D["static_H1"]["clip_median_ADE"] * 1.08, f"중앙값 {D['static_H1']['clip_median_ADE']:.2f} m", ha="right", fontsize=8)
ax.axhline(D["static_H1"]["pooled_ADE"], color=INK, lw=1, ls="--")
ax.text(len(vals) - 1, D["static_H1"]["pooled_ADE"] * 1.08, f"점 가중 평균 {D['static_H1']['pooled_ADE']:.2f} m", ha="right", fontsize=8)
for i in range(3):
    ax.text(i + 0.4, vals[i], pc[i][0], fontsize=7.5, rotation=0, va="bottom")
ax.set_xlabel("DAVIS 시퀀스(오차가 큰 순, 89개)")
ax.set_ylabel("Static ADE (m, 로그 축)")
ax.set_title("DAVIS Static 기준선: 상위 5개 시퀀스가 점 가중 오차의 %d%%" % round(100 * D["static_H1"]["share_of_pooled_error_top5_clips"]), fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_davis_tail.png"), dpi=160)
plt.close(fig)

# 3) 학습 클립 길이: 단계 2 미래 목표를 채우는 클립 비율
names = ["egodex", "hdepic", "xperience", "droid", "stereo4d", "ytvis"]
disp = {"egodex": "EgoDex", "hdepic": "HD-EPIC", "xperience": "Xperience", "droid": "DROID", "stereo4d": "Stereo4D", "ytvis": "YT-VIS"}
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ys = [100 * C[n]["frac_ge_33_frames"] for n in names]
cols = [BLUE if n != "droid" else GREY for n in names]
ax.bar(range(len(names)), ys, color=cols)
for i, n in enumerate(names):
    fps = "/".join(str(f) for f in C[n]["fps_values"][:3])
    ax.text(i, ys[i] + 1.5, f"{ys[i]:.0f}%\n{fps} fps\n중앙 {C[n]['median_len_sec']:.1f} s", ha="center", fontsize=7.8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([disp[n] for n in names])
ax.set_ylim(0, 105)
ax.text(1.5, 45, "회색: 공개 기본 학습 혼합에서 제외", ha="center", fontsize=8, color="#555555")
ax.set_ylabel("33프레임 이상(H=3, F=30)인 클립 비율 (%)")
ax.set_title("단계 2의 2초 목표를 끝까지 채우는 클립은 조작 코퍼스에서 7-12%", fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_training_horizon.png"), dpi=160)
plt.close(fig)
print("ok")
