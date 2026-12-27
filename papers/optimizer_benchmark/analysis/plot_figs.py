"""checks_results.json 과 fig_points.json 으로 직접 그린 그래프 세 장을 만든다 (report/figures/own_*.png).
  own_gap_heatmap.png    : 설정 6개에서 AdamW 대비 손실 격차(AdamW - 옵티마이저). 잡음 문턱(0.0055) 안은 회색.
  own_batch_dependence.png: 124M, 16.8B 토큰에서 격차가 배치 토큰 수에 따라 어떻게 바뀌나
  own_budget.png         : 옵티마이저별 학습한 모델 수(부록 B)
모든 값은 논문 그림에서 읽은 값이다(그림 1, 5, 6, 13, 19). 실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
THR = 0.0055  # 두 단일 실행의 차이가 95%로 구별되는 문턱 (시드 잡음 0.002 가정)

# ---- 1. 히트맵
cols = [
    ("124M\n배치 16k토큰\n16.8B", lambda o: R["gap_and_speedup"]["fig5a_bs32"]["optimizers"].get(o, {}).get("gap_adamw_minus_opt", [None])[-1]),
    ("124M\n배치 131k\n16.8B", lambda o: R["gap_and_speedup"]["fig5b_bs256"]["optimizers"].get(o, {}).get("gap_adamw_minus_opt", [None])[-1]),
    ("124M\n배치 262k\n16.8B", lambda o: R["bars"]["fig6_bs512_16.8B"]["gap_adamw_minus_opt"].get(o)),
    ("124M\n배치 131k\n33.6B", lambda o: R["bars"]["fig6_bs256_33.6B"]["gap_adamw_minus_opt"].get(o)),
    ("210M\n배치 131k\n16.8B", lambda o: R["gap_and_speedup"]["fig13_210m"]["optimizers"].get(o, {}).get("gap_adamw_minus_opt", [None])[-1]),
    ("720M\n배치 1M\n48B", lambda o: R["gap_and_speedup"]["fig1_720m"]["optimizers"].get(o, {}).get("gap_adamw_minus_opt", [None])[-1]),
    ("520M MoE\n배치 131k\n44B", lambda o: R["bars"]["fig19_moe_44B"]["gap_adamw_minus_opt"].get(o)),
]
opts = ["AdEMAMix", "SOAP", "D-Muon", "ADOPT", "MARS", "Prodigy", "Lion", "Signum", "Sophia", "SF-AdamW"]
M = np.full((len(opts), len(cols)), np.nan)
for j, (_, f) in enumerate(cols):
    for i, o in enumerate(opts):
        v = f(o)
        if v is not None:
            M[i, j] = v
fig, ax = plt.subplots(figsize=(9.2, 5.6))
vmax = 0.04
cmap = plt.get_cmap("RdBu").copy()
cmap.set_bad("#eeeeee")
im = ax.imshow(np.clip(M, -vmax, vmax), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(len(opts)):
    for j in range(len(cols)):
        v = M[i, j]
        if np.isnan(v):
            ax.text(j, i, "-", ha="center", va="center", color="#888")
            continue
        within = abs(v) <= THR
        ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 0.027 else "#111",
                fontweight="normal" if within else "bold")
        if within:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", edgecolor="#777", lw=0))
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([c[0] for c in cols], fontsize=8.5)
ax.set_yticks(range(len(opts)))
ax.set_yticklabels(opts)
ax.set_title("AdamW 대비 최종 손실 격차 (양수 = 옵티마이저가 낫다). 빗금 = 격차 0.0055 이내(AdamW와 구별 안 됨)", fontsize=9.5)
fig.colorbar(im, ax=ax, shrink=0.8, label="AdamW 손실 - 옵티마이저 손실 (±0.04에서 자름)")
fig.text(0.01, 0.01, "출처: 논문 그림 1, 5, 6, 13, 19에서 읽은 값. 단일 실행, 시드 잡음 0.002 가정 시 두 실행 차이의 95% 문턱 0.0055.", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "own_gap_heatmap.png", dpi=170)
plt.close(fig)

# ---- 2. 배치 의존성
B = R["batch_dependence_124M_16.8B_gap_adamw_minus_opt"]
xs = [16384, 131072, 262144]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
colors = {"AdEMAMix": "#d62728", "SOAP": "#1b7a2d", "D-Muon": "#111111", "MARS": "#8a4b08", "Lion": "#e6b800", "Prodigy": "#8e24aa", "ADOPT": "#e377a2", "Signum": "#30c9b8"}
for o, c in colors.items():
    ys = [B[o]["bs32(16k tok)"], B[o]["bs256(131k tok)"], B[o]["bs512(262k tok)"]]
    ax.plot(xs, ys, "-o", color=c, label=o, lw=1.6, ms=4)
ax.axhspan(-THR, THR, color="#999", alpha=0.18, label="AdamW와 구별 안 됨(±0.0055)")
ax.set_xscale("log", base=2)
ax.set_xticks(xs)
ax.set_xticklabels(["16k\n(배치 32)", "131k\n(배치 256)", "262k\n(배치 512)"])
ax.set_ylim(-0.06, 0.04)
ax.set_ylabel("AdamW 손실 - 옵티마이저 손실")
ax.set_xlabel("배치당 토큰 수 (124M, 16.8B 토큰, 같은 토큰 수)")
ax.set_title("배치가 커질수록 부호 기반·MARS가 AdamW를 따라잡는다 (Signum 16k -0.197, MARS -0.141은 그림 밖)", fontsize=9)
ax.axhline(0, color="#444", lw=0.8)
ax.legend(fontsize=7.5, ncol=2, loc="lower right")
fig.text(0.01, 0.005, "출처: 논문 그림 5, 6에서 읽은 값(단일 실행).", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "own_batch_dependence.png", dpi=170)
plt.close(fig)

# ---- 3. 학습한 모델 수
M2 = R["budget"]["models_trained"]
names = sorted(M2, key=lambda k: -M2[k])
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.barh(range(len(names)), [M2[n] for n in names], color=["#1f5fae" if n == "AdamW" else "#9aa7b8" for n in names])
for i, n in enumerate(names):
    ax.text(M2[n] + 8, i, str(M2[n]), va="center", fontsize=8)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names)
ax.invert_yaxis()
ax.set_xlabel("학습한 모델 수 (전 크기·배치·기간 합, 부록 B)")
ax.set_title(f"AdamW가 전체의 25%({M2['AdamW']}/{R['budget']['sum_listed']}), 나머지 중앙값의 4.5배", fontsize=9.5)
fig.text(0.01, 0.005, "출처: 논문 부록 B 본문의 개수(합 2,966, 본문은 약 2,900).", fontsize=7.5, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "own_budget.png", dpi=170)
plt.close(fig)
print("wrote 3 figures")
