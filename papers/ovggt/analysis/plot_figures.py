"""OVGGT 분석용 그래프 네 장(matplotlib). verify_tables_results.json, cache_cost_results.json 과 논문 표 값만 쓴다.
실행: python3 -I analysis/plot_figures.py  -> report/figures/own_*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = json.load(open(os.path.join(HERE, "cache_cost_results.json"), encoding="utf-8"))
V = json.load(open(os.path.join(HERE, "verify_tables_results.json"), encoding="utf-8"))
INK, BLUE, ORANGE, GREY, RED, GREEN = "#222222", "#2b6cb0", "#d9822b", "#9aa5b1", "#c0392b", "#2f855a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 1) KV 캐시 크기(GB)를 프레임 수의 함수로
per_frame = C["kv_cache"]["StreamVGGT_MB_per_frame"] / 1000.0
T = np.logspace(0, 4, 400)
sv = T * per_frame
per_tok = C["kv_cache"]["bytes_per_token_per_layer"]
M, L = C["constants"]["M_tokens_per_frame"], C["constants"]["L_global_layers"]


def ov(B):
    return np.minimum(T * M * L, B) * per_tok / 1e9


fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.plot(T, sv, color=RED, lw=2, label="StreamVGGT (전부 보관): 0.102 GB x T")
ax.plot(T, ov(200_000), color=BLUE, lw=2, label="OVGGT B=200K: 상한 0.82 GB")
ax.plot(T, ov(400_000), color=GREEN, lw=1.6, ls="--", label="OVGGT B=400K: 상한 1.64 GB")
ax.axhline(32, color=GREY, ls=":", lw=1)
ax.text(1.2, 36, "32 GB (RTX 5090 전체 메모리)", fontsize=7, color=INK)
ax.axvline(8.0, color=GREY, ls=":", lw=1)
ax.text(8.6, 0.012, "T=8: B=200K 캐시가 참", fontsize=7, color=INK)
ax.scatter([100], [10.23], color=RED, zorder=5)
ax.annotate("논문: 100프레임 약 10 GB (일치)", (100, 10.23), (2.0, 18), fontsize=7, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("처리한 프레임 수 T (518x392, 프레임당 1,041 토큰, bf16 가정)")
ax.set_ylabel("KV 캐시 크기 (GB)")
ax.set_title("KV 캐시: 상수가 되는 것은 약 8프레임 뒤부터이고, 상수 값은 0.82 GB입니다", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.set_xlim(1, 1e4)
ax.set_ylim(0.01, 3000)
ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000])
ax.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
ax.minorticks_off()
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_kv_cache_vs_frames.png"), dpi=160)
plt.close(fig)

# 2) 프레임당 MAC (전역 어텐션 + 고정 항)
rows = C["macs_by_T"]
Ts = sorted(int(k) for k in rows)
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.plot(Ts, [rows[str(t)]["StreamVGGT_total_GMAC"] / 1000 for t in Ts], "o-", color=RED, lw=2, label="StreamVGGT")
ax.plot(Ts, [rows[str(t)]["OVGGT200K_total_GMAC"] / 1000 for t in Ts], "o-", color=BLUE, lw=2, label="OVGGT B=200K")
ax.axhline(C["macs"]["fixed_GMAC_per_frame"] / 1000, color=GREY, ls=":", lw=1)
ax.text(30, C["macs"]["fixed_GMAC_per_frame"] / 1000 * 0.97, "프레임당 고정 항(선형층 + 프레임 어텐션) 1.05 TMAC", fontsize=7, va="top")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("처리한 프레임 수 T")
ax.set_ylabel("프레임 하나의 MAC (TMAC, DPT 헤드 제외)")
ax.set_title("프레임당 계산: 어텐션은 상수가 되지만 전체는 약 1.5 TMAC 아래로 내려가지 않습니다", fontsize=9, loc="left")
r200 = rows["200"]["total_ratio"]
ax.annotate(f"T=200: 산술 {r200:.1f}배, 측정 FPS비 3.9배", (200, rows["200"]["StreamVGGT_total_GMAC"] / 1000), (3, 40), fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color=GREY))
ax.legend(frameon=False, fontsize=8, loc="upper left")
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_step_macs.png"), dpi=160)
plt.close(fig)

# 3) 길이에 따른 자세 오차(ATE, 표 S1), 로그-로그
S1 = {"TUM-Dynamic": {"L": [100, 300, 500, 800, 1000], "Evict3R†": [.017, .032, .045, .074, .083], "InfiniteVGGT": [.018, .034, .046, .061, .066], "OVGGT": [.014, .029, .039, .047, .058]},
      "ScanNet": {"L": [100, 300, 500, 800, 1000], "Evict3R†": [.060, .184, .285, .430, .491], "InfiniteVGGT": [.056, .202, .329, .438, .478], "OVGGT": [.056, .198, .284, .385, .427]}}
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharey=False)
for ax, (ds, d) in zip(axes, S1.items()):
    for m, col in (("Evict3R†", GREY), ("InfiniteVGGT", ORANGE), ("OVGGT", BLUE)):
        ax.plot(d["L"], d[m], "o-", color=col, lw=2 if m == "OVGGT" else 1.3, label=m)
    key = ds.split("-")[0]
    b = V["tableS1"][f"{key}-Ours"]["exponent_b(ATE~L^b)"]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks([100, 300, 1000])
    ax.set_xticklabels(["100", "300", "1000"])
    yt = [0.015, 0.03, 0.06] if key == "TUM" else [0.05, 0.1, 0.2, 0.4]
    ax.set_yticks(yt)
    ax.set_yticklabels([str(v) for v in yt])
    ax.set_title(f"{ds}: OVGGT의 ATE ~ L^{b} (5개 길이로 적합)", fontsize=8.5, loc="left")
    ax.set_xlabel("프레임 수")
    ax.set_ylabel("ATE (낮을수록 좋음)")
    ax.legend(frameon=False, fontsize=7.5)
    clean(ax)
fig.suptitle("메모리가 상수여도 자세 오차는 길이와 함께 계속 쌓입니다 (표 S1, ATE ~ L^0.6-0.9)", fontsize=9, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_error_growth.png"), dpi=160)
plt.close(fig)

# 4) 예산 B 절제(표 4): 7-Scenes 는 100K 에서 나빠지고 NRGBD 는 예산이 커질수록 나빠짐
Bs = ["100K", "200K", "500K", "750K", "1M"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
a7 = V["table4"]["7S_Acc_mean"]
an = V["table4"]["NRGBD_Acc_mean"]
cn = V["table4"]["NRGBD_Comp_mean"]
axes[0].bar(Bs, [a7[b] for b in Bs], color=[RED] + [BLUE] * 4)
axes[0].set_title("7-Scenes 300프레임 Acc(평균)", fontsize=8.5, loc="left")
axes[1].plot(Bs, [an[b] for b in Bs], "o-", color=BLUE, label="Acc(평균)")
axes[1].plot(Bs, [cn[b] for b in Bs], "s-", color=ORANGE, label="Comp(평균)")
axes[1].set_title("NRGBD 300프레임: 예산이 클수록 오히려 나쁩니다", fontsize=8.5, loc="left")
axes[1].legend(frameon=False, fontsize=7.5)
for ax in axes:
    ax.set_xlabel("캐시 예산 B (토큰, 24층 합)")
    ax.set_ylabel("오차 (낮을수록 좋음)")
    clean(ax)
fig.suptitle("표 4: 'B=200K에서 안정, 이후 수익 체감'은 7-Scenes에만 해당합니다 (인쇄 해상도 0.001)", fontsize=9, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_budget_ablation.png"), dpi=160)
plt.close(fig)
print("wrote figures to", OUT)
