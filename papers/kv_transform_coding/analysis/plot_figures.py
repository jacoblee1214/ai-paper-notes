"""재계산 결과로 그래프 네 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것).

  own_eff_cr.png : 부록 B.15 식으로 센 창·싱크 포함 실효 압축률(문맥 길이별)과 표 19 범위
  own_diff.png   : kvtc16x - vanilla 점수 차(표 2)와 표 19 표준오차로 만든 구간, 1점 한계선
  own_calib.png  : 표 8 보정 토큰 수 대 평균 점수(CR 군별)와 표 10의 보정 표준편차 대 LM Eval Harness 표준오차
  own_latency.png: 표 5 지연 합계와 KV 전송 시간 세기(가정 대역폭), 표 22 kvtc/vanilla 비

먼저 python3 -I analysis/kvtc_recompute.py 로 kvtc_recompute_results.json 을 만든다.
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
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "kvtc_recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.6)
    ax.set_axisbelow(True)


def eff_cr(ctx, cr, w=128, s=4):
    return ctx / ((ctx - w - s) / cr + w + s / 2)


# ---- 1. 실효 압축률
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ctx = np.logspace(np.log10(512), np.log10(131072), 200)
for cr, col in ((10, GREY), (20, BLUE), (40, ORANGE), (75, RED)):
    ax.plot(ctx, eff_cr(ctx, cr), color=col, lw=2, label=f"명목 {cr}배(창·싱크 제외 압축 토큰 기준)")
    ax.axhline(cr, color=col, lw=0.6, ls=":")
ax.axvline(8192, color="#444", lw=0.8, ls="--")
ax.text(8700, 5.0, "8K 문맥", fontsize=8, color="#444")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("문맥 길이 (토큰)")
ax.set_ylabel("창 128 + 싱크 4를 센 실효 압축률")
ax.set_title("명목 20배는 8K 문맥에서 약 15배, 2K에서 약 9배 (부록 B.15 식)", fontsize=10)
ax.legend(fontsize=8, frameon=False, loc="lower right")
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_eff_cr.png", dpi=170)
plt.close(fig)

# ---- 2. kvtc16 - vanilla 점수 차
S3 = R["S3_table2"]["kvtc16_vs_vanilla"]
labels, d, lo0, hi0, lo8, hi8, has = [], [], [], [], [], [], []
for model, tasks in S3.items():
    for t, e in tasks.items():
        labels.append(f"{model.replace('Llama-3.1-8B','Llama 8B').replace('MN-Minitron-8B','Minitron 8B').replace('Mistral-NeMo-12B','NeMo 12B')} {t}")
        d.append(e["diff"])
        if e.get("se_diff_rho0.0") is not None:
            has.append(True)
            lo0.append(e["diff"] - 1.96 * e["se_diff_rho0.0"])
            hi0.append(e["diff"] + 1.96 * e["se_diff_rho0.0"])
            lo8.append(e["diff"] - 1.96 * e["se_diff_rho0.8"])
            hi8.append(e["diff"] + 1.96 * e["se_diff_rho0.8"])
        else:
            has.append(False)
            lo0.append(np.nan)
            hi0.append(np.nan)
            lo8.append(np.nan)
            hi8.append(np.nan)
y = np.arange(len(labels))[::-1]
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.axvspan(-1, 1, color="#eef3fa")
ax.axvline(0, color="#444", lw=0.8)
for yi, di, a0, b0, a8, b8, h in zip(y, d, lo0, hi0, lo8, hi8, has):
    if h:
        ax.plot([a0, b0], [yi, yi], color=GREY, lw=3, alpha=0.55, solid_capstyle="butt")
        ax.plot([a8, b8], [yi, yi], color=BLUE, lw=3, solid_capstyle="butt")
    ax.plot([di], [yi], "o", color=RED if not h else "#111", ms=5)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlabel("kvtc16x(CR 17-22) - vanilla (점수). 띠 = ±1 점")
ax.set_title("1점 이내 점추정(14/15) 대 95% 구간: 회색 = 비짝, 파랑 = 쌍 상관 0.8 가정\n(빨간 점 = QASPER, 표준오차 없음)", fontsize=9)
ax.set_xlim(-4.6, 4.6)
ax.grid(axis="x", color="#e5e3dc", lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "own_diff.png", dpi=170)
plt.close(fig)

# ---- 3. 보정: 표 8 + 표 10
rows8 = [
    (20, 32, 71.6), (20, 64, 68.6), (20, 256, 42.3), (40, 32, 72.1), (40, 64, 70.3), (40, 256, 42.4),
    (80, 32, 72.2), (80, 64, 70.0), (80, 256, 46.6), (160, 32, 72.6), (160, 64, 70.8), (160, 256, 51.0),
]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax = axs[0]
for cr, col in ((32, BLUE), (64, ORANGE), (256, RED)):
    xs = [r_[0] for r_ in rows8 if r_[1] == cr]
    ys = [r_[2] for r_ in rows8 if r_[1] == cr]
    ax.plot(xs, ys, "o-", color=col, label=f"kvtc {cr}x")
ax.set_xlabel("보정 토큰 수 (K)")
ax.set_ylabel("5개 과제 평균 (표 8, NeMo 12B)")
ax.set_title("평균 분산의 97%는 CR 군 사이(군 안 변화는 작음)", fontsize=9)
ax.legend(fontsize=8, frameon=False)
clean(ax)
ax = axs[1]
cal = R["S9_calibration_variance"]["calibration_std_over_harness_se"]
tasks = ["GSM8K", "MMLU", "LITM", "VT"]
x = np.arange(len(tasks))
w = 0.26
for i, (lvl, col) in enumerate((("kvtc16", BLUE), ("kvtc32", ORANGE), ("kvtc64", RED))):
    vals = [cal[lvl][t] for t in tasks]
    ax.bar(x + (i - 1) * w, vals, w, color=col, label=lvl.replace("kvtc", "kvtc ") + "x")
ax.axhline(1, color="#444", lw=0.8, ls="--")
ax.set_xticks(x)
ax.set_xticklabels(tasks)
ax.set_yscale("log")
ax.set_ylabel("보정 집합 5개의 표준편차 / 표 19 표준오차")
ax.set_title("LITM·VT에서 보정 변동이 보고된 오차의 수십 배 (표 10 대 표 19)", fontsize=9)
ax.legend(fontsize=8, frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_calib.png", dpi=170)
plt.close(fig)

# ---- 4. 지연
S6 = R["S6_latency_table5"]["BS8_8K"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax = axs[0]
names = ["재계산\n(TTFT)", "kvtc 복원\n(TTFT)", "kvtc 복원\n(합계)", "원본 전송\nPCIe5 55GB/s*", "원본 전송\nPCIe4 25GB/s*"]
vals = [3098, 380, 267, S6["raw_transfer_ms_pcie5_55GBs"], S6["raw_transfer_ms_pcie4_25GBs"]]
cols = [GREY, BLUE, BLUE, ORANGE, ORANGE]
ax.bar(names, vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 40, f"{v:.0f}", ha="center", fontsize=8)
ax.set_ylabel("ms (BS=8, 8K, NeMo 12B, KV 10 GiB)")
ax.set_title("논문은 재계산과만 비교 (* 우리가 가정한 전송 시간)", fontsize=9)
ax.tick_params(axis="x", labelsize=7)
clean(ax)
ax = axs[1]
rat = R["S7_lmcache_table22"]["ratios"]
ns = [int(k) for k in rat]
ax.plot(ns, [rat[str(n)]["ttft_kvtc_over_vanilla"] for n in ns], "o-", color=BLUE, label="TTFT")
ax.plot(ns, [rat[str(n)]["latency_kvtc_over_vanilla"] for n in ns], "s-", color=ORANGE, label="100토큰 응답 지연")
ax.axhline(1, color="#444", lw=0.8)
ax.axvline(11, color=RED, lw=0.8, ls="--")
ax.text(11.2, 0.9, "호스트 메모리 초과(재계산 시작)", fontsize=7, color=RED)
ax.set_yscale("log")
ax.set_yticks([0.04, 0.1, 0.2, 0.5, 1.0])
ax.set_yticklabels(["0.04", "0.1", "0.2", "0.5", "1"])
ax.minorticks_off()
ax.set_xlabel("동시 클라이언트 수")
ax.set_ylabel("kvtc 16x / vanilla (표 22)")
ax.set_title("용량이 모자라기 전에는 kvtc가 같거나 느리다", fontsize=9)
ax.legend(fontsize=8, frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_latency.png", dpi=170)
plt.close(fig)
print("wrote 4 figures to", FIG)
