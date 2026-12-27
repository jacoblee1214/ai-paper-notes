"""직접 그린 그래프 (report/figures/own_*.png). 입력은 *_points.json, checks_results.json이며 계산은 하지 않는다.
그림 1·2·3·4와 그림 8–19에서 읽은 값을 다시 그린 것이다(원문 그림을 넣은 것이 아님).
실행: python3 analysis/plot_figs.py   (matplotlib)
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
for cand in ("Noto Sans CJK KR", "Noto Sans CJK JP", "AppleSDGothicNeo", "Apple SD Gothic Neo", "AppleGothic"):
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["text.usetex"] = False
COL = {"SGD": "#555555", "Adam": "#D55E00", "Adafactor": "#CC79A7", "Lion": "#009E73", "Signum": "#E69F00"}
F1 = json.loads((HERE / "fig1_points.json").read_text())
CH = json.loads((HERE / "checks_results.json").read_text())

# 1. 그림 1을 읽은 값으로 다시 그린 학습률 곡선(네 크기), 읽은 점만 표시
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), constrained_layout=True)
for ax, pan in zip(axs, ["150m", "300m", "600m", "1.2b"]):
    for opt, pts in F1[pan]["curves"].items():
        ks = [p["k"] for p in pts if p["loss"] is not None and p["k"] >= -1.0]
        ls = [p["loss"] for p in pts if p["loss"] is not None and p["k"] >= -1.0]
        ax.plot(ks, ls, "o-", ms=3, color=COL[opt], label=opt, lw=1.4)
    lo = min(p["loss"] for o in F1[pan]["curves"] if o != "SGD" for p in F1[pan]["curves"][o] if p["loss"] is not None)
    ax.set_ylim(lo - 0.01, lo + 0.16)
    ax.set_title(pan)
    ax.set_xlabel("최적 학습률 대비 log10 배수 (격자 0.5 간격)")
axs[0].set_ylabel("최종 검증 손실 (그림 1에서 읽은 값)")
axs[0].legend(fontsize=8)
fig.savefig(OUT / "own_fig1_redraw.png", dpi=150)
plt.close(fig)

# 2. 최적 손실 격차(Adam - 최고)와 잡음 대리값 띠, 토큰 환산
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
sizes = ["150m", "300m", "600m", "1.2b"]
gaps = [CH["S3_gaps"][s]["adam_minus_best"] for s in sizes]
x = np.arange(4)
ax[0].bar(x, gaps, color="#D55E00", width=0.55, label="Adam - 네 옵티마이저 중 최고")
ax[0].axhspan(np.sqrt(2) * 0.001, np.sqrt(2) * 0.0045, color="#bbbbbb", alpha=0.5, label="짝 격차 잡음 √2σ, σ = 0.001–0.0045(대리값)")
for i, g in enumerate(gaps):
    ax[0].text(i, g + 0.0004, f"{g:.4f}", ha="center", fontsize=9)
ax[0].set_xticks(x, sizes)
ax[0].set_ylabel("최적 학습률에서 손실 격차")
ax[0].legend(fontsize=8, loc="upper left")
ax[0].set_ylim(0, 0.024)
ax[0].set_title("Adam이 최고보다 나쁜 정도(격자 최적, 시드 1개)")
tf = [CH["S5_gap_as_token_factor"][s]["token_factor_adam_vs_best"] for s in sizes]
ax[1].bar(x, [t - 1 for t in tf], color="#0072B2", width=0.55)
for i, t in enumerate(tf):
    ax[1].text(i, t - 1 + 0.004, f"×{t:.2f}", ha="center", fontsize=9)
ax[1].set_xticks(x, sizes)
ax[1].set_ylabel("같은 손실에 더 필요한 토큰 비 - 1")
ax[1].set_ylim(0, 0.22)
ax[1].set_title("토큰 환산(150m 25k→100k 단계 기울기 0.0717/배)")
fig.savefig(OUT / "own_gap.png", dpi=150)
plt.close(fig)

# 3. SGD 모멘텀 민감도: 관측과 유효 학습률 예측
S6 = CH["S6_sgd_momentum_vs_effective_lr"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
for a, key, ttl in zip(ax, ["150m_standard", "150m_noQKz"], ["150m 표준", "150m QK norm·z-loss 없음"]):
    bs = ["0.95", "0.9", "0.8"]
    obs = [S6[key][b]["observed"] for b in bs]
    pred = [S6[key][b]["predicted_from_lr_curve"] for b in bs]
    xx = np.arange(3)
    a.bar(xx - 0.18, pred, 0.35, color="#999999", label="그림 1·2의 SGD 학습률 곡선에서 예측(유효 학습률 (1-0.98)/(1-β)배)")
    a.bar(xx + 0.18, obs, 0.35, color=COL["SGD"], label="그림 4에서 읽은 값(학습률 1.0 고정)")
    a.set_xticks(xx, [f"β={b}" for b in bs])
    a.set_ylim(3.1, 3.42)
    a.set_title(ttl)
    a.set_ylabel("최종 검증 손실")
    for i in range(3):
        a.text(i + 0.18, obs[i] + 0.004, f"{obs[i]:.3f}" + ("+" if S6[key][bs[i]]["observed_clipped_at_axis_top"] else ""), ha="center", fontsize=8)
        a.text(i - 0.18, pred[i] + 0.004, f"{pred[i]:.3f}", ha="center", fontsize=8)
    a.axhline(S6[key]["0.95"]["observed"] - S6[key]["0.95"]["excess_over_base_obs"], color="k", ls=":", lw=1)
ax[0].legend(fontsize=7, loc="upper left")
fig.savefig(OUT / "own_sgd_momentum.png", dpi=150)
plt.close(fig)

# 4. Adalayer* 변형별 최적 손실 - Adam 최적 손실(같은 크기)
T = CH["S7_adalayer_table"]
rows = [(k, v) for k, v in T.items() if k.startswith("150m") and "minus_adam_best" in v and "SGD(beta1" not in k and "그림 17" not in k]
rows.sort(key=lambda kv: kv[1]["minus_adam_best"])
fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
yy = np.arange(len(rows))
ax.barh(yy, [v["minus_adam_best"] for _, v in rows], color="#0072B2")
ax.axvspan(0.0118, 0.0178, color="#bbbbbb", alpha=0.45, label="2절 네 옵티마이저의 Adam 대비 격차 범위(0.012–0.018)")
ax.set_yticks(yy, [k.replace("150m ", "") for k, _ in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("최적 손실 - 150m Adam 최적 손실(3.0742), 읽은 값")
for i, (_, v) in enumerate(rows):
    ax.text(v["minus_adam_best"] + 0.001, i, f"{v['minus_adam_best']:+.3f}", va="center", fontsize=8)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("150m: Adalayer*와 변형이 Adam에서 떨어진 정도 (그림 8–10, 13, 14, 17–19의 벡터 값)")
fig.savefig(OUT / "own_adalayer.png", dpi=150)
plt.close(fig)
print("wrote figures to", OUT)
