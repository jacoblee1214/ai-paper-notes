"""직접 그린 그래프 4장 (report/figures/own_*.png). 입력은 *_results.json과 tables.json이며 계산은 하지 않는다.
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
COL = {"STP": "#0072B2", "NTK": "#E69F00", "muP": "#009E73", "MFP": "#CC79A7"}
T = json.loads((HERE / "tables.json").read_text())
TC = json.loads((HERE / "table_checks_results.json").read_text())
TOY = json.loads((HERE / "toy_checks_results.json").read_text())
SIZES = ["1.1B", "1.9B", "4B", "7B", "15.3B", "26.8B"]
sd = TC["noise_from_smoothness"]["Adam"]["pooled_sd"]

# 1. Adam: 매개변수화별 손실과 STP 기준 격차
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for p in COL:
    y = [T["e1"]["Adam"][p][s]["perlayer_full_optimal"] for s in SIZES]
    ax[0].plot(range(6), y, "o-", color=COL[p], label=p)
ax[0].set_xticks(range(6), SIZES)
ax[0].set_ylabel("eval loss (Adam, 층별 완전 정렬 + 최적 상수)")
ax[0].set_title("표 E1 값 그대로")
ax[0].legend()
base = [T["e1"]["Adam"]["STP"][s]["perlayer_full_optimal"] for s in SIZES]
for p in ("NTK", "muP", "MFP"):
    y = [T["e1"]["Adam"][p][s]["perlayer_full_optimal"] - b for s, b in zip(SIZES, base)]
    ax[1].plot(range(6), y, "o-", color=COL[p], label=f"{p} - STP")
ax[1].axhspan(-2 * sd, 2 * sd, color="0.85", label=f"±2 SD (곡선 적합 잔차 {sd:.4f})")
ax[1].axhline(0, color="0.4", lw=0.8)
ax[1].set_xticks(range(6), SIZES)
ax[1].set_ylabel("STP 대비 손실 차이")
ax[1].set_title("STP와의 격차, 회색은 잡음 척도")
ax[1].legend(fontsize=8)
fig.savefig(OUT / "own_gap.png", dpi=150)
plt.close(fig)

# 2. 한 스텝 토이: 폭 기울기
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
rows = [r for r in TOY["one_step_slopes"] if r["optimizer"] == "adam"]
w = 0.18
for k, (key, ttl) in enumerate((("slope_dzL", "특징 변화 Δz_L의 폭 기울기"), ("slope_dlogit", "logit 변화의 폭 기울기"))):
    for j, p in enumerate(COL):
        for m, al in enumerate(("full", "none")):
            r = next(x for x in rows if x["parameterization"].replace("standard", "STP").replace("ntk", "NTK").replace("mup", "muP").replace("meanfield", "MFP") == p and x["alignment"] == al)
            ax[k].bar(j + (m - 0.5) * 0.36, r[key], width=0.34, color=COL[p], alpha=1.0 if al == "full" else 0.45,
                      hatch="" if al == "full" else "//", edgecolor="k", lw=0.5)
    ax[k].set_xticks(range(4), list(COL))
    ax[k].axhline(0, color="0.4", lw=0.8)
    ax[k].set_title(ttl)
    ax[k].set_ylabel("log2 크기 대 log2 폭 기울기")
fig.suptitle("Adam, 배치 1, 첫 스텝. 진한 막대 = 완전 정렬 학습률, 빗금 = 무정렬 학습률", fontsize=10)
for a in ax:
    a.set_ylim(-0.05, 1.05)
fig.savefig(OUT / "own_onestep.png", dpi=150)
plt.close(fig)

# 3. atan2: 기울기 크기에 따른 갱신 크기
d = TOY["atan2"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
sc = [-np.log10(r["scale"]) for r in d["scale_invariance_10step"]]
ax[0].set_yscale("log")
from matplotlib.ticker import FuncFormatter
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: "1e%d" % round(np.log10(v))))
ax[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax[0].plot(sc, [r["rms_adam_eps1e9"] for r in d["scale_invariance_10step"]], "o-", color="#D55E00", label="Adam (ε = 1e-9)")
ax[0].plot(sc, [r["rms_adam_eps0"] for r in d["scale_invariance_10step"]], "s--", color="0.4", label="Adam (ε = 0)")
ax[0].plot(sc, [r["rms_atan2"] for r in d["scale_invariance_10step"]], "^-", color="#0072B2", label="Adam-atan2 (a = b = 1)")
ax[0].set_xlabel("기울기 수열 크기 = 10^(-x)  (같은 10스텝 수열에 곱함)")
ax[0].set_ylabel("갱신 RMS")
ax[0].set_title("크기 불변성")
ax[0].legend(fontsize=8)
mus = list(d["steady_state_ratio"])
ax[1].bar(range(len(mus)), [d["steady_state_ratio"][m]["rms_ratio_atan2_over_adam"] for m in mus], color="#0072B2")
ax[1].axhline(1, color="0.4", lw=0.8)
ax[1].axhline(np.pi / 4, color="#D55E00", lw=0.8, ls="--")
ax[1].text(-0.4, np.pi / 4 - 0.03, "첫 스텝 비 π/4 = 0.785", color="#D55E00", fontsize=8, ha="left")
ax[1].set_xticks(range(len(mus)), [m.replace("mean_signal=", "기울기 평균 ") + " (표준편차 1)" for m in mus], fontsize=8)
ax[1].set_ylim(0.6, 1.05)
ax[1].set_ylabel("atan2 갱신 RMS / Adam(ε=0) 갱신 RMS")
ax[1].set_title("200스텝 평형 근처에서 유효 학습률 비")
fig.savefig(OUT / "own_atan2.png", dpi=150)
plt.close(fig)

# 4. 표 C3 동치류 검산: 관측 대 예측
fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
mk = {"SGD": "o", "Adam": "s", "Adam+PS": "^", "Adafactor": "D"}
for r in TC["c3_equivalence"]:
    ax.scatter(r["predicted_log2"], r["observed_log2"], marker=mk[r["optimizer"]], color=COL["STP"] if r["pair"].startswith("STP") else COL["muP"], s=45, edgecolor="k", lw=0.5)
lim = [-13, 6]
ax.plot(lim, lim, color="0.5", lw=0.8)
ax.fill_between(lim, [x - 1 for x in lim], [x + 1 for x in lim], color="0.9")
ax.set_xlabel("동치류가 예측하는 log2 비 이동")
ax.set_ylabel("표 C3에서 관측한 log2 비 이동")
ax.set_title("관측 대 예측 (파랑 STP→NTK, 초록 muP→MFP)")
ax.text(0.02, 0.02, "모양: ○SGD □Adam △Adam+PS ◇Adafactor, 회색 띠 = ±1", transform=ax.transAxes, fontsize=8)
fig.savefig(OUT / "own_c3.png", dpi=150)
plt.close(fig)
print("ok")
