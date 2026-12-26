"""우리가 그린 차트 하나(3칸). 결과: ../figures/pd_toy_closed_forms.png
 (a) 정확한 가우스 교사로 N스텝 DDIM이 만드는 출력 분산 / 데이터 분산 (닫힌 식, 표본 없음)
 (b) 매개화별 x 예측 오차 증폭 (eps: sigma/alpha, v: sigma, x: 1) 대 log-SNR
 (c) 손실 가중 w(λ)와 코사인 일정의 밀도를 곱한 유효 가중 (로그 축)
입력: minimal_impl.py (결과 json은 쓰지 않고 바로 계산한다)."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch
from matplotlib.ticker import FuncFormatter

import minimal_impl as M

for name in ("Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

Ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 8192]
for s2, c in [(0.04, "#4c78a8"), (0.25, "#f58518"), (1.0, "#54a24b")]:
    r = [float(M.gauss_output_variance(N, s2) / s2) for N in Ns]
    ax[0].plot(Ns, r, "o-", color=c, ms=3, label=f"데이터 분산 s²={s2}")
ax[0].axhline(1.0, color="gray", lw=0.8, ls="--")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("DDIM 스텝 수 N (정확한 교사)")
ax[0].set_ylabel("출력 분산 / 데이터 분산")
ax[0].set_title("(a) 정확한 교사의 N스텝 DDIM은 분산이 모자란다\n1스텝은 평균 하나로 붕괴 (가우스, 닫힌 식)", fontsize=9)
ax[0].legend(fontsize=7)

lam = torch.linspace(-20, 20, 401)
a, s = M.alpha_sigma(lam)
ax[1].semilogy(lam, s / a, color="#e45756", label="ε 예측 → x 예측: σ/α")
ax[1].semilogy(lam, s, color="#4c78a8", label="v 예측 → x 예측: σ")
ax[1].semilogy(lam, torch.ones_like(lam), color="#54a24b", ls="--", label="x 예측 → x 예측: 1")
ax[1].set_xlabel("log-SNR λ (왼쪽이 잡음, t=1)")
ax[1].set_ylabel("신경망 출력 오차가 x 예측 오차가 되는 배율")
ax[1].set_title("(b) 매개화별 x 예측 오차 증폭: ε는 λ=-20에서 2.2×10⁴", fontsize=9)
ax[1].legend(fontsize=7)

lam = torch.linspace(-12, 12, 481)
for wt, c, lab in [("snr", "#e45756", "SNR (ε-MSE)"), ("snr_trunc", "#4c78a8", "절단 SNR"), ("v_mse", "#54a24b", "SNR+1 (v-MSE)")]:
    ax[2].semilogy(lam, M.effective_weight(wt, lam), color=c, label=lab)
ax[2].set_xlabel("log-SNR λ")
ax[2].set_ylabel("w(λ)·p(λ)  (코사인 일정, t~U[0,1])")
ax[2].set_title("(c) x-오차에 대한 유효 가중: SNR 가중은 저 SNR에서 e^(3λ/2)로 사라짐", fontsize=9)
ax[2].legend(fontsize=7)
for a_ in (ax[1], ax[2]):
    a_.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(math.log10(v)))}"))
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "pd_toy_closed_forms.png", dpi=130)
print("saved", out / "pd_toy_closed_forms.png")
