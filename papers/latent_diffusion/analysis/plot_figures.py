"""우리가 계산한 값으로 그린 그래프 두 장. 논문 그림은 쓰지 않는다."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as M  # noqa: E402

plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
R = json.loads((HERE / "run_checks_results.json").read_text())

# 1. 축소율 f별 U-Net 순전파 GMACs(표 13 설정)와 NFE 50 표집 총비용(복호기 포함)
rows = R["E1_table13_unet"]
fs = [r["f"] for r in rows]
unet = [r["unet_gmacs"] for r in rows]
dec = {d["f"]: d["decoder_gmacs"] for d in R["E2_decoder_and_sampling"]}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(fs, unet, "o-", color="#4c78a8", label="U-Net 1회 순전파")
tot = [50 * u + dec.get(f, 0) for f, u in zip(fs, unet)]
ax.plot(fs, tot, "s--", color="#e45756", label="NFE 50 표집 총합(복호기 포함)")
for r in rows:
    ax.annotate(f"{r['latent'][0]}x{r['latent'][1]}x{r['latent'][2]}\n{r['element_ratio']:.0f}배", (r["f"], r["unet_gmacs"]),
                textcoords="offset points", xytext=(-36 if r["f"] == 32 else 4, -26), fontsize=7)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(fs); ax.set_xticklabels(fs)
ax.set_xlabel("축소율 f (표 13 설정, 256x256 이미지)"); ax.set_ylabel("GMACs (표본 1개)")
ax.set_title("U-Net 계산량은 f가 클수록 급감하고 복호기가 바닥을 만든다", fontsize=9)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "own_unet_gmacs_vs_f.png", dpi=150); plt.close(fig)

# 2. 잠재 표준편차가 유효 SNR과 최적 ε 예측 오차에 주는 영향(Stable Diffusion v1 잡음 일정)
ab = M.alphas_cumprod(M.linear_betas(1000, 0.00085, 0.012))
t = np.arange(1000)
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
for s, col, lab in ((1.0, "#4c78a8", "표준편차 1(배율 적용 후)"), (1 / 0.18215, "#e45756", "표준편차 5.49(배율 없음)")):
    axs[0].semilogy(t, M.snr_eff(ab, s), color=col, label=lab)
    axs[1].plot(t, M.eps_mmse(ab, s), color=col, label=lab)
axs[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axs[0].axhline(1, color="gray", lw=0.8, ls=":")
axs[0].set_xlabel("시각 t"); axs[0].set_ylabel("유효 SNR = s²·ᾱ / (1-ᾱ)"); axs[0].legend(fontsize=8)
axs[1].set_xlabel("시각 t"); axs[1].set_ylabel("최적 ε 예측의 MSE (가우시안 잠재)")
axs[0].set_title("SNR이 1 아래로 내려가는 시각: 354 대 816", fontsize=9)
axs[1].set_title("같은 네트워크 용량에서 손실 지형이 달라진다", fontsize=9)
for a in axs: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "own_snr_latent_scale.png", dpi=150); plt.close(fig)
print("saved figures")
