"""CSFM 분석 그래프 네 장(report/figures/own_*.png). 인쇄된 표 값과 derivation_results.json·recompute_results.json만 읽는다.
실행: python3 -I analysis/plot_figures.py"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8984", "#b23a48"
rec = json.loads((HERE / "recompute_results.json").read_text())

# 1. 내재 분산 프로파일과 이상화된 균형 σ*
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
t = np.linspace(0.001, 0.999, 600)
s = 0.3
for sig, c in ((1.0, BLUE), (0.5, ORANGE), (0.1, RED)):
    ax[0].plot(t, sig**2 * s**2 / ((1 - t) ** 2 * sig**2 + t**2 * s**2), color=c, label=f"σ={sig}  (평균 {math.pi/2*sig*s:.3f})")
ax[0].set_xlabel("보간 시간 t"); ax[0].set_ylabel("Var(Δ | X_t, C), 한 차원")
ax[0].set_title("가우시안 쌍(s=0.3): 조건부 내재 분산\n평균 이동 μ에는 불변, σ에만 비례")
ax[0].legend(frameon=False, fontsize=9)
ss = np.linspace(0.05, 3.0, 100)
lam = 5.0
b = math.pi * ss / (2 * lam)
ax[1].plot(ss, (-b + np.sqrt(b * b + 4)) / 2, color=BLUE)
ax[1].axhline(1.0, color=GREY, lw=0.8, ls=":")
ax[1].set_xlabel("X1|c의 한 차원 표준편차 s"); ax[1].set_ylabel("균형 σ*")
ax[1].set_title("λ_VarReg=5일 때 이상화된 균형 σ*\n(속도망 완벽·t 균등 가정, 유도는 03 §3)")
ax[1].set_ylim(0.4, 1.05)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "own_intrinsic.png", dpi=150); plt.close(fig)

# 2. 붕괴: 속도장 기울기와 야코비안
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
t = np.linspace(0.005, 1, 600)
for sig, c in ((1.0, BLUE), (0.1, ORANGE), (0.01, RED)):
    k = (t * s**2 - (1 - t) * sig**2) / ((1 - t) ** 2 * sig**2 + t**2 * s**2)
    ax[0].plot(t, k, color=c, label=f"σ={sig}")
ax[0].plot(t, 1 / t, color=GREY, ls=":", label="1/t")
ax[0].set_ylim(-3, 25); ax[0].set_xlabel("t"); ax[0].set_ylabel("∂u_t/∂x = k(t)")
ax[0].set_title("σ가 작아지면 t→0에서 속도장 기울기가 1/t로 커짐"); ax[0].legend(frameon=False, fontsize=9)
sigs = np.array([1, 0.5, 0.1, 0.01, 0.001])
ax[1].bar([str(x) for x in sigs], s / sigs, color=BLUE)
ax[1].set_yscale("log"); ax[1].set_xlabel("원천 표준편차 σ"); ax[1].set_ylabel("흐름 지도 야코비안 s/σ (t=1)")
ax[1].set_title("점질량으로 수렴할수록 흐름 지도가 폭발 (s=0.3)")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "own_collapse.png", dpi=150); plt.close(fig)

# 3. 표 1 FID와 가정한 노이즈 띠
labels = ["FM", "FM†\n(파라미터↑)", "KL\n(정렬 없음)", "VarReg\n(정렬 없음)", "MSE+\nVarReg", "CosSim+\nVarReg\n(CSFM)"]
vals = [3.036, 2.925, 2.904, 2.765, 2.942, 2.453]
colors = [GREY, GREY, ORANGE, ORANGE, ORANGE, BLUE]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
ax.bar(range(6), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
band = 2 * 0.06 * math.sqrt(2)
ax.axhspan(3.036 - band, 3.036 + band, color=GREY, alpha=0.18, lw=0)
ax.text(5.45, 3.036 + band + 0.01, f"FM 기준 ±{band:.2f}\n(가정: 시드 SD 0.06, 2·√2·SD)", ha="right", va="bottom", fontsize=8, color="#55544f")
ax.set_ylim(2.0, 3.45); ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("FID (낮을수록 좋음)"); ax.set_title("표 1, UnifiedNextDiT 100K 스텝: 구성 요소별 FID (시드 1개)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "own_table1_fid.png", dpi=150); plt.close(fig)

# 4. GenEval 범주별 차이와 프롬프트 수준 95% 구간
cats = list(rec["T2_geneval"]["cat"].keys())
d = [rec["T2_geneval"]["cat"][c]["diff"] for c in cats]
se = [rec["T2_geneval"]["cat"][c]["diff"] / rec["T2_geneval"]["cat"][c]["z_unpaired_prompt_level"] if rec["T2_geneval"]["cat"][c]["z_unpaired_prompt_level"] != 0 else 0 for c in cats]
cats += ["총점"]
d += [rec["T2_geneval"]["overall"]["diff"]]
se += [rec["T2_geneval"]["overall"]["se_unpaired_prompt_level"]]
fig, ax = plt.subplots(figsize=(8.6, 4.0))
y = np.arange(len(cats))[::-1]
ax.errorbar(d, y, xerr=[1.96 * x for x in se], fmt="o", color=BLUE, capsize=3)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks(y); ax.set_yticklabels(cats)
ax.set_xlabel("CSFM - FM (GenEval 점수), 막대는 프롬프트 수준 비짝 95% 구간")
ax.set_title("표 9, 1.3B: 범주별 차이는 모두 0을 포함 (범주별 프롬프트 수는 외부 지식)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "own_geneval.png", dpi=150); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
