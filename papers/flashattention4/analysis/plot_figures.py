"""우리가 그린 그래프 두 장. results.json 을 읽는다. 실행: python3 plot_figures.py"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import minimal_impl as mi

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
for name in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic", "AppleGothic"):
    try:
        matplotlib.font_manager.findfont(name, fallback_to_default=False)
        plt.rcParams["font.family"] = name
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 1. roofline: 타일 M=256, N=128에서 머리 차원별 사이클(순전파)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
for ax, (name, hw) in zip(axes, [("H100", mi.H100), ("B200", mi.B200), ("B300", mi.B300)]):
    ds = [64, 128, 192]
    mma = [mi.roofline_forward(256, 128, d, hw)["mma"] for d in ds]
    exp = [mi.roofline_forward(256, 128, d, hw)["exp"] for d in ds]
    smem = [mi.roofline_forward(256, 128, d, hw)["smem"] if name != "H100" else np.nan for d in ds]
    x = np.arange(3)
    ax.bar(x - 0.27, mma, 0.27, label="텐서 코어(MMA)", color="#4c78a8")
    ax.bar(x, exp, 0.27, label="지수(MUFU)", color="#e45756")
    ax.bar(x + 0.27, smem, 0.27, label="공유 메모리", color="#9d9d9d")
    ax.set_xticks(x, [f"d={d}" for d in ds])
    ax.set_title(name + (" (SMEM 모형 없음)" if name == "H100" else ""), fontsize=10)
    ax.set_ylabel("타일당 사이클" if name == "H100" else "")
axes[0].legend(fontsize=8)
fig.suptitle("순전파 타일(256x128) 자원별 사이클: 논문 식 (1)-(3)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "own_roofline_forward.png", dpi=140)

# 2. exp2 다항식 상대 오차 (격자 2^18점)
x = np.arange(0, 1 << 18, dtype=np.float64) / (1 << 18)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for deg in range(1, 6):
    y = mi.exp2_poly(x.astype(np.float32), deg).astype(np.float64)
    ax.semilogy(x, np.maximum(np.abs(y / np.exp2(x) - 1), 1e-9), lw=0.8, label=f"차수 {deg}")
ax.axhline(2.0 ** -8, color="k", ls="--", lw=0.8)
ax.text(0.02, 2.0 ** -8 * 1.25, "bf16 반올림 오차 2^-8", fontsize=8)
ax.axhline(2.0 ** -11, color="gray", ls=":", lw=0.8)
ax.text(0.02, 2.0 ** -11 * 1.25, "fp16 반올림 오차 2^-11", fontsize=8)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))
ax.set_xlabel("소수부 x_frac"); ax.set_ylabel("상대 오차 |poly/2^x - 1|")
ax.set_title("다항식 exp2의 소수부 오차(float32 평가, 공식 코드 계수)", fontsize=10)
ax.legend(fontsize=8, ncol=2); fig.tight_layout()
fig.savefig(FIG / "own_exp2_poly_error.png", dpi=140)
print("ok")
