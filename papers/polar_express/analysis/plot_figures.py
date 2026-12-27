"""results.json과 minimal_impl로 우리가 직접 그리는 그래프 세 장(논문 그림은 쓰지 않는다)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import torch
from matplotlib.ticker import FuncFormatter

from minimal_impl import F64, JORDAN, NS5, PAPER, YOU, scalar_map

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
R = json.loads((HERE / "results.json").read_text())

for fam in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False)
        plt.rcParams["font.family"] = fam
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
LOGFMT = FuncFormatter(lambda v, _: "1e%d" % round(math.log10(v)) if v > 0 else "0")

# 1. 합성 행렬(sigma_min=1e-6) 반복별 스펙트럴 오차
c = R["E5_error_curves"]["synthetic_spec_norm"]
fig, ax = plt.subplots(figsize=(7, 4))
for name, v in c.items():
    v = v[:26]  # 30단계 목록의 마지막 다항식(안전 계수 없음)이 만드는 끝점 효과를 피한다
    ax.semilogy(range(1, len(v) + 1), v, label=name, lw=1.8, ls="--" if name.startswith("PE l=1e-08") or name.startswith("PE l=0.0001") else "-")
ax.set_xlabel("반복 횟수"); ax.set_ylabel("스펙트럴 오차 || polar(M) - X_T ||2")
ax.set_title("합성 행렬 256x256, σ 범위 [1e-6, 1] (직접 계산, float64)")
ax.yaxis.set_major_formatter(LOGFMT); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "own_error_vs_iter.png", dpi=140); plt.close(fig)

# 2. 5단계 뒤 특이값 사상
x = torch.logspace(-5, 0, 4000, dtype=F64)
fig, ax = plt.subplots(figsize=(7, 4))
for name, co, T in [("Polar Express (Impl. 1, T=5)", PAPER, 5), ("Polar Express (Impl. 1, T=6)", PAPER, 6), ("Jordan T=5", JORDAN, 5), ("You T=6", YOU, 6), ("Newton-Schulz5 T=5", NS5, 5)]:
    ax.semilogx(x, scalar_map(co, x, T), label=name, lw=1.8)
ax.axhline(1, color="k", lw=.6); ax.axvline(1e-3, color="gray", ls=":", lw=1)
ax.set_xlabel("입력 특이값 σ"); ax.xaxis.set_major_formatter(LOGFMT); ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: "")); ax.set_ylabel("출력 특이값")
ax.set_title("반복 후 특이값 사상 (직접 계산)"); ax.set_ylim(0, 1.5); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "own_sigma_map.png", dpi=140); plt.close(fig)

# 3. bfloat16 대 float64: 256x128 가우스 행렬의 6단계 오차
b = R["E10_bfloat16"]["gauss_256x128"]["variants"]
names = list(b)
fig, ax = plt.subplots(figsize=(7, 4))
w = 0.38
xs = range(len(names))
ax.bar([i - w / 2 for i in xs], [b[n]["err_f64_vs_exact"] for n in names], w, label="float64")
ax.bar([i + w / 2 for i in xs], [b[n]["err_bf16_vs_exact"] for n in names], w, label="bfloat16")
ax.set_yscale("log"); ax.yaxis.set_major_formatter(LOGFMT); ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "")); ax.set_xticks(list(xs)); SHORT = {"PE Impl1": "PE\nImpl1", "PE raw (no safety/cushion, no 1.01)": "PE\n순수 최적", "PE cushion only (no safety, no 1.01)": "PE\n쿠션만",
         "PE safety only (no cushion; 1.01 norm.)": "PE\n안전 계수만", "PE raw coeffs + 1.01 norm. only": "PE 순수\n+1.01 정규화", "NS5": "NS5", "Jordan": "Jordan", "You(6)": "You(6)"}
ax.set_xticklabels([SHORT.get(n, n) for n in names], fontsize=7)
ax.set_ylabel("6단계 스펙트럴 오차"); ax.set_title("가우스 256x128, 정밀도별 오차 (직접 계산)")
ax.legend(); ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(FIG / "own_bf16.png", dpi=140); plt.close(fig)
