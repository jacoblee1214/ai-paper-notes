"""theory_results.json에서 우리가 그리는 차트 (논문 그림은 쓰지 않음) -> ../figures/vd_checks.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).parent
r = json.loads((here / "theory_results.json").read_text())

import matplotlib.font_manager as fm
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

# (a) 전체 3D 대 분해 attention 점수 쌍 수의 비
import numpy as np
HW = np.array([16, 64, 256, 1024, 4096, 16384])
for F_ in (9, 16, 32):
    ax[0].plot(HW, F_ * HW / (F_ + HW), marker="o", label=f"F={F_}")
pts = [(c["HW"], c["ratio_pairs"]) for c in r["cost"]]
ax[0].scatter([p[0] for p in pts], [p[1] for p in pts], c="k", marker="x", zorder=5, label="논문 설정(부록 A)")
ax[0].set_xscale("log")
ax[0].set_xlabel("프레임당 토큰 수 HW")
ax[0].set_ylabel("전체 3D 쌍 수 / 분해 쌍 수")
ax[0].set_title("(a) F·HW/(F+HW): 항상 min(F, HW) 미만")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

# (b) 식 7과 정확한 보정의 연산자 오차 (가우스 닫힌 식)
for blk in r["recon_guidance_operator"]:
    ts = [x["t"] for x in blk["rows"]]
    ax[1].plot(ts, [x["op_rel_err"] for x in blk["rows"]], marker="o", label=f"사전 공분산 배율 {blk['prior_scale']}")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("t (작을수록 잡음 적음)")
ax[1].set_ylabel("‖K_정확 - K_식7‖ / ‖K_정확‖")
ax[1].set_title("(b) 식 7(wr=1)의 근사 오차")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")

# (c) 최소제곱 wr*
for blk in r["recon_guidance_operator"]:
    ts = [x["t"] for x in blk["rows"]]
    ax[2].plot(ts, [x["ls_scalar_wr"] for x in blk["rows"]], marker="o", label=f"배율 {blk['prior_scale']}")
ax[2].axhline(1, color="gray", ls="--", lw=1)
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xlabel("t")
ax[2].set_ylabel("정확한 보정에 가장 가까운 스칼라 wr")
ax[2].set_title("(c) 가우스 모형에서 wr* >= 1, 잡음이 클수록 커짐")
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3, which="both")

from matplotlib.ticker import FuncFormatter
fmt = FuncFormatter(lambda v, _: f"{v:g}")
for a_ in ax:
    a_.xaxis.set_major_formatter(fmt)
    a_.yaxis.set_major_formatter(fmt)
    a_.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    a_.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
fig.tight_layout()
out = here.parent / "figures" / "vd_checks.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print("wrote", out)
