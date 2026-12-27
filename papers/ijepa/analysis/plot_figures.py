"""우리가 계산한 값으로 그래프 두 장을 그린다(논문 그림, 이미지 예시 없음). 실행: python3 plot_figures.py (run_checks.py 뒤)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
res = json.loads((HERE / "results.json").read_text())["A_masks"]

# 그림 1: 마스크 커버리지 지도(패치를 덮은 블록 수의 이미지 평균; 문맥은 최대 1, 타깃은 최대 4) (16x16 격자, 이미지 400장, 고정 시드 표본)
cov = res["coverage16"]
panels = [("context block (code behaviour)", cov["enc"]),
          ("target blocks (code behaviour)", cov["pred_code"]),
          ("target blocks (positions incl. last row)", cov["pred_inclusive"])]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5))
vmax = max(np.max(p[1]) for p in panels)
for a, (title, m) in zip(ax, panels):
    im = a.imshow(np.array(m), cmap="viridis", vmin=0, vmax=vmax)
    a.set_title(title, fontsize=8)
    a.set_xticks([0, 5, 10, 15]); a.set_yticks([0, 5, 10, 15])
    a.axhline(14.5, color="white", lw=0.8, ls="--"); a.axvline(14.5, color="white", lw=0.8, ls="--")
fig.colorbar(im, ax=ax, shrink=0.8, label="blocks per image")
fig.suptitle("16x16 patch grid (ViT-H/14, 224 px), 400 sampled images. Code behaviour: last row/column never covered; context block always at top-left", fontsize=8, y=1.02)
fig.savefig(FIG / "own_mask_coverage.png", dpi=150, bbox_inches="tight")

# 그림 2: 문맥 비율 대 배치 크기 (자르기 전 평균과 배치 최솟값으로 자른 뒤)
fig, ax = plt.subplots(figsize=(4.8, 3.3))
Bs = [4, 32, 128]
for grid, c in ((14, "#4c78a8"), (16, "#e45756")):
    ax.plot(Bs, [res[f"grid{grid}"][f"B{B}"]["ctx_ratio_truncated"] for B in Bs], "o-", c=c, label=f"{grid}x{grid}: after truncation")
    ax.plot(Bs, [res[f"grid{grid}"][f"B{B}"]["ctx_ratio_raw_mean"] for B in Bs], "s--", c=c, alpha=0.6, label=f"{grid}x{grid}: per-image mean")
ax.axhline(0.25, color="k", lw=1, ls=":")
ax.text(4.3, 0.255, "paper Table 6 'Avg. Ratio' 0.25", fontsize=7)
ax.set_xscale("log", base=2); ax.set_xticks(Bs); ax.set_xticklabels(Bs)
ax.set_xlabel("batch size per device"); ax.set_ylabel("context patches / all patches")
ax.set_ylim(0.15, 0.5); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "own_context_ratio_vs_batch.png", dpi=150)
print("ok")
