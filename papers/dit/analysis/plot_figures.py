"""우리가 계산한 값으로 그린 그래프 두 장. 논문 그림은 쓰지 않는다."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as M  # noqa: E402

plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
R = json.loads((HERE / "run_checks_results.json").read_text())

# 1. 표 4: log10 Gflops 대 FID-50K
g = np.array([v[0] for v in M.TABLE4.values()]); f = np.array([v[2] for v in M.TABLE4.values()])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
colors = {"S": "#4c78a8", "B": "#f58518", "L": "#54a24b", "XL": "#b279a2"}
for name, (gg, pm, fid) in M.TABLE4.items():
    s = name.split("/")[0]
    ax.scatter(gg, fid, color=colors[s], s=36, zorder=3)
    ax.annotate(name, (gg, fid), textcoords="offset points", xytext=(6, -11) if name == "S/2" else (4, 4), fontsize=8)
b1, b0 = np.polyfit(np.log10(g), f, 1)
xs = np.logspace(np.log10(g.min()), np.log10(g.max()), 50)
ax.plot(xs, b0 + b1 * np.log10(xs), color="gray", lw=1, ls="--", zorder=2)
ax.set_xscale("log"); ax.set_xlabel("순전파 Gflops (표 4)"); ax.set_ylabel("FID-50K, 400K 스텝 (표 4)")
r = R["E4_correlation"]["pearson_log10gflops_fid"]; lo, hi = R["E4_correlation"]["fisher95_ci_log10gflops"]
ax.set_title(f"표 4 12개 모델: r(log10 Gflops, FID) = {r:.2f}, 95% 구간 [{lo:.2f}, {hi:.2f}]", fontsize=9)
ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(OUT / "own_gflops_fid.png", dpi=150); plt.close(fig)

# 2. 초기화 시점 깊이별 활성 RMS
e6 = R["E6_activation_rms_d256_N12_T64"]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
for key, lab, col in (("adaln_zero", "adaLN-Zero (게이트 0)", "#4c78a8"), ("adaln", "adaLN (변조 무작위)", "#e45756")):
    ax.plot(range(len(e6[key]["rms_by_depth"])), e6[key]["rms_by_depth"], marker="o", ms=3, label=lab, color=col)
ax.set_xlabel("통과한 DiT 블록 수"); ax.set_ylabel("토큰 활성 RMS")
ax.set_title("초기화 시점 활성 크기 (d=256, 12블록, 토큰 64개)", fontsize=9)
ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "own_init_rms.png", dpi=150); plt.close(fig)
