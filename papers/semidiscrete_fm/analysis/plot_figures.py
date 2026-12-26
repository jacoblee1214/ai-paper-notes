"""그래프 세 장 -> ../report/figures/own_*.png (결과 JSON만 읽음)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
T = json.load(open(os.path.join(HERE, "tables_results.json")))
D = json.load(open(os.path.join(HERE, "derivation_results.json")))
C1, C2, C3 = "#2563eb", "#dc2626", "#6b7280"

# 1. NFE가 늘수록 개선률이 줄어든다 + NFE 등가 배수
ifm = {"ImageNet-32 무조건부*": [67.70, 24.64, 12.03, 5.13], "ImageNet-32 조건부*": [31.78, 12.18, 6.95, 3.41]}
sd = {"ImageNet-32 무조건부*": [28.3, 13.5, 8.41, 4.19], "ImageNet-32 조건부*": [20.9, 9.61, 5.81, 2.69]}
t2 = T["S1_table2"]["rel_improvement_pct_eps0_vs_IFM"]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
xs = [0, 1, 2, 3]
for k, v in ifm.items():
    ax[0].plot(xs, [100 * (a - b) / a for a, b in zip(v, sd[k])], "o--", label=k, alpha=0.8)
for k, v in t2.items():
    ax[0].plot(xs, v, "o-", label=k.replace(" (PCA 500)", "").replace(" (full d)", "").replace(" unc", " 무조건부").replace(" cond", " 조건부"))
ax[0].set_xticks(xs); ax[0].set_xticklabels(["Euler 4", "Euler 8", "Euler 16", "Dopri5"], fontsize=8)
ax[0].set_ylabel("I-FM 대비 FID 감소율 (%)"); ax[0].set_title("SD-FM(ε=0) 개선은 NFE가 늘면 줄어든다", fontsize=10); ax[0].legend(fontsize=6); ax[0].text(0.02, 0.02, "* 그림에서 읽은 근사값", transform=ax[0].transAxes, fontsize=7, color=C3)
names, mult = [], []
for k, v in T["S3_nfe_equivalence"].items():
    names.append(k.replace(" (fig4, SD=readout)", "*").replace(" (fig7, SD=readout)", "*").replace(" (PCA 500)", "").replace(" (full d)", "").replace(" unc", " 무조건부").replace(" cond", " 조건부"))
    mult.append([r["multiplier"] for r in v["rows"]])
import numpy as np
w = 0.27
for j, n in enumerate((4, 8, 16)):
    ax[1].barh(np.arange(len(names)) + (j - 1) * w, [m[j] for m in mult], w, label=f"SD-FM Euler {n}")
ax[1].axvline(1, color=C3, lw=0.8); ax[1].axvline(2, color=C3, lw=0.8, ls=":")
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=6.5); ax[1].set_xlabel("같은 FID의 I-FM NFE / SD-FM NFE"); ax[1].legend(fontsize=7)
ax[1].set_title("NFE 등가 배수 (로그-로그 보간)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/own_nfe_gain.png", dpi=150); plt.close(fig)

# 2. 계산 시간 구성 (ImageNet-32, 읽기값 기반 추정)
c = T["S6_cost"]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
lo = [c["fm_training_hours_if_theta_is_node_amortized"][0], c["lookup_hours"][0]]
hi = [c["fm_training_hours_if_theta_is_node_amortized"][1], c["lookup_hours"][1]]
for i, (nm, vals) in enumerate((("범위 하한(Θ=1.1e-4 s)", lo), ("범위 상한(Θ=1.4e-4 s)", hi))):
    y = 1 - i
    ax.barh(y + 0.2, vals[0], 0.35, color=C1, label="FM 학습 (I-FM 전체)" if i == 0 else None)
    ax.barh(y - 0.2, 12, 0.35, color=C2, label="SD-OT 포텐셜 (논문: 12시간, 8×H100)" if i == 0 else None)
    ax.barh(y - 0.2, vals[0], 0.35, left=12, color=C1, alpha=0.6)
    ax.barh(y - 0.2, vals[1], 0.35, left=12 + vals[0], color="#f59e0b", label="쌍 조회(MIPS)" if i == 0 else None)
ax.set_yticks([1, 0]); ax.set_yticklabels(["하한", "상한"]); ax.set_xlabel("시간 (h), 가정: Θ는 노드 단위 쌍당 시간")
ax.set_title("ImageNet-32: I-FM 대비 SD-FM 총 시간 약 2.0-2.1배", fontsize=10); ax.set_xlim(0, 52); ax.legend(fontsize=7, loc="center right")
fig.tight_layout(); fig.savefig(f"{OUT}/own_cost.png", dpi=150); plt.close(fig)

# 3. δ_ε 의 ε→0 거동
rows = D["S5_delta_decay"]["rows"]
eps = [r["eps"] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
ax[0].plot(eps, [r["rho_weighted_mean_abs_delta"] for r in rows], "o-", color=C1, label=r"$E_{\rho_t}|\delta_\epsilon|$")
ax[0].plot(eps, [r["rho_weighted_mean_abs_(tv-x)/(1-t)"] for r in rows], "s-", color=C3, label=r"$E_{\rho_t}|(tv-x)/(1-t)|$")
ax[0].set_xscale("log"); ax[0].invert_xaxis(); ax[0].set_ylim(0, 2); ax[0].set_xlabel("ε"); ax[0].legend(fontsize=8); ax[0].set_title("ρ 가중 평균은 0으로 가지 않는다", fontsize=10)
ax[1].plot(eps, [r["rho_mass_where_abs_delta_gt_1"] for r in rows], "o-", color=C2, label="|δ|>1 인 곳의 ρ 질량")
ax[1].plot(eps, [r["max_abs_delta_on_grid"] / 100 for r in rows], "s-", color=C3, label="max|δ| / 100 (∝ 1/ε)")
ax[1].set_xscale("log"); ax[1].invert_xaxis(); ax[1].set_xlabel("ε"); ax[1].legend(fontsize=8); ax[1].set_title("질량은 ε로 줄고 높이는 1/ε로 큼", fontsize=10)
fig.suptitle("1차원 3점 토이(t=0.5): δ_ε 는 셀 경계 층에 몰린다", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/own_delta.png", dpi=150); plt.close(fig)
print("ok")
