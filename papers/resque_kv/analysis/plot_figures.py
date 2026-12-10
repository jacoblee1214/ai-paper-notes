"""재계산 결과로 그래프 네 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것).

  own_margin.png : 27개 셀에서 ReSQue 가 최고 기준선을 앞선 폭과 ±1.96 SE(비짝) 띠
  own_kl_acc.png : 표 6의 KL 대 MLVU 정확도(백본별 6개 질의) 와 스피어만, ReSQue 를 뺀 5개 상관
  own_family.png : 표 7·8의 적합한 매개화 안에서 KL 대 정확도, 지연
  own_cost.png   : 예산별 KV 캐시 크기(식으로 센 값)와 라운드 지연(표 4)

먼저 python3 -I analysis/resque_recompute.py 로 resque_recompute_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "resque_recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.6)
    ax.set_axisbelow(True)


# 1. 간격
cells = R["significance_vs_best_baseline"]["셀"]
fig, ax = plt.subplots(figsize=(10, 4.4))
colors = {"MLVU": BLUE, "Video-MME": ORANGE, "LongVideoBench": GREEN}
for i, c in enumerate(cells):
    se = c["se_unpaired_pt"]
    ax.errorbar(i, c["margin"], yerr=1.96 * se, fmt="o", color=colors[c["bench"]], ecolor=colors[c["bench"]], alpha=0.85, capsize=2, ms=5)
ax.axhline(0, color="#333", lw=0.8)
for k in (9, 18):
    ax.axvline(k - 0.5, color="#bbb", lw=0.7, ls="--")
for k, name in enumerate(["Qwen2.5-VL", "Qwen3-VL", "LLaVA-OV"]):
    ax.text(k * 9 + 4, 1.01, name, ha="center", fontsize=10, transform=ax.get_xaxis_transform())
ax.set_xticks(range(27))
ax.set_xticklabels([f"{c['budget']}\n{c['bench'][:3]}" for c in cells], fontsize=6.5)
ax.set_ylabel("ReSQue - 최고 기준선 (정확도 pt)")
ax.set_ylim(-9.5, 9.5)
ax.set_title("")
handles = [plt.Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in colors.items()]
ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=False, ncol=3)
fig.suptitle("셀마다 앞선 폭은 대부분 0-2점이고, 비짝 95% 구간이 0을 덮습니다 (문항 단위 결과가 없어 짝 정보는 반영 못 함)", fontsize=10, y=0.995)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_margin.png", dpi=170)
plt.close(fig)

# 2. KL 대 정확도
T6 = {
    "Qwen2.5-VL": ([1.82, 1.28, 0.71, 1.21, 0.62, 0.41], [49.4, 49.0, 51.1, 50.3, 53.2, 55.9]),
    "Qwen3-VL": ([1.81, 1.01, 0.57, 1.55, 0.57, 0.35], [49.2, 53.5, 53.3, 52.6, 54.2, 58.1]),
    "LLaVA-OV": ([1.72, 1.17, 0.91, 1.22, 0.79, 0.34], [43.6, 42.6, 42.2, 42.5, 45.2, 45.9]),
}
names = ["최근 시각 토큰", "채팅 템플릿", "DESCRIBE", "Expected Att.", "TriAttention", "ReSQue"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True)
for ax, (bb, (kl, acc)) in zip(axs, T6.items()):
    for k, (x, y) in enumerate(zip(kl, acc)):
        ax.scatter(x, y, color=RED if k == 5 else BLUE, s=36, zorder=3)
        ax.annotate(names[k], (x, y), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    r = R["table6_spearman"][bb]
    ax.set_title(f"{bb}\n6개 rho={r['rho(-KL,Acc)']} (p={r['p_exact']}) | ReSQue 제외 rho={r['ReSQue 제외 5개 rho(-KL,Acc)']} (p={r['ReSQue 제외 p_exact']})", fontsize=8)
    ax.set_xlabel("forward KL 대 a* (왼쪽이 좋음)")
    ax.invert_xaxis()
    clean(ax)
axs[0].set_ylabel("MLVU 정확도 (6K, %)")
fig.tight_layout()
fig.savefig(FIG / "own_kl_acc.png", dpi=170)
plt.close(fig)

# 3. 적합한 매개화 안에서
T7 = [("soft n=1", 0.685, 54.3, 114), ("n=2", 0.542, 54.7, 116), ("n=4", 0.451, 54.5, 115), ("n=8", 0.369, 54.3, 119), ("n=16", 0.313, 54.9, 124), ("n=32", 0.315, 55.4, 133)]
T8 = [("MLP K", 0.414, 54.7, 301), ("MLP K,V", 0.418, 54.3, 329), ("Transf K", 0.554, 54.3, 298), ("Transf K,V", 0.660, 53.6, 299)]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
ax = axs[0]
for lab, kl, acc, ms in T7:
    ax.scatter(kl, acc, color=ORANGE, s=34, zorder=3)
    ax.annotate(lab, (kl, acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
for lab, kl, acc, ms in T8:
    ax.scatter(kl, acc, color=GREEN, s=34, zorder=3)
    ax.annotate(lab, (kl, acc), fontsize=7, xytext=(3, -9), textcoords="offset points")
ax.scatter(0.409, 55.9, color=RED, s=60, zorder=4)
ax.annotate("ReSQue S=8", (0.409, 55.9), fontsize=8, xytext=(4, 4), textcoords="offset points", color=RED)
se = R["fitted_family_kl_vs_acc"]["MLVU 정확도 SE(pt, p=0.55)"]
ax.errorbar(0.69, 57.5, yerr=1.96 * se, fmt="none", ecolor=GREY, capsize=3)
ax.text(0.675, 61.3, f"MLVU 정확도 1.96 SE = ±{1.96 * se:.1f}pt", fontsize=7, color=GREY, ha="left")
ax.invert_xaxis()
ax.set_xlabel("MLVU KL (왼쪽이 좋음)")
ax.set_ylabel("MLVU 정확도 (Qwen2.5-VL, 6K, %)")
ax.set_title("soft token n=8-32 는 KL이 더 낮은데 정확도는 낮습니다", fontsize=9)
clean(ax)
ax = axs[1]
lab = [t[0] for t in T7] + [t[0] for t in T8] + ["ReSQue"]
ms = [t[3] for t in T7] + [t[3] for t in T8] + [93]
col = [ORANGE] * 6 + [GREEN] * 4 + [RED]
ax.barh(range(len(lab)), ms, color=col)
ax.set_yticks(range(len(lab)))
ax.set_yticklabels(lab, fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("라운드 지연 (ms, 표 7·8)")
ax.set_title("지연은 ReSQue가 가장 짧습니다 (soft n=32 대비 1.43배, MLP 대비 3.24배)", fontsize=9)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_family.png", dpi=170)
plt.close(fig)

# 4. 비용
kv = R["kv_and_flops"]
bbs = ["Qwen2.5-VL-7B", "Qwen3-VL-8B", "LLaVA-OV-7B"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
ax = axs[0]
w = 0.2
keys = ["1K 캐시 GiB(1/6)", "3K 캐시 GiB(절반)", "6K 캐시 GiB", "50K 토큰 캐시 GiB"]
labs = ["1K", "3K", "6K", "Full KV 50K 토큰"]
for j, (k, l) in enumerate(zip(keys, labs)):
    vals = [kv[b][k] for b in bbs]
    ax.bar(np.arange(3) + (j - 1.5) * w, vals, w, label=l, color=[BLUE, "#5b8bc7", ORANGE, GREY][j])
    for x, v in zip(np.arange(3) + (j - 1.5) * w, vals):
        ax.text(x, v + 0.08, f"{v:.2f}", ha="center", fontsize=6.5)
ax.set_xticks(range(3))
ax.set_xticklabels(bbs, fontsize=8)
ax.set_ylabel("KV 캐시 (GiB, bf16, 식으로 센 값)")
ax.set_title("예산별 KV 캐시 크기 (층x2xKV헤드xdx2바이트xtokens)", fontsize=9)
ax.legend(fontsize=7.5, frameon=False)
clean(ax)
ax = axs[1]
lat = {"SWA": 90, "ReSQue": 93, "InfiniPot-V": 101, "TriAttention": 109, "StreamMem": 128, "Expected Att.": 141, "KeyDiff": 143, "HERMES(6-fr.)": 150, "CoRDS": 546}
ks = list(lat)
ax.barh(range(len(ks)), [lat[k] for k in ks], color=[GREY if k == "SWA" else RED if k == "ReSQue" else BLUE for k in ks])
ax.axvline(84, color="#333", lw=0.8, ls="--")
ax.text(200, 1.6, "점선: 모든 방법이 내는 공통 비용 84 ms\n(청크 인코딩과 순전파)", fontsize=7.5)
ax.set_yticks(range(len(ks)))
ax.set_yticklabels(ks, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("6프레임 라운드 지연 (ms, Qwen2.5-VL 6K, 표 4)")
ax.set_title("점수 계산 8 ms 는 라운드의 9%, 점수 FLOPs는 순전파의 0.07%", fontsize=9)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_cost.png", dpi=170)
plt.close(fig)
print("wrote 4 figures")
