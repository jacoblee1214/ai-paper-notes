"""Point4D 분석용 그래프 네 장(matplotlib). verify_tables_results.json, arch_cost_results.json 만 쓴다.
실행: python3 -I analysis/plot_figures.py  -> report/figures/own_*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open(os.path.join(HERE, "verify_tables_results.json"), encoding="utf-8"))
A = json.load(open(os.path.join(HERE, "arch_cost_results.json"), encoding="utf-8"))
INK, BLUE, ORANGE, GREY, RED, GREEN = "#222222", "#2b6cb0", "#d9822b", "#9aa5b1", "#c0392b", "#2f855a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# 1) 표 1 EPE를 Point4D = 1 로 맞춘 상대 비교 (1보다 작으면 Point4D보다 좋음)
T1_EPE = {  # 표 1 EPE (PointOdyssey, Dynamic Replica, PStudio)
    "TAPIP3D": (.952, .185, .230), "SpatialTrackV2": (.498, .218, .234), "4RC": (.789, .336, .379),
    "VDPM": (.736, .386, .280), "Any4D": (1.026, .364, .497),
}
P4 = (.616, .155, .236)
ds = ["PointOdyssey", "Dynamic Replica", "PStudio"]
fig, ax = plt.subplots(figsize=(7.8, 3.8))
names = list(T1_EPE)
cols = [GREEN, GREEN, BLUE, BLUE, GREY]
w = 0.16
for j, n in enumerate(names):
    xs = [i + (j - 2) * w for i in range(3)]
    ys = [T1_EPE[n][i] / P4[i] for i in range(3)]
    ax.bar(xs, ys, w, color=cols[j], alpha=1.0 - 0.15 * (j % 2), label=n)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.04, f"{y:.2f}", ha="center", fontsize=6.5, color=INK)
ax.axhline(1.0, color=INK, lw=1, ls="--")
ax.text(2.45, 1.04, "Point4D = 1", ha="right", fontsize=8)
ax.set_xticks(range(3))
ax.set_xticklabels(ds)
ax.set_ylabel("EPE / Point4D의 EPE (1 미만이면 Point4D보다 좋음)")
ax.set_title("표 1 EPE: PointOdyssey에서 SpatialTrackV2, PStudio에서 TAPIP3D·SpatialTrackV2가 Point4D와 같거나 앞섬", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper right")
ax.set_ylim(0, 3.2)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table1_relative_epe.png"), dpi=160)
plt.close(fig)

# 2) 가시성별 EPE 이득 분해(추정 가중치 곱)
D = V["D_visibility"]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
regs = ["보임", "가림", "화면 밖"]
cc = [BLUE, ORANGE, GREY]
for i, d in enumerate(D):
    g = D[d]["gain_over_Selection_by_regime"]
    bottom = 0
    for k in range(3):
        val = max(g[k], 0)
        ax.bar(i, val, 0.5, bottom=bottom, color=cc[k], label=regs[k] if i == 0 else None)
        bottom += val
    ax.text(i, bottom + 0.005, f"합 {D[d]['gain_over_Selection_total_est']:.3f}\n보임 {g[0] / D[d]['gain_over_Selection_total_est'] * 100:.0f}%", ha="center", fontsize=8)
ax.set_xticks(range(3))
ax.set_xticklabels(list(D))
ax.set_ylabel("EPE 감소량(4RC 선택 연결 대비, 추정)")
ax.set_title("Point4D의 EPE 이득은 가림 점만이 아니라 보이는 점에서도 큼 (표 6·7, 가시성 가중치는 우리 추정)", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, title="핸드오프 가시성", title_fontsize=8)
ax.set_ylim(0, 0.24)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_visibility_gain.png"), dpi=160)
plt.close(fig)

# 3) 길이에 따른 EPE 증가(표 9 / 표 1)
Rr = V["E_length_and_ablation"]["table9_vs_table1_EPE_ratio"]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ms = ["TAPIP3D", "SpatialTrackV2", "4RC", "VDPM", "Point4D"]
w = 0.36
for j, (key, lab, col) in enumerate([("PointOdyssey", "PointOdyssey 200→500프레임", BLUE), ("DynamicReplica", "Dynamic Replica 200→300프레임", ORANGE)]):
    xs = [i + (j - 0.5) * w for i in range(len(ms))]
    ys = [Rr[m][key]["ratio"] for m in ms]
    ax.bar(xs, ys, w, color=col, label=lab)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.03, f"{y:.2f}", ha="center", fontsize=8)
ax.axhline(1.0, color=INK, lw=1, ls="--")
ax.set_xticks(range(len(ms)))
ax.set_xticklabels(ms)
ax.set_ylabel("EPE(긴 평가) / EPE(200프레임)")
ax.set_title("긴 평가의 EPE 증가배수: Point4D는 PointOdyssey에서 1.58배 (시퀀스 집합이 다를 수 있어 참고용)", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(0, 2.5)
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_length_ratio.png"), dpi=160)
plt.close(fig)

# 4) 청크당 디코더 FLOPs 대 인코더 FLOPs (질의 수)
enc = A["encoder_flops_per_chunk"]["total"]
per = A["decoder_flops_per_query_target"]["total"]
Ns = [10 ** (k / 4) for k in range(4, 21)]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.loglog(Ns, [n * 48 * per / 1e12 for n in Ns], color=BLUE, lw=2, label="디코더(질의 N개 x 청크 48프레임)")
ax.axhline(enc / 1e12, color=ORANGE, lw=2, label="인코더(청크 1개)")
cx = A["crossover_queries_decoder_equals_encoder"]
ax.axvline(cx, color=GREY, ls=":")
ax.text(cx * 1.1, 40, f"교차 약 {cx:,}개", fontsize=8)
for n, lab in ((390, "데모 기본 390"), (5000, "그림 7 최대 5,000"), (294 * 518, "전 픽셀 152,292")):
    ax.plot([n], [n * 48 * per / 1e12], "o", color=RED)
    ax.text(n * 1.15, n * 48 * per / 1e12 * 0.7, lab, fontsize=7.5)
ax.set_xlabel("질의 수 N (첫 프레임 점)")
ax.set_ylabel("청크당 FLOPs (TFLOPs, 추정)")
ax.set_title("질의 기반 디코딩 비용은 질의 수에 선형: 약 2천 개부터 인코더보다 커짐 (산술 추정, 측정 아님)", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left")
clean(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_decode_cost.png"), dpi=160)
plt.close(fig)
print("ok")
