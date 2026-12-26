"""재계산 결과로 그래프 네 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것).

  own_scaling_N.png  : 그림 5에서 읽은 12점과 인쇄된 식·재적합선, 거듭제곱 적합의 잔차(곡률)
  own_frontier_C.png : 그림 6의 파레토 프런티어(읽은 점)와 인쇄된 식, 잔차
  own_complexity.png : 해상도별 어텐션 쌍 수(AR 대 VAR, KV 캐시 유무)와 순차 단계 수
  own_time_flops.png : 표 1의 상대 시간과 순전파 곱셈-덧셈 수(DiT-XL/2 대 VAR)

먼저 python3 -I analysis/var_recompute.py 로 var_recompute_results.json, var_points.csv 를 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "var_recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


from matplotlib.ticker import FuncFormatter, NullFormatter


def plain(ax, axis="both"):
    """로그 축 눈금을 mathtext 대신 일반 숫자로 쓴다(한글 글꼴에 U+2212가 없어서)."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e3dc", lw=0.6)
    ax.set_axisbelow(True)


# 점 읽기(csv)
fig5, fig6 = [], {}
section = None
with open(HERE / "var_points.csv") as fh:
    for row in csv.reader(fh):
        if not row:
            continue
        if row[0] == "source" and row[1] == "depth":
            section = "5"
            continue
        if row[0] == "source" and row[1] == "C_PFlops":
            section = "6"
            continue
        if section == "5":
            fig5.append([float(v) for v in row[1:]])
        else:
            fig6.setdefault(row[0], []).append((float(row[1]), float(row[2])))
fig5 = np.array(fig5)
N = fig5[:, 1]
Y = {"L_last": fig5[:, 3], "L_all": fig5[:, 4], "Err_last": fig5[:, 5], "Err_all": fig5[:, 6]}

# 1 스케일링 N
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
ax = axes[0]
Ng = np.logspace(math.log10(N[0] * 0.8), math.log10(N[-1] * 2.2), 100)
for key, col, lab in (("L_last", BLUE, "마지막 스케일 손실"), ("L_all", ORANGE, "전체 스케일 평균 손실")):
    f = R["fig5_refit"][key]
    ax.plot(N, Y[key], "o", color=col, ms=4.5, label=f"{lab} (그림 5에서 읽은 12점)")
    pb, pa = f["printed"]["beta"], f["printed"]["alpha"]
    ax.plot(Ng, (pb * Ng) ** pa, "--", color=col, lw=1.2, label=f"인쇄된 식 ({pb:g}N)^{pa}")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("파라미터 수 N (십억, 코드로 센 값)")
ax.set_ylabel("시험 손실")
ax.set_yticks([0.7, 1, 1.5, 2])
ax.set_xticks([0.02, 0.1, 0.5, 2])
plain(ax)
ax.legend(fontsize=7, frameon=False)
ax.set_title("12점, 거듭제곱 적합은 r = -0.9993 / -0.9995", fontsize=9.5)
clean(ax)
ax = axes[1]
for key, col in (("L_last", BLUE), ("L_all", ORANGE), ("Err_last", RED), ("Err_all", GREEN)):
    lx, ly = np.log(N), np.log(Y[key])
    p = np.polyfit(lx, ly, 1)
    res = (ly - np.polyval(p, lx)) * 100
    ax.plot(N, res, "o-", color=col, ms=4, lw=1, label=f"{key} (이차항 p={R['fig5_extra'][key]['p_quad']:.3g})")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xscale("log")
ax.set_xticks([0.02, 0.1, 0.5, 2])
plain(ax, "x")
ax.set_xlabel("파라미터 수 N (십억)")
ax.set_ylabel("거듭제곱 적합의 잔차 (%)")
ax.legend(fontsize=7, frameon=False)
ax.set_title("직선에서 체계적으로 휘어 있다 (양, 음, 양)", fontsize=9.5)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_scaling_N.png", dpi=170)
plt.close(fig)

# 2 프런티어 C
fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2))
for ax, key, title in zip(axes.ravel(), ("L_all", "L_last", "Err_all", "Err_last"), ("시험 손실 (전체 스케일)", "시험 손실 (마지막 스케일)", "토큰 오류율 (전체 스케일)", "토큰 오류율 (마지막 스케일)")):
    pts = np.array(fig6["fig6_" + key])
    C, V = pts[:, 0], pts[:, 1]
    f = R["fig6_refit"][key]
    pb, pa = f["printed"]["beta"], f["printed"]["alpha"]
    line = (pb * C) ** pa
    ax.plot(C, V, "-", color="black", lw=1.5, label="프런티어(그림 6에서 읽음)")
    ax.plot(C, line, "--", color=RED, lw=1.2, label=f"인쇄된 식 ({pb:g}C)^{pa:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel("학습 계산량 C (PFlops, 그림 6 단위)")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax.set_yticks([v for v in ([0.8, 1, 1.5, 2, 3] if key.startswith("L") else [0.9, 0.92, 0.94, 0.96, 0.98, 1.0]) if V.min() * 0.97 < v < V.max() * 1.03])
    plain(ax)
    clean(ax)
    ins = ax.inset_axes([0.55, 0.55, 0.4, 0.3])
    ins.plot(C, (line / V - 1) * 100, color=RED, lw=1)
    ins.axhline(0, color=GREY, lw=0.6)
    ins.set_xscale("log")
    ins.set_xticks([1e2, 1e3, 1e4, 1e5])
    plain(ins, "x")
    ins.set_title("식/프런티어 - 1 (%)", fontsize=6.5)
    ins.tick_params(labelsize=6)
fig.suptitle("프런티어는 4.2 자릿수에 걸쳐 있고(논문 본문 '6 자릿수'), 인쇄된 식에서 최대 8-11% 벗어난다", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_frontier_C.png", dpi=170)
plt.close(fig)

# 3 복잡도
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
ax = axes[0]
res_names = ["256", "512", "1024"]
x = np.arange(3)
w = 0.2
series = [("AR, 캐시 없음 (식 17)", "attn_pairs_ar_nocache", GREY), ("VAR, 캐시 없음 (식 19)", "attn_pairs_var_nocache", BLUE),
          ("AR, KV 캐시", "attn_pairs_ar_kv", ORANGE), ("VAR, KV 캐시", "attn_pairs_var_kv", GREEN)]
for i, (lab, key, col) in enumerate(series):
    ax.bar(x + (i - 1.5) * w, [R["tokens"][r][key] for r in res_names], w, color=col, label=lab)
ax.set_yscale("log")
ax.set_yticks([1e3, 1e5, 1e7, 1e9, 1e11])
ax.set_xticks(x)
ax.set_xticklabels(["256x256\n(16x16 잠재)", "512x512\n(32x32)", "1024x1024\n(64x64)"])
ax.set_ylabel("어텐션 쌍 수 (이미지 한 장)")
ax.legend(fontsize=7, frameon=False)
ax.set_title("O(n^6) 대 O(n^4)는 캐시 없는 AR과의 비교", fontsize=9.5)
clean(ax)
ax = axes[1]
tk = [R["tokens"][r]["tokens_var"] / R["tokens"][r]["tokens_raster"] for r in res_names]
st = [R["tokens"][r]["seq_steps_ratio"] for r in res_names]
ax.bar(x - 0.18, tk, 0.36, color=ORANGE, label="VAR 토큰 수 / 래스터 토큰 수")
ax.bar(x + 0.18, st, 0.36, color=BLUE, label="순차 단계 수 비 (래스터 / VAR)")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(["256", "512", "1024"])
for xi, a, b in zip(x, tk, st):
    ax.text(xi - 0.18, a * 1.1, f"{a:.2f}x", ha="center", fontsize=7)
    ax.text(xi + 0.18, b * 1.1, f"{b:.0f}x", ha="center", fontsize=7)
ax.legend(fontsize=7, frameon=False)
ax.set_title("선형 계산량은 2.2-2.7배 늘고, 순차 단계가 26-290배 준다", fontsize=9.5)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_complexity.png", dpi=170)
plt.close(fig)

# 4 시간 대 MAC
fig, ax = plt.subplots(figsize=(6.4, 3.8))
names = ["VAR-d16", "VAR-d20", "VAR-d24", "VAR-d30", "DiT-XL/2\n(250스텝)"]
t = [0.4, 0.5, 0.6, 1.0, 45]
macs30 = R["macs"]["var_d30_G"]["total"]
m = [R["macs"][f"var_d{d}_G"]["total"] / macs30 for d in (16, 20, 24, 30)] + [250 * R["macs"]["dit_xl2_per_forward_G"] / macs30]
x = np.arange(5)
ax.bar(x - 0.18, t, 0.36, color=BLUE, label="표 1의 상대 시간 (VAR-d30 = 1)")
ax.bar(x + 0.18, m, 0.36, color=ORANGE, label="순전파 MAC (VAR-d30 = 1, 우리 계산)")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=8)
for xi, a, b in zip(x, t, m):
    ax.text(xi - 0.18, a * 1.1, f"{a:g}", ha="center", fontsize=7)
    ax.text(xi + 0.18, b * 1.1, f"{b:.2g}", ha="center", fontsize=7)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.set_title("작은 VAR는 FLOPs에 비례하지 않는다(지연 시간 지배), DiT는 대체로 비례", fontsize=9)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_time_flops.png", dpi=170)
plt.close(fig)
print("wrote figures")
