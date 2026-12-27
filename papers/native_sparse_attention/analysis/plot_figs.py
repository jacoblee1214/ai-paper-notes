"""우리가 직접 그린 그래프 네 장 (report/figures/own_*.png). nsa_checks_results.json과 fig_reads.json을 읽는다.

  own_decode_access.png : 표 4 재계산(읽는 토큰 구성)과 기대 가속
  own_speedup_bound.png : 그림 6 읽은 배수 대 연산량 상한
  own_attn_share.png    : 디코딩 attention 비중(배치별)과 종단 가속 상한(Amdahl)
  own_stats.png         : 표 1·2 차이와 95% 구간(독립 가정)
실행: python3 -I analysis/plot_figs.py   (matplotlib, numpy)
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "nsa_checks_results.json").read_text())
I = json.loads((ROOT / "analysis" / "inputs.json").read_text())
names = {f.name for f in font_manager.fontManager.ttflist}
for f in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic", "AppleGothic"):
    if f in names:
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, GREEN = "#1f5fae", "#c8641e", "#8a8984", "#3a8a5c"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e3e1da", lw=0.6)
    ax.set_axisbelow(True)


# 1 표 4
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ctx = I["table4"]["ctx"]
l, d, lp, n, w = (I["nsa"][k] for k in ("l", "d", "lprime", "n", "w"))
cmp_ = [s / d for s in ctx]
x = range(len(ctx))
ax.bar(x, cmp_, color=BLUE, width=0.55, label="압축 s/16")
ax.bar(x, [n * lp] * 4, bottom=cmp_, color=ORANGE, width=0.55, label="선택 1024")
ax.bar(x, [w] * 4, bottom=[c + n * lp for c in cmp_], color=GRAY, width=0.55, label="윈도 512")
for i, s in enumerate(ctx):
    tot = s / d + n * lp + w
    ax.text(i, tot + 120, f"{int(tot)}\n(기대 {s/tot:.1f}배)", ha="center", fontsize=8)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{s//1024}k" for s in ctx])
ax.set_ylabel("디코딩 한 스텝이 읽는 토큰 수")
ax.set_ylim(0, 6800)
ax.set_title("표 4 재계산: 읽는 토큰 구성 (Full은 s개)", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "own_decode_access.png", dpi=170)
plt.close(fig)

# 2 그림 6
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=False)
for ax, key, ttl in ((axs[0], "forward", "순전파"), (axs[1], "backward", "역전파")):
    ls = ["8k", "16k", "32k", "64k"]
    meas = [R["fig6_vs_flops"][key][k]["speedup_read_from_fig"] for k in ls]
    bound = [R["fig6_vs_flops"][key][k]["pair_ratio_upper_bound"] for k in ls]
    ax.plot(ls, bound, "--", color=GRAY, marker="o", ms=5, label="연산량(쌍 수) 비율")
    ax.plot(ls, meas, "-", color=BLUE, marker="o", ms=5, label="그림 6에서 읽은 배수")
    for i, v in enumerate(meas):
        ax.text(i, v - 0.9 if key == "forward" else v + 0.35, f"{v:.1f}", ha="center", fontsize=8, color=BLUE)
    ax.set_title(ttl, fontsize=10)
    ax.set_ylim(0, 10.5)
    style(ax)
axs[0].set_ylabel("Triton FA2 대비 배수")
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "own_speedup_bound.png", dpi=170)
plt.close(fig)

# 3 attention 비중과 Amdahl
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
ax = axs[0]
Bs = [1, 2, 4, 8, 16, 32, 64]
f6 = [R["decode_attn_share_64k"][str(b)]["attn_share_if_W6GB"] * 100 for b in Bs]
f54 = [R["decode_attn_share_64k"][str(b)]["attn_share_if_W54GB"] * 100 for b in Bs]
ax.axhspan(70, 80, color="#e8eef7")
ax.plot(Bs, f6, color=BLUE, marker="o", ms=4, label="가중치 6 GB")
ax.plot(Bs, f54, color=ORANGE, marker="o", ms=4, label="가중치 54 GB")
ax.set_xscale("log", base=2)
ax.set_xticks(Bs)
ax.set_xticklabels([str(b) for b in Bs])
ax.set_xlabel("배치")
ax.set_ylabel("64k 디코딩 attention 비중 (%)")
ax.set_title("논문 \"70–80%\"(띠)는 배치에 달림", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="lower right")
style(ax)
ax = axs[1]
fs = [0.5, 0.7, 0.8, 0.9]
ax.bar([str(int(f * 100)) + "%" for f in fs], [R["amdahl_decode_64k_total_speedup_if_attention_share"][str(f)] for f in fs], color=BLUE, width=0.5)
for i, f in enumerate(fs):
    v = R["amdahl_decode_64k_total_speedup_if_attention_share"][str(f)]
    ax.text(i, v + 0.1, f"{v:.1f}배", ha="center", fontsize=8)
ax.axhline(11.6, color=GRAY, ls="--", lw=1)
ax.text(3.4, 11.0, "attention만 11.6배", ha="right", fontsize=8, color=GRAY)
ax.set_xlabel("attention 비중")
ax.set_ylabel("종단 디코딩 가속 상한")
ax.set_ylim(0, 12.5)
ax.set_title("Amdahl 상한", fontsize=9)
style(ax)
fig.tight_layout()
fig.savefig(OUT / "own_attn_share.png", dpi=170)
plt.close(fig)

# 4 통계
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.8))
for ax, rows, ttl in ((axs[0], R["table1"]["rho_0.0"]["rows"], "표 1 일반 벤치마크"), (axs[1], R["table2"]["NSA_vs_Full_rho_0.0"]["rows"], "표 2 LongBench")):
    lab = [r.get("bench") or r.get("subset") for r in rows]
    y = list(range(len(rows)))[::-1]
    for yi, r in zip(y, rows):
        lo, hi = r["diff"] - 1.96 * r["se"], r["diff"] + 1.96 * r["se"]
        c = BLUE if lo > 0 or hi < 0 else GRAY
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.6)
        ax.plot(r["diff"], yi, "o", color=c, ms=5)
    ax.axvline(0, color="#55544f", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=8)
    ax.set_xlabel("NSA 빼기 Full (95% 구간, 독립 가정)")
    ax.set_title(ttl, fontsize=9)
    ax.grid(axis="x", color="#e3e1da", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_stats.png", dpi=170)
plt.close(fig)
print("ok")
