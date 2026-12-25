"""recompute_results.json 로 그림 세 장을 report/figures/에 그린다 (matplotlib, CPU 1초).
  own_relacc.png   : 표 1·2 RelAcc 대 남긴 토큰 비율
  own_latency.png  : 표 5 시간 분해(사전 채우기 + 나머지)와 배속
  own_sig.png      : LearnPruner 대 각 기준선, 벤치마크 칸별 독립 z 분류
실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text())
for f in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"):
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 1) RelAcc
rows = R["relacc_rows"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
cfg = [("T1", 576, "LLaVA-1.5-7B (표 1)", ["FastV", "SparseVLM", "DivPrune", "VisPruner", "VisionZip", "TwigVLM", "LearnPruner"]),
       ("T2", 2880, "LLaVA-NeXT-7B (표 2)", ["SparseVLM", "DivPrune", "VisionZip", "TwigVLM", "LearnPruner"])]
col = {"FastV": "#b9b6ad", "SparseVLM": "#c9a56b", "DivPrune": "#6aa6a0", "VisPruner": "#8c7bb5", "VisionZip": "#5b8fd0", "TwigVLM": "#d38b5d", "LearnPruner": "#c0392b"}
for ax, (t, full, title, methods) in zip(axs, cfg):
    for m in methods:
        pts = sorted((r["budget"], r["printed"]) for r in rows if r["table"] == t and r["method"] == m)
        ax.plot([100 * b / full for b, _ in pts], [v for _, v in pts], "o-", color=col[m], lw=2.2 if m == "LearnPruner" else 1.2, label=m, ms=4)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("남긴 시각 토큰 비율 (%, 명목 토큰 수 기준)")
    ax.set_xscale("log")
    ax.set_xticks([5.6, 11.1, 22.2])
    ax.set_xticklabels(["5.6", "11.1", "22.2"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axhline(95, color="#999", lw=0.8, ls="--")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
axs[0].set_ylabel("RelAcc (%, 인쇄값)")
axs[0].set_ylim(55, 101)
fig.suptitle("표 1·2: 같은 토큰 비율에서 LearnPruner는 위쪽, 점선은 95%. 5.6%의 RelAcc는 94.8(LLaVA-1.5), 94.0(NeXT)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_relacc.png", dpi=150)
plt.close(fig)

# 2) 시간 분해
t5 = R["table5_ratios"]
raw = {"llava15": [(576, 463.2, 761.6), (128, 262.6, 569.8), (32, 201.4, 507.3)], "next": [(2880, 1891.5, 2307.6), (640, 683.0, 1083.6), (160, 315.6, 711.7)]}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
for ax, (k, title) in zip(axs, [("llava15", "LLaVA-1.5-7B"), ("next", "LLaVA-NeXT-7B")]):
    labels = [f"{n}" for n, _, _ in raw[k]]
    pre = [p for _, p, _ in raw[k]]
    rest = [t - p for _, p, t in raw[k]]
    ax.bar(labels, pre, color="#5b8fd0", label="사전 채우기")
    ax.bar(labels, rest, bottom=pre, color="#c9a56b", label="나머지(총 시간 - 사전 채우기)")
    for i, (n, p, t) in enumerate(raw[k]):
        ax.text(i, t + 20, f"총 {raw[k][0][2] / t:.2f}x\n사전 {raw[k][0][1] / p:.2f}x", ha="center", fontsize=8)
    ax.set_title(f"{title} (A100-80GB, POPE, 표 5)", fontsize=10)
    ax.set_xlabel("명목 시각 토큰 수")
    ax.set_ylabel("ms")
    ax.set_ylim(0, max(t for _, _, t in raw[k]) * 1.25)
    ax.legend(fontsize=7, loc="upper right")
fig.suptitle("총 시간의 약 300(1.5)/400(NeXT) ms는 토큰 수와 무관한 고정분. 초록의 3.2배는 NeXT 160토큰 한 칸", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_latency.png", dpi=150)
plt.close(fig)

# 3) 표본 오차 분류
S = R["sig_summary"]
names = ["T1_FastV", "T1_VisPruner", "T1_DivPrune", "T1_VisionZip", "T1_VisionZip‡", "T1_TwigVLM", "T2_DivPrune", "T2_VisionZip", "T2_VisionZip‡", "T2_TwigVLM"]
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, nm in enumerate(names):
    s = S[nm]["unpaired"]
    ax.barh(i, s["lp_better_sig"], color="#2e8b57", label="LearnPruner가 유의하게 높음" if i == 0 else None)
    ax.barh(i, s["indistinct"], left=s["lp_better_sig"], color="#cfcdc4", label="구별되지 않음" if i == 0 else None)
    ax.barh(i, s["lp_worse_sig"], left=s["lp_better_sig"] + s["indistinct"], color="#c0392b", label="LearnPruner가 유의하게 낮음" if i == 0 else None)
ax.set_yticks(range(len(names)))
ax.set_yticklabels([n.replace("T1_", "표1 ").replace("T2_", "표2 ") for n in names], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("칸 수 (벤치마크 × 토큰 예산, MME 제외)")
ax.set_title("LearnPruner 대 기준선: 독립 이항 z 분류(|z| > 1.96). 문항 수는 공개 벤치마크의 일반 크기를 가정", fontsize=9)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_sig.png", dpi=150)
plt.close(fig)
print("figures written")
