"""results.json로 우리 그래프 세 장을 그린다(논문 그림 없음). 실행: python3 -I plot_figures.py (CPU, 수 초)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(here, "results.json")))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
out = os.path.join(os.path.dirname(here), "figures"); os.makedirs(out, exist_ok=True)
C1, C2, C3, G = "#1f5fae", "#d1603d", "#2a9d8f", "#888888"

# ---- 1. 규모 간 상관(논문 그림 3을 PDF 벡터에서 읽은 점): 400M, 1B, 3B 점수 대 7B-1x 점수
F3 = R["V15_fig3_points"]; CORR3 = R["V15_fig3_corr"]
fig, ax = plt.subplots(1, 3, figsize=(11.4, 4.0), sharey=True)
for a, sc in zip(ax, ("400M-1x", "1B-1x", "3B-1x")):
    xs, ys = F3[sc]["x"], F3[sc]["y"]
    a.scatter(xs[:4], ys[:4], c=C2, s=38, zorder=3, label="공개 기준 데이터 4개")
    a.scatter(xs[4:], ys[4:], c=C1, s=38, zorder=3, label="fastText·DFN 변형 6개")
    a.grid(alpha=.25); a.set_xlabel(f"{sc} CORE (v1 척도)")
    c, v = CORR3[sc], CORR3[sc + "_variants_only"]
    a.set_title(f"{sc}: 전체 r = {c['pearson']:.2f} (n=10)\n변형 6개만 r = {v['pearson']:.2f} [{v['pearson_fisher_ci'][0]:.2f}, {v['pearson_fisher_ci'][1]:.2f}]", fontsize=9.5)
ax[0].set_ylabel("7B-1x CORE (v1 척도)"); ax[0].legend(fontsize=8, loc="lower right")
fig.suptitle("그림 3 재현(논문 r 0.838, 0.956, 0.982 = 우리 0.837, 0.955, 0.982)과 변형끼리의 상관", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_scale_corr.png"), dpi=170); plt.close(fig)

# ---- 2. 표 4 필터 비교: 점수, 문항 SE, 반복 실행 SD
v = R["V6_table4_fasttext_vs_others"]; sp = R["V6_table4_spread"]["values"]
names = ["PageRank 상위 20%", "SemDedup", "BGE 분류기", "RefinedWeb 재현", "AskLLM", "Perplexity", "Top-k logits", "fastText OH-2.5+ELI5"]
key = ["Top 20% by Pagerank", "SemDedup", "BGE classifier", "RefinedWeb reproduction", "AskLLM", "Perplexity", "Top-k logits"]
vals = [v[k]["core"] for k in key] + [30.21]
order = np.argsort(vals)
se = 0.6; sd = R["V5_pooled_sd_1B1x"]["pooled_sd"]; sd_low = R["V5_nominal_replicates_refinedweb_repro"]["sd"]
fig, ax = plt.subplots(figsize=(8.6, 4.4))
ys = np.arange(len(vals))
ax.barh(ys, [vals[i] for i in order], color=[C1 if names[i].startswith("fastText") else G for i in order], height=0.55, zorder=2)
ax.errorbar([vals[i] for i in order], ys, xerr=1.96 * se, fmt="none", ecolor="k", capsize=3, lw=1, zorder=3, label="문항 표본 오차 ±1.96 SE (0.6)")
ax.errorbar([vals[i] + 0.25 for i in order], ys + 0.28, xerr=1.96 * sd, fmt="none", ecolor=C2, capsize=2, lw=1, zorder=3, label=f"같은 이름·같은 HP 실행의 SD {sd:.2f} (구조 변형 포함, 시드 반복 아님)")
ax.set_yticks(ys); ax.set_yticklabels([names[i] for i in order], fontsize=9); ax.set_xlim(24, 33.5)
ax.set_xlabel("CORE (1B-1x, v1 척도, 실행 하나)"); ax.grid(axis="x", alpha=.25, zorder=0); ax.legend(fontsize=8, loc="lower right")
ax.set_title("표 4: fastText는 기본 필터·PageRank·SemDedup·BGE보다는 분명히 높지만\nAskLLM·Perplexity·Top-k와의 차이(1.0–1.6점)는 잡음 가정에 따라 갈림 (시드 반복 없음)", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_filter_table4.png"), dpi=170); plt.close(fig)

# ---- 3. v1 대 v2 기준선: 표 8 모델별 이동량
t8 = R["V3_table8_v1_v2"]
nm = sorted(t8, key=lambda k: t8[k]["core_v1"])
fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]; ys = np.arange(len(nm))
a.barh(ys + .2, [t8[k]["core_v1"] for k in nm], height=.38, color=C1, label="v1 (논문 표 8)")
a.barh(ys - .2, [t8[k]["core_v2"] for k in nm], height=.38, color=C3, label="v2 (2025-09 수정 기준선)")
a.set_yticks(ys); a.set_yticklabels(nm, fontsize=8); a.set_xlim(30, 63); a.legend(fontsize=8, loc="lower right"); a.set_xlabel("CORE")
a.set_title("표 8 모델 CORE: 순서는 같고 수준이 1–2.6점 내려감", fontsize=9.5)
b = ax[1]
ch = R["V2_baseline_changes"]["changed_tasks"]; core = set(R["V2_baseline_changes"]["changed_in_core"])
labs = sorted(ch, key=lambda k: -(ch[k][1] - ch[k][0]))
b.barh(np.arange(len(labs)), [ch[k][1] - ch[k][0] for k in labs], color=[C2 if k in core else G for k in labs], height=.55)
b.set_yticks(np.arange(len(labs))); b.set_yticklabels([k.replace("bigbench_", "bb_") for k in labs], fontsize=7.5)
b.set_xlabel("무작위 기준선 변화 (점수 %p, v2 - v1)"); b.invert_yaxis()
b.set_title("바뀐 과제 12개 (주황: CORE 22개에 속한 3개)", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_baseline_v1_v2.png"), dpi=170); plt.close(fig)
print("figures ok")
