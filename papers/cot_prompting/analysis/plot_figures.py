"""우리가 그리는 그래프 다섯 장(논문 그림은 쓰지 않는다). 입력: recompute_results.json
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import math
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
COL = {"LaMDA": "#1f77b4", "GPT-3": "#2ca02c", "PaLM": "#d62728"}
MK = {"LaMDA": "o", "GPT-3": "s", "PaLM": "^"}


def size_of(model):
    f, s = model.split()
    return f, (None if s == "None" else float(s))


def cells(col, table="T2"):
    out = {}
    for c in R["sec3_sampling_error"]["cells"]:
        if c["table"] == table and c["col"] == col:
            f, s = size_of(c["model"])
            if f in COL and s is not None:
                out.setdefault(f, []).append((s, c))
    for f in out:
        out[f].sort(key=lambda t: t[0])
    return out


# 1. 규모별 사고 사슬 - 표준 격차와 비짝 z 기반 95% 구간
fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True)
for ax, col in zip(axs, ["GSM8K", "SVAMP", "MAWPS"]):
    for f, rows in cells(col).items():
        xs = [s for s, _ in rows]
        d = [c["diff"] for _, c in rows]
        n = rows[0][1]["N"]
        se = []
        for _, c in rows:
            p = (c["std"] + c["cot"]) / 200
            se.append(1.96 * math.sqrt(2 * p * (1 - p) / n) * 100)
        ax.errorbar(xs, d, yerr=se, color=COL[f], marker=MK[f], ms=5, lw=1, capsize=2, label=f)
        for (s, c), y in zip(rows, d):
            if not c["holm_sig"]:
                ax.plot(s, y, marker=MK[f], ms=5, mfc="white", mec=COL[f], ls="none", zorder=5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_title(f"{col} (N={cells(col)['PaLM'][0][1]['N']:,})", fontsize=9)
    ax.set_xlabel("모델 크기 (B 파라미터, 로그)", fontsize=8)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("사고 사슬 - 표준 정확도 (%p)", fontsize=8)
axs[0].legend(fontsize=7)
fig.suptitle("규모별 사고 사슬 이득과 95% 구간(비짝 z, 같은 문항이면 이보다 좁음). 속이 빈 점은 Holm 보정(126칸) 뒤 유의하지 않음", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_gain_by_size.png"), dpi=150)
plt.close(fig)

# 2. 로짓 척도 격차
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4))
G = R["sec4_scale"]["logit_gap_cot_minus_std"]
for ax, col in zip(axs, ["GSM8K", "MAWPS"]):
    for f in COL:
        pts = G[f"{f}/{col}"]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[f], marker=MK[f], lw=1, label=f)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_title(col, fontsize=9)
    ax.set_xlabel("모델 크기 (B 파라미터, 로그)", fontsize=8)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("logit(사고 사슬) - logit(표준)", fontsize=8)
axs[0].legend(fontsize=7)
fig.suptitle("로짓 척도의 사고 사슬 격차: PaLM은 8B에서 62B 사이에 0을 넘고 62B에서 540B로 가며 증가폭이 줄어듦", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_logit_gap.png"), dpi=150)
plt.close(fig)

# 3. 우연 수준 아래 칸
T2 = {}
T4 = {}
import importlib.util

spec = importlib.util.spec_from_file_location("rc", os.path.join(HERE, "recompute.py"))
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, (title, T, ci, chance) in zip(axs, [("AQuA (5지선다, 우연 20%)", rc.T2, 3, 20.0), ("StrategyQA (이진, 우연 50%)", rc.T4, 1, 50.0), ("Sports (이진, 우연 50%)", rc.T4, 3, 50.0)]):
    ax.axhspan(0, chance, color="#f4d6d6", alpha=0.5, lw=0)
    ax.axhline(chance, color="k", lw=0.8, ls="--")
    for f in COL:
        keys = sorted([k for k in T if k[0] == f], key=lambda k: k[1])
        xs = [k[1] for k in keys]
        ax.plot(xs, [T[k][ci][0] for k in keys], color=COL[f], marker=MK[f], mfc="white", lw=1, ls=":", ms=5)
        ax.plot(xs, [T[k][ci][1] for k in keys], color=COL[f], marker=MK[f], lw=1.2, ms=5, label=f if True else None)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("모델 크기 (B 파라미터, 로그)", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_ylim(-2, 100 if chance > 20 else 60)
axs[0].set_ylabel("정확도 (%)", fontsize=8)
axs[0].legend(fontsize=7, title="실선=사고 사슬, 점선(속 빈 점)=표준", title_fontsize=6.5)
fig.suptitle("우연 수준(붉은 영역) 아래 칸: 정답을 못 맞힌 것이 아니라 답을 파싱하지 못한 출력으로 읽어야 하는 칸이 작은 모델에 몰려 있음", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_below_chance.png"), dpi=150)
plt.close(fig)

# 4. 예시·주석자 민감도
fig, axs = plt.subplots(2, 5, figsize=(11.5, 5.2))
S6, S7 = rc.T6, rc.T7
panels = [("GSM8K", S6, 0, 1319), ("SVAMP", S6, 1, 1000), ("ASDiv", S6, 2, 2096), ("MAWPS", S6, 3, 2065), None,
          ("Date", S7, 0, None), ("Sports", S7, 1, None), ("SayCan", S7, 2, None), ("Letter concat", S7, 3, None), ("Coin flip", S7, 4, None)]
groups = {"standard": ("#7f7f7f", "o"), "cot": ("#1f77b4", "o"), "annotator_B": ("#ff7f0e", "o"), "annotator_C": ("#ff7f0e", "o"), "concise": ("#ff7f0e", "o"),
          "gsm8k_alpha": ("#9467bd", "o"), "gsm8k_beta": ("#9467bd", "o"), "gsm8k_gamma": ("#9467bd", "o"),
          "equation_only": ("#8c564b", "D"), "variable_compute_only": ("#8c564b", "D"), "reasoning_after_answer": ("#8c564b", "D")}
for ax, p in zip(axs.ravel(), panels):
    if p is None:
        ax.axis("off")
        h = [plt.Line2D([], [], color=c, marker=m, ls="none", label=l) for l, (c, m) in
             [("표준", groups["standard"]), ("사고 사슬(주석자 A)", groups["cot"]), ("다른 주석자·간결체", groups["annotator_B"]), ("GSM8K 학습 예시 3벌", groups["gsm8k_alpha"]), ("절제(식만, 계산 길이만, 답 뒤)", groups["equation_only"])]]
        ax.legend(handles=h, fontsize=7, loc="center")
        continue
    name, T, i, n = p
    for j, (k, (c, m)) in enumerate(groups.items()):
        if k in T:
            v, sd = T[k][i]
            ax.errorbar(j, v, yerr=sd, color=c, marker=m, ms=5, capsize=2, ls="none")
    if n:
        v = T["standard"][i][0]
        se = 1.96 * math.sqrt(v / 100 * (1 - v / 100) / n) * 100
        ax.axhspan(v - se, v + se, color="#7f7f7f", alpha=0.15, lw=0)
    ax.set_title(name, fontsize=9)
    ax.set_xticks([])
    ax.grid(alpha=0.3)
axs[0, 0].set_ylabel("정확도 (%)", fontsize=8)
axs[1, 0].set_ylabel("정확도 (%)", fontsize=8)
fig.suptitle("LaMDA 137B의 표 6·7: 점=평균, 막대=예시 순서 5개의 SD, 회색 띠=표준 프롬프트의 문항 표집 95% 구간(N 있는 열만)", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_exemplar_range.png"), dpi=150)
plt.close(fig)

# 5. 길이 일반화
geo = R["sec4_scale"]["length_generalization_geometric"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, kind, key_pred, title in [(axs[0], "concat", "geometric_pred_from_L2", "마지막 글자 이어붙이기 (단어 수 2, 3, 4)"), (axs[1], "coin", "independent_flip_error_pred", "동전 뒤집기 (뒤집기 횟수 2, 3, 4)")]:
    for name, c in [("PaLM 62", "#d62728"), ("LaMDA 137", "#1f77b4"), ("PaLM 540", "#8c1c1c")]:
        d = geo[f"{name} {kind}"]
        ax.plot([2, 3, 4], d["observed"], color=c, marker="o", lw=1.3, label=f"{name}B 관측")
        ax.plot([2, 3, 4], d[key_pred], color=c, marker="x", lw=1, ls="--", label=f"{name}B 합성 모형 예측")
    ax.set_xticks([2, 3, 4])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("길이 (예시는 2만 봄)", fontsize=8)
    ax.grid(alpha=0.3)
axs[0].set_ylabel("정확도 (%)", fontsize=8)
axs[1].legend(fontsize=6, ncol=1, loc="lower left")
fig.suptitle("사고 사슬의 길이 일반화: 길이 2 정확도에서 독립 오류 합성으로 예측한 값(x)보다 관측(o)이 크게 낮음", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_length_gen.png"), dpi=150)
plt.close(fig)
print("wrote figures to", OUT)
