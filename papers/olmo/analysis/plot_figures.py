"""results.json로 우리 그래프 네 장을 그린다(논문 그림 없음). 실행: python3 -I plot_figures.py (CPU, 수 초)"""
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(here, "results.json")))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
out = os.path.join(os.path.dirname(here), "figures")
os.makedirs(out, exist_ok=True)
C1, C2, C3, G = "#1f5fae", "#d1603d", "#2a9d8f", "#888888"

# ---- 1. OLMo-7B 빼기 각 7B 모델의 과제별 차이와 95% 구간(문항 표본 오차만, 비쌍 가정, 시나리오 A)
V5 = R["V5_sampling_error"]["A_test_split"]["rho=0.0"]
models = ["Falcon-7B", "LLaMA 7B", "Llama 2 7B", "MPT-7B", "Pythia 6.9B", "RPJ-INCITE-7B"]
tasks = [t["task"] for t in V5["Llama 2 7B"]["tasks"]] + ["평균"]
fig, ax = plt.subplots(1, 6, figsize=(13.5, 3.9), sharey=True)
for a, m in zip(ax, models):
    rows = V5[m]["tasks"]
    d = [t["diff"] for t in rows] + [V5[m]["avg_diff"]]
    se = [t["se"] for t in rows] + [V5[m]["avg_se"]]
    y = np.arange(len(d))[::-1]
    col = [C3 if (abs(x / s) > 2) else G for x, s in zip(d, se)]
    a.errorbar(d, y, xerr=[1.96 * s for s in se], fmt="none", ecolor="#bbbbbb", capsize=2, zorder=1)
    a.scatter(d, y, c=col, s=26, zorder=3)
    a.axvline(0, color="k", lw=.8)
    a.set_title(m, fontsize=9.5)
    a.grid(alpha=.25, axis="x")
    a.set_xlabel("OLMo-7B 정확도 - 상대 모델 (점)", fontsize=8)
ax[0].set_yticks(np.arange(len(tasks))[::-1])
ax[0].set_yticklabels(tasks, fontsize=8)
fig.suptitle("표 3의 과제별 차이와 95% 구간(문항 표본 오차만, 비쌍 가정). 초록 = |z| > 2", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "own_task_diffs.png"), dpi=170)
plt.close(fig)

# ---- 2. 판 간 변화: Llama 2 7B와 LLaMA 7B의 과제별 값(v1 대 v4), OLMo-7B는 그대로
V4 = R["V4_versions"]["baseline_changes"]
fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.0), sharey=True)
cols = ["arc_c", "arc_e", "boolq", "hellaswag", "obqa", "piqa", "sciq", "winogrande"]
olmo = [48.5, 65.4, 73.4, 76.4, 50.4, 78.4, 93.8, 67.9]
for a, nm in zip(ax, ("Llama 2", "LLaMA")):
    y = np.arange(len(cols))[::-1]
    v1 = [V4[nm][c]["v1"] for c in cols]
    v4 = [V4[nm][c]["v4"] for c in cols]
    for yi, a1, a4 in zip(y, v1, v4):
        a.plot([a1, a4], [yi, yi], color="#cccccc", zorder=1)
    a.scatter(v1, y, c=C2, s=34, zorder=3, label="v1(2024-02-01)")
    a.scatter(v4, y, c=C1, s=34, zorder=3, label="v3·v4")
    a.scatter(olmo, y, marker="D", facecolor="none", edgecolor="k", s=40, zorder=4, label="OLMo-7B(전 판 동일)")
    a.set_title(f"{nm}: 8과제 평균 {V4[nm]['avg8_v1']:.1f} → {V4[nm]['avg8_v4']:.1f}", fontsize=10)
    a.grid(alpha=.25, axis="x")
    a.set_xlabel("정확도(%)")
ax[0].set_yticks(np.arange(len(cols))[::-1])
ax[0].set_yticklabels(cols, fontsize=8.5)
ax[0].legend(fontsize=8, loc="lower left")
fig.suptitle("기준 모델 값이 판마다 바뀜: OLMo-7B 평균 69.3은 같고 상대 모델이 올라감", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "own_version_changes.png"), dpi=170)
plt.close(fig)

# ---- 3. Paloma bpb: 출처별 OLMo-7B 대 가장 좋은 모델(그림 2의 마커를 PDF 벡터에서 읽음)
V8 = R["V8_paloma"]
srcs, models8 = V8["sources"], V8["models"]
B = np.array(V8["bpb"])
order = np.argsort(B[:, 6] - B.min(1))
fig, ax = plt.subplots(figsize=(8.6, 4.4))
for i, k in enumerate(order):
    best = B[k].min()
    ax.plot([0, B[k, 6] - best], [i, i], color="#dddddd", zorder=1)
    ax.scatter(B[k, 6] - best, i, c=C3 if B[k, 6] - best <= V8["tolerance_bpb"] else C2, s=40, zorder=3)
ax.axvline(V8["tolerance_bpb"], color=G, ls="--", lw=.9)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([srcs[k] for k in order], fontsize=8.5)
ax.set_xlabel("OLMo-7B의 bpb 에서 그 출처 최저 bpb 를 뺀 값 (작을수록 좋음, 점선 = 판독 오차 0.005)")
ax.set_title("Paloma 11개 출처에서 OLMo-7B의 위치(그림 2 마커 판독)", fontsize=10)
ax.grid(alpha=.25, axis="x")
fig.tight_layout()
fig.savefig(os.path.join(out, "own_paloma_gap.png"), dpi=170)
plt.close(fig)

# ---- 4. 학습 토큰 수 대 8과제 평균(표 3), 6개 기준 모델의 추세선과 OLMo-7B
V6 = R["V6_tokens"]
tok = V6["tokens_B_from_fig2_markers"]
fn = {"Falcon-7B": "Falcon-7B", "LLaMA 7B": "LLaMA-7B", "Llama 2 7B": "LLaMA2-7B", "MPT-7B": "MPT-7B", "Pythia 6.9B": "Pythia-6.9B", "RPJ-INCITE-7B": "RPJ-INCITE-7B"}
avg = {"Falcon-7B": 70.3, "LLaMA 7B": 69.6, "Llama 2 7B": 70.5, "MPT-7B": 69.8, "Pythia 6.9B": 63.0, "RPJ-INCITE-7B": 66.6}
fig, ax = plt.subplots(figsize=(6.4, 4.2))
xs = [np.log10(tok[fn[m]]) for m in avg]
ax.scatter(xs, list(avg.values()), c=C1, s=40, zorder=3)
for m, x in zip(avg, xs):
    ax.annotate(m, (x, avg[m]), textcoords="offset points", xytext=(5, -9 if m == "LLaMA 7B" else 4), fontsize=8)
f = V6["avg8_vs_log10_tokens_6_baselines"]
xx = np.linspace(2.4, 3.5, 20)
ax.plot(xx, f["intercept"] + f["slope_per_decade"] * xx, color=G, lw=1)
xo = np.log10(tok["OLMo-7B"])
ax.errorbar([xo], [69.3], yerr=[[0], [0]], fmt="D", color=C2, ms=7, zorder=4)
ax.annotate("OLMo-7B", (xo, 69.3), textcoords="offset points", xytext=(-48, -14), fontsize=8, color=C2)
ax.vlines(xo, f["olmo_pred"] - f["pi95"], f["olmo_pred"] + f["pi95"], color=G, lw=3, alpha=.5)
ax.set_xlabel("학습 토큰 수 (log10 십억, 그림 2 마커 위치)")
ax.set_ylabel("표 3의 8과제 평균(%)")
ax.set_title(f"기준 6개 추세(기울기 {f['slope_per_decade']:.1f}점/자릿수)와 OLMo-7B 잔차 {f['olmo_resid']:+.1f}\n(회색 막대 = 추세의 95% 예측 구간)", fontsize=9.5)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(out, "own_tokens_score.png"), dpi=170)
plt.close(fig)
print("figures ok")
