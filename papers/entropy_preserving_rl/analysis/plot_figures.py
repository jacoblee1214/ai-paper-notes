"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: recompute_results.json, digitize_results.json
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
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
D = json.load(open(os.path.join(HERE, "digitize_results.json")))
C = {"GRPO": "#1f77b4", "REPO-R": "#ff7f0e", "DAPO": "#2ca02c", "ADAPO": "#d62728", "GSPO": "#9467bd", "RLOO": "#9467bd"}

# 1. 엔트로피 곡선과 표 역산 초기 엔트로피
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for ax, f, ttl in zip(axs, ("fig4", "fig5", "fig6"), ("그림 4 (8B AppWorld)", "그림 5 (32B AppWorld)", "그림 6 (8B AIME)")):
    for a, c in D[f]["Entropy"]["curves"].items():
        P = np.array(c["points"])
        ax.plot(P[:, 0], P[:, 1], color=C[a], lw=1.2, label=a)
    lo, hi = R["digitized_entropy_vs_tables"][f]["H0_table_interval"]
    ax.axhspan(lo, hi, color="k", alpha=0.25, label="표 ΔH로 역산한 H0")
    ax.set_title(ttl, fontsize=9)
    ax.set_xlabel("반복")
    ax.set_ylim(0, 0.8 if f != "fig5" else 1.6 if False else 1.6)
    ax.grid(alpha=0.3)
axs[0].set_ylim(0, 0.25); axs[2].set_ylim(0, 0.5)
axs[0].set_ylabel("토큰 평균 엔트로피")
axs[2].legend(fontsize=6.5)
fig.suptitle("PDF 벡터에서 읽은 엔트로피 곡선: AIME 칸은 표 역산 H0의 약 2배에서 시작", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_entropy_vs_table_h0.png"), dpi=150)
plt.close(fig)

# 2. 누적 엔트로피 대 반복 번호(시계)
K = R["cumulative_entropy_clock_confound"]
names = list(K.keys())
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(8.4, 3.6))
w = 0.2
ax.bar(x - 1.5 * w, [K[n]["spearman_acc_cumEntropy"] for n in names], w, label="점수-누적 엔트로피", color="#1f5fae")
ax.bar(x - 0.5 * w, [K[n]["spearman_acc_iteration"] for n in names], w, label="점수-반복 번호(시계)", color="#7f8c8d")
ax.bar(x + 0.5 * w, [K[n]["partial_given_iteration_cumEntropy"] for n in names], w, label="누적 엔트로피(반복 통제 후)", color="#d98200")
ax.bar(x + 1.5 * w, [K[n]["partial_given_iteration_entropy_now"] for n in names], w, label="현재 엔트로피(반복 통제 후)", color="#c0392b")
ax.set_xticks(x)
ax.set_xticklabels([n.replace(" ", "\n", 1).replace("Test ", "T").replace(" TGC", "").replace(" pass@1", "") for n in names], fontsize=7)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("상관(스피어먼 / 순위 잔차 피어슨)")
ax.set_title("누적 엔트로피와 점수의 상관은 대부분 반복 번호의 상관", fontsize=10)
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cumulative_entropy_clock.png"), dpi=150)
plt.close(fig)

# 3. 제안법 대 기준선 차이의 95% 구간(평균±sd, 시드 3개)
rows = [r for r in R["paired_vs_baseline"]["rows"] if (r["a"], r["b"]) in (("ADAPO", "DAPO"), ("REPO-R", "GRPO")) and r["p_sample_sd"] is not None]
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for i, r in enumerate(rows):
    col = "#d62728" if r["a"] == "ADAPO" else "#ff7f0e"
    ax.plot(r["ci95_pp"], [i, i], color=col, lw=2)
    ax.plot(r["diff_pp"], i, "o", color=col)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f'{r["table"].split()[0]} {r["col"]} {r["a"]}-{r["b"]}' for r in rows], fontsize=7)
ax.set_xlabel("점수 차이(%p), Welch 95% 구간(n = 3 시드, 표본 sd 가정)")
ax.set_title("16개 짝 비교 중 구간이 0을 벗어나는 것은 1개", fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_seed_forest.png"), dpi=150)
plt.close(fig)

# 4. bf16 격자: 명목 문턱 대비 실효 문턱
L = R["theorem3_bf16"]["lattice_effective_thresholds_nominal_0.28_0.20"]
ks = list(L.keys())
lab = [k.split(" ulp=")[0].replace("|logp| in ", "") for k in ks]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
x = np.arange(len(ks))
ax.plot(x, [L[k]["eff_eps_high"] for k in ks], "o-", color="#c0392b", label="실효 ε_high (명목 0.28)")
ax.plot(x, [L[k]["eff_eps_low"] for k in ks], "s-", color="#1f5fae", label="실효 ε_low (명목 0.20)")
ax.axhline(0.28, color="#c0392b", ls=":", lw=1); ax.axhline(0.20, color="#1f5fae", ls=":", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=7)
ax.set_xlabel("|log π_old| 구간(구간마다 bf16 눈금 간격이 2배)")
ax.set_ylabel("실효 클립 폭")
ax.set_title("bf16 반올림이 클립 문턱을 옮기는 정도(결정적 격자 열거)", fontsize=10)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_bf16_lattice.png"), dpi=150)
plt.close(fig)

# 5. 시험 세트 크기와 점수 차이
fig, ax = plt.subplots(figsize=(6.6, 3.4))
se = R["test_set_se"]
ax.bar(list(se.keys()), [v["binomial_SE_pp"] for v in se.values()], color=["#1f5fae", "#1f5fae", "#d98200"])
for i, v in enumerate(se.values()):
    ax.text(i, v["binomial_SE_pp"] + 0.2, f'{v["binomial_SE_pp"]}%p\n(1문항 {v["one_task_pp"]}%p)', ha="center", fontsize=8)
ax.set_ylabel("한 모델 정확도의 이항 표준오차(%p)")
ax.set_title("시험 세트 크기별 표집 오차(점수 0.5, 0.3, 0.45 가정)", fontsize=10)
ax.set_ylim(0, 11.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_test_set_se.png"), dpi=150)
plt.close(fig)
print("ok")
