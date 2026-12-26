"""우리가 만드는 그래프(논문 그림은 쓰지 않는다: arXiv 라이선스가 CC BY가 아니다). 입력: recompute_results.json, data/results (AIME24 문항별 결과)
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import glob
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
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
BL, RD, GY, GN = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c"


def wil(k, n=30):
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


# 1. AIME24 곡선: 상한(조기 종료)과 Wait, 가로축은 평균 사고 길이의 문자 수 대리량(2.65 문자/토큰)
cap = R["cap_length_proxy"]
wl = R["wait_length_proxy"]
capk = R["cap_curve"]
wk = R["wait_curve"]
cap_names = ["forcing500", "forcing1k", "forcing2k", "forcing4k", "forcing8k", "forcing32k"]
x_cap = [cap[n]["est_tokens_at_2.65"] for n in cap_names]
k_cap = [capk[n]["k"] for n in cap_names]
wait_names = ["forcingauto"] + [f"forcingignore{i}wait" for i in range(1, 9)]
x_w = [wl[n]["est_tokens_at_2.65"] for n in wait_names]
k_w = [wk[n]["k"] for n in wait_names]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
for xs, ks, c, lab in [(x_cap, k_cap, BL, "상한을 걸어 일찍 끊기 (500-32k)"), (x_w, k_w, RD, "Wait 0-8번 덧붙이기")]:
    lo = [100 * ks[i] / 30 - wil(ks[i])[0] for i in range(len(ks))]
    hi = [wil(ks[i])[1] - 100 * ks[i] / 30 for i in range(len(ks))]
    ax.errorbar(xs, [100 * k / 30 for k in ks], yerr=[lo, hi], fmt="o-", color=c, capsize=2, lw=1.2, ms=4, label=lab, alpha=0.9)
ax.axvspan(x_w[0], x_w[-1], color=RD, alpha=0.07)
ax.set_xlabel("평균 사고 길이(토큰 대리량, 문자수/2.65)")
ax.set_ylabel("AIME24 정확도 (%), 30문항, Wilson 95%")
ax.set_title("곡선의 기울기는 상한 쪽이 만든다")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.25)
# 오른쪽: Wait 횟수별 세 벤치마크
ax = axs[1]
wt = R["wait_count_three_benchmarks"]
xs = list(range(0, 9))
keys = ["0 (cap auto)"] + [f"{i}x Wait" for i in range(1, 9)]
for j, (lab, c, n) in enumerate([("AIME24 (n=30)", RD, 30), ("MATH500 (n=500)", GN, 500), ("GPQA Diamond (n=198)", BL, 198)]):
    y = [wt[k][j] for k in keys]
    ax.plot(xs, np.array(y) - y[0], "o-", color=c, ms=4, label=lab)
ax.axhline(0, color=GY, lw=0.8)
ax.set_xlabel("Wait 덧붙인 횟수")
ax.set_ylabel("상한 없음 대비 정확도 변화 (%p)")
ax.set_title("Wait 횟수별 변화(단일 실행)")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "own_curves.png"), dpi=170)
plt.close()

# 2. 문항 x 실행 히트맵(AIME24 30문항, Wait 0-8번)
DATA = os.path.join(ROOT, "data", "results")
cols = ["forcingauto"] + [f"forcingignore{i}wait" for i in range(1, 9)]
M = []
for c in cols:
    f = glob.glob(os.path.join(DATA, c, "*", "samples_aime24_nofigures*.jsonl"))[0]
    rows = sorted((json.loads(l) for l in open(f)), key=lambda r: r["doc_id"])
    M.append([int(r["exact_match"]) for r in rows])
M = np.array(M).T  # 30 x 9
order = np.argsort(-M.sum(axis=1), kind="stable")
fig, ax = plt.subplots(figsize=(6.2, 5.6))
ax.imshow(M[order], cmap="Greys", aspect="auto", vmin=0, vmax=1.4)
ax.set_xticks(range(9))
ax.set_xticklabels(["0"] + [f"{i}" for i in range(1, 9)])
ax.set_xlabel("Wait 덧붙인 횟수")
ax.set_yticks(range(30))
ax.set_yticklabels([f"Q{int(i)}" for i in order], fontsize=6)
for r, i in enumerate(order):
    if 0 < M[i].sum() < 9:
        ax.get_yticklabels()[r].set_color(RD)
        ax.add_patch(plt.Rectangle((-0.5, r - 0.5), 9, 1, fill=False, ec=RD, lw=1.5))
ax.set_title("AIME24 문항별 정오(검정=정답): 30문항 중 2문항만 바뀝니다")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "own_wait_heatmap.png"), dpi=170)
plt.close()

# 3. 데이터 절제 표 2: 차이, 논문 구간, 정확 McNemar p
T2 = R["table2_ablation"]
labs = ["1K-random", "1K-diverse", "1K-longest", "59K-full"]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
for ax, (t, nm) in zip(axs, [("aime", "AIME24 (n=30)"), ("math500", "MATH500 (n=500)"), ("gpqa", "GPQA (n=198)")]):
    for i, l in enumerate(labs):
        e = T2[l][t]
        paper = T2[l]["paper_ci_aime_math_gpqa"][["aime", "math500", "gpqa"].index(t)]
        ax.plot(paper, [i, i], color=BL, lw=3, alpha=0.5, solid_capstyle="butt", label="논문 표 2의 95% 구간" if i == 0 else None)
        ax.plot([e["diff_points"]], [i], "o", color="black", ms=5)
        sig = "McNemar p=%.3f, Holm %.2f" % (e["mcnemar_p"], e["holm_p_12"])
        ax.text(ax.get_xlim()[1] if False else 0.99, i + 0.28, sig, fontsize=6.3, transform=ax.get_yaxis_transform(), ha="right", color=RD)
    ax.axvline(0, color=GY, lw=0.8)
    ax.set_title(nm, fontsize=10)
    ax.set_xlabel("s1K 대비 차이 (%p)")
    ax.grid(alpha=0.25)
axs[0].set_yticks(range(4))
axs[0].set_yticklabels(labs)
axs[0].invert_yaxis()
axs[0].legend(fontsize=7, loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "own_table2_tests.png"), dpi=170)
plt.close()

# 4. 거부 표집: 두 AIME24 판
rs = R["rejection_sampling"]
fig, ax = plt.subplots(figsize=(5.4, 3.6))
x = np.array(rs["limits"]) / 1000
for ks, c, lab in [(rs["k_nofigures"], RD, "aime24_nofigures (논문)"), (rs["k_figures"], GY, "aime24_figures")]:
    lo = [100 * k / 30 - wil(k)[0] for k in ks]
    hi = [wil(k)[1] - 100 * k / 30 for k in ks]
    ax.errorbar(x, [100 * k / 30 for k in ks], yerr=[lo, hi], fmt="o-", color=c, capsize=2, ms=4, lw=1.1, label=lab)
ax.set_xscale("log")
ax.set_xticks([3.5, 4, 5, 6, 8, 16])
ax.set_xticklabels(["3.5", "4", "5", "6", "8", "16"])
ax.set_xlabel("사고 토큰 상한 (k, 이 안에 들어올 때까지 표집)")
ax.set_ylabel("AIME24 정확도 (%)")
ax.set_title("거부 표집의 역스케일링은 한 판에서만 단조")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "own_rejection.png"), dpi=170)
plt.close()

# 5. 최댓값 선택: 순열 귀무 분포
perm = R["wait_permutation"]
M2 = M.copy()
rng = np.random.default_rng(0)
idx = np.argsort(rng.random((20000, 30, 9)), axis=2)
P = np.take_along_axis(np.broadcast_to(M2, (20000, 30, 9)), idx, axis=2)
a = P.mean(axis=1)
T = 100 * (a[:, 1:].max(axis=1) - a[:, 0])
fig, ax = plt.subplots(figsize=(5.4, 3.4))
vals, counts = np.unique(np.round(T, 1), return_counts=True)
ax.bar(vals, counts / counts.sum(), width=2.2, color=GY, alpha=0.8)
ax.axvline(perm["T_max_minus_base_points"], color=RD, lw=2)
ax.text(perm["T_max_minus_base_points"] + 0.6, ax.get_ylim()[1] * 0.85, "관측 +%.1f%%p\np=%.2f" % (perm["T_max_minus_base_points"], perm["p_max"]), color=RD, fontsize=9)
ax.set_xlabel("Wait 8개 설정 중 최고 - 기준 (%p), 귀무 아래")
ax.set_ylabel("확률")
ax.set_title("최고 지점을 고른 이득은 귀무에서 흔합니다")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "own_max_null.png"), dpi=170)
plt.close()
print("ok")
