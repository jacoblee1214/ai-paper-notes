"""우리가 그린 그래프 다섯 장(논문 그림은 쓰지 않음). 입력: recompute_results.json, coverage_toy_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
ct = json.load(open(os.path.join(HERE, "coverage_toy_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"

# 1. 정리 2: 같은 관측에서 Theta + h*Delta 로 갈 때 두 후보의 기대 점수 차가 h 에 선형이고 0 에서 부호가 바뀐다 (M=3,4,5)
rng = np.random.default_rng(3)


def one_case(M):
    while True:
        th = rng.dirichlet(np.ones(M) * 2.0, size=M).T
        if not np.all(np.diff(th[0]) < -1e-3):
            continue
        w = np.arange(M, dtype=float)
        _, _, vt = np.linalg.svd(np.vstack([np.ones(M), w]))
        a = vt[-1]
        eps = 0.05
        p1, p2 = np.ones(M) / M + eps * a / 2, np.ones(M) / M - eps * a / 2
        if p1.min() < 0 or p2.min() < 0:
            continue
        g1, g2 = th @ p1, th @ p2
        u = np.linalg.solve(th.T, w)
        D = np.outer(u - u.mean(), a)
        hs = np.linspace(-0.004, 0.004, 41)
        ys = []
        ok = True
        for h in hs:
            t2 = th + h * D
            if t2.min() < 0:
                ok = False
                break
            q1, q2 = np.linalg.solve(t2, g1), np.linalg.solve(t2, g2)
            ys.append(w @ (q1 - q2))
        if ok:
            return hs, np.array(ys)


fig, ax = plt.subplots(figsize=(6.2, 3.8))
for M, c in zip((3, 4, 5), (BLUE, ORG, GRN)):
    hs, ys = one_case(M)
    ax.plot(hs, ys / np.abs(ys).max(), color=c, lw=2, label=f"M={M} 점수 단계")
ax.axhline(0, color="#222", lw=0.8); ax.axvline(0, color="#222", lw=0.8)
ax.set_xlabel("판정자 꼭짓점 이동량 h  (Θ → Θ + hΔ, 관측 γ는 고정)")
ax.set_ylabel("두 후보의 기대 점수 차 (규격화)")
ax.set_title("3단계 이상이면 같은 관측이 두 후보의 순서를 뒤집는 판정자를 허용한다\n(h=0 에서 동점으로 만든 구성, 정리 2의 증명 검산)", fontsize=9)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_thm2_flip.png"), dpi=160); plt.close(fig)

# 2. 토이 A: 불변성 위반 크기 s 별로 반영 정도 tau 에 따른 포함 확률과 구간 폭
tab = ct["A_M2_constancy_violation"]["table"]
S = [0.0, 0.03, 0.06, 0.10]
T = [0.0, 0.02, 0.05, 0.10]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8))
for s, c in zip(S, (GREY, BLUE, ORG, RED)):
    axs[0].plot(T, [tab[f"s={s}|tau={t}"]["coverage"] for t in T], "o-", color=c, label=f"불변성 위반 sd s={s}")
    axs[1].plot(T, [tab[f"s={s}|tau={t}"]["mean_width_ranks"] for t in T], "o-", color=c)
axs[0].axhline(0.95, color="#222", ls=":", lw=1); axs[0].text(0.1, 0.953, "95%", ha="right", fontsize=7)
axs[0].set_ylabel("후보 순위 95% 구간의 참 순위 포함 비율"); axs[1].set_ylabel("평균 구간 폭 (순위 단위, 후보 12개)")
for ax in axs:
    ax.set_xlabel("구간에 넣은 판정자 불확실성 sd  τ  (τ=0: 무시)")
axs[0].legend(fontsize=7, frameon=False, loc="lower right")
axs[0].set_title("M=2, 후보별 판정자 오차가 어긋날 때", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_coverage_toy.png"), dpi=160); plt.close(fig)

# 3. 표 1: 베이즈 대 부트스트랩 커버리지와 Wilson 구간(층 포함 단위, 후보 군집)
rows = rc["table1_coverage_gap_tests"]
fig, ax = plt.subplots(figsize=(8.6, 3.9))
x = 0
ticks, labels = [], []
for ds in ("GPQA", "MMLU", "Omni-MATH", "SummEval"):
    r = rows[ds]["Bootstrap"]
    for k, (lab, key_c, key_u, col) in enumerate((("베이즈", "wilson_bayes_clusters", "wilson_bayes_units", BLUE), ("부트스트랩", "wilson_other_clusters", "wilson_other_units", GREY))):
        num = int(r["bayes" if k == 0 else "other"].split("/")[0]); den = int(r["bayes" if k == 0 else "other"].split("/")[1])
        p = num / den
        lo_u, hi_u = r[key_u]; lo_c, hi_c = r[key_c]
        ax.plot([x + k * 0.34] * 2, [lo_c, hi_c], color=col, lw=2, alpha=0.35)
        ax.plot([x + k * 0.34] * 2, [lo_u, hi_u], color=col, lw=5, alpha=0.8, solid_capstyle="butt")
        ax.scatter([x + k * 0.34], [p], color="white", edgecolor=col, zorder=3, s=26)
    ticks.append(x + 0.17); labels.append(f"{ds}\n(p 단위 {r['fisher_p_units']:.1g}\n군집 {r['fisher_p_candidate_clusters_worst_case']:.2g})")
    x += 1.2
ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("순위 구간의 참 순위 포함 비율 (표 1)"); ax.set_ylim(0, 1.05)
ax.set_title("굵은 선: 후보x층을 독립으로 본 Wilson 95%, 가는 선: 후보만 군집으로 본 보수적 구간. 파랑 베이즈, 회색 부트스트랩", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_table1_cov.png"), dpi=160); plt.close(fig)

# 4. 판본 변화: 같은 방법·같은 칸의 커버리지 v1, v2, v3
vd = rc["version_drift"]
fig, axs = plt.subplots(1, 3, figsize=(9.8, 3.4), sharey=True)
for ax, key, ttl in zip(axs, ("GPQA_cov", "MMLU_cov", "Omni_cov"), ("GPQA", "MMLU Pro", "Omni-MATH")):
    ba = list(vd[key]["Bayesian"].values()); bo = list(vd[key]["Bootstrap"].values())
    ax.plot(["v1", "v2", "v3"], ba, "o-", color=BLUE, label="베이즈"); ax.plot(["v1", "v2", "v3"], bo, "s--", color=GREY, label="부트스트랩")
    ax.set_title(ttl, fontsize=9); ax.set_ylim(0, 1.05)
axs[0].set_ylabel("커버리지 (표 1 / v1 표 5.1)"); axs[0].legend(fontsize=7, frameon=False)
fig.suptitle("같은 방법의 같은 칸이 판본마다 0.1–0.5 움직인다 (v1은 자기 선호 보정+ω=0 행)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_version_drift.png"), dpi=160); plt.close(fig)

# 5. 토이 B: M=3 강한 불변성, 무시 대 반영(사전 강도별)
resB = ct["B_M3_strong_constancy_nonidentifiable"]["results"]
keys = list(resB.keys())
short = {"mixed|asym_judge": "혼합 후보\n비대칭 판정자", "separated|good_judge": "분리 후보\n좋은 판정자", "separated|compressing_judge": "분리 후보\n눌러내는 판정자",
         "clustered|good_judge": "몰린 후보\n좋은 판정자", "clustered|compressing_judge": "몰린 후보\n눌러내는 판정자"}
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2))
meth = ["ignore", "b0", "b5", "b20"]
lab = ["무시", "반영 (사전 약함 β=0)", "반영 (β=5)", "반영 (사전 강함 β=20)"]
cols = [GREY, RED, ORG, BLUE]
w = 0.2
for i, m in enumerate(meth):
    axs[0].bar(np.arange(len(keys)) + i * w, [resB[k]["coverage"][m] for k in keys], w, color=cols[i], label=lab[i])
    axs[1].bar(np.arange(len(keys)) + i * w, [resB[k]["mean_width_ranks"][m] for k in keys], w, color=cols[i])
for ax in axs:
    ax.set_xticks(np.arange(len(keys)) + 1.5 * w); ax.set_xticklabels([short[k] for k in keys], fontsize=7)
axs[0].set_ylim(0.85, 1.0); axs[0].axhline(0.95, color="#222", ls=":", lw=1)
axs[0].text(0.2, 0.893, "*", fontsize=12, color=RED, ha="center")
axs[0].set_ylabel("포함 비율 (후보 8개, 반복 100회)"); axs[1].set_ylabel("평균 구간 폭 (순위)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=8, frameon=False, ncol=4, loc="upper center")
fig.text(0.5, 0.01, "* 혼합 구성의 약한 사전(β=0)은 둘러싸는 사전 표본이 표집의 64%에서 없어 위반 최소 표본으로 대체했으므로 해석하지 않는다", fontsize=7, ha="center")
fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig(os.path.join(OUT, "own_toy_b.png"), dpi=160); plt.close(fig)
print("ok")
