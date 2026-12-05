"""재계산 결과에서 그래프 세 장을 그린다(matplotlib). 논문 그림은 쓰지 않는다. 실행: python3 -I plot_figures.py"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

# 1) 같은 표본 수에서 정보원이 더해질 때의 정확도 (이 저장소의 재계산·인용 카드 값, 출처는 캡션)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ms = [5, 10, 20]
frac = [71, 90, 96]  # self_consistency: m=40 이득 대비 중앙값 비율(%), 14곡선
ax.plot(ms + [40], frac + [100], "o-", color=BLUE)
for x, y in zip(ms, frac):
    ax.annotate(f"{y}%", (x, y), xytext=(4, -13), textcoords="offset points", fontsize=9)
ax.set_xlabel("표집 수 m (같은 분포에서 독립 표집)")
ax.set_ylabel("m=40 이득 중 얻은 몫 (%)")
ax.set_title("표집만 늘릴 때: 이득이 일찍 포화", fontsize=10.5)
ax.set_ylim(50, 103)
ax = axes[1]
labs = ["다수결\n(표집만)", "결과 보상\n모델(ORM)", "과정 보상\n모델(PRM)"]
vals = [69.6, 72.4, 78.2]  # prm_verify_step: MATH 500문항, best-of-1860
bars = ax.bar(labs, vals, color=[GREY, ORANGE, BLUE], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v}", ha="center", fontsize=10)
ax.set_ylim(60, 82)
ax.set_ylabel("MATH best-of-1860 정답률 (%)")
ax.set_title("같은 후보 풀에 외부 정보(라벨로 학습한 점수)를 더하면", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "own_info_ladder.png", dpi=150)
plt.close(fig)

# 2) 질문 선택 장난감(정확 계산)
FC = json.loads((HERE / "formal_checks_results.json").read_text(encoding="utf-8"))
tab = {r["H"]: r for r in FC["F2"]["table"]}
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9), sharey=False)
for ax, H in zip(axes, (16, 64, 256)):
    r = tab[H]
    Ns = [1, 4, 16, 64]
    ax.plot(Ns, [r[f"bestofN_N{n}"] for n in Ns], "o-", color=BLUE, label="5%가 균형인 제안 중 N개에서 정보 점수 최고 선택")
    ax.axhline(r["random_rho0.1"], color=GREY, ls="--", label="모든 제안이 희소 질문(ρ=0.1)")
    ax.axhline(r["random_rho0.5"], color=GREEN, ls=":", label="모든 질문이 균형일 때 무작위")
    ax.axhline(r["greedy"], color=RED, ls="-.", label="정보 최선(균형 질문 항상)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("제안 수 N")
    ax.set_title(f"가설 H={H}", fontsize=10.5)
    if H == 16:
        ax.set_ylabel("참 가설을 가리기까지 기대 실험 수")
axes[0].legend(fontsize=7.4, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "own_query_toy.png", dpi=150)
plt.close(fig)

# 3) WorldLLM 표 1: 무작위 실험자 대비 호기심 실험자의 차이와 95% 구간(Welch, 8시드)
WR = json.loads((HERE / "worldllm_recheck_results.json").read_text(encoding="utf-8"))
T1 = {
    "O-Random": [(0.97, .01), (0.45, .16), (0.40, .15), (0.34, .24), (0.44, .16), (0.40, .17)],
    "RL-LogP": [(0.93, .01), (0.52, .07), (0.53, .07), (0.62, .09), (0.61, .07), (0.60, .07)],
    "RL-ALPEXP": [(0.95, .02), (0.44, .16), (0.40, .14), (0.42, .25), (0.52, .19), (0.49, .19)],
    "RL-ALP": [(0.98, .01), (0.18, .08), (0.17, .06), (-0.07, .05), (0.16, .04), (0.08, .07)],
}
types = ["Standing", "Holding 1", "Holding 2", "Grow Plant", "Grow S.H.", "Grow B.H."]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
off = {"RL-LogP": -0.2, "RL-ALPEXP": 0.0, "RL-ALP": 0.2}
col = {"RL-LogP": BLUE, "RL-ALPEXP": ORANGE, "RL-ALP": RED}
for name in ("RL-LogP", "RL-ALPEXP", "RL-ALP"):
    d, lo, hi = [], [], []
    for i in range(6):
        (m1, s1), (m2, s2) = T1[name][i], T1["O-Random"][i]
        diff = m1 - m2
        se2 = (s1 ** 2 + s2 ** 2) / 8
        se = np.sqrt(se2)
        dfree = (se2 ** 2) / ((s1 ** 2 / 8) ** 2 / 7 + (s2 ** 2 / 8) ** 2 / 7)
        h = stats.t.ppf(0.975, dfree) * se
        d.append(diff); lo.append(diff - h); hi.append(diff + h)
    x = np.arange(6) + off[name]
    ax.errorbar(x, d, yerr=[np.array(d) - np.array(lo), np.array(hi) - np.array(d)], fmt="o", color=col[name], capsize=2.5, label=name)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(6))
ax.set_xticklabels(types, fontsize=9)
ax.set_ylabel("정규화 면적 차이 (호기심 실험자 - 무작위)")
ax.set_title("WorldLLM 표 1 재계산: 무작위 대비 차이와 95% 구간(8시드, 표의 ±를 표준편차로 가정)", fontsize=9.5)
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_worldllm.png", dpi=150)
plt.close(fig)
print("ok")
