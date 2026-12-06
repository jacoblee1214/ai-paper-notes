"""minimal_impl_results.json 에서 우리 그래프 세 장을 그린다: report/figures/own_*.png

실행: python3 -I analysis/plot_figures.py   (matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

d = json.loads((HERE / "minimal_impl_results.json").read_text(encoding="utf-8"))

# 1. Thompson 장난감: 관측 보상만 알면 천장이 sum(pi^2), 합의 선택의 천장은 max(pi)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=150, sharey=True)
for ax, pi in zip(axes, ([0.8, 0.2], [0.6, 0.4])):
    t = next(x for x in d["thompson"] if x["pi"] == pi)
    r = range(1, len(t["obs_success"]) + 1)
    ax.plot(r, t["full_success"], color="#2e7d32", label="정답 테스트 피드백(r까지 관측)")
    ax.plot(r, t["obs_robs"], color="#999", ls=":", label="관측 보상 r_obs (토이에서는 환경 유효성, 논문 그림 3은 1보다 훨씬 낮음)")
    ax.plot(r, t["obs_success"], color="#c0392b", label="자기 테스트 피드백(r_obs만 관측): 정답률")
    ax.axhline(t["collision"], color="#c0392b", ls="--", lw=0.9)
    ax.axhline(t["max_pi"], color="#4c8bbd", ls="--", lw=0.9)
    ax.text(len(t["obs_success"]) * 0.52, t["collision"] + 0.02, f"sum(pi^2) = {t['collision']:.2f} (1 - Δ)", color="#c0392b", fontsize=8)
    ax.text(len(t["obs_success"]) * 0.52, t["max_pi"] + 0.02, f"max(pi) = {t['max_pi']:.2f} (합의 선택의 천장)", color="#4c8bbd", fontsize=8)
    ax.set_title(f"해석 분포 pi = {tuple(pi)}", fontsize=9)
    ax.set_xlabel("라운드 T")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("정답 확률")
axes[0].legend(fontsize=6.5, loc="lower right", bbox_to_anchor=(1.0, 0.02))
fig.suptitle("토이: 관측 보상 r_obs가 포화해도 Thompson 표집의 정답률은 충돌 확률 sum(pi^2)에서 멈춘다", fontsize=9.5)
fig.text(0.01, 0.005, "우리 토이(analysis/minimal_impl.py ts_run): 알고리즘 해석 2개, 변형 4개(동작 확률 0.5), 2만 궤적. 논문 Cor 4.2와 4.3절의 구조를 유한 가설에서 돌린 것이며 논문의 그림이 아님. r_obs 포화는 토이의 설계(자기 테스트가 틀리게 실패하지 않음)", fontsize=6, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(FIG / "own_ts_ceiling.png")
plt.close(fig)

# 2. 선택: 묶음 오정렬 lam과 거짓 통과 beta
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=150)
s = d["selection_lam_sweep"]
ax = axes[0]
ax.plot(s["lam"], s["soft"], "o-", color="#4c8bbd", ms=3, label="MaxPass soft (닫힌 식)")
ax.plot(s["lam"], s["hard"], "s-", color="#c0392b", ms=3, label="MaxPass hard (닫힌 식)")
for row in d["selection"]:
    if row["alpha"] == 0.9 and row["beta"] == 0.3:
        ax.plot([row["lam"]], [row["soft_mc"]], "x", color="k", ms=6)
        ax.plot([row["lam"]], [row["hard_mc"]], "x", color="k", ms=6)
ax.plot([], [], "x", color="k", label="시뮬레이션 (6만 시행)")
ax.axhline(0.3, color="#555", ls="--", lw=0.9)
ax.text(0.02, 0.32, "무작위 선택 = p = 0.3", fontsize=8, color="#555")
ax.set_xlabel("잘못 정렬된 테스트 묶음 비율 λ (정답 코드를 떨어뜨림)")
ax.set_ylabel("선택이 정답을 고를 확률")
ax.set_title("테스트가 모호한 명세를 잘못 읽으면 선택의 이득이 사라진다", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
ax = axes[1]
b = d["selection_beta_sweep_small"]
b2 = d["selection_beta_sweep"]
ax.plot(b["beta"], b["soft"], "o-", color="#4c8bbd", ms=3, label="soft, 묶음 2 x 2칸")
ax.plot(b["beta"], b["hard"], "s-", color="#c0392b", ms=3, label="hard, 묶음 2 x 2칸")
ax.plot(b2["beta"], b2["soft"], "o--", color="#4c8bbd", ms=3, alpha=0.6, label="soft, 묶음 5 x 4칸")
ax.plot(b2["beta"], b2["hard"], "s--", color="#c0392b", ms=3, alpha=0.6, label="hard, 묶음 5 x 4칸")
ax.axhline(0.3, color="#555", ls="--", lw=0.9)
ax.set_xlabel("거짓 통과 확률 β (오답 코드가 테스트 칸을 통과)")
ax.set_title("약한 테스트: 칸이 많으면 β 0.6까지 이득이 남는다", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.text(0.01, 0.005, "우리 토이: 후보 5개, 정답 확률 0.3, 정답 코드의 칸 통과 확률 α=0.9, 동점은 무작위. 논문의 모형이 아니라 논문 3절 위에 얹은 확장", fontsize=6, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "own_selection_weak_tests.png")
plt.close(fig)

# 3. 합의 선택과 오류 상관
fig, ax = plt.subplots(figsize=(5.2, 3.8), dpi=150)
rows = {(r["p"], r["rho"]): r for r in d["plurality"]}
ns = [1, 3, 5, 7]
for (p, ls) in ((0.4, "-"), (0.3, "--")):
    for rho, c in ((0.0, "#2e7d32"), (0.5, "#e69f00"), (1.0, "#c0392b")):
        ax.plot(ns, [rows[(p, rho)][f"n{n}_exact"] for n in ns], ls, color=c, marker="o", ms=3,
                label=f"p={p}, 오류 상관 ρ={rho}")
ax.set_xlabel("후보 수 n")
ax.set_ylabel("다수 클래스가 정답일 확률")
ax.set_title("오류가 한 오답으로 몰리면 합의가 무작위보다 나쁘다", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=6.5)
fig.text(0.01, 0.005, "우리 토이(정확 열거): 6개 클래스, 오답 질량의 ρ를 한 오답 클래스에 몰고 나머지는 고르게", fontsize=6, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "own_consensus_correlation.png")
plt.close(fig)
print("saved", sorted(p.name for p in FIG.glob("own_*.png")))
