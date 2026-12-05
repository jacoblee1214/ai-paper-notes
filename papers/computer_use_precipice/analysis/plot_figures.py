"""분석 그래프 네 장(recompute_results.json에서 다시 그림). 논문 그림은 쓰지 않는다.
실행: python3 -I plot_figures.py  -> ../report/figures/own_*.png
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
FMT = matplotlib.ticker.FuncFormatter(lambda v, _: ("%g" % v))
BLUE, ORANGE, GRAY, RED, GREEN = "#1f5fae", "#d89b3c", "#8a8a85", "#b3261e", "#2f8f5b"

# 1. 리플레이 기대 성공률: pass@k와 깨지는 조건
rows = R["T2"]["rows"]
ks = [r["k"] for r in rows]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.plot(ks, [r["pass_at_k_closed"] for r in rows], "-", color=BLUE, lw=2, label="pass@k 닫힌 식 1-E[(1-p)^k]")
ax.plot(ks, [r["replay_mc_deterministic"] for r in rows], "o", color=BLUE, ms=6, mfc="none", label="리플레이 MC, 결정적 환경 (일치)")
ax.plot(ks, [r["closed_flaky"] for r in rows], "-", color=ORANGE, lw=1.5)
ax.plot(ks, [r["replay_mc_flaky_q0.95"] for r in rows], "s", color=ORANGE, ms=5, mfc="none", label="리플레이 성공률 q=0.95 (불안정): q·pass@k")
ax.plot(ks, [r["closed_mixed"] for r in rows], "-", color=GREEN, lw=1.5)
ax.plot(ks, [r["replay_mc_mixed_phi0.15_M10"] for r in rows], "^", color=GREEN, ms=5, mfc="none", label="초기 상태 M=10, 15% 과제만 상태 무관")
ax.plot(ks, [r["closed_state_specific"] for r in rows], "-", color=RED, lw=1.5)
ax.plot(ks, [r["replay_mc_state_specific_M10"] for r in rows], "v", color=RED, ms=5, mfc="none", label="초기 상태 M=10, 모두 상태 의존: pass@k/M")
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel("원 에이전트 롤아웃 수 k (과제당 성공 궤적 하나 저장)"); ax.set_ylabel("리플레이 기대 성공률")
ax.set_title("리플레이 기대 성공률 = pass@k는 결정적 환경에서만 (선: 닫힌 식, 점: 과제 100만 개 몬테카를로)", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(alpha=0.25); ax.set_ylim(0, 0.95)
fig.tight_layout(); fig.savefig(OUT / "own_replay_identity.png", dpi=150); plt.close(fig)

# 2. Wald 대 Wilson 포함률 (부록 M.1 보정 분포)
cov = R["T5_coverage_prior68_32"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
Rs = [c["R"] for c in cov]
ax.plot(Rs, [c["wilson"] for c in cov], "o-", color=BLUE, label="Wilson")
ax.plot(Rs, [c["wald"] for c in cov], "s--", color=ORANGE, label="Wald")
ax.axhline(0.95, color=GRAY, ls=":", lw=1)
for c in cov:
    ax.annotate("%.2f" % c["wald"], (c["R"], c["wald"]), textcoords="offset points", xytext=(0, -13), fontsize=8, ha="center", color=ORANGE)
ax.set_xscale("log"); ax.set_xticks(Rs); ax.set_xticklabels(Rs); ax.set_ylim(0, 1.05)
ax.set_xlabel("설정당 롤아웃 수 R"); ax.set_ylabel("포함률 (참 p의 사전분포에 대한 평균)")
ax.set_title("우리가 부록 M.1 설정(0.68 Beta(.5,3.5) + 0.32 Beta(3.5,.5))으로 닫힌 식 계산: 그림 1a와 일치", fontsize=9.5)
ax.legend(frameon=False); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "own_wald_wilson.png", dpi=150); plt.close(fig)

# 3. 표 1: 리플레이 대 원 에이전트의 짝지은 McNemar 정확 검정 p (원 에이전트만 이긴 과제 수 c에 대한 범위)
cm = {r["cmp"]: r for r in R["T3_compare"]}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
cs = ["c=0", "c=1", "c=2", "c=4", "c=8", "c=16"]
for ax, (name, ds, title) in zip(axes, [("OSWorld(n=369)", ("2", "3"), "OSWorld (369과제, 0.5%p ≈ 2~3과제)"),
                                       ("MobileWorld(n=96)", ("8", "9"), "MobileWorld (96과제 부분집합, 8.8%p ≈ 8~9과제)")]):
    for d, col in zip(ds, (BLUE, ORANGE)):
        ys = [max(cm[name]["mcnemar_by_c(b=d+c)"][d][c], 1e-3) for c in cs]
        ax.plot(range(6), ys, "o-", color=col, label=f"리플레이만 이긴 과제 - 원 에이전트만 이긴 과제 = {d}")
    ax.axhline(0.05, color=RED, ls="--", lw=1)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1.5); ax.yaxis.set_major_formatter(FMT); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(range(6)); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    ax.set_xlabel("원 에이전트만 이긴 과제 수 c"); ax.set_title(title, fontsize=9.5); ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
axes[0].set_ylabel("McNemar 정확 p (양측)")
fig.suptitle("표 1의 격차가 표본 오차 위인가: OSWorld는 어떤 짝에서도 아니고, MobileWorld는 c가 2~4 이하일 때만 p<0.05(점선)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_table1_mcnemar.png", dpi=150); plt.close(fig)

# 4. 그림 2a: 겹침 대 짝지은 차이
t6 = R["T6"]["by_rho"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
rhos = [r["rho_between_models(suite_score_correlation_proxy)"] for r in t6]
ax.plot(rhos, [r["p_two_sided"] for r in t6], "o-", color=BLUE)
ax.axhline(0.05, color=RED, ls="--", lw=1)
ax.set_yscale("log"); ax.yaxis.set_major_formatter(FMT); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("두 모델 점수 추정치의 상관 ρ (같은 시나리오를 풀어서 생기는 짝지음)")
ax.set_ylabel("Claude 0.455 대 Gemini 0.525의 양측 p")
ax.set_title("그림 2a 구간이 겹쳐도 짝지은 차이는 유의할 수 있다 (ρ ≥ 0.3이면 p<0.05)", fontsize=9.5)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(OUT / "own_overlap_vs_paired.png", dpi=150); plt.close(fig)
print("ok")
