"""그래프 네 장 -> ../report/figures/own_*.png (결과 JSON만 읽음)."""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager as fm

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
G = json.load(open(os.path.join(HERE, "gradient_cos_results.json")))
T = json.load(open(os.path.join(HERE, "tables_results.json")))
C1, C2, C3 = "#2563eb", "#dc2626", "#6b7280"

# 1. 기울기 코사인 (닫힌 식 가우시안 장)
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
lam = [x["lambda"] for x in G["blend_lambda"]]; cl = [x["cos"] for x in G["blend_lambda"]]
ax[0].plot(lam, cl, "o-", color=C1); ax[0].axhline(-1, color=C3, lw=0.8, ls=":")
ax[0].set_ylim(-1.05, 0.2); ax[0].set_xlabel(r"$u_\theta=(1-\lambda)u^*+\lambda v$ 의 $\lambda$"); ax[0].set_ylabel("cos(TFM, TCc) 평균 기울기")
ax[0].set_title("순간 속도 쪽으로 블렌드", fontsize=10)
mu = [x["mu"] for x in G["scale_mu"]]; cm = [x["cos"] for x in G["scale_mu"]]
ax[1].plot(mu, cm, "o-", color=C2); ax[1].axhline(-1, color=C3, lw=0.8, ls=":"); ax[1].axhline(0, color=C3, lw=0.8)
ax[1].set_ylim(-1.05, 0.2); ax[1].set_xlabel(r"$u_\theta=\mu\,u^*$ 의 $\mu$"); ax[1].set_title("최적해의 배율 변화", fontsize=10)
fig.suptitle("가우시안 자료 닫힌 식 장의 기울기 코사인(구적, 표본 없음)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/own_cos.png", dpi=150); plt.close(fig)

# 2. α 스케줄과 실효 전환 구간
def alpha(k, ks, ke, g=25.0, eta=5e-3):
    if ke == ks: return 1.0 if k < ks else 0.0
    a = 1 - 1 / (1 + math.exp(-((k - (ks + ke) / 2) / (ke - ks)) * g))
    return 1.0 if a > 1 - eta else (0.0 if a < eta else a)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for (name, ks, ke), col in zip((("150K→250K", 150_000, 250_000), ("200K→200K", 200_000, 200_000), ("0K→400K", 0, 400_000)), (C1, C3, C2)):
    xs = list(range(0, 400_001, 1000)); ax[0].plot([x / 1000 for x in xs], [alpha(x, ks, ke) for x in xs], color=col, label=f"Sigmoid {name}")
    if ke > ks:
        h = (ke - ks) * 0.2117 ; mid = (ks + ke) / 2
        ax[0].axvspan((mid - h) / 1000, (mid + h) / 1000, color=col, alpha=0.08)
ax[0].set_xlabel("학습 단계 (K)"); ax[0].set_ylabel(r"$\alpha$"); ax[0].set_title("B/2 절제(표 2a)의 세 행", fontsize=10); ax[0].legend(fontsize=7)
xs = list(range(0, 1_200_001, 4000)); ax[1].plot([x / 1000 for x in xs], [alpha(x, 600_000, 1_000_000) for x in xs], color=C1, label="XL/2 (600K→1M)")
ax[1].plot([x / 1000 for x in xs], [alpha(x, 0, 1_200_000) for x in xs], color=C2, label="B/2 CFG (0→1.2M)")
ax[1].set_xlabel("학습 단계 (K)"); ax[1].set_title("본 학습 설정 (공식 config)", fontsize=10); ax[1].legend(fontsize=7)
fig.suptitle("γ=25, η=0.005에서 α가 (η, 1-η)에 있는 실효 전환 구간은 [ks,ke] 길이의 42%", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/own_schedule.png", dpi=150); plt.close(fig)

# 3. 구별 가능성: z=2가 되는 실행당 변동계수(%)
base = {"XL/2 1-NFE": (3.47, 0.52), "XL/2 2-NFE": (2.46, 0.12), "XL/2+ 1-NFE": (3.06, 0.48), "XL/2+ 2-NFE": (2.16, 0.01),
        "B/2 1-NFE": (6.04, 0.64), "B/2 2-NFE": (5.17, 0.16), "표2a 150→250 대 상수": (44.4, 3.1), "표2a 0→400 대 즉시전환": (41.4, 1.4),
        "표2a 150→250 대 즉시전환": (41.4, 0.1)}
labs = list(base); vals = [100 * d / (2 * math.sqrt(2)) / b for b, d in base.values()]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.barh(labs[::-1], vals[::-1], color=[C1 if v > 3 else ("#d9822b" if v > 1 else C2) for v in vals[::-1]])
ax.axvspan(1, 3, color=C3, alpha=0.18); ax.text(1.7, -0.9, "가정한 실행간 변동계수 1-3%", ha="center", fontsize=8)
ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}")); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlabel("z=2가 되는 실행당 변동계수 (%): 오른쪽일수록 잡음이 커도 구별됨")
ax.set_title("논문 표의 개선폭이 단일 실행 잡음 위에 있는가", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/own_distinguish.png", dpi=150); plt.close(fig)

# 4. 균형 클래스
S5 = T["S5_balanced_class"]["aF_vs_MF_improvement_pct"]
keys = ["1FID", "1FDD", "1FCD", "2FID", "2FDD", "2FCD"]
fig, ax = plt.subplots(figsize=(7, 3.3)); w = 0.38
ax.bar([i - w / 2 for i in range(6)], [S5["random"]["XL/2"][k] for k in keys], w, label="무작위 클래스(표 1)", color=C1)
ax.bar([i + w / 2 for i in range(6)], [S5["balanced"]["XL/2"][k] for k in keys], w, label="균형 클래스(부록 I)", color=C2)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(6)); ax.set_xticklabels(["1-NFE\nFID", "1-NFE\nFDD", "1-NFE\nFCD", "2-NFE\nFID", "2-NFE\nFDD", "2-NFE\nFCD"], fontsize=8)
ax.set_ylabel("MeanFlow 대비 상대 개선 (%)"); ax.set_title("α-Flow-XL/2 대 MeanFlow-XL/2 (표 6 재계산)", fontsize=10); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/own_balanced.png", dpi=150); plt.close(fig)
print("ok")
