"""results.json과 닫힌 식으로 그래프 두 장을 그린다(논문 그림 아님). 실행: python3 plot_figures.py -> ../figures/own_*.png"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import minimal_impl as mi

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
for name in ["AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"]:
    try:
        from matplotlib import font_manager as fm
        fm.findfont(name, fallback_to_default=False)
        plt.rcParams["font.family"] = name
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False

res = json.loads((HERE / "results.json").read_text())

# 그림 1: 정확한 하한 log N - L_N^opt 대 N (x축 로그)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for (K, eps), color in zip([(3, 0.05), (3, 0.2), (3, 0.5)], ["#1b6ca8", "#d1495b", "#2e8b57"]):
    rows = [r for r in res["bound_vs_N"] if r["K"] == K and r["eps"] == eps]
    ax.plot([r["N"] for r in rows], [r["bound"] for r in rows], "o-", color=color, label=f"하한 (K={K}, eps={eps})")
    ax.axhline(rows[0]["I"], color=color, ls="--", lw=1)
ax.set_xscale("log", base=2)
ax.set_xlabel("후보 수 N (양성 1 + 음성 N-1)")
ax.set_ylabel("nat")
ax.set_title("정확한 InfoNCE 하한 log N - L_N 은 N과 함께 늘고 I(점선)에 붙는다")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_bound_vs_N.png", dpi=150)
plt.close(fig)

# 그림 2: 포화. x = c 채널(I = log K), 고정 N에서 하한 대 I
fig, ax = plt.subplots(figsize=(6.4, 4.2))
Ks = [2 ** e for e in range(1, 21)]
Is = [math.log(K) for K in Ks]
ax.plot(Is, Is, "k--", lw=1, label="참 I (하한이 닿을 수 있는 최댓값)")
for N, color in zip([16, 64, 256], ["#1b6ca8", "#d1495b", "#2e8b57"]):
    ax.plot(Is, [math.log(N) - mi.deterministic_channel_loss(K, N) for K in Ks], "-", color=color, label=f"하한, N={N}")
    ax.axhline(math.log(N), color=color, ls=":", lw=1)
ax.set_xlabel("참 상호정보 I = log K (nat)")
ax.set_ylabel("log N - L_N (nat)")
ax.set_title("I가 log N(점선)을 넘으면 하한은 log N에서 멈춘다")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_saturation.png", dpi=150)
plt.close(fig)
print("saved")
