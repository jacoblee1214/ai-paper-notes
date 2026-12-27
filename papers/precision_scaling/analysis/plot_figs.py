"""precision_checks_results.json과 표 2 상수로 직접 그린 그래프 네 장을 report/figures/own_*.png로 저장한다.

실행(논문 폴더에서): MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "precision_checks_results.json").read_text())

for cand in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"]:
    if any(f.name == cand for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False

GW, NW, GI, NI, GKV, NKV = 2.6745, 0.3037, 2.2102, 1.4072, 0.9578, 2.4185
GBAR = (GW + GI + GKV) / 3
f_off = lambda P, g, n: 1 - np.exp(-(P / g - n))
f_none = lambda P, g: 1 - np.exp(-P / g)
P = np.linspace(3, 16, 400)
prod_off = f_off(P, GW, NW) * f_off(P, GI, NI) * f_off(P, GKV, NKV)
cube = f_none(P, GBAR) ** 3
prod_no = f_none(P, GW) * f_none(P, GI) * f_none(P, GKV)

# 1. N_eff/N: 오프셋 곱 꼴이 그림 3을 따라가고, 식 4의 오프셋 없는 꼴은 아니다
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(P, prod_off, label="표 2 상수, 지수에 오프셋 (P/γ - n)의 곱", color="#1f5fae", lw=2)
ax.plot(P, prod_no, label="오프셋 없는 곱 (식 4 그대로)", color="#c0392b", lw=1.6, ls="--")
ax.plot(P, cube, label="(1 - e^(-P/γ평균))³, γ평균 = 세 γ의 평균 1.95", color="#7f8c8d", lw=1.6, ls=":")
ax.scatter([3, 4, 6], [-0.02, 0.17, 0.60], color="k", zorder=5, label="그림 3 왼쪽 'Tied'에서 읽은 값")
ax.axhline(0, color="#bbb", lw=0.8)
ax.set_xlabel("정밀도 P (비트, 세 부분 모두 같음)")
ax.set_ylabel("N_eff / N")
ax.set_title("표 2 상수로 그린 N_eff/N")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "own_neff.png", dpi=160)
plt.close(fig)

# 2. 계산 최적 P*는 N_eff(P)/비용(P)의 최대점
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
for y, lab, c, ls in [(prod_off / P, "오프셋 곱 (그림 3과 일치)", "#1f5fae", "-"), (cube / P, "오프셋 없는 입방체", "#7f8c8d", ":")]:
    yy = y / np.nanmax(y)
    ax[0].plot(P, yy, label=lab, color=c, ls=ls, lw=2)
    ax[0].axvline(P[np.nanargmax(y)], color=c, ls=ls, lw=0.8)
ax[0].set_xlabel("정밀도 P")
ax[0].set_ylabel("(N_eff / P) 최댓값 1로 정규화")
ax[0].set_title("P* = argmax N_eff(P)/P (A, B, α, C와 무관)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
sens = R["S3"]["cost_sensitivity"]
labels = ["cost=P^0.5", "cost=P^0.75", "cost=P^1.0", "cost=P^1.25", "cost=P+2", "cost=P+4", "cost=P+8"]
vals = [sens[k]["product_offset"] for k in labels]
ax[1].barh(range(len(labels)), vals, color="#1f5fae")
ax[1].set_yticks(range(len(labels)))
ax[1].set_yticklabels([k.replace("cost=", "비용 ") for k in labels], fontsize=8)
for i, v in enumerate(vals):
    ax[1].text(v + 0.05, i, f"{v:.1f}", va="center", fontsize=8)
ax[1].axvline(7, color="k", lw=0.8, ls=":")
ax[1].set_xlim(0, 10.5)
ax[1].set_xlabel("P* (비트)")
ax[1].set_title("비용 모형에 따른 P* (오프셋 곱 꼴)")
fig.tight_layout()
fig.savefig(FIG / "own_pstar.png", dpi=160)
plt.close(fig)

# 3. 그림 6 왼쪽 재계산
s2 = R["S2"]
x = np.arange(5)
fig, ax = plt.subplots(figsize=(6.6, 3.8))
w = 0.26
ax.bar(x - w, s2["fig6_pred_read"], w, label="논문 그림 6 왼쪽에서 읽은 값 (INT 예측)", color="#9bb7d4")
ax.bar(x, s2["product_offset"]["loss"], w, label="표 2 + 오프셋 곱으로 재계산", color="#1f5fae")
ax.bar(x + w, s2["product_nooffset"]["loss"], w, label="오프셋 없는 식 4로 재계산", color="#c0392b")
ax.plot(x + 0.0, s2["fig6_empirical_FP_labelled"], "k^", label="논문 FP 실측 (그림 1·6, 숫자 표기)")
ax.set_xticks(x)
ax.set_xticklabels([f"{c}\n({n})" for c, n in zip(s2["configs"], ["1.76B", "1.17B", "0.88B", "0.44B", "0.22B"])], fontsize=8)
ax.set_ylim(2.9, 3.45)
ax.set_ylabel("검증 손실 (D = 16B 토큰, N·P 일정)")
ax.legend(fontsize=7.5, loc="upper center", ncol=2)
ax.set_title("그림 6 왼쪽은 표 2 상수로 ±0.001에 재현된다")
fig.tight_layout()
fig.savefig(FIG / "own_fig6.png", dpi=160)
plt.close(fig)

# 4. D_crit/N 대 PTQ 정밀도
s5 = R["S5"]["Dcrit_tokens"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for key, c in zip(["N=3e+07", "N=2e+08", "N=1e+09", "N=8e+09"], ["#c0392b", "#e67e22", "#1f5fae", "#27ae60"]):
    ps = [3, 4, 5, 6, 8]
    ax.semilogy(ps, [s5[key][f"P={p}"]["D_over_N"] for p in ps], "o-", color=c, label=f"N = {float(key[2:]):.0e}".replace("e+0", "e").replace("e+", "e"))
ax.axhline(1875, color="k", ls=":", lw=1)
ax.text(6.3, 1100, "Llama-3-8B의 D/N ≈ 1,875", fontsize=8)
ax.set_xlabel("PTQ 정밀도 P_post (비트)")
ax.set_ylabel("D_crit / N (식 13, 표 2 상수, 상한)")
ax.set_title("이 토큰 수를 넘기면 학습이 더 길수록 양자화 후 손실이 오른다")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(FIG / "own_dcrit.png", dpi=160)
plt.close(fig)
print("ok")
