"""우리가 그린 그림 한 장(두 패널). 입력은 minimal_impl뿐이고 난수가 없다.

왼쪽: 폭 4 빔(n=16, b=4)의 탈락 확률. 정확한 1차원 적분값 대 논문 식 (7)의 칸텔리 상한, Δ_eff = 0 지점.
오른쪽: 같은 정규 잡음 모형에서 "정답이 이미 풀에 있다" 조건의 1등 확률(풀이 커지면 감소)과 끝-과제 best-of-N 정확도
        (두 부류의 표준편차가 같으면 비감소, 오답 쪽이 더 퍼지면 정점 후 하락).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import minimal_impl as m  # noqa: E402

OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
for f in ("AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    if any(f in x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

# 왼쪽
k = 4
B = m.beam_cutoff(k)
ds = np.linspace(0.0, 4.0, 81)
exact = [m.drop_probability(k, k * k - 1, d) for d in ds]
cant = [m.cantelli_bound(d - B) for d in ds]
ax[0].plot(ds, exact, color="#1b6ca8", lw=2, label="정확한 탈락 확률(적분)")
ax[0].plot(ds, cant, color="#c0392b", lw=2, ls="--", label="식 (7) 칸텔리 상한")
ax[0].axvline(B, color="gray", ls=":")
ax[0].text(0.05, 0.06, f"점선: Δ = B4 = {B:.2f}σ (Δeff = 0)\n이 지점의 탈락 확률은 약 50%", fontsize=9, color="dimgray")
ax[0].set_xlabel("품질 격차 Δ / σ")
ax[0].set_ylabel("정답 경로가 탈락할 확률")
ax[0].set_title("폭 4 빔(n=16, b=4)의 한 단계 탈락")
ax[0].set_ylim(0, 1.02)
ax[0].legend(loc="upper right", fontsize=9)

# 오른쪽
Ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
win = [m.top1_win_probability(n, 2.0) for n in Ns]
eq = [m.best_of_n_accuracy(n, 0.3, 2.0, 1.0, 0.0, 1.0) for n in Ns]
wd = [m.best_of_n_accuracy(n, 0.3, 2.0, 1.0, 0.0, 2.0) for n in Ns]
ax[1].semilogx(Ns, win, color="#7f8c8d", lw=2, marker="o", ms=4, label="정답 1개가 풀에 이미 있을 때 1등 확률")
ax[1].semilogx(Ns, eq, color="#1b6ca8", lw=2, marker="s", ms=4, label="best-of-N 정확도, 오답 sd = 정답 sd")
ax[1].semilogx(Ns, wd, color="#c0392b", lw=2, marker="^", ms=4, label="best-of-N 정확도, 오답 sd = 2배")
ax[1].set_xlabel("후보 수 N (Δ/σ = 2, 정답 비율 p = 0.3)")
ax[1].set_ylabel("확률")
ax[1].set_title("끝-과제 정확도는 모형에 따라 다르다")
ax[1].set_ylim(0, 1.02)
ax[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "own_drop_and_best_of_n.png", dpi=150)
print("saved", OUT / "own_drop_and_best_of_n.png")
