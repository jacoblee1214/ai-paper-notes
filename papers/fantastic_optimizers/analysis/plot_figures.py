"""우리가 다시 그린 그래프 세 장 (report/figures/own_*.png). 입력: recompute_results.json, repo_results.json."""
import json, pathlib, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for f in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
D = json.loads((HERE / "recompute_results.json").read_text())
R = json.loads((HERE / "repo_results.json").read_text())
SIZES = ["130m", "300m", "520m", "1.2b"]
NP = {"130m": 130, "300m": 300, "520m": 520, "1.2b": 1200}
COL = {"muon": "#1f77b4", "soape": "#d62728", "nadamw": "#7f7f7f", "kron": "#2ca02c"}
LAB = {"muon": "Muon", "soape": "SOAP", "nadamw": "NAdamW", "kron": "Kron"}

# 그림 1: 8x와 1x 속도 향상 대 모델 크기 (+ 잡음 sigma=0.002의 5-95% 구간은 8x만)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
sp = D["speedup_repo_min_fit1to8"]
for ax, r in zip(axs, [1, 8]):
    for o in ["muon", "soape", "nadamw"]:
        xs = [NP[s] for s in SIZES]
        ys = [sp[s].get(f"{o}|{r}") for s in SIZES]
        ax.plot(xs, ys, "o-", color=COL[o], label=LAB[o])
        if r == 8:
            lo = [D["mc_speedup_8x"][f"{o}|{s}|8x|sigma=0.002"]["p05"] for s in SIZES]
            hi = [D["mc_speedup_8x"][f"{o}|{s}|8x|sigma=0.002"]["p95"] for s in SIZES]
            ax.fill_between(xs, lo, hi, color=COL[o], alpha=0.12)
    ax.axhline(1.0, color="k", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_xticks(list(NP.values())); ax.set_xticklabels(["130M", "300M", "520M", "1.2B"])
    ax.set_title(f"{r}x Chinchilla" + (" (띠: 손실 잡음 0.002의 5-95%)" if r == 8 else ""))
    ax.set_xlabel("모델 크기")
axs[0].set_ylabel("AdamW 대비 토큰 속도 향상 배수")
axs[0].legend()
fig.suptitle("공식 코드 결과(min_loss)로 다시 계산한 속도 향상", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "own_speedup_vs_size.png", dpi=150); plt.close(fig)

# 그림 2: 행렬 기반 3종의 최고 대비 손실 차이 (논문 표 기준), 3e-3 띠
trio = D["matrix_trio"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, s in zip(axs, SIZES[:3]):
    rows = [t for t in trio if t["size"] == s]
    for o in ["muon", "soape", "kron"]:
        xs, ys = [], []
        for t in rows:
            vals = [t[k] for k in ["muon", "soape", "kron"] if t[k] is not None]
            if t[o] is not None:
                xs.append(t["ratio"]); ys.append(t[o] - min(vals))
        ax.plot(xs, ys, "o-", color=COL[o], label=LAB[o])
    ax.axhspan(0, 0.003, color="gray", alpha=0.15)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
    ax.set_title(s.upper()); ax.set_xlabel("Chinchilla 배수")
axs[0].set_ylabel("손실 - (세 옵티마이저 중 최소)")
axs[0].legend()
fig.suptitle("행렬 기반 세 종의 순위: 8x 이상에서 격차는 회색 띠(3e-3, 논문의 Δ1) 안", fontsize=11)
fig.tight_layout(); fig.savefig(FIG / "own_matrix_trio_gap.png", dpi=150); plt.close(fig)

# 그림 3: 부록 B.1 스케일링 법칙의 Muon-AdamW 격차 (논문 계수) + 재적합 잡음 띠
def law(X, a, A, b, B, c):
    N, Dd = X
    return a * N ** (-A) + b * Dd ** (-B) + c
NPAR = {"130m": 130e6, "300m": 300e6, "520m": 520e6, "1.2b": 1.2e9}
rng = np.random.default_rng(1)
def fit(o, sigma):
    N, Dd, L = [], [], []
    for s in SIZES:
        for r in [1, 2, 4, 8]:
            k = f"{o}|{s}|{r}x"
            N.append(NPAR[s]); Dd.append(r * 20 * NPAR[s]); L.append(R[k]["min_loss"] + rng.normal(0, sigma))
    p, _ = curve_fit(law, (np.array(N), np.array(Dd)), np.array(L), p0=[21.4, 0.155, 276, 0.28, 1.73], maxfev=200000)
    return p
Ns = np.logspace(8.3, 10.8, 60)
def delta(pa, pm):
    return np.array([law((n, 20 * n), *pm) - law((n, 20 * n), *pa) for n in Ns])
pa = D["scaling_law_B1"]["paper_B1"]["adamw"]; pm = D["scaling_law_B1"]["paper_B1"]["muon"]
curves = []
for _ in range(300):
    try:
        curves.append(delta(fit("adamw", 0.002), fit("muon", 0.002)))
    except Exception:
        pass
curves = np.array(curves)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.fill_between(Ns, np.percentile(curves, 5, axis=0), np.percentile(curves, 95, axis=0), color="#1f77b4", alpha=0.2, label="재적합 5-95% (손실 잡음 0.002)")
ax.plot(Ns, delta(pa, pm), color="#1f77b4", label="논문 계수 (부록 B.1)")
ax.axhline(0, color="k", lw=1); ax.axvline(7e9, color="gray", ls=":")
ax.set_xscale("log"); ax.set_xlabel("모델 크기 N (1x Chinchilla, D=20N)"); ax.set_ylabel("Muon 손실 - AdamW 손실")
ax.set_title("7B에서 Muon이 더 나쁘다는 예측은 잡음 안", fontsize=11); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_scaling_law_gap.png", dpi=150); plt.close(fig)
print("figures ok")
