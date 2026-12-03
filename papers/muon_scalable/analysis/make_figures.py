"""우리가 그린 그래프 세 장. analysis/*_results.json과 fig1a_points.json을 읽는다. 실행: python3 -I analysis/make_figures.py"""
import json, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for p in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
J = lambda n: json.load(open(os.path.join(HERE, n)))
pts, sc, up, ce = J("fig1a_points.json"), J("scaling_refit_results.json"), J("muon_update_check_results.json"), J("cost_and_eval_results.json")

# 그림 1: 스케일링 점, 적합, FLOPs 비율
M, A = np.array(pts["Muon"]), np.array(pts["AdamW"])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
x = np.logspace(-1, 1.1, 100)
ax[0].loglog(M[:, 0], M[:, 1], "o", color="#1f5fae", label="Muon 점(그림 1a에서 읽음)")
ax[0].loglog(A[:, 0], A[:, 1], "s", color="#c0392b", label="AdamW 점")
ax[0].loglog(x, 2.506 * x**-0.052, "-", color="#1f5fae", lw=1, label="표 3 적합식")
ax[0].loglog(x, 2.608 * x**-0.054, "-", color="#c0392b", lw=1)
ax[0].axvspan(4.04, 12, color="#eeeeee", zorder=0)
ax[0].text(4.5, 2.62, "AdamW 외삽 구간", fontsize=7, color="#555")
ax[0].set_xlabel("PFLOP/s-days"); ax[0].set_ylabel("LM loss (8K)"); ax[0].legend(fontsize=7); ax[0].set_xlim(0.1, 12)
ax[0].set_title("점은 모델당 하나, 크기 5개", fontsize=9)
c = np.logspace(-1, 2, 100)
r_t3 = [sc["R3_ratio_fits"]["table3"]]  # 곡선은 식으로 다시 계산
f = lambda aM, bM, aA, bA, C: C / (((aM * C**-bM) / aA) ** (-1 / bA))
ax[1].semilogx(c, f(2.506, .052, 2.608, .054, c), color="k", label="표 3 식")
ax[1].semilogx(c, f(sc["R2_fit"]["Muon"]["a"], sc["R2_fit"]["Muon"]["b"], sc["R2_fit"]["AdamW"]["a"], sc["R2_fit"]["AdamW"]["b"], c), "--", color="gray", label="우리 재적합")
lo, hi = sc["R4_table3_rounding_ratio_range_at_C4.04"]
ax[1].errorbar([4.04], [0.5 * (lo + hi)], yerr=[[0.5 * (hi - lo)], [0.5 * (hi - lo)]], fmt="o", color="#1f5fae", capsize=3, label="C=4.04, 표 3 지수 반올림 범위")
ax[1].plot([4.04], [0.519], "*", color="orange", ms=10, label="그림 1a의 0.519")
ax[1].axvspan(0.2, 4.04, color="#e8f0fa", zorder=0); ax[1].axhline(0.5, color="#999", lw=0.5)
ax[1].set_xlabel("Muon FLOPs (PFLOP/s-days)"); ax[1].set_ylabel("같은 손실에 드는 FLOPs 비 (Muon/AdamW)"); ax[1].set_ylim(0.35, 0.65); ax[1].legend(fontsize=7)
ax[1].set_title("비율은 상수가 아니고 크기에 따라 서서히 커집니다 (파란 영역: 측정 범위)", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_scaling_refit.png"), dpi=170); plt.close()

# 그림 2: NS 출력 RMS 대 반복 수, 스칼라 사상
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for r in up["S3_ns_rms_gaussian"]:
    Ns = sorted(int(k) for k in r["by_N"])
    ax[0].plot(Ns, [r["by_N"][str(n)]["scaled_update_rms"] for n in Ns], "o-", ms=3, label=f"{r['shape'][0]}x{r['shape'][1]}")
ax[0].axhline(0.2, color="k", lw=0.8, ls="--"); ax[0].text(1.1, 0.205, "목표 0.2 (정확한 직교화일 때)", fontsize=7)
ax[0].set_xlabel("Newton-Schulz 반복 수 N"); ax[0].set_ylabel("0.2*sqrt(max(A,B))*RMS(O)"); ax[0].legend(fontsize=7)
ax[0].set_title("가우시안 행렬: N=5에서 0.18~0.19 (90~97%)", fontsize=9)
a, b, cc = 3.4445, -4.7750, 2.0315
fx = lambda t: a * t + b * t**3 + cc * t**5
xs = np.logspace(-3.5, 0, 2000)
y1 = fx(xs); y5 = xs.copy()
for _ in range(5): y5 = fx(y5)
y10 = xs.copy()
for _ in range(10): y10 = fx(y10)
ax[1].semilogx(xs, y5, label="N=5"); ax[1].semilogx(xs, y10, label="N=10", alpha=0.7)
ax[1].axhline(1, color="k", lw=0.6); ax[1].axhspan(0.68, 1.13, color="#e8f0fa", zorder=0)
ax[1].set_xlabel("입력 특이값 x"); ax[1].set_ylabel("출력 특이값"); ax[1].legend(fontsize=7)
ax[1].set_title("f(1)=0.70, 출력은 1로 모이지 않고 [0.68, 1.13] 안을 맴돕니다", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_ns_check.png"), dpi=170); plt.close()

# 그림 3: 통제된 격차 대 비통제 격차
k = ce["K3_benchmarks"]
names = list(k["table4_muon_minus_adamw_1p2T"])
ctrl = [k["table4_muon_minus_adamw_1p2T"][n]["diff"] for n in names]
cse = [1.96 * k["table4_muon_minus_adamw_1p2T"][n]["se_diff_pt"] for n in names]
unc = [k["table5_moonlight_vs_dsv2lite"][n]["diff"] for n in names]
fig, ax = plt.subplots(figsize=(9, 3.8)); xx = np.arange(len(names)); w = 0.38
ax.bar(xx - w / 2, ctrl, w, yerr=cse, capsize=2, color="#1f5fae", label="Moonlight 대 Moonlight-A (AdamW), 1.2T, 같은 설정 (표 4)")
ax.bar(xx + w / 2, unc, w, color="#c9c6bb", label="Moonlight 대 DSV2-Lite, 5.7T, 데이터 다름 (표 5)")
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(xx); ax.set_xticklabels(names, rotation=30, fontsize=8)
ax.set_ylabel("점수 차 (%p)"); ax.legend(fontsize=7)
ax.set_title("옵티마이저만 바꾼 격차(오차막대: 비짝지음 95%)는 표 5의 격차보다 훨씬 작습니다", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "own_gaps.png"), dpi=170); plt.close()
print("ok")
