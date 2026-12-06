"""그래프 네 장(우리가 다시 그림, 논문 그림은 쓰지 않음). 입력: table_data.py, extract_fig2_results.json, recompute_tide_results.json
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import table_data as D
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "report", "figures"); os.makedirs(OUT, exist_ok=True)
T1 = D.parse(D.T1, 10); T2 = D.parse(D.T2, 5); T7 = D.parse(D.T7, 10)
COL = ["#1f5fae", "#e08a3c", "#3a9a5c", "#c0392b", "#7d5ba6"]

# 1 AUV 대 SR, 환경별 효율 E=AUV/SR 등고선
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for j, e in enumerate(D.ENVS):
    ax.scatter([T1[i][2*j] for i in range(17)], [T1[i][2*j+1] for i in range(17)], s=22, color=COL[j], label=f"{e} (t_max={D.TMAX[e]})")
xs = [0, 100]
for eff in (0.4, 0.6, 0.8):
    ax.plot(xs, [eff*x for x in xs], color="#999", lw=0.8, ls="--"); ax.text(101, eff*100-1, f"E={eff}", fontsize=7, color="#666", va="center")
ax.set_xlim(0, 108); ax.set_ylim(0, 80); ax.set_xlabel("SR (%)"); ax.set_ylabel("AUV (%)")
ax.set_title("AUV는 SR과 푼 과제의 효율 E=AUV/SR의 곱 (환경별 스피어만 0.92–0.999)", fontsize=9.5)
ax.legend(fontsize=7, frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_auv_vs_sr.png"), dpi=150); plt.close(fig)

# 2 그림 2 곡선(벡터에서 읽은 값)과 최대 차
R = json.load(open(os.path.join(HERE, "extract_fig2_results.json")))
C = R["curves_P_t"]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5))
a = axs[0]; ts = list(range(0, 61))
a.step(ts, C["AlfWorld 파랑"], where="post", color="#1f5fae", label="Gemini 2.5 Pro  AUV 0.629")
a.step(ts, C["AlfWorld 빨강"], where="post", color="#c0392b", label="DeepSeek-V3.2  AUV 0.590")
a.set_title("AlfWorld (n=140): SR 0.807로 같음\n독립 KS 최대 차 0.136 < 임계 0.163", fontsize=8.5); a.set_xlabel("턴"); a.set_ylabel("누적 성공률 P_t"); a.legend(fontsize=7, frameon=False, loc="lower right")
b = axs[1]; tf = list(range(0, 31))
b.step(tf, C["FrozenLake 파랑"], where="post", color="#1f5fae", label="GLM-4-32B  AUV 0.499")
b.step(tf, C["FrozenLake 빨강"], where="post", color="#c0392b", label="Qwen3-4B-Instruct  AUV 0.461")
b.set_title("FrozenLake (n=100): SR 0.67 대 0.59\n독립 KS 최대 차 0.080 < 임계 0.192", fontsize=8.5); b.set_xlabel("턴"); b.legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("논문 그림 2의 곡선을 PDF 벡터에서 읽어 다시 그림 (AUV 4/4 재현)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_fig2_curves.png"), dpi=150); plt.close(fig)

# 3 MI 잡음: FrozenLake와 BlocksWorld의 MI와 독립 표본 하한 오차(1.96*sqrt2*SE_lb)
def se_lb(sr, auv, n):
    p = sr/100; a = auv/100
    return 100*math.sqrt(p*(1-p)*(a/p)**2/n) if p > 0 else 0.0
fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.4), sharex=True)
for ax, (j, e) in zip(axs, [(1, "FrozenLake"), (0, "BlocksWorld")]):
    mi = [T7[i][2*j+1] for i in range(17)]
    thr = [1.96*math.sqrt(2)*se_lb(T1[i][2*j], T1[i][2*j+1], D.N_TASKS[e]) for i in range(17)]
    y = list(range(17))
    ax.barh(y, mi, color=["#c0392b" if (m < 0 and abs(m) > t) else ("#e9a8a0" if m < 0 else "#8aa6c9") for m, t in zip(mi, thr)])
    ax.errorbar([0]*17, y, xerr=thr, fmt="none", ecolor="#444", capsize=2, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(D.MODELS if ax is axs[0] else [], fontsize=6.5); ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6); ax.set_title(f"{e} MI(막대)와 0 주변 독립 표본 하한 임계(±선)", fontsize=8.5); ax.set_xlabel("MI = AUV(w/ memory) - AUV(w/o memory)")
fig.suptitle("음수 MI 중 하한 임계를 넘는 칸(진한 빨강)은 3칸뿐. 연한 빨강은 표본 오차 안", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_mi_noise.png"), dpi=150); plt.close(fig)

# 4 LR 대 SR, LR 대 효율 E (SR>=10%)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6))
for j, e in enumerate(D.ENVS):
    sr = [T1[i][2*j] for i in range(17)]; lr = [T2[i][j] for i in range(17)]; eff = [T1[i][2*j+1]/T1[i][2*j] if T1[i][2*j] >= 10 else None for i in range(17)]
    axs[0].scatter(sr, lr, s=18, color=COL[j], label=e)
    axs[1].scatter([l for l, x in zip(lr, eff) if x], [x for x in eff if x], s=18, color=COL[j])
axs[0].set_xlabel("SR (%)"); axs[0].set_ylabel("LR (%)"); axs[0].set_title("LR은 SR이 낮은 칸에서 큼 (스피어만 -0.52)", fontsize=8.5)
axs[1].set_xlabel("LR (%)"); axs[1].set_ylabel("효율 E = AUV/SR"); axs[1].set_title("SR≥10% 78칸: LR과 E는 거의 무관 (-0.11, SR 통제 -0.04)", fontsize=8.5)
axs[0].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_lr_sr.png"), dpi=150); plt.close(fig)
print("ok")
