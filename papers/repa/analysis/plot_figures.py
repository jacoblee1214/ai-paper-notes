"""그래프 세 장 -> ../report/figures/own_*.png (결과 JSON과 인쇄 표 값만 사용)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
T = json.load(open(os.path.join(HERE, "tables_results.json")))
C1, C2, C3 = "#2563eb", "#dc2626", "#6b7280"

# 1. FID 대 반복 수와 목표 FID별 속도 향상
rep = {"SiT-B/2": {50: 78.2, 100: 49.5, 200: 33.2, 400: 24.4},
       "SiT-L/2": {50: 55.4, 100: 24.1, 200: 14.0, 400: 10.0},
       "SiT-XL/2": {50: 52.3, 100: 19.4, 200: 11.1, 400: 7.9, 1000: 6.4, 4000: 5.9}}
van = {"SiT-B/2": {400: 33.0}, "SiT-L/2": {400: 18.8}, "SiT-XL/2": {400: 17.2, 7000: 8.3}}
cols = {"SiT-B/2": "#d97706", "SiT-L/2": C1, "SiT-XL/2": C2}
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6))
for m, c in rep.items():
    ax[0].plot(list(c), list(c.values()), "o-", color=cols[m], label=m + " + REPA", ms=4)
    ax[0].plot(list(van[m]), list(van[m].values()), "s", color=cols[m], mfc="white", ms=7, label=m + " 기준선(SiT 논문 값)")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("학습 반복 수 (K)"); ax[0].set_ylabel("FID-50K (cfg 없음)")
ax[0].annotate("17.5배: 7M(8.3) 대 400K(7.9)", xy=(400, 8.3), xytext=(60, 6.2), fontsize=8, arrowprops=dict(arrowstyle="->", color=C3))
ax[0].legend(fontsize=6.5, ncol=1); ax[0].grid(alpha=0.3, which="both")
tg = ["B 33.0\n(400K)", "L 18.8\n(400K)", "XL 17.2\n(400K)", "XL 8.3\n(7M)"]
sp = [T["S1_speedup_by_target_fid"][k]["speedup"] for k in ("B@vanilla400K(FID 33.0)", "L@vanilla400K(FID 18.8)", "XL@vanilla400K(FID 17.2)", "XL@vanilla7000K(FID 8.3)")]
b = ax[1].bar(tg, sp, color=[cols["SiT-B/2"], cols["SiT-L/2"], cols["SiT-XL/2"], cols["SiT-XL/2"]])
for r, v in zip(b, sp):
    ax[1].text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.1f}x", ha="center", fontsize=8)
ax[1].set_ylabel("같은 FID에 이르는 반복 수 비 (보간)"); ax[1].set_title("기준선 목표 FID에 따른 속도 향상", fontsize=9)
ax[1].tick_params(axis="x", labelsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_speedup.png"), dpi=180); plt.close(fig)

# 2. 교사 순전파 오버헤드와 보정된 속도 향상
ov = T["S3_compute"]["train_overhead_ratio"]
keys = ["SiT-XL+DINOv2-B", "SiT-L+DINOv2-B", "SiT-L+DINOv2-L", "SiT-B+DINOv2-B", "SiT-XL+DINOv2-g"]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
vals = [100 * ov[k] for k in keys]
ax.barh(keys[::-1], vals[::-1], color=C1)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 1, i, f"+{v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("학습 한 스텝당 추가 계산량 (%) = 교사 순전파 / 학생 순전파+역전파 (MACs 산술)")
ax.xaxis.label.set_size(7.5); ax.set_xlim(0, 100)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_overhead.png"), dpi=180); plt.close(fig)

# 3. 잡음 가정 아래 절제 차이의 z 값
z1 = T["S5_noise_sensitivity"]["cv=0.01"]; z3 = T["S5_noise_sensitivity"]["cv=0.03"]
labs, a, c = [], [], []
for g in z1:
    for k in z1[g]:
        labs.append(f"{g.split('(')[0]}:{k}"); a.append(abs(z1[g][k])); c.append(abs(z3[g][k]))
fig, ax = plt.subplots(figsize=(8.4, 3.4))
x = range(len(labs))
ax.bar([i - 0.2 for i in x], a, 0.4, color=C1, label="FID 상대 표준편차 1% 가정")
ax.bar([i + 0.2 for i in x], c, 0.4, color=C2, label="3% 가정")
ax.axhline(2, color=C3, ls="--", lw=1)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, rotation=70, ha="right", fontsize=6.5)
ax.set_ylabel("|차이| / 표준오차 (z)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_noise.png"), dpi=180); plt.close(fig)
print("ok")
