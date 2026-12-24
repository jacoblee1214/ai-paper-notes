"""Self-Distilled RLVR 분석 그래프 세 장(matplotlib). recompute_results.json과 식 15/16 정의에서 그린다.

  own_rlsd_vs_grpo.png   : 벤치마크별 RLSD - GRPO 차이와 비짝 95% 구간(Table 2, 문항 수 가정)
  own_lambda_schedule.png: lambda 감쇠가 만드는 이점 배율의 유효 범위(논문 50스텝, 공개 스크립트 60스텝)
  own_eq15_eq16.png      : 식 15, 식 16, Alg.1/코드의 토큰 이점 배율 비교
실행: cd analysis && python3 -I plot_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)

for f in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    if os.path.exists(f):
        fm.fontManager.addfont(f)
        plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY = "#1f5fae", "#d9822b", "#6b6b66"

R = json.load(open(os.path.join(HERE, "recompute_results.json")))

# ---- 1. RLSD - GRPO 차이와 구간
rows = R["C_stats"]["RLSD_vs_GRPO"]
names = ["MMMU", "MathVista", "MathVision", "ZeroBench", "WeMath"]
diff = [rows[n]["diff_pts"] for n in names] + [rows["avg_of_5"]["diff_pts"]]
se = [rows[n]["se_diff_unpaired_pts"] for n in names] + [rows["avg_of_5"]["se_unpaired_pts"]]
lab = [f"{n}\n(N={rows[n]['N']})" for n in names] + ["5개 평균"]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
y = np.arange(len(diff))[::-1]
ax.axvline(0, color=GREY, lw=1)
for yi, d, s, l in zip(y, diff, se, lab):
    c = ORANGE if l.startswith("5개") else BLUE
    ax.errorbar(d, yi, xerr=1.96 * s, fmt="o", color=c, capsize=4, lw=1.6)
    ax.text(max(d + 1.96 * s, d) + 0.25, yi, f"{d:+.2f}p", va="center", fontsize=9, color=c)
ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=9)
ax.set_xlabel("RLSD - GRPO (정확도 %p), 비짝 95% 구간")
ax.set_title("표 2의 이득은 MathVision만 구간이 0을 벗어난다\n(한 번의 실행, 벤치마크 문항 수만 고려한 가장 보수적 구간)", fontsize=10)
ax.set_xlim(-6, 10.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_rlsd_vs_grpo.png"), dpi=170); plt.close(fig)

# ---- 2. lambda 일정과 유효 배율
t = np.arange(0, 201)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for decay, c, lab_ in ((50, BLUE, "논문 5.1절: 50스텝에 걸쳐 0으로"), (60, ORANGE, "공개 스크립트: 60스텝")):
    hw = 0.2 * 0.5 * np.clip(1 - t / decay, 0, None)
    ax.fill_between(t, 1 - hw, 1 + hw, color=c, alpha=0.30, label=lab_)
    ax.plot(t, 1 + hw, color=c, lw=1.2); ax.plot(t, 1 - hw, color=c, lw=1.2)
ax.axhline(1, color=GREY, lw=1)
ax.axhline(1.1, color=GREY, lw=0.8, ls=":"); ax.axhline(0.9, color=GREY, lw=0.8, ls=":")
ax.text(150, 1.103, "감쇠 없는 lambda=0.5의 한계 [0.9, 1.1]", fontsize=8.5, color=GREY, ha="center")
ax.set_xlabel("학습 스텝"); ax.set_ylabel("토큰 이점 배율 (1-lambda)+lambda*clip(w)")
ax.set_ylim(0.88, 1.12)
ax.set_title("lambda를 0으로 줄이면 50~60스텝 뒤 RLSD의 이점은 GRPO와 같다\n(eps_w=0.2, lambda 초기값 0.5)", fontsize=10)
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_lambda_schedule.png"), dpi=170); plt.close(fig)

# ---- 3. 식 15 / 식 16 / 코드
w = np.exp(np.linspace(np.log(0.1), np.log(5), 400))
eps = 0.2
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=False)
for ax, A in zip(axs, (+1.0, -1.0)):
    e15 = A * np.clip(w, 1 - eps, 1 + eps)
    e16 = np.minimum(w * A, np.clip(w, 1 - eps, 1 + eps) * A)
    cd = A * ((1 - 0.5) + 0.5 * np.clip(w, 1 - eps, 1 + eps))
    ax.plot(w, np.abs(e15), color=BLUE, lw=2, label="식 15 (clip)")
    ax.plot(w, np.abs(e16), color=ORANGE, lw=1.6, ls="--", label="식 16 (min 형태)")
    ax.plot(w, np.abs(cd), color=GREY, lw=1.6, ls=":", label="Alg. 1과 코드, lambda=0.5")
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.2, 0.5, 0.8, 1.2, 2, 5]); ax.set_xticklabels(["0.1", "0.2", "0.5", "0.8", "1.2", "2", "5"]); ax.minorticks_off(); ax.set_xlabel("증거 가중치 w_t (로그 눈금)")
    ax.set_title(f"A = {A:+.0f}일 때 |토큰 이점|", fontsize=10)
    ax.set_ylim(0, 2.2 if A < 0 else 1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("식 16은 A>0에서 w<0.8, A<0에서 w>1.2일 때 클립되지 않는다", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_eq15_eq16.png"), dpi=170); plt.close(fig)
print("done")
