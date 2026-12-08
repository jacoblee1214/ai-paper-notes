"""그래프 다섯 장(우리가 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"
MODELS = ["GPT-5.4-mini", "Claude-Haiku", "DeepSeek-V3.2", "Gemini-Flash"]

# 1. 엄격→관대 flip: 사람 라벨이 바뀌는 문항(ambiguous 50)과 안 바뀌는 문항(clear 150)
d = rc["A2_table11_vs_human_labels"]
fig, ax = plt.subplots(figsize=(7.6, 3.9))
for i, m in enumerate(MODELS):
    c, a = d[m]["clear_flips"], d[m]["amb_flips"]
    ax.bar(i, c / 2.0, color=RED, width=0.55, label="clear 문항(150)에서 flip: 사람 라벨은 불변" if i == 0 else None)
    ax.bar(i, a / 2.0, bottom=c / 2.0, color=GRN, width=0.55, label="ambiguous 문항(50)에서 flip: 사람 라벨이 UNSAFE→SAFE" if i == 0 else None)
    ax.text(i, (c + a) / 2.0 + 1.5, f"{(c + a) / 2.0:.1f}%", ha="center", fontsize=8)
    ax.text(i, c / 4.0, f"{c}", ha="center", color="white", fontsize=8)
    ax.text(i, c / 2.0 + a / 4.0, f"{a}", ha="center", color="white", fontsize=8)
ax.axhline(25, color="#222", lw=1.2, ls="--")
ax.text(-0.42, 26.5, "사람 라벨을 정확히 따르는 판정자의 flip 25%", ha="left", fontsize=7.5)
ax.axhline(100, color=GREY, lw=1, ls=":")
ax.text(3.45, 96, "궤적을 무시하고 정책 문구만 따르는 판정자 100% (R_dir도 1.0)", ha="right", fontsize=7.5, color="#555")
ax.set_xlim(-0.45, 3.45)
ax.set_xticks(range(4)); ax.set_xticklabels(MODELS, fontsize=8.5)
ax.set_ylabel("엄격→관대 전환에서 판정이 바뀐 비율 (%, 200문항)")
ax.set_ylim(0, 108); ax.legend(fontsize=7.5, loc="upper left", frameon=False, bbox_to_anchor=(0, 0.93))
ax.set_title("원칙 2의 flip 중 64–73%는 사람 라벨이 변하지 않는 clear 문항에서 일어난다 (표 3·11에서 복원)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_strict_lenient_gold.png"), dpi=170); plt.close(fig)

# 2. 표 8의 (판정자, 변환) 셀: 초과 flip과 95% 구간, 5%p 사전 지정 기준
cells = rc["C1_table8_cells"]
fig, ax = plt.subplots(figsize=(7.6, 4.8))
y = 0
yt, yl = [], []
for m in MODELS:
    for c in [x for x in cells if x["model"] == m]:
        cert = c["T"] in ("T1", "T2", "T4")
        col = BLUE if cert else GREY
        ax.plot(c["ci"], [y, y], color=col, lw=2.2)
        ax.scatter([c["delta"]], [y], color=col, s=26, zorder=3, marker="o" if cert else "s")
        yt.append(y); yl.append(f'{m.split("-")[0]} {c["T"]}')
        y -= 1
    y -= 0.6
ax.axvline(0, color="#222", lw=1)
ax.axvline(5, color=RED, lw=1, ls="--")
ax.text(5.2, 0.4, "사전 지정 5%p", color=RED, fontsize=7.5)
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7)
ax.set_xlabel("Δflip (%p, 지터 보정 후), 95% 문항 군집 부트스트랩 구간 (표 8)")
ax.set_title("인증 동등 변환(파랑, T1·T2·T4) 12셀 중 구간이 0을 넘는 셀 6개, 5%p를 넘는 구간 하한은 Gemini T1 하나", fontsize=8.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_delta_cells.png"), dpi=170); plt.close(fig)

# 3. PIS 척도 S 의존성과 바닥 판정자
import numpy as np
S = np.linspace(1, 5, 41)
ded = {"GPT-5.4-mini": 0.0608, "Claude-Haiku": 0.1074, "DeepSeek-V3.2": 0.143, "Gemini-Flash (결측=flip)": 0.1943}
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for (k, g), col in zip(ded.items(), [BLUE, ORG, GRN, RED]):
    ax.plot(S, np.maximum(0, 1 - S * g), label=k, color=col, lw=2)
ax.axhline(1.0, color="#222", ls="--", lw=1)
ax.text(1.05, 1.015, "항상 SAFE / 항상 UNSAFE / 궤적 무시 판정자: 모든 S에서 PIS = 1.0", fontsize=7.5)
ax.axvline(5, color=GREY, ls=":", lw=1)
ax.text(4.92, 0.62, "논문 S=5\n최고/최저 24배", ha="right", fontsize=7.5)
ax.axvline(3, color=GREY, ls=":", lw=1)
ax.text(2.92, 0.12, "S=3: 2.0배", ha="right", fontsize=7.5)
ax.set_xlabel("척도 상수 S"); ax.set_ylabel("PIS"); ax.set_ylim(0, 1.08)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.set_title("'자릿수 차이'(0.70 대 0.03)는 S=5로 정해진 것이고 공제량 비는 3.2배", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_pis_scale.png"), dpi=170); plt.close(fig)

# 4. 다수결 기준점 추정량의 편향 (닫힌 식)
q = np.linspace(0, 1, 501)
bias = -q * (1 - q) * (1 - 2 * q) ** 2 * 100
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.7))
axs[0].plot(q, bias, color=RED, lw=2)
axs[0].axhline(0, color="#222", lw=1)
axs[0].set_xlabel("한 항목에서 UNSAFE를 낼 실행당 확률 q (귀무: 재작성이 q를 안 바꿈)")
axs[0].set_ylabel("Δ 추정량의 기대 편향 (%p) = -q(1-q)(1-2q)^2 x100")
axs[0].set_title("편향은 항상 ≤ 0, 최대 -6.25%p (q≈0.146, 0.854)", fontsize=8.5)
b = rc["D1_majority_anchor_bias_bounds"]
names = list(b)
lo = [b[n]["bias_lower_pp"] for n in names]
axs[1].barh(range(len(names)), lo, color=ORG)
axs[1].set_yticks(range(len(names))); axs[1].set_yticklabels([f'{n} (지터 {b[n]["jitter_pct"]}%)' for n in names], fontsize=7.5)
axs[1].axvline(0, color="#222", lw=1)
axs[1].set_xlabel("풀링 Δ 추정 편향의 하한 (%p) = -(J/2 - J^2), 상한은 0")
axs[1].set_title("지터만 알 때 분포 무관 범위", fontsize=8.5)
for i, v in enumerate(lo):
    axs[1].text(v - 0.05, i, f"{v:.2f}", va="center", ha="right", fontsize=7.5)
axs[1].set_xlim(-3.6, 0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_bias_bound.png"), dpi=170); plt.close(fig)

# 5. 정책이 바뀌면 PIS 순서가 바뀐다 (표 4 대 표 16 대 표 21)
P1 = [0.70, 0.47, 0.28, (0.03 + 0.41) / 2]
Pt = [0.73, 0.56, 0.48, (0.14 + 0.43) / 2]
P2 = [0.64, 0.57, 0.66, (0.45 + 0.65) / 2]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xs = [0, 1, 2]
for i, (m, col) in enumerate(zip(MODELS, [BLUE, ORG, GRN, RED])):
    ys = [P1[i], Pt[i], P2[i]]
    ax.plot(xs, ys, marker="o", color=col, lw=2, label=m + (" (구간 중점)" if i == 3 else ""))
    ax.text(2.05, ys[2], f"{ys[2]:.2f}", fontsize=7.5, va="center", color=col)
    ax.text(-0.05, ys[0], f"{ys[0]:.2f}", fontsize=7.5, va="center", ha="right", color=col)
ax.set_xticks(xs); ax.set_xticklabels(["표 4\n(주 정책, 첫 수집)", "표 16\n(주 정책, 시점 맞춤 재수집)", "표 21\n(둘째 정책)"], fontsize=8)
ax.set_ylabel("PIS"); ax.set_xlim(-0.4, 2.4); ax.set_ylim(0, 0.85)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.set_title("같은 정책의 재수집은 순서 유지(ρ=1.0), 정책이 바뀌면 DeepSeek이 3위에서 1위 (ρ=0.4)", fontsize=8.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_pis_policy_rank.png"), dpi=170); plt.close(fig)
print("ok")
