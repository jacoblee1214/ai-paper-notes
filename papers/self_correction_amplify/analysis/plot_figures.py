"""그래프 네 장(우리가 다시 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json, fig_values_results.json
실행: python3 -I plot_figures.py  -> ../report/figures/own_*.png (한글 폰트: Apple SD Gothic Neo 또는 Noto Sans CJK)"""
import json
import math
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
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, RED, GREY, ORANGE, GREEN = "#1f5fae", "#b3261e", "#7d8a99", "#e08a3c", "#3f7a3d"

# ---- 1. 방법 - Frozen 의 CHAIRs 차이(95% 구간), 백본별
rows = []  # (백본, 방법, 차이, 반폭)
q_se = math.sqrt(.07 * .93 / 1000)
rows += [("Qwen2.5-Omni\n(그림 4)", "L1 결합 피드백", .080 - .070, 1.96 * math.sqrt(2) * q_se, RED),
         ("Qwen2.5-Omni\n(그림 4)", "L2 텍스트 피드백", .070 - .070, 1.96 * math.sqrt(2) * q_se, ORANGE),
         ("Qwen2.5-Omni\n(그림 4)", "TIGER", .050 - .070, 1.96 * math.sqrt(q_se ** 2 + .05 * .95 / 1000) , BLUE)]
t14 = R["amplification_claim"]["cross_backbone_L1_vs_Frozen"]
tp = R["main_tests"]["table14"]["per_column"]
for bi, b in enumerate(("GPT-5.5", "Gemini 3.5 Flash", "Claude Haiku 4.5")):
    c = t14[b]["CHAIRs"]
    col = tp[f"{b} CHAIRs"]
    se_f = math.sqrt(c["Frozen"] * (1 - c["Frozen"]) / 1000)
    for name, key, colr in (("L1 결합 피드백", "L1", RED), ("L2 텍스트 피드백", "L2", ORANGE), ("TIGER", "TIGER", BLUE)):
        se_m = math.sqrt(c[key] * (1 - c[key]) / 1000)
        rows.append((b.replace(" ", "\n", 1), name, c[key] - c["Frozen"], 1.96 * math.sqrt(se_f ** 2 + se_m ** 2), colr))
fig, ax = plt.subplots(figsize=(7.4, 4.1))
backs = []
for r in rows:
    if r[0] not in backs:
        backs.append(r[0])
w = 0.26
for bi, b in enumerate(backs):
    for j, name in enumerate(("L1 결합 피드백", "L2 텍스트 피드백", "TIGER")):
        r = [x for x in rows if x[0] == b and x[1] == name][0]
        x = bi + (j - 1) * w
        ax.errorbar(x, r[2], yerr=r[3], fmt="o", color=r[4], capsize=3, label=name if bi == 0 else None)
        ax.text(x, r[2] + r[3] + .003, f"{r[2]:+.3f}", ha="center", fontsize=6.5, color=r[4])
ax.axhline(0, color="#222", lw=1)
ax.set_xticks(range(len(backs)))
ax.set_xticklabels(backs, fontsize=8)
ax.set_ylabel("CHAIRs 변화 (방법 - Frozen), 95% 구간")
ax.set_title("결합 피드백(L1)이 CHAIRs를 올린 백본은 4개 중 2개, L1 구간은 4개 모두 0을 포함(Claude·Gemini는 경계)", fontsize=8.8)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.text(0.99, 0.02, "구간: n=1000 이항 SE 가정, 짝지음 무시(독립 근사)", transform=ax.transAxes, ha="right", fontsize=6.5, color=GREY)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_l1_vs_frozen.png"), dpi=150)
plt.close(fig)

# ---- 2. McNemar 정확 p 대 불일치 쌍 수
from scipy import stats  # noqa: E402


def pcurve(k, dmax=140):
    ds = [d for d in range(k, dmax + 1) if (d - k) % 2 == 0]
    ps = []
    for d in ds:
        b = (d + k) // 2
        c = d - b
        ps.append(min(1.0, 2 * stats.binom.cdf(min(b, c), d, .5)))
    return ds, ps


fig, ax = plt.subplots(figsize=(7.2, 3.9))
d1, p1 = pcurve(10)
d2, p2 = pcurve(20)
ax.plot(d1, p1, color=RED, label="L1 대 L0, CHAIRs 80 대 70장 (순차이 10)")
ax.plot(d2, p2, color=BLUE, label="TIGER 대 Frozen, CHAIRs 50 대 70장 (순차이 20)")
ax.axhline(.05, color="#222", lw=.8, ls="--")
ax.text(138, .06, "p = 0.05", fontsize=7, ha="right")
ax.axvline(138.8, color=RED, lw=.8, ls=":")
ax.text(137, .55, "독립이면 기대\n불일치 약 139", fontsize=6.8, color=RED, ha="right")
ax.axvline(113, color=BLUE, lw=.8, ls=":")
ax.text(111, .15, "독립이면 약 113", fontsize=6.8, color=BLUE, ha="right")
ax.set_xlabel("불일치 쌍 수(한쪽만 환각인 이미지 수). 저자 결과 파일이 없어 알 수 없음")
ax.set_ylabel("정확 McNemar p (양측)")
ax.set_ylim(0, 1.02)
ax.set_title("불일치 쌍이 20(L1)·94(TIGER)보다 많으면 유의하지 않다", fontsize=9)
ax.legend(fontsize=7.3, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mcnemar_range.png"), dpi=150)
plt.close(fig)

# ---- 3. 그림 6(b) 사실 구성(PDF 벡터에서 읽음)
fb = R["fig6b_fact_composition"]
fig, ax = plt.subplots(figsize=(5.8, 4.1))
labels = ["Frozen (Y0)", "TIGER (YT)"]
parts = [("correct_in_GX", "참조 지지, GX에 있음", "#3f7a3d"), ("correct_not_in_GX", "참조 지지, GX에 없음", "#9bd29b"), ("wrong", "참조 그래프에 없음('wrong')", RED)]
bottoms = [0, 0]
for key, lab, col in parts:
    vals = [fb["frozen"][key], fb["tiger"][key]]
    ax.bar(labels, vals, bottom=bottoms, color=col, label=lab, width=.55)
    for i, v in enumerate(vals):
        ax.text(i, bottoms[i] + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if col != "#9bd29b" else "#222")
    bottoms = [b + v for b, v in zip(bottoms, vals)]
for i, t in enumerate(bottoms):
    ax.text(i, t + .2, f"합 {t:.2f}", ha="center", fontsize=8.5)
ax.set_ylabel("이미지당 사실 수 (그림 6b 막대, PDF 벡터에서 읽음)")
ax.set_ylim(0, 16)
ax.set_title(f"TIGER 출력은 추출 사실이 {abs(fb['total_change_pct']):.0f}% 적다", fontsize=9.3)
ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fig6b_composition.png"), dpi=150)
plt.close(fig)

# ---- 4. TIGER 대 가장 좋은 기준선의 z (해석 A)
items = []
for tname, tag in (("table2", "표 2"), ("table14", "표 14"), ("table3", "표 3"), ("table4", "표 4")):
    for c, v in R["main_tests"][tname]["per_column"].items():
        b = v["vs_best_baseline"]
        zA = b["zA"]
        sgn = 1 if b["tiger_better"] else -1
        items.append((f"{tag} {c} (vs {v['best_baseline']})", sgn * abs(zA), tag))
cols = {"표 2": BLUE, "표 14": GREEN, "표 3": ORANGE, "표 4": GREY}
items.reverse()
fig, ax = plt.subplots(figsize=(7.4, 9.0))
for i, (lab, z, tag) in enumerate(items):
    ax.barh(i, z, color=cols[tag], height=.7)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([x[0] for x in items], fontsize=6.3)
ax.axvline(1.96, color="#222", ls="--", lw=.8)
ax.axvline(-1.96, color="#222", ls="--", lw=.8)
ax.axvline(0, color="#222", lw=.8)
ax.set_xlabel("z (TIGER가 더 좋은 쪽이 +), ± 인쇄값을 평균의 SE로 본 근사. 점선 = ±1.96")
n_sig = sum(1 for _, z, _ in items if z > 1.96)
ax.set_title(f"가장 좋은 기준선 대비 TIGER: {len(items)}칸 중 {n_sig}칸만 z > 1.96", fontsize=9.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_vs_best_baseline.png"), dpi=150)
plt.close(fig)
n_sig = sum(1 for _, z, _ in items if z > 1.96)
print("items", len(items), "z>1.96:", n_sig)
