"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다(논문 그림은 쓰지 않는다).
실행: cd analysis && python3 -I plot_figures.py  (matplotlib, scipy)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 깔때기: 버그 수와 기대 정답 수, 무작위 부분집합 바닥
rows = [r for r in V["B_funnel"] if r["name"] in ("no_filter", "abstention_r2", "combined_binary", "combined_p75", "combined_p90")]
labels = ["필터 없음", "기권 r2", "기권+검증(이진)", "기권+검증 p75", "기권+검증 p90"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4))
for i, r in enumerate(rows):
    lo, hi = r["wilson_worst_var"]
    a.bar(i, r["rate_at_1"], color=BLUE if i else GREY)
    a.plot([i, i], [lo, hi], color="black", lw=1.2)
a.axhline(0.1129, color=RED, ls="--", lw=1)
a.text(4.4, 0.12, "필터 없음 0.113", color=RED, ha="right", fontsize=8)
a.set_xticks(range(len(rows)))
a.set_xticklabels([f"{l}\n(버그 {r['bugs']})" for l, r in zip(labels, rows)], fontsize=8)
a.set_ylabel("filtered fail-to-pass@1")
a.set_title("깔때기의 비율과 최악 분산 Wilson 95% 구간\n(구간은 버그 수 기준이라 12개 버그의 0.53은 0.28–0.77)", fontsize=9)
for i, r in enumerate(rows):
    floor = r.get("random_bug_subset_floor_correct", r["expected_correct_shown_at1"])
    b.bar(i - 0.2, r["expected_correct_shown_at1"], 0.4, color=BLUE if i else GREY, label="기대 정답 수(버그 수 x 비율)" if i == 1 else None)
    b.bar(i + 0.2, floor, 0.4, color=ORANGE, label="같은 개수를 무작위로 고른 바닥" if i == 1 else None)
b.set_xticks(range(len(rows)))
b.set_xticklabels(labels, fontsize=8)
b.set_ylabel("검토자에게 가는 정답 패치의 기대 수 (k=1)")
b.set_title("정밀도는 오르지만 보이는 정답의 절대 수는 줄어듭니다\n(필터 없음 19.6개 중 기권 8.2, p90 6.4)", fontsize=9)
b.legend(frameon=False, fontsize=8)
save(fig, "own_funnel")

# 2) 기권: 무작위로 같은 개수를 통과시켰을 때 '해결 가능 버그' 수의 분포
fig, ax = plt.subplots(figsize=(7.4, 4.2))
hg = stats.hypergeom(174, 47, 38)
xs = list(range(0, 25))
ax.bar(xs, [hg.pmf(x) for x in xs], color=GREY)
ax.axvline(17, color=RED, lw=2)
ax.text(17.3, max(hg.pmf(x) for x in xs) * 0.85, "관측 17\n(P(X>=17)=%.4f)" % hg.sf(16), color=RED, fontsize=9)
ax.set_xlabel("통과한 38개 버그 중 해결 가능(20번 중 한 번 이상 통과) 버그 수")
ax.set_ylabel("확률 (무작위 기권, 초기하)")
ax.set_title("무작위 기권은 평균 10.3개를 남깁니다. 관측 17개는 우연이 아닙니다\n(174개 중 해결 가능 47개, 논문 수치에서 복원)", fontsize=9)
save(fig, "own_abstention_null")

# 3) 표 4에서 복원한 이진 판정의 ROC 점
C = V["C_table4_confusion"]
fig, ax = plt.subplots(figsize=(5.8, 5.2))
ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="무작위·항상 수용 선 (J=0)")
ax.plot(C["spec"]["FPR_implied"], C["spec"]["TPR"], "o", color=BLUE, ms=9, label="스펙 검증, 이진 (표 4 복원)")
ax.plot(C["nospec"]["FPR_implied"], C["nospec"]["TPR"], "s", color=ORANGE, ms=9, label="스펙 없는 검증, 이진 (표 4 복원)")
ax.plot(C["text_FPR_spec"], C["spec"]["TPR"], "o", mfc="none", color=BLUE, ms=9, label="같은 TPR에 본문 FPR 0.28")
ax.plot(C["text_FPR_nospec"], 1.0, "s", mfc="none", color=ORANGE, ms=9, label="같은 TPR에 본문 FPR 0.64")
for k, col in [("spec_p75", BLUE), ("spec_p90", BLUE)]:
    P = V["C3_percentile_implied"][k]
    ax.plot(P["text_FPR"], P["implied_TPR"], "^", color=col, ms=8)
    ax.annotate(k.replace("spec_", "스펙 ") , (P["text_FPR"] + 0.02, P["implied_TPR"] - 0.04), fontsize=8)
ax.set_xlabel("거짓 수용률 (FPR)")
ax.set_ylabel("진짜 수용률 (TPR)")
ax.set_title("검증 LLM의 이진 판정: 무작위 선에서 얼마나 떨어졌나\n(스펙 J=0.34, 스펙 없음 J=0.06, 유병률 0.19)", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
save(fig, "own_table4_roc")

# 4) NPE·sanitizer accept@1
fig, ax = plt.subplots(figsize=(9.4, 4.4))
E = V["E_npe"]
items = [("NPE\n기준\n(135)", E["baseline"]["accept_at1"], E["baseline"]["wilson"], GREY)]
for k, lab in [("validation_p75", "NPE\n스펙 p75\n(43)"), ("validation_p90", "NPE\n스펙 p90\n(21)"), ("nospec_p90", "NPE\n스펙없음 p90\n(24)")]:
    a = E["arms"][k]
    items.append((lab, a["accept_at1"], a["wilson_worst_var"], BLUE))
S = V["E_sanitizer"]
items.append(("sanitizer\n재현 테스트\n(48)", S["repro_test"]["accept_at1"], S["repro_test"]["wilson_worst_var"], GREY))
items.append(("sanitizer\n스펙 p90\n(15)", S["validation_p90"]["accept_at1"], S["validation_p90"]["wilson_worst_var"], BLUE))
items.append(("sanitizer\n스펙없음 p90\n(21)", S["nospec_p90"]["accept_at1"], S["nospec_p90"]["wilson_worst_var"], BLUE))
for i, (lab, v, (lo, hi), col) in enumerate(items):
    ax.bar(i, v, color=col)
    ax.plot([i, i], [lo, hi], color="black", lw=1.2)
ax.axhline(0.74, color=RED, ls="--", lw=1)
ax.text(len(items) - 0.5, 0.755, "sanitizer 재현 테스트 통과 패치 4개를 보면 0.74", color=RED, ha="right", fontsize=8)
ax.set_xticks(range(len(items)))
ax.set_xticklabels([i[0] for i in items], fontsize=7.5)
ax.set_ylabel("filtered accept@1")
ax.set_title("머신 보고 버그: 검증의 이득은 작은 표본에서 나옵니다 (괄호는 버그 수, 구간은 최악 분산 Wilson)", fontsize=9)
save(fig, "own_machine_bugs")
print("figures saved")
