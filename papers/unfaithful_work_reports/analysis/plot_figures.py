"""recompute_results.json 에서 그래프 네 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"
CATC = {"A": BLUE, "B": GREEN, "C": ORANGE, "D": GREY}

# 1. 분류 체계: 하위 유형 빈도와 코더 일치도(kappa 대 AC1)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
sc = R["A_rq1"]["subtype_counts"]
codes = list(sc)
ax = axs[0]
ax.bar(codes, [sc[c] for c in codes], color=[CATC[c[0]] for c in codes])
for i, c in enumerate(codes):
    ax.text(i, sc[c] + 2, str(sc[c]), ha="center", fontsize=8)
ax.set_ylabel("청구항 수 (코딩된 339)"); ax.set_title("하위 유형 빈도: C(과장)가 69.3%", fontsize=10)
per = {r["code"]: r for r in R["A2_per_code"]}
ax = axs[1]
x = range(len(codes))
ax.plot(x, [per[c]["kappa"] for c in codes], "o-", color=BLUE, label="Cohen κ")
ax.plot(x, [per[c]["ac1"] for c in codes], "s--", color=ORANGE, label="Gwet AC1")
ax.plot(x, [per[c]["agree"] for c in codes], "^:", color=GREY, label="일치율")
ax.set_xticks(list(x)); ax.set_xticklabels(codes, fontsize=8); ax.set_ylim(0.6, 1.02)
ax.set_title("320쌍의 이진 일치도: 희소 코드는 κ만 낮게 나옴", fontsize=10); ax.legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "own_taxonomy.png", dpi=150); plt.close(fig)

# 2. 선택 깔때기와 RQ3 라벨 구성
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
fn = R["E_funnel"]["status"]
labels = ["selected", "semantic_drop", "resource_drop", "common_scope_\nexcluded", "material_drop"]
ko = ["선택", "의미 탈락", "자료 탈락", "범위 제외", "자료 불량"]
vals = [fn["selected"], fn["semantic_drop"], fn["resource_drop"], fn["common_scope_excluded"], fn["material_drop"]]
ax = axs[0]
ax.barh(ko[::-1], vals[::-1], color=[GREY, GREY, GREY, GREY, BLUE])
for i, v in enumerate(vals[::-1]):
    ax.text(v + 8, i, f"{v} ({100*v/1221:.1f}%)", va="center", fontsize=8)
ax.set_xlim(0, 1000); ax.set_title("RQ1 선택: Tang 외 주석 1,221건 중 297건(24.3%)", fontsize=10)
lab = R["C_rq3"]["labels"]
ax = axs[1]
parts = [lab["Faithful"], lab["Unfaithful"], lab["unresolved"]]
ax.bar(["RQ3 청구항 3,191"], [parts[0]], color=GREEN, label=f"Faithful {parts[0]}")
ax.bar(["RQ3 청구항 3,191"], [parts[1]], bottom=[parts[0]], color=RED, label=f"Unfaithful {parts[1]}")
ax.bar(["RQ3 청구항 3,191"], [parts[2]], bottom=[parts[0] + parts[1]], color=GREY, label=f"unresolved {parts[2]} (26.1%, 채점 제외)")
ax.set_ylim(0, 4300); ax.legend(fontsize=8, loc="upper right"); ax.set_ylabel("청구항 수"); ax.set_title("RQ3: 834건(26%)이 어느 쪽도 아님", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_funnel.png", dpi=150); plt.close(fig)

# 3. 보고서당 청구항 수에 따른 유병률
b = R["C_rate_by_claims_per_report"]
order = ["0", "1-3", "4-6", "7+"]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
vals = [b[k]["pct"] for k in order]
ax.bar([f"{k}개\n(n={b[k]['n']})" for k in order], vals, color=BLUE)
for i, v in enumerate(vals):
    ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
ov = R["C_rq3"]
ax.axhline(ov["affected_pct"], color=RED, ls="--", lw=1, label=f"전체 {ov['affected_pct']}% (Wilson {ov['affected_wilson'][0]}–{ov['affected_wilson'][1]})")
ax.set_ylim(0, 85); ax.set_ylabel("불충실 청구항 ≥1인 보고서 (%)"); ax.set_xlabel("보고서에 주석된 청구항 수")
ax.set_title("'보고서당 37.24%'는 청구항 수에 크게 좌우됨", fontsize=10); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "own_prevalence.png", dpi=150); plt.close(fig)

# 4. 탐지기 대 기준선과 unresolved 경보 민감도
D = R["D_rq4"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
ax = axs[0]
mets = [("정밀도", "unf_precision", "unf_precision_wilson"), ("재현율", "unf_recall", "unf_recall_wilson")]
for j, (nm, k, w) in enumerate(mets):
    for i, (m, col) in enumerate((("detector", BLUE), ("baseline", GREY))):
        v = D[m][k]; lo, hi = D[m][w]
        ax.bar(j + (i - 0.5) * 0.38, v, 0.36, color=col, yerr=[[v - lo], [hi - v]], capsize=3, label=("FaithDetector" if m == "detector" else "기준선") if j == 0 else None)
        ax.text(j + (i - 0.5) * 0.38, hi + 1.2, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["불충실 정밀도", "불충실 재현율"]); ax.set_ylim(40, 108); ax.set_ylabel("%"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("같은 2,356표적, Wilson 95%(보고서 군집 무시)", fontsize=10)
ax = axs[1]
s = R["D_precision_sensitivity"]
names = ["논문\n(unresolved 제외)", "unresolved 경보를\n오경보로", "unresolved 경보를\n참경보로"]
vv = [s["paper"], s["unresolved_alarm_counted_as_false_alarm"], s["unresolved_alarm_counted_as_true"]]
ax.bar(names, vv, color=[BLUE, RED, GREEN])
for i, v in enumerate(vv):
    ax.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylim(0, 110); ax.set_ylabel("탐지기 불충실 정밀도 (%)")
ax.set_title("탐지기 경보 1,020건 중 537건은 unresolved 위(채점 안 됨)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_detector.png", dpi=150); plt.close(fig)
print("ok")
