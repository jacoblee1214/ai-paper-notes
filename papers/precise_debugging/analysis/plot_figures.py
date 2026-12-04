"""그래프 세 장(matplotlib): report/figures/own_*.png. 입력은 analysis/*_results.json. 저장소 루트에서 python3 -I precise_debugging/analysis/plot_figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for f in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(ROOT, "analysis/pdb_results.json")))
C = json.load(open(os.path.join(ROOT, "analysis/cap_results.json")))
S = json.load(open(os.path.join(ROOT, "analysis/stray_bracket_results.json")))
BLUE, RED, GREY, GREEN = "#1f5fae", "#c0392b", "#7a7870", "#2e7d4f"

# 1) 단위 대 정밀도 (Single, 군집 부트스트랩 95% 구간)
t = R["table_single"]
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for m, v in t.items():
    x, y = v["unit"]["mean"], v["prec"]["mean"]
    col = RED if m == "Kimi-K2.6" else BLUE
    ax.errorbar(x, y, xerr=[[x - v["unit"]["cl_lo"]], [v["unit"]["cl_hi"] - x]], yerr=[[y - v["prec"]["cl_lo"]], [v["prec"]["cl_hi"] - y]],
                fmt="o", color=col, ecolor=col, alpha=0.9, capsize=2, ms=5)
    off = {"Gemini-2.5-Pro": (5, -11), "Gemini-3.1-Pro": (5, -11)}.get(m, (5, 4))
    ax.annotate(m, (x, y), textcoords="offset points", xytext=off, fontsize=7.5)
k = S["kimi_k26_correction"]
ax.plot([k["unit_reported"], k["unit_if_hit_like_nonhit"]], [k["prec_reported"], k["prec_without_bracket_line"]], "--", color=RED, lw=1)
ax.plot(k["unit_if_hit_like_nonhit"], k["prec_without_bracket_line"], "o", mfc="none", color=RED, ms=7)
ax.annotate("K2.6 ']' 첫 줄 보정(추정)", (k["unit_if_hit_like_nonhit"], k["prec_without_bracket_line"]), textcoords="offset points", xytext=(6, -12), fontsize=7.5, color=RED)
ax.set_xlabel("단위 테스트 통과율 (%)"); ax.set_ylabel("편집 정밀도 (%)")
ax.set_title("PDB-Single 5,751문항: 통과율과 정밀도 (95% 구간은 원문 과제 단위 군집 부트스트랩)", fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_unit_vs_precision.png"), dpi=200); plt.close(fig)

# 2) 버그 수 k에 따른 정밀도: 전체 평균과 같은 편집 크기 구간
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ks = [1, 2, 3, 4]
ax.plot(ks, [C["by_k"][str(k)]["mean_prec"] for k in ks], "k-o", lw=2, label="전체 평균")
cols = ["#7fb2e5", "#3d86c6", "#1f5fae", "#0f3a73"]
for (lab, d), c in zip(C["prec_by_npred_bin_and_k"].items(), cols):
    ax.plot(ks, [d[str(k)]["prec"] for k in ks], "--s", color=c, ms=4, label=f"예측 편집 {lab.split()[1]}줄만")
ax.set_xticks(ks); ax.set_xlabel("주입 버그 수 k"); ax.set_ylabel("편집 정밀도 (%)")
ax.set_title("같은 크기의 편집이라도 k가 클수록 정밀도가 오릅니다 (신용 상한 k x 3줄)", fontsize=9)
ax.grid(alpha=0.25); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_k_confound.png"), dpi=200); plt.close(fig)

# 3) 통과한 패치 중 정밀도 < 0.5 비율 (임계값 변경에도 순위 유지)
c5 = R["pass_prec_lt_0.5_ci"]; c25 = R["pass_prec_lt_0.25_ci"]
order = sorted(c5, key=lambda m: c5[m]["point"])
fig, ax = plt.subplots(figsize=(7.2, 4.8))
y = range(len(order))
for i, m in enumerate(order):
    p, lo, hi = c5[m]["point"] * 100, c5[m]["ci"][0] * 100, c5[m]["ci"][1] * 100
    ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt="o", color=BLUE, capsize=2, ms=5)
    ax.plot(c25[m]["point"] * 100, i, "s", color=GREEN, ms=4)
ax.set_yticks(list(y)); ax.set_yticklabels(order, fontsize=8)
ax.set_xlabel("통과한 패치 중 정밀도가 임계값 미만인 비율 (%)")
ax.set_title("통과했지만 과하게 고친 패치: 파랑 정밀도 < 0.5 (95% 구간), 초록 정밀도 < 0.25", fontsize=9)
ax.grid(alpha=0.25, axis="x")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_overedit_share.png"), dpi=200); plt.close(fig)
print("figures written")
