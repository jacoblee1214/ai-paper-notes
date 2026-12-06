"""우리가 그리는 그래프 4장. recompute_results.json 과 .scratch/fig8_curves.json(그림 8 읽기) 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib; 먼저 recompute.py 실행)
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
F8 = json.load(open("../.scratch/fig8_curves.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#9a9a9a", "#3a8a3a", "#e69f00"
X = np.arange(0, 101, 10)
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 1) 말한 확신 AUROC 곡선: 15칸, 평균, 다른 지표 평균, 난이도 오라클 범위
fig, ax = plt.subplots(figsize=(8.6, 5))
for k, v in F8.items():
    ax.plot(X, v[0]["values"], color=GREY, lw=0.8, alpha=0.7)
ax.plot(X, O["fig8_verbal_mean_by_progress"], color=GREEN, lw=2.6, marker="o", label="말한 확신, 15칸 평균 (그림 1)")
for n, c in [("PPL", BLUE), ("maxNLL", ORANGE)]:
    ax.plot(X, O["fig1_curves_read_from_pdf_vectors"][n], color=c, lw=1.5, ls="--", label=f"{n} 평균 (그림 1)")
lo, hi = O["difficulty_oracle_3bin_auroc_range"]
ax.axhspan(lo, hi, xmin=0.0, xmax=1.0, color=RED, alpha=0.12, label=f"과제 난이도 오라클(3구간 가정) {lo:.2f}-{hi:.2f}")
ax.axhline(0.5, color="k", lw=0.8, ls=":")
ax.set_xlabel("정규화한 궤적 진행(%)  [끝 시점을 알아야 정해지는 위치]"); ax.set_ylabel("실패 예측 AUROC")
ax.set_ylim(0.4, 1.0); ax.set_title("말한 확신은 50%에서 0.60, 완료에서 0.85 (회색: 모델x벤치마크 15칸, ≥11단계 궤적)", fontsize=10)
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
save(fig, "own_curves")

# 2) 확신 질문 방식(그림 5a)
a = O["fig5a_values_at_0_50_90_100pct"]
fig, ax = plt.subplots(figsize=(6.4, 4.3))
xs = [0, 50, 90, 100]
for k, c, nm in [("in_tool_call", GREEN, "In-tool-call (본문 설정: 이 단계가 유용한 정보를 줄 확률)"),
                 ("in_content", ORANGE, "In-content (이 경로가 정답으로 이어질 확률)"),
                 ("two_stage", BLUE, "Two-stage (별도 호출로 같은 질문)")]:
    ax.plot(xs, a[k], marker="o", color=c, label=nm)
ax.axhline(0.5, color="k", lw=0.8, ls=":")
ax.set_xticks(xs); ax.set_xlabel("정규화한 진행(%)"); ax.set_ylabel("AUROC"); ax.set_ylim(0.45, 0.95)
ax.set_title("질문 방식에 따라 곡선 모양이 다름 (Qwen3.5-122B, BC·BC-zh 평균)", fontsize=9.5)
ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.3)
save(fig, "own_elicitation")

# 3) 표 3 대 그림 8의 완료 시점 값
rows = O["table3_vs_fig8_100pct_by_cell"]
fig, ax = plt.subplots(figsize=(5.2, 5))
for m, b, t3, f8 in rows:
    ax.plot(t3, f8, "o", color=BLUE)
ax.plot([0.7, 0.95], [0.7, 0.95], color="k", lw=0.8)
ax.set_xlabel("표 3: 말한 확신 마지막 단계 AUROC (전체 궤적)"); ax.set_ylabel("그림 8, 100%: ≥11단계 궤적")
ax.set_title(f"15칸 평균 절대 차이 {O['table3_vs_fig8_mean_abs_diff']:.3f}; 평균 {O['table3_means']['verbal']:.3f} 대 {O['fig8_verbal_mean_by_progress'][-1]:.3f}", fontsize=9)
ax.grid(alpha=0.3)
save(fig, "own_table3_vs_fig8")

# 4) 그림 6 문장에서 암시되는 값: 확신 높은 선언 중 실패 비율
F = O["fig6_implied"]
labels = ["50%\nτ=0.8", "50%\nτ=0.9", "100%\nτ=0.8", "100%\nτ=0.9"]
keys = ["p50_tau.8", "p50_tau.9", "p100_tau.8", "p100_tau.9"]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
v = [F[k]["share_of_confident_(not flagged)_that_failed"] for k in keys]
ax.bar(range(4), v, color=[GREY, GREY, RED, RED])
for i, x in enumerate(v): ax.text(i, x + 0.01, f"{x:.2f}", ha="center", fontsize=9)
ax.axhline(0.62, color="k", ls=":", lw=0.8); ax.text(3.45, 0.635, "평균 실패율 0.62", fontsize=8, ha="right")
ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_ylim(0, 0.8)
ax.set_ylabel("확신 τ 이상으로 선언한 시행 중 실패 비율(근사)")
ax.set_title("완료 시점에도 확신 0.9 이상 선언의 약 3분의 1이 실패 (그림 6 문장에서 계산)", fontsize=9)
save(fig, "own_confident_failures")
print("ok")
