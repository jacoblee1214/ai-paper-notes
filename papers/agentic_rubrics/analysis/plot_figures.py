"""표 전사값과 재계산 결과에서 그래프 세 장을 그린다(matplotlib). 실행: 이 폴더에서 python3 -I plot_figures.py
논문 그림은 쓰지 않고 모두 다시 그린다(그림 3은 막대 높이를 픽셀에서 읽은 값으로 다시 그림)."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import table_data as T

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
RC = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
F3 = json.loads((HERE / "fig3_extract_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

# 1) Best@16과 Wilson 95% 구간 (문항 500개, 짝 없음), 무작위·오라클 기준선
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=False)
names = ["Self-Consistency", "Agentic Tests", "Agentic Patch Similarity", "Patch Classifier", "Agentic Rubrics"]
short = ["자기 일관성", "에이전트 테스트", "에이전트 패치 유사도", "패치 분류기", "에이전트 루브릭"]
for gi, (ax, g) in enumerate(zip(axes, ["Qwen3-32B", "Qwen3-Coder-30B-A3B"])):
    key = ["Qwen3-32B", "Qwen3-Coder"][gi]
    ys = np.arange(len(names))
    for y, nm in zip(ys, names):
        v = T.FIG2[nm][gi]; lo, hi = SG["wilson"][key][nm]["wilson95"]
        c = BLUE if nm == "Agentic Rubrics" else GREY
        ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt="o", color=c, capsize=3, lw=1.4)
        ax.text(hi + 0.4, y, f"{v:.1f}", va="center", fontsize=8)
    ax.axvline(T.FIG2["Random Pass@16"][gi], color=RED, lw=1, ls="--"); ax.axvline(T.FIG2["Oracle Pass@16"][gi], color=GREEN, lw=1, ls="--")
    ax.text(T.FIG2["Random Pass@16"][gi], len(names) - 0.35, "무작위", color=RED, fontsize=8, ha="center")
    ax.text(T.FIG2["Oracle Pass@16"][gi], len(names) - 0.35, "오라클", color=GREEN, fontsize=8, ha="center")
    ax.set_yticks(ys); ax.set_yticklabels(short if gi == 0 else [""] * 5, fontsize=8.5)
    ax.set_title(f"생성기 {g}", fontsize=10); ax.set_xlabel("Best@16 해결률 (%), 95% Wilson 구간(문항 500)")
    ax.grid(axis="x", alpha=0.3); ax.set_ylim(-0.6, len(names) - 0.1)
fig.tight_layout(); fig.savefig(FIG / "own_best16_ci.png", dpi=150); plt.close(fig)

# 2) 그림 3 다시 그리기: 루브릭 점수 분포(해결/실패 롤아웃 각각 100%로 정규화), 문턱 0.7
edges = np.array(F3["bin_edges"]); mid = (edges[:-1] + edges[1:]) / 2
fail = np.array(F3["fail_pct"]); pas = np.array(F3["pass_pct"])
fig, ax = plt.subplots(figsize=(8.4, 3.8))
w = 0.017
ax.bar(mid - w / 1.8, fail, width=w, color=RED, label="GT 테스트 실패 롤아웃")
ax.bar(mid + w / 1.8, pas, width=w, color=GREEN, label="GT 테스트 통과 롤아웃")
ax.axvline(0.7, color="black", ls="--", lw=1)
f = RC["fig3"]; t = f["threshold_table"]["0.7"]
ax.text(0.695, 31, f"문턱 0.7: 실패 롤아웃의 {100*t['FPR(실패 패치 수용)']:.0f}%가 수용,\n통과 롤아웃의 {100*f['pass_rollouts_below_0.7']:.0f}%가 기각\n(해결 비율 22.6% 가정 시 수용 중 {100*t['수용 중 실패 비율']:.0f}%가 실패)", ha="right", fontsize=8.5)
ax.set_xlabel("루브릭 점수 (Sonnet-4.5 루브릭, Qwen3-32B 롤아웃)"); ax.set_ylabel("해당 집단 안 비율 (%)")
ax.set_title("논문 그림 3의 막대 높이를 픽셀에서 읽어 다시 그림 (근사, 막대당 약 ±0.2%p)", fontsize=9.5)
ax.legend(loc="upper left", fontsize=8.5); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_fig3_reread.png", dpi=150); plt.close(fig)

# 3) 짝지은 McNemar 민감도: 불일치 문항 수 D에 따른 p (루브릭 대 패치 분류기)
from scipy.stats import norm
Ds = np.linspace(20, 260, 200)
fig, ax = plt.subplots(figsize=(8.4, 3.8))
for lab, delta, c, key in [("Qwen3-32B (+3.5%p = 17.5문항)", 17.5, BLUE, 0), ("Qwen3-Coder (+4.0%p = 20문항)", 20.0, ORANGE, 1)]:
    ax.plot(Ds, 2 * (1 - norm.cdf(delta / np.sqrt(Ds))), color=c, label=lab)
    row = [r for r in SG["paired_sensitivity"] if r["comparison"].endswith("Patch Classifier") and r["comparison"].startswith(["Qwen3-32B", "Qwen3-Coder"][key])][0]
    d1, d2 = row["scenarios"][1]["D_ind"], row["scenarios"][0]["D_ind"]
    ax.axvspan(min(d1, d2), max(d1, d2), color=c, alpha=0.15)
ax.axhline(0.05, color="black", lw=0.8, ls="--"); ax.text(255, 0.057, "p = 0.05", ha="right", fontsize=8.5)
ax.set_yscale("log"); ax.set_ylim(1e-3, 1.0)
ax.set_yticks([0.001, 0.01, 0.05, 0.1, 0.3, 1.0]); ax.set_yticklabels(["0.001", "0.01", "0.05", "0.1", "0.3", "1"]); ax.minorticks_off()
ax.set_xlabel("두 검증기의 선택이 갈리는 문항 수 D (모름)"); ax.set_ylabel("짝지은 McNemar p (정규 근사)")
ax.set_title("음영: 두 규칙이 독립이라 둘 때의 D 범위. 이보다 D가 작으면(검증기가 자주 같은 패치를 고르면) p가 더 작다", fontsize=8.8)
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "own_paired_sensitivity.png", dpi=150); plt.close(fig)
print("wrote", [p.name for p in FIG.glob("own_*.png")])
