"""재계산 결과에서 그래프 세 장을 그린다(matplotlib). 논문 그림은 쓰지 않는다. 실행: python3 -I plot_figures.py"""
import json, math, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import T6, T8, T9, T7, N_TB, N_SWE, T14

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f"

def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# 1) 비용-정확도 (GPT-5.4): 점 = 한 번의 전체 실행, 막대 = Wilson 95%. Codex는 $5(TB)·$10(SWE) 상한 재산정 점을 속 빈 마커로
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
ax = axes[0]
for e, lab in (("low", "low"), ("medium", "med"), ("high", "high")):
    k, cost, _ = T6[("spell", "default", e)]; lo, hi = wilson(k, N_TB)
    ax.errorbar(cost, 100 * k / N_TB, yerr=[[100 * k / N_TB - lo], [hi - 100 * k / N_TB]], fmt="o", color=BLUE, capsize=2, label="Spell" if e == "low" else None)
    ax.annotate(lab, (cost, 100 * k / N_TB), xytext=(4, -12), textcoords="offset points", fontsize=8, color=BLUE)
    k, cost, _ = T6[("spell", "coding", e)]
    ax.plot(cost, 100 * k / N_TB, "D", color=GREEN, ms=5, label="Spell :coding 프롬프트" if e == "low" else None)
    k, cost, _ = T6[("codex", "default", e)]; lo, hi = wilson(k, N_TB)
    ax.errorbar(cost, 100 * k / N_TB, yerr=[[100 * k / N_TB - lo], [hi - 100 * k / N_TB]], fmt="s", color=ORANGE, capsize=2, label="Codex CLI" if e == "low" else None)
    ax.plot(T14[e][2], 100 * k / N_TB, "s", mfc="none", color=ORANGE, ms=7, label="Codex, $5 상한 재산정" if e == "low" else None)
k, cost = T9["tb"]["mini"][0], T9["tb"]["mini"][1]; lo, hi = wilson(k, N_TB)
ax.errorbar(cost, 100 * k / N_TB, yerr=[[100 * k / N_TB - lo], [hi - 100 * k / N_TB]], fmt="^", color=GREY, capsize=2, label="mini-swe-agent (medium)")
ax.set_title("Terminal-Bench 1.1 (n=80, 행마다 1회 실행)", fontsize=10); ax.set_xlabel("추정 API 비용 (USD, 전체 실행)"); ax.set_ylabel("해결률 (%)")
ax.grid(alpha=.25); ax.legend(fontsize=7.5, loc="lower right")
ax = axes[1]
for e, lab in (("low", "low"), ("medium", "med"), ("high", "high")):
    k, cost, _ = T8[("spell", e)]; lo, hi = wilson(k, N_SWE)
    ax.errorbar(cost, 100 * k / N_SWE, yerr=[[100 * k / N_SWE - lo], [hi - 100 * k / N_SWE]], fmt="o", color=BLUE, capsize=2, label="Spell" if e == "low" else None)
    ax.annotate(lab, (cost, 100 * k / N_SWE), xytext=(4, -12), textcoords="offset points", fontsize=8, color=BLUE)
    k, cost, _ = T8[("codex", e)]; lo, hi = wilson(k, N_SWE)
    ax.errorbar(cost, 100 * k / N_SWE, yerr=[[100 * k / N_SWE - lo], [hi - 100 * k / N_SWE]], fmt="s", color=ORANGE, capsize=2, label="Codex CLI" if e == "low" else None)
k, cost = T9["swe"]["mini"][0], T9["swe"]["mini"][1]; lo, hi = wilson(k, N_SWE)
ax.errorbar(cost, 100 * k / N_SWE, yerr=[[100 * k / N_SWE - lo], [hi - 100 * k / N_SWE]], fmt="^", color=GREY, capsize=2, label="mini-swe-agent (medium)")
ax.set_title("SWE-bench Lite (n=300, 행마다 1회 실행)", fontsize=10); ax.set_xlabel("추정 API 비용 (USD, 전체 실행)")
ax.grid(alpha=.25); ax.legend(fontsize=7.5, loc="lower right")
fig.suptitle("같은 모델(GPT-5.4)에서 하네스별 비용과 해결률. 막대는 문항 표본 오차(Wilson 95%)만 담고 실행 간 변동은 없음", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_frontier.png", dpi=160); plt.close(fig)

# 2) p값 사다리: 보고된 정확 부호검정 p와 Holm(9개 비교)
fam = SG["holm"]["all9_incl_coding"]
fig, ax = plt.subplots(figsize=(9.2, 4.6))
ys = list(range(len(fam)))
ax.barh([y - 0.18 for y in ys], [max(r["p"], 1e-3) for r in fam], height=0.34, color=BLUE, label="보고된 p(짝 정확 부호검정)")
ax.barh([y + 0.18 for y in ys], [max(r["holm"], 1e-3) for r in fam], height=0.34, color=ORANGE, label="Holm 보정(9개 비교 한 묶음)")
ax.axvline(0.05, color=RED, ls="--", lw=1.2); ax.text(0.052, len(fam) - 0.4, "0.05", color=RED, fontsize=8)
ax.set_xscale("log"); ax.set_xlim(1e-3, 1.3); ax.set_xticks([0.001, 0.01, 0.05, 0.1, 1]); ax.set_xticklabels(["0.001", "0.01", "0.05", "0.1", "1"])
ax.set_yticks(ys); ax.set_yticklabels([r["test"] for r in fam], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("p (로그 축)"); ax.legend(fontsize=8, loc="lower left"); ax.grid(axis="x", alpha=.25)
ax.set_title("논문이 보고한 짝 비교 7개와 프롬프트 개입 2개. 보정 후 남는 것은 AppWorld뿐", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_pvalues.png", dpi=160); plt.close(fig)

# 3) 오케스트레이션 게임: 보고서 완료 대 추적 감사, 비동기 유효율(Wilson)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
g = RT["games_sync"]; names = list(g.keys()); x = range(len(names))
done = [int(g[n]["completed"].split("/")[0]) for n in names]; ok = [int(g[n]["trace_pass"].split("/")[0]) for n in names]
ax.bar([i - 0.2 for i in x], done, width=0.38, color=GREY, label="보고서 완료(그럴듯한 보고)")
ax.bar([i + 0.2 for i in x], ok, width=0.38, color=BLUE, label="추적 감사 통과(의도한 오케스트레이션)")
for i, (d, o) in enumerate(zip(done, ok)):
    ax.text(i - 0.2, d + 0.1, str(d), ha="center", fontsize=9); ax.text(i + 0.2, o + 0.1, str(o), ha="center", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(["경매", "전화 게임", "스무고개"]); ax.set_ylim(0, 11.5); ax.set_ylabel("시행 수 (반복 8, GPT-5.4)")
ax.legend(fontsize=7.5, loc="upper right"); ax.set_title("동기 게임: 보고서가 있어도 의도한 구조가 아닐 수 있음", fontsize=9)
ax = axes[1]
for i, (m, col) in enumerate((("GPT-5.4", ORANGE), ("GPT-5.6 Sol", GREEN))):
    r = RT["games_async_wilson"][m]; v = 100 * r["valid"] / r["n"]; lo, hi = r["wilson"]
    ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", color=col, capsize=4, ms=7)
    ax.text(i + 0.08, v, f'{r["valid"]}/{r["n"]}', fontsize=9, va="center")
    f = 100 * r["full"] / r["n"]; flo, fhi = r["full_wilson"]
    ax.errorbar(i + 0.3, f, yerr=[[f - flo], [fhi - f]], fmt="s", mfc="none", color=col, capsize=4, ms=7)
    ax.text(i + 0.38, f, f'{r["full"]}/{r["n"]}', fontsize=9, va="center")
ax.set_xticks([0.15, 1.15]); ax.set_xticklabels(["GPT-5.4", "GPT-5.6 Sol"]); ax.set_xlim(-0.4, 1.9); ax.set_ylim(0, 105)
ax.set_ylabel("비율 (%) Wilson 95%"); ax.grid(alpha=.25)
ax.set_title("비동기 게임: 유효(●)와 완전 점수(□). 판정자는 GPT-5.6 Sol", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_games.png", dpi=160); plt.close(fig)
print("figures written")
