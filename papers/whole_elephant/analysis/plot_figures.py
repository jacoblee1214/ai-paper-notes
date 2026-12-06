"""그래프 세 장(우리가 다시 그림): 에이전트 수준 대 최빈 유형 기준선, 관측 절제의 절대·상대 차이, 단계 수준 대 상수 단계 기준선."""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from table_data import *
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "report", "figures")
R = json.load(open(os.path.join(HERE, "recount_tables_results.json")))
SYS = ["Captain-Agent", "Magentic-One", "SWE-Agent"]

def wilson(k, n, z=1.959964):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h, c+h

# 1 에이전트 수준
fig, ax = plt.subplots(figsize=(7.2, 4))
w = 0.26
for i, s in enumerate(SYS):
    n = N[s]
    for j, (lab, col, c) in enumerate((("All-at-Once", "#8aa6c9", 0), ("Static Agentic", "#1f5fae", 3))):
        v = T2[(s, "GT")][c][0]; k = round(v/100*n); lo, hi = wilson(k, n)
        ax.bar(i+(j-0.5)*w, v, w, color=col, label=lab if i == 0 else None)
        ax.errorbar(i+(j-0.5)*w, v, yerr=[[v-100*lo], [100*hi-v]], color="k", capsize=3, lw=1)
    m = FIG4_MAJ[s][1]
    ax.hlines(m, i-0.4, i+0.4, colors="#c0392b", lw=2.2, label="항상 최빈 에이전트 유형 (그림 4)" if i == 0 else None)
    ax.text(i+0.42, m, f"{m}%", color="#c0392b", va="center", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{s}\n(n={N[s]})" for s in SYS])
ax.set_ylabel("에이전트 수준 정확도 (%, GT 제공, GPT-4o)"); ax.set_ylim(0, 100); ax.legend(loc="upper right", fontsize=8, frameon=False)
ax.set_title("에이전트 수준: 최빈 유형 상수와 비슷하거나 낮다 (Wilson 95%)", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_agent_baseline.png"), dpi=150); plt.close(fig)

# 2 관측 절제
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.8))
labs = ["full", "no_meta", "no_input", "no_meta_input"]; names = ["전체", "메타 없음", "입력 없음", "메타·입력 없음"]
for ax, m, title in zip(axs, ("AAO", "StaticAgentic"), ("All-at-Once", "Static Agentic")):
    ag = [100*T3[m][l][0] for l in labs]; st = [100*T3[m][l][1] for l in labs]
    x = range(4)
    ax.bar([i-0.2 for i in x], ag, 0.4, color="#1f5fae", label="에이전트")
    ax.bar([i+0.2 for i in x], st, 0.4, color="#e08a3c", label="단계")
    for i in x:
        if i:
            ax.text(i-0.2, ag[i]+1, f"-{ag[0]-ag[i]:.0f}p\n({ag[i]/ag[0]*100-100:.0f}%)", ha="center", fontsize=7)
            ax.text(i+0.2, st[i]+1, f"-{st[0]-st[i]:.0f}p\n({st[i]/st[0]*100-100:.0f}%)", ha="center", fontsize=7)
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=7.5, rotation=15); ax.set_ylim(0, 85); ax.set_title(title, fontsize=10)
axs[0].set_ylabel("정확도 (%)"); axs[0].legend(fontsize=8, frameon=False)
fig.suptitle("절대 하락은 에이전트 11-12p, 단계 12-13p로 같다 (괄호는 상대 변화)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_ablation_abs_rel.png"), dpi=150); plt.close(fig)

# 3 단계 수준
fig, ax = plt.subplots(figsize=(7.2, 4))
M = R["step_baseline"]["modal_bin_constant"]
for i, s in enumerate(SYS):
    for j, (lab, col, c) in enumerate((("All-at-Once", "#8aa6c9", 0), ("Static Agentic", "#1f5fae", 3), ("Dynamic Agentic", "#0b3a73", 4))):
        v = T2[(s, "GT")][c][1]
        ax.bar(i+(j-1)*0.22, v, 0.22, color=col, label=lab if i == 0 else None)
    lo, hi = M[s]["const_step_lower_pct"], M[s]["const_step_upper_pct"]
    ax.fill_between([i-0.42, i+0.42], lo, hi, color="#c0392b", alpha=0.25, label="최빈 막대의 상수 단계 기준선 (근사 범위)" if i == 0 else None)
    ax.hlines([lo, hi], i-0.42, i+0.42, colors="#c0392b", lw=1.2)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{s}\n(n={N[s]})" for s in SYS])
ax.set_ylabel("단계 수준 정확도 (%, GT 제공)"); ax.set_ylim(0, 40); ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title("단계 수준: 균등 무작위(3-5%)보다 높지만 상수 단계 상한과 겹친다", fontsize=10.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_step_baseline.png"), dpi=150); plt.close(fig)
print("ok")
