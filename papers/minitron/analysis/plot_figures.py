"""우리가 그리는 그래프 세 장 -> report/figures/own_*.png. param_flops.py, table_check.py를 먼저 실행할 것.
실행: python3 plot_figures.py (analysis/ 안에서)"""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
C = {"ink": "#1b1b1a", "gray": "#8a8982", "blue": "#1f5fae", "orange": "#d9731a", "red": "#b3342b", "green": "#2e8b57"}
pf = json.load(open(HERE / "param_flops_results.json"))
tc = json.load(open(HERE / "table_check_results.json"))

# 1. 절감 배수: 계정 방식에 따라 달라진다
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1, 1]})
fam = [("논문 식 (8T 동일 토큰 가정)", pf["family_paper_formula"]["saving"], C["blue"]),
       ("같은 가정, 6N 계산", pf["family_scenarios"]["A_paper_assumption_6N"]["saving"], C["blue"]),
       ("실제 토큰(3.8T 대 94B) + 교사 순전파", pf["family_scenarios"]["B_actual_tokens"]["saving_with_teacher"], C["orange"]),
       ("위에 탐색 후보 재학습 포함", pf["family_scenarios"]["B_actual_tokens"]["saving_with_teacher_and_search"], C["orange"])]
a.barh(range(len(fam))[::-1], [x[1] for x in fam], color=[x[2] for x in fam])
for i, x in enumerate(fam):
    a.text(x[1] + 0.03, len(fam) - 1 - i, f"{x[1]:.2f}배", va="center", fontsize=9)
a.set_yticks(range(len(fam))[::-1]); a.set_yticklabels([x[0] for x in fam], fontsize=8)
a.axvline(1, color=C["ink"], lw=0.8); a.set_xlim(0, 2.3)
a.set_title("가족 전체(15B+8B+4B) 학습 비용 절감 배수", fontsize=9.5)
m = pf["family_scenarios"]["C_marginal_one_model_8B"]
bars = [("토큰 수 (3.8T/94B)", m["token_ratio"], C["blue"]), ("FLOPs + 교사 순전파", m["flops_ratio_with_teacher"], C["orange"]),
        ("FLOPs + 교사 + 후보 탐색", m["flops_ratio_with_teacher_and_search"], C["orange"])]
b.bar(range(3), [x[1] for x in bars], color=[x[2] for x in bars])
for i, x in enumerate(bars):
    b.text(i, x[1] + 0.6, f"{x[1]:.1f}배", ha="center", fontsize=9)
b.set_xticks(range(3)); b.set_xticklabels([x[0] for x in bars], fontsize=8); b.set_ylim(0, 48)
b.set_title("8B 한 개의 한계 비용: 대 Nemotron-3 8B", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_savings.png", dpi=170); plt.close(fig)

# 2. 표 11 MMLU: 처음부터 학습한 기준선이 무작위(25%)다
n = 14042
names = ["처음부터\n150B", "처음부터\n400B", "가지치기\n+일반학습 150B", "가지치기+증류\n(15B) 100B", "가지치기+증류\n(8B) 100B"]
vals = [24.36, 26.24, 24.57, 37.81, 42.45]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for i, v in enumerate(vals):
    p = v / 100; h = 1.96 * math.sqrt(p * (1 - p) / n) * 100
    ax.bar(i, v, color=C["gray"] if i < 3 else C["blue"], yerr=h, capsize=3)
    ax.text(i, v + 1.2, f"{v:.2f}", ha="center", fontsize=9)
ax.axhline(25, color=C["red"], lw=1, ls="--"); ax.text(4.45, 25.6, "무작위 25%", color=C["red"], ha="right", fontsize=8.5)
ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 52); ax.set_ylabel("MMLU (%), 막대: 이항 95% 구간(n=14,042 가정)")
ax.set_title("표 11: 4B 학습 전략. 처음부터 학습한 두 기준선이 무작위 수준", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_mmlu_chance.png", dpi=170); plt.close(fig)

# 3. 표 19 후보의 파라미터 수와 8B ±5% 띠
rows = pf["table19"]["rows"]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for i, r in enumerate(rows):
    ok = r["within_5pct_of_8B"]
    ax.bar(i, r["params_B"], color=C["blue"] if ok else C["red"])
ax.axhspan(7.6, 8.4, color=C["green"], alpha=0.12); ax.axhline(8.0, color=C["green"], lw=0.8)
ax.set_ylim(7.4, 8.7); ax.set_xticks(range(len(rows))); ax.set_xticklabels([f'{r["L"]}L\n{r["H"]}H\n{r["d"]}' for r in rows], fontsize=6.5)
ax.set_ylabel("총 파라미터 (B), 내 식(임베딩 입출력 분리)")
ax.set_title("표 19의 15개 후보: 내 계산에서 2개(빨강)가 8B ±5% 밖", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_candidates.png", dpi=170); plt.close(fig)
print("ok")
