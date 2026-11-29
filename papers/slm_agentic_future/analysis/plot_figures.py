"""그래프 두 장 -> report/figures/own_*.png. claim_check.py를 먼저 실행할 것. 실행: python3 analysis/plot_figures.py"""
import json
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
R = json.load(open(HERE / "claim_check_results.json"))
C = {"ink": "#1b1b1a", "gray": "#8a8982", "blue": "#1f5fae", "orange": "#d9731a", "red": "#b3342b", "green": "#2e8b57"}

# 1. R1-Distill-Qwen-7B 대 GPT-4o / Claude 3.5 Sonnet: 벤치마크별 차이(%p)
b = list(R["r1_7b"]["vs_gpt4o"].keys())
fig, ax = plt.subplots(figsize=(7.4, 4.0))
w = 0.38
for k, (key, lab, col) in enumerate([("vs_gpt4o", "GPT-4o-0513", C["blue"]), ("vs_claude35", "Claude-3.5-Sonnet-1022", C["orange"])]):
    v = [R["r1_7b"][key][x] for x in b]
    ax.bar([i + (k - 0.5) * w for i in range(len(b))], v, w, color=col, label=lab)
ax.axhline(0, color=C["ink"], lw=0.8)
ax.axhspan(-5, 5, color=C["gray"], alpha=0.12)
ax.set_xticks(range(len(b))); ax.set_xticklabels(["AIME24\npass@1", "AIME24\ncons@64", "MATH-500", "GPQA-D", "LiveCode\nBench"], fontsize=8)
ax.set_ylabel("R1-Distill-Qwen-7B - 비교 모델 (점수 %p)")
ax.set_title("'7B가 큰 모델을 능가'는 수학에서만 크게 성립 (GPQA-D 0.8%p는 표본 오차 안)", fontsize=9.5)
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "own_r1_7b.png", dpi=170); plt.close(fig)

# 2. 사례 연구 비율 -> 시스템 전체 절감 배수 (k=10, f=0 / f=0.3 / 상한)
names = list(R["case_saving_x"].keys())
keys = [("k=10,f=0.3,w=1.0", "k=10, 실패 재호출 30%", C["red"]), ("k=10,f=0.0,w=1.0", "k=10, 재호출 없음", C["orange"]),
        ("k=inf,f=0.0,w=1.0", "SLM 비용 0 (암달 상한)", C["green"])]
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for j, (key, lab, col) in enumerate(keys):
    v = [R["case_saving_x"][n][key] for n in names]
    ax.bar([i + (j - 1) * 0.27 for i in range(3)], v, 0.27, color=col, label=lab)
    for i, x in enumerate(v):
        ax.text(i + (j - 1) * 0.27, x + 0.04, f"{x:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{n}\n(대체 {int(x*100)}%)" for n, x in zip(names, (0.6, 0.4, 0.7))], fontsize=8.5)
ax.set_ylabel("시스템 전체 비용 절감 배수 (질의 수 = 비용 비중 가정)")
ax.set_title("부록 B 비율이 맞아도 시스템 절감은 1.3-3.3배 (대체된 호출 단가의 10-30배와 다름)", fontsize=9.5)
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "own_case_saving.png", dpi=170); plt.close(fig)
print("ok")
