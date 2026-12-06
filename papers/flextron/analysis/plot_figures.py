"""그래프 세 장 -> report/figures/own_*.png. recompute.py를 먼저 실행할 것. 실행: python3 analysis/plot_figures.py"""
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
R = json.load(open(HERE / "recompute_results.json"))
C = {"ink": "#1b1b1a", "gray": "#8a8982", "blue": "#1f5fae", "orange": "#d9731a", "red": "#b3342b", "green": "#2e8b57"}

# 1. 표 1: 파라미터 대 평균(MMLU 포함, 제외)
rows = {r["name"]: r for r in R["table1_avg"]["rows"]}
groups = {
    "Flextron-Llama2 하위": [n for n in rows if n.startswith("FL ") and "Full" not in n],
    "Flextron-GPT3-8B 하위": [n for n in rows if n.startswith("F8 ") and "Full" not in n],
    "기준선": ["OpenLLaMA-3Bv2", "OpenLLaMA-7Bv2", "Pythia-1.4B", "Pythia-2.8B", "Pythia-6.9B", "Sheared-LLaMA-1.3B", "Sheared-LLaMA-2.7B"],
    "기반 모델": ["Llama2-7B", "GPT3-8B"],
}
col = {"Flextron-Llama2 하위": C["blue"], "Flextron-GPT3-8B 하위": C["green"], "기준선": C["gray"], "기반 모델": C["red"]}
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9), sharex=True)
for ax, key, title in zip(axs, ("avg_recomputed", "avg_ex_mmlu"), ("6개 평균 (MMLU 포함)", "5개 평균 (MMLU 제외)")):
    for g, names in groups.items():
        ax.scatter([rows[n]["params_B"] for n in names], [rows[n][key] for n in names], c=col[g], s=26, label=g)
    for n in ("Sheared-LLaMA-2.7B", "OpenLLaMA-3Bv2", "FL Dynamic-0.5"):
        ax.annotate(n.replace("FL ", "Flextron-Llama2 "), (rows[n]["params_B"], rows[n][key]), fontsize=6.5, xytext=(4, -9), textcoords="offset points")
    ax.set_xlabel("비임베딩 파라미터(B)"); ax.set_title(title, fontsize=10)
axs[0].set_ylabel("평균 점수(%)"); axs[0].legend(fontsize=7, loc="lower right")
fig.suptitle("표 1 다시 그리기: MMLU를 빼면 Flextron 하위 모델의 우위가 사라집니다", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "own_table1_ex_mmlu.png", dpi=150); plt.close(fig)

# 2. 토큰 대 계산량: Flextron-Llama2 대 Sheared-LLaMA 두 모델
T = R["token_accounting"]
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
lab = ["Flextron-Llama2\n(하위 구조 전부)", "Sheared-LLaMA\n(1.3B+2.7B, 두 모델)"]
axs[0].bar(lab, [T["flextron_llama_tokens_B"], T["sheared_tokens_two_models_B"]], color=[C["blue"], C["gray"]])
for i, v in enumerate([T["flextron_llama_tokens_B"], T["sheared_tokens_two_models_B"]]):
    axs[0].text(i, v + 2, f"{v:.0f}B", ha="center", fontsize=8.5)
axs[0].set_ylabel("학습 토큰(B)"); axs[0].set_title("토큰은 비슷합니다", fontsize=10)
axs[1].bar(lab, [T["flextron_llama_ct_flops_e21"], T["sheared_two_models_flops_e21"]], color=[C["blue"], C["gray"]])
for i, v in enumerate([T["flextron_llama_ct_flops_e21"], T["sheared_two_models_flops_e21"]]):
    axs[1].text(i, v + 0.2, f"{v:.1f}e21", ha="center", fontsize=8.5)
axs[1].set_ylabel("근사 FLOPs (6·N·토큰, 1e21)"); axs[1].set_title(f"계산량은 약 {T['flextron_over_sheared_flops']:.0f}배(가정: 층당 균일 추출, 4개 모델/스텝)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_token_vs_flops.png", dpi=150); plt.close(fig)

# 3. Dynamic - Static 평균 차이(짝 없는 SE 두 배 막대)와 Full - 기반 모델 칸별 차이
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
ents = R["dynamic_vs_static"]["entries"]
labs = [f'{"GPT3-8B" if e["family"]=="F8" else "Llama2-7B"}\n{e["target"]}x' for e in ents]
axs[0].errorbar(range(len(ents)), [e["avg_diff"] for e in ents], yerr=[1.96 * e["avg_diff_se_unpaired"] for e in ents],
                fmt="o", color=C["blue"], capsize=3)
axs[0].axhline(0, color=C["ink"], lw=0.8)
axs[0].set_xticks(range(len(ents))); axs[0].set_xticklabels(labs, fontsize=7)
axs[0].set_ylabel("평균 점수 차(점)"); axs[0].set_title("Dynamic - Static (평균, 95%, 짝 없는 SE)", fontsize=9.5)
tasks = ["ARC-E", "LAMBADA", "PIQA", "Wino", "MMLU", "HellaS"]
for k, (key, c) in enumerate((("GPT3-8B", C["orange"]), ("Llama2-7B", C["blue"]))):
    cells = R["full_vs_base"][key]["cells"]
    axs[1].errorbar([i + (k - 0.5) * 0.25 for i in range(6)], [r["diff"] for r in cells], yerr=[1.96 * r["se"] for r in cells],
                    fmt="o", color=c, capsize=3, label=f"Flextron Full - {key}")
axs[1].axhline(0, color=C["ink"], lw=0.8)
axs[1].set_xticks(range(6)); axs[1].set_xticklabels(tasks, fontsize=8)
axs[1].set_title("탄력 학습이 전체 모델을 바꾼 정도(칸별 95%)", fontsize=9.5); axs[1].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "own_dyn_static_full_base.png", dpi=150); plt.close(fig)
print("ok")
