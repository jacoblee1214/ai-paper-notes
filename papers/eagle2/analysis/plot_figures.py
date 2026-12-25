"""우리가 그린 그림 세 장 (matplotlib). 입력: table_results.json, arith_results.json, data_results.json.
출력: report/figures/own_*.png
실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = ["Apple SD Gothic Neo", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
T = json.load(open(HERE / "table_results.json"))
A = json.load(open(HERE / "arith_results.json"))
D = json.load(open(HERE / "data_results.json"))
C = ["#4c72b0", "#dd8452", "#55a868", "#8172b3"]

# 1. 절제 단계별 평균 변화와 95% 반폭(ρ=0, ρ=0.6 가정), 표 N 참고선
steps = [("표5 " + s["step"].replace("+ ", ""), s) for s in T["T5_steps"]] + \
        [("표6 " + s["step"].replace("+ ", ""), s) for s in T["T6_steps"]]
fig, ax = plt.subplots(figsize=(9, 6.4))
for i, (name, s) in enumerate(steps):
    d = s["rho0.0"]["avg_delta"]
    h0 = 1.96 * s["rho0.0"]["avg_se_diff"]
    h6 = 1.96 * s["rho0.6"]["avg_se_diff"]
    ax.errorbar(d, i, xerr=h0, fmt="none", ecolor="#bbbbbb", elinewidth=5, capsize=0)
    ax.errorbar(d, i, xerr=h6, fmt="o", color=C[0], ecolor=C[0], elinewidth=1.6, capsize=3, ms=5)
ax.axvline(0, color="k", lw=0.8)
ref = T["tableN"]["mean_diff"]
ax.axvline(ref, color=C[1], ls="--", lw=1.2)
ax.text(ref + 0.05, len(steps) - 0.45, f"표 N 패킹 변경 +{ref:.2f}", color=C[1], fontsize=8, va="center")
ax.set_ylim(len(steps) - 0.2, -0.8)
ax.set_yticks(range(len(steps)))
ax.set_yticklabels([n for n, _ in steps], fontsize=8)
ax.set_xlabel("13개 평균 점수 변화(점). 회색 막대 = 95% 반폭(ρ=0), 파란 막대 = ρ=0.6 가정")
ax.set_title("Eagle 2 절제 단계별 평균 변화 (시험 표본 오차만, 단일 실행)")
fig.tight_layout()
fig.savefig(FIG / "own_step_deltas.png", dpi=150)
plt.close(fig)

# 2. 표 7: Eagle2-9B 대 각 모델, 점 추정 승 칸 수와 95% 오차 밖 승/구간 안/오차 밖 패
cmp7 = T["table7_compare"]
names = ["GPT-4o-0513", "GPT-4V", "InternVL2-8B", "Qwen2-VL-7B", "MiniCPM-V2.6", "LLaVA-OneVision-7B",
         "InternVL2-26B", "LLaVA-OneVision-72B", "LLaMA-3.2-90B-Vision"]
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, n in enumerate(names):
    s = {k: len(v) for k, v in cmp7[n]["sig_rho0"].items() if isinstance(v, list)}
    ax.barh(i, s["win"], color=C[2], label="오차 밖 승" if i == 0 else None)
    ax.barh(i, s["tie"], left=s["win"], color="#cccccc", label="구간 안" if i == 0 else None)
    ax.barh(i, s["lose"], left=s["win"] + s["tie"], color=C[1], label="오차 밖 패" if i == 0 else None)
    ax.text(s["win"] + s["tie"] + s["lose"] + 0.2, i, f"점 추정 승 {cmp7[n]['point_wins']}/{cmp7[n]['n_compared']}", va="center", fontsize=8)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("비교 가능한 벤치마크 칸 수 (짝 없는 95% 구간, 표 7 기준)")
ax.set_xlim(0, 16)
ax.set_title("Eagle2-9B 대 비교 모델: 점 추정 승과 표본 오차 밖 승은 다르다")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_table7_vs.png", dpi=150)
plt.close(fig)

# 3. 프리필 계산량에서 SigLIP 비중(왼쪽), 부록 표 합계 대 본문 총량(오른쪽)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axs[0]
tiles = [r["tiles_forward"] for r in A["flops"]]
for j, m in enumerate(["Eagle2-1B", "Eagle2-2B", "Eagle2-9B"]):
    ax.plot(tiles, [100 * r[m]["siglip_share_of_siglip_plus_llm"] for r in A["flops"]], "o-", color=C[j], label=m)
ax.set_xlabel("비전 전방 횟수(타일 + 썸네일)")
ax.set_ylabel("SigLIP FLOPs 비중 (%)")
ax.set_ylim(0, 100)
ax.set_title("프리필 계산량 중 SigLIP 비중 (ConvNeXt 제외)")
ax.legend(fontsize=8)
ax = axs[1]
tot = D["total_M"]
paper = D["paper_totals_M"]
x = [0, 1]
ax.bar([i - 0.2 for i in x], [paper["s15"], paper["s2"]], 0.4, color=C[0], label="본문 총량")
ax.bar([i + 0.2 for i in x], [tot["s15_with_repeats"], tot["s2_with_repeats"]], 0.4, color=C[1], label="부록 표 B–J 합(반복 포함)")
for i, (p, t) in enumerate([(paper["s15"], tot["s15_with_repeats"]), (paper["s2"], tot["s2_with_repeats"])]):
    ax.text(i, max(p, t) + 0.5, f"차이 {p - t:.2f}M ({100 * (p - t) / p:.0f}%)", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(["단계 1.5", "단계 2"])
ax.set_ylabel("표본 수 (M)")
ax.set_ylim(0, 25)
ax.set_title("학습 표본 수: 본문 대 부록 표 합계")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_compute_data.png", dpi=150)
plt.close(fig)
print("ok")
