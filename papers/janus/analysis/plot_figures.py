"""Janus 분석의 자체 그림 세 장을 그린다(논문 그림 아님). report/figures/ 에 저장.

  own_ablation_gap.png  : 표 5의 "이해 전용 - 통합 학습" 격차를 공유 인코더(C-B)와 분리 인코더(E-D)로 나눠 95% 구간과 함께
  own_vs_llava.png      : 표 2에서 Janus - LLaVA-v1.5 7B 차이와 95% 구간(문항 수 가정, 비짝지음)
  own_geneval_cat.png   : 표 3의 GenEval 하위 항목별 Janus, Show-o, SDXL, DALL-E 2

실행: python3 -I analysis/plot_figures.py   (analysis/recompute_results.json 필요, matplotlib 필요)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GREY, BLUE, ORANGE, GREEN = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e", "#3a8a5a"

# ---- 그림 1: 이해 전용과 통합 학습의 격차
did = res["table5_did"]
pw = res["table5_pairwise"]
keys = list(did)
se_c = [pw[[k for k in pw if k.startswith("B->C")][0]][b]["se"] for b in keys]
se_e = [pw[[k for k in pw if k.startswith("D->E")][0]][b]["se"] for b in keys]
fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=200)
w = 0.36
xs = list(range(len(keys)))
g_sh = [did[b]["gap_shared_C_minus_B"] for b in keys]
g_de = [did[b]["gap_decoupled_E_minus_D"] for b in keys]
ax.bar([x - w / 2 for x in xs], g_sh, w, yerr=[1.96 * s for s in se_c], color=BLUE, capsize=3, label="공유 인코더 (C - B)")
ax.bar([x + w / 2 for x in xs], g_de, w, yerr=[1.96 * s for s in se_e], color=ORANGE, capsize=3, label="분리 인코더 (E - D)")
for x, a, b_, sa, sb in zip(xs, g_sh, g_de, se_c, se_e):
    ax.text(x - w / 2, a + 1.96 * sa + 0.3, f"{a:+.1f}", ha="center", fontsize=8, color=INK)
    ax.text(x + w / 2, b_ - 1.96 * sb - 0.9, f"{b_:+.1f}" if b_ < 0 else f"{b_:+.1f}", ha="center", fontsize=8, color=INK)
ax.axhline(0, color=GREY, lw=0.8)
ax.set_ylim(-7.5, 13)
ax.set_xticks(xs)
ax.set_xticklabels([f"{b}\n(이중 차이 {did[b]['did']:+.1f}, Holm p " + ("< 1e-4" if did[b]["p_holm"] < 1e-4 else f"= {did[b]['p_holm']:.3g}") + ")" for b in keys], fontsize=9)
ax.set_ylabel("이해 전용 점수 - 통합 학습 점수 (점)")
ax.set_title("통합 학습으로 잃는 이해 성능: 공유 대 분리 (표 5, 문항 수 가정, 단일 실행)", fontsize=10)
ax.legend(frameon=False, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_ablation_gap.png")
plt.close(fig)

# ---- 그림 2: Janus - LLaVA-v1.5 7B
cmp_ = res["table2_vs_llava15_7b"]["cmp"]
bn = [b for b in cmp_ if b != "MME-P"]
fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=200)
for i, b in enumerate(bn):
    d, se = cmp_[b]["diff"], cmp_[b]["se_unpaired"]
    sig = abs(cmp_[b]["z"]) > 1.96
    col = (GREEN if d > 0 else ORANGE) if sig else GREY
    ax.errorbar(d, i, xerr=1.96 * se, fmt="o", color=col, capsize=3)
    ax.text(max(d + 1.96 * se, 0) + 0.5, i, f"{d:+.1f} (z {cmp_[b]['z']:.1f})", va="center", fontsize=8, color=INK)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(bn)))
ax.set_yticklabels(bn)
ax.invert_yaxis()
ax.set_xlim(-9, 13)
ax.set_xlabel("Janus 1.3B - LLaVA-v1.5 7B (점, 95% 구간)")
ax.set_title("표 2 비교: 구분되는 우위 3개, 구분되는 열세 3개, 구분 안 됨 1개(MM-Vet)", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_vs_llava.png")
plt.close(fig)

# ---- 그림 3: GenEval 하위 항목
cats = ["단일 물체", "두 물체", "개수", "색", "위치", "색 속성"]
data = {
    "Janus": [0.97, 0.68, 0.30, 0.84, 0.46, 0.42],
    "Show-o": [0.95, 0.52, 0.49, 0.82, 0.11, 0.28],
    "SDXL": [0.98, 0.74, 0.39, 0.85, 0.15, 0.23],
    "DALL-E 2": [0.94, 0.66, 0.49, 0.77, 0.10, 0.19],
}
cols = {"Janus": ORANGE, "Show-o": BLUE, "SDXL": GREEN, "DALL-E 2": GREY}
fig, ax = plt.subplots(figsize=(9.0, 3.8), dpi=200)
w = 0.2
for j, (k, v) in enumerate(data.items()):
    ax.bar([i + (j - 1.5) * w for i in range(6)], v, w, color=cols[k], label=k)
ax.set_xticks(range(6))
ax.set_xticklabels(cats)
ax.set_ylabel("정확도")
ax.set_title("GenEval 하위 항목 (표 3): Janus의 우위는 위치·색 속성에 있고 개수는 약함", fontsize=10)
ax.legend(frameon=False, ncol=4, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "own_geneval_cat.png")
plt.close(fig)
print("wrote 3 figures")
