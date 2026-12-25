"""PE 분석의 자체 그림 세 장을 그린다(논문 그림 아님). report/figures/ 에 저장.

  own_best_vs_last.png   : 표 13의 최적 층과 마지막 층 차이(DAVIS J&F, ADE20k mIoU)와 최적 층의 상대 깊이
  own_table10_z.png      : 표 10에서 PElang G 대 SigLIP2-so의 벤치마크별 차이를 비짝지음 z로(가정한 문항 수)
  own_fig9_layers.png    : 그림 9의 ViT-L/14 누적 절제에서 마지막 층과 최적 층 COCO box AP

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

# ---- 그림 1: 최적 층 대비 마지막 층
t13 = res["table13_best_vs_last"]
names = list(t13.keys())
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=200, sharey=True)
for ax, key, depth_i, title in ((axes[0], "DAVIS_best_minus_last", 0, "DAVIS 추적 J&F: 최적 층 - 마지막 층"),
                                (axes[1], "ADE_best_minus_last", 1, "ADE20k mIoU: 최적 층 - 마지막 층")):
    vals = [t13[n][key] for n in names]
    cols = [ORANGE if n.startswith("PE") else BLUE for n in names]
    y = range(len(names))
    ax.barh(list(y), vals, color=cols)
    for i, n in enumerate(names):
        ax.text(vals[i] + 0.3, i, f'{vals[i]:.1f} (깊이 {t13[n]["relative_depth_best"][depth_i]:.2f})', va="center", fontsize=7.5, color=INK)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlim(0, max(vals) * 1.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].set_yticks(list(range(len(names))))
axes[0].set_yticklabels(names, fontsize=8)
axes[0].invert_yaxis()
fig.suptitle("마지막 층이 최적 층에 못 미치는 정도(괄호는 최적 층의 상대 깊이, 표 13)", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "own_best_vs_last.png")
plt.close(fig)

# ---- 그림 2: 표 10 z
pair1024 = next(p for p in res["table10_pairs"] if p["b"].startswith("SigLIP2") and p["group_tokens"][0] == 1024)
pair576 = next(p for p in res["table10_pairs"] if p["b"].startswith("SigLIP2") and p["group_tokens"][0] == 576)
keys = list(pair1024["per_benchmark"].keys())
fig, ax = plt.subplots(figsize=(8.4, 3.8), dpi=200)
w = 0.38
for j, (pair, col, lab) in enumerate(((pair1024, BLUE, "1,024 토큰 (PElang G 448 대 SigLIP2-so 512)"),
                                       (pair576, ORANGE, "576 토큰 (PElang G 336 대 SigLIP2-so 384)"))):
    zs = [pair["per_benchmark"][k]["z"] for k in keys]
    ax.bar([i + (j - 0.5) * w for i in range(len(keys))], zs, w * 0.95, color=col, label=lab)
ax.axhspan(-1.96, 1.96, color=GREY, alpha=0.18, lw=0)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels(keys, fontsize=8, rotation=20)
ax.set_ylabel("비짝지음 z (양수 = PElang G 우위)", fontsize=8.5)
ax.set_title("회색 띠(|z| < 1.96) 안의 벤치마크는 표본 오차로 구분되지 않음 (문항 수는 가정값)", fontsize=9, color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "own_table10_z.png")
plt.close(fig)

# ---- 그림 3: 그림 9
f9 = res["fig9_coco_L14_ablation"]
steps = list(f9.keys())
fig, ax = plt.subplots(figsize=(8.0, 3.7), dpi=200)
x = range(len(steps))
ax.plot(list(x), [f9[s]["best"] for s in steps], "-o", color=ORANGE, label="최적 층")
ax.plot(list(x), [f9[s]["last"] for s in steps], "-o", color=BLUE, label="마지막 층")
for i, s in enumerate(steps):
    ax.text(i, f9[s]["best"] + 0.5, f'L{f9[s]["argmax_layer_of_24"]}', ha="center", fontsize=7.5, color=ORANGE)
ax.set_xticks(list(x))
ax.set_xticklabels([s.split(" ", 1)[0] for s in steps], fontsize=8)
ax.set_xlabel("누적 절제 단계 (1 기준선, 2 점진 해상도, 3 배치, 4 LAMB, 5 해상도, 6 RoPE, 7 어텐션 풀링, 8 증강, 9 마스크)", fontsize=7.5)
ax.set_ylabel("COCO box AP (고정 인코더)", fontsize=8.5)
ax.set_title("그림 9: 단계마다 한 번씩 학습, 시드·구간 없음. 숫자는 최적 층 번호(24층 중)", fontsize=9, color=INK)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "own_fig9_layers.png")
plt.close(fig)
print("wrote 3 figures to", OUT)
