"""우리가 계산한 결과 한 장(두 패널). recompute_results.json을 읽는다. 논문 그림은 쓰지 않는다.
(a) 묶인 임베딩 토이: 직교화와 방향 제거의 로짓 차이를 제거 효과로 나눈 비 대 정규화 이득의 퍼짐
(b) 표 8 인쇄 수치: 벤치마크별 직교화 대비 기준 증감(13개 모델)
실행: python3 plot_figures.py  -> ../figures/own_tied_embedding_and_benchmarks.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
r = json.loads((H / "recompute_results.json").read_text(encoding="utf-8"))
for f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
    try:
        plt.rcParams["font.family"] = f
        plt.figure().canvas.get_renderer()
        plt.close()
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
C1, C2, INK, GRID = "#1f5fa8", "#c4551c", "#222222", "#dddddd"

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
t = r["toy_tied_embedding_gain_spread"]
x = [row["gain_std"] for row in t]
a.plot(x, [100 * row["tied_diff_over_effect"] for row in t], "o-", color=C2, lw=2, ms=7, label="임베딩 묶음")
a.plot(x, [100 * row["untied_max_logit_diff"] / row["ablation_effect"] for row in t], "s--", color=C1, lw=2, ms=7, label="묶지 않음")
a.set_xlabel("정규화 이득의 표준편차"); a.set_ylabel("직교화 vs 방향 제거 로짓 차이 (제거 효과 대비 %)")
a.set_title("(a) 묶인 임베딩에서는 동치가 어긋남 (토이)", fontsize=10, color=INK)
a.legend(frameon=False)
b_names = ["MMLU", "ARC", "WinoGrande", "GSM8K", "TruthfulQA"]
cells = r["table8_cells"]
for i, bn in enumerate(b_names):
    ds = [c["delta_pp"] for c in cells if c["bench"] == bn]
    b.scatter([i] * len(ds), ds, s=28, color=C1, alpha=0.75, zorder=3)
    mean = sum(ds) / len(ds)
    b.plot([i - 0.28, i + 0.28], [mean, mean], color=C2, lw=2.5, zorder=4)
b.axhline(0, color=INK, lw=0.8)
b.set_xticks(range(len(b_names))); b.set_xticklabels(b_names)
b.set_ylabel("직교화 대비 기준 (%p)")
b.set_title("(b) 표 8 인쇄 수치: 모델 13개의 증감 (주황 = 평균)", fontsize=10, color=INK)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
out = H.parent / "figures" / "own_tied_embedding_and_benchmarks.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print("wrote", out)
