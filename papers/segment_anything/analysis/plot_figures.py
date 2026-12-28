"""scale_arith_results.json으로 우리가 직접 그린 그래프 한 장. 실행: python plot_figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

r = json.loads((HERE / "scale_arith_results.json").read_text())
xs, ys = r["curve_prompts"], [v * 100 for v in r["curve_ratio"]]
auto = r["auto"]

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
ax.plot(xs, ys, color="#1f77b4", lw=2, marker="o", ms=4, label="디코더 누적 / 인코더 1회")
ax.axhline(100, color="#555", lw=1, ls="--")
ax.text(1.2, 115, "인코더 1회와 같은 비용 (프롬프트 약 %d개)" % round(r["break_even_prompts_per_encode"]), fontsize=8, color="#555")
per_enc = auto["prompts_per_image"] / auto["encoder_runs_per_image"]
ax.scatter([per_enc], [per_enc * r["decoder_gmacs_one_point"] / r["encoder_gmacs"] * 100], color="#d62728", zorder=5)
ax.annotate("SA-1B 자동 생성\n(영상당 프롬프트 %d개, 인코더 %d회\n= 인코더 1회당 %d개, 비용비 %.1f%%)" % (auto["prompts_per_image"], auto["encoder_runs_per_image"], per_enc, auto["decoder_over_encoder"] * 100),
            (per_enc, per_enc * r["decoder_gmacs_one_point"] / r["encoder_gmacs"] * 100), (2.2, 3.0), fontsize=8, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728"))
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1", "10", "100", "1000"])
ax.set_yticks([0.1, 1, 10, 100])
ax.set_yticklabels(["0.1", "1", "10", "100"])
ax.set_xlabel("영상 임베딩 1개당 프롬프트 수")
ax.set_ylabel("MAC 비용 비 (%)")
ax.set_title("ViT-H 인코더 1회 대비 점 프롬프트 디코더 누적 비용", fontsize=10)
ax.grid(alpha=0.3, which="both")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_decoder_vs_encoder.png")
print("saved", FIG / "own_decoder_vs_encoder.png")
