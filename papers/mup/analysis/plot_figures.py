"""results.json에서 그래프 두 장을 그린다(우리가 만든 수치, 논문 그림 아님)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager

# 한글 폰트: Linux Noto CJK, macOS Apple SD Gothic Neo 순서
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
FMT = FuncFormatter(lambda v, _: f"{v:g}")
plt.rcParams["mathtext.fontset"] = "dejavusans"

HERE = Path(__file__).parent
r = json.loads((HERE / "results.json").read_text())
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
COL = {"SP": "#c0392b", "T3": "#1f6fb2"}
LAB = {"SP": "SP", "T3": "muP (표 3)"}

# 그림 1: MLP 한 스텝 뒤 변화 RMS(h2, f) 대 폭
fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True)
for j, opt in enumerate(("adam", "sgd")):
    for i, (k, title) in enumerate((("h2", "hidden pre-activation h2"), ("f", "output f"))):
        ax = axes[i][j]
        for t in ("SP", "T3"):
            e = r["mlp"][f"{t}/{opt}"]
            ax.loglog(e["widths"], e[k]["delta_t1_rms"], "o-", color=COL[t], label=f"{LAB[t]} (기울기 {e[k]['delta_t1_slope']:.2f})")
        ax.set_title(f"{opt.upper()}: {title}", fontsize=9)
        ax.set_xticks(e["widths"]); ax.set_xticklabels(e["widths"], fontsize=8)
        ax.legend(fontsize=7); ax.grid(alpha=.3); ax.minorticks_off()
        if i == 1: ax.set_xlabel("width n")
        if j == 0: ax.set_ylabel("RMS(x_1 - x_0)")
fig.suptitle("MLP: 갱신 한 스텝 뒤 변화 (기준 폭 64, 우리 토이)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_mlp_one_step.png", dpi=130)

# 그림 2: Transformer 블록, Adam 한 스텝 (논문 그림 5와 같은 양)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (k, title) in zip(axes, (("logits", "logits"), ("att", "attention logits"), ("emb", "word embedding"))):
    for t in ("SP", "T3"):
        e = r["transformer"][f"{t}/adam"]
        ax.loglog(e["widths"], e[k]["delta_t1_rms"], "o-", color=COL[t], label=f"{LAB[t]} ({e[k]['delta_t1_slope']:.2f})")
    ax.set_xticks(e["widths"]); ax.set_xticklabels(e["widths"], fontsize=8); ax.minorticks_off(); ax.set_title(title, fontsize=9); ax.set_xlabel("width n"); ax.grid(alpha=.3); ax.legend(fontsize=7)
axes[2].set_ylim(0.005, 0.02); axes[2].set_yticks([0.005, 0.01, 0.02]); axes[2].set_yticklabels(["0.005", "0.01", "0.02"])
axes[0].set_ylabel("RMS(x_1 - x_0)")
fig.suptitle("pre-LN Transformer 블록, Adam 한 스텝 (괄호는 로그-로그 기울기)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_transformer_one_step.png", dpi=130)
print("ok")
