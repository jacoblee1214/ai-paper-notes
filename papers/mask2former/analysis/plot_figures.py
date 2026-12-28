"""arith_results.json, verify_results.json에서 우리가 그린 그래프 두 장을 만든다 (논문 그림은 쓰지 않음)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
arith = json.loads((HERE / "arith_results.json").read_text())
ver = json.loads((HERE / "verify_results.json").read_text())

# 1. 표 4d FLOPs 차이: 논문 대 디코더 MAC 산술(모수 1개), 표 4a 차이는 표본 밖 예측
d = arith["flops_4d"]["table_vs_model_delta_G"]
names = list(d) + ["masked attn\n(Table 4a, held-out)"]
paper = [d[n]["paper"] for n in d] + [arith["flops_4a"]["paper_delta_G"]]
model = [d[n]["model"] for n in d] + [arith["flops_4a"]["nine_intermediate_mask_heads_G"]]
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(len(names))
ax.bar([i - 0.2 for i in x], paper, 0.4, label="paper (G FLOPs over 1/32 baseline)", color="#4C78A8")
ax.bar([i + 0.2 for i in x], model, 0.4, label="MAC arithmetic (1 fitted parameter)", color="#F58518")
ax.set_xticks(list(x))
ax.set_xticklabels([n.replace("_", " ") for n in names], fontsize=8)
ax.set_ylabel("FLOPs difference (G)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("Table 4d/4a FLOPs differences vs decoder MAC arithmetic", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_flops_fit.png", dpi=150)
plt.close(fig)

# 2. 수렴 6배: 에폭 대 반복 수 (MaskFormer 대비 Mask2Former, N = 학습 이미지 수로 정규화한 값)
c = ver["convergence_6x_claim"]
labels = ["R50 row\n(300 vs 50 epochs)", "Swin-L row\n(300 vs 100 epochs)"]
epochs_ratio = [300 / 50, 300 / 100]
iters_ratio = [c["iters_ratio_R50_if_maskformer_bs64"], c["iters_ratio_SwinL_if_maskformer_bs64"]]
fig, ax = plt.subplots(figsize=(6, 3.4))
x = range(2)
ax.bar([i - 0.2 for i in x], epochs_ratio, 0.4, label="epochs ratio (MaskFormer / Mask2Former)", color="#4C78A8")
ax.bar([i + 0.2 for i in x], iters_ratio, 0.4, label="iterations ratio (MaskFormer bs64, Mask2Former bs16)", color="#F58518")
ax.axhline(1, color="gray", lw=0.8, ls="--")
ax.set_xticks(list(x))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("ratio")
ax.legend(fontsize=7, frameon=False)
ax.set_title('"6x faster convergence": epochs vs iterations', fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_convergence_ratio.png", dpi=150)
plt.close(fig)
print("ok")
