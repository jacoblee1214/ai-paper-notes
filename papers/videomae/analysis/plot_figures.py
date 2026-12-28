"""닫힌 식에서 우리가 그린 그래프 두 장 (논문 그림은 쓰지 않음). 결과는 ../figures/.
실행: python plot_figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import minimal_impl as M

FIG = Path(__file__).parent.parent / "figures"
FIG.mkdir(exist_ok=True)

# 1. 마스킹 비율에 따른 사전학습 순전파 MAC 분해 (ViT-B 16x224, 디코더 4x384)
ratios = [0.5, 0.75, 0.9, 0.95, 0.99]
kw = dict(Tp=8, S=196, d=768, depth=12, dd=384, ddepth=4)
full = M.videomae_pretrain_macs(ratio=0.9, visible_only=False, **kw)["total"]
rows = [M.videomae_pretrain_macs(ratio=r, **kw) for r in ratios]
enc = [r["encoder"] / 1e9 for r in rows]
dec = [(r["decoder"] + r["enc_to_dec"] + r["head"]) / 1e9 for r in rows]
emb = [r["patch_embed"] / 1e9 for r in rows]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
x = range(len(ratios))
ax.bar(x, enc, 0.6, label="encoder (visible tokens only)", color="#4C78A8")
ax.bar(x, dec, 0.6, bottom=enc, label="decoder 4x384 + projections (all tokens)", color="#F58518")
ax.bar(x, emb, 0.6, bottom=[a + b for a, b in zip(enc, dec)], label="cube embedding", color="#9D9D9D")
for i, r in enumerate(rows):
    ax.text(i, r["total"] / 1e9 + 2, f"{full / r['total']:.1f}x", ha="center", fontsize=9)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{int(r * 100)}%\n({row['N_visible']} visible)" for r, row in zip(ratios, rows)], fontsize=8)
ax.set_ylabel("forward G MACs per clip")
ax.set_xlabel("requested mask ratio (visible tokens of 1,568)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("VideoMAE ViT-B pre-training cost (number = saving vs. mask tokens in encoder)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_pretrain_macs.png", dpi=150)
plt.close(fig)

# 2. 가린 토큰의 같은 위치에 보이는 짝이 있을 확률: 무작위 마스킹 대 튜브 마스킹 (16x224, 닫힌 식)
N, T = 8 * 196, 8
rs = [i / 100 for i in range(50, 100)]
same = [float(M.p_same_position_leak_random(N, int(r * N), T)) for r in rs]
adj = [float(M.p_adjacent_leak_random(N, int(r * N), T)) for r in rs]
fig, ax = plt.subplots(figsize=(6.2, 3.5))
ax.plot([r * 100 for r in rs], same, label="random masking: same position, any other time slot", color="#E45756")
ax.plot([r * 100 for r in rs], adj, label="random masking: same position, adjacent time slot", color="#F58518")
ax.axhline(0, color="#4C78A8", label="tube masking (both)", lw=2)
for r in (90, 95):
    ax.axvline(r, color="#999999", lw=0.6, ls=":")
ax.set_xlabel("mask ratio (%)")
ax.set_ylabel("P(masked cube has a visible copy)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("Leakage of masked content through time (exact formulas, 8 time slots)", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_mask_leak.png", dpi=150)
plt.close(fig)
print("ok")
