"""우리가 그린 그래프 두 장 (figures/own_*.png). 논문 그림은 쓰지 않는다. 실행: python3 plot_figures.py"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "AppleGothic", "Apple SD Gothic Neo"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "results.json")))

# ---- 그림 1: 공개 config의 KV 캐시 (32k 토큰, bf16): MHA로 만들었다면 / 실제 / MQA로 만들었다면
names = list(R["configs"])
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.27
for i, (key, lab, c) in enumerate((("mha", "MHA였다면 (H개)", "#7f7f7f"), ("actual", "실제 config (G개)", "#1f77b4"), ("mqa", "MQA였다면 (1개)", "#d62728"))):
    ax.bar([j + (i - 1) * w for j in range(len(names))], [R["configs"][n]["kv_GiB_at_32k_tokens"][key] for n in names], w, label=lab, color=c)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.replace("-v0.1", "") for n in names], rotation=20, ha="right")
ax.set(ylabel="KV 캐시 (GiB, 시퀀스 1개, 32,768 토큰)", title="공개 config 값으로 센 KV 캐시: 층 x 2 x KV head x head 차원 x 길이 x 2바이트")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_kv_cache.png"), dpi=140)

# ---- 그림 2: Fig. 6의 읽은 값(근사) 대 두 가지 대역폭 모델
f6 = R["fig6_model_comparison"]
G = [int(k) for k in f6]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(G, [f6[str(g)]["observed"] for g in G], "o-", color="#1f77b4", label="논문 Fig. 6에서 읽은 값(근사)")
ax.plot(G, [f6[str(g)]["linear_in_G"] for g in G], "s--", color="#7f7f7f", label="모델 A: 시간이 G에 선형")
ax.plot(G, [f6[str(g)]["sharded8_max(1,G/8)"] for g in G], "^--", color="#d62728", label="모델 B: 칩당 KV head = max(1, G/8)")
ax.set_xscale("log", base=2)
ax.set_xticks(G)
ax.set_xticklabels([str(g) for g in G])
ax.set(xlabel="GQA 그룹 수 G (T5-XXL, 64 head)", ylabel="샘플당 시간 (s, 근사)", title="디코딩 시간: 두 모델 모두 중간 그룹 수를 과대 예측")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_decode_time.png"), dpi=140)
print("ok")
