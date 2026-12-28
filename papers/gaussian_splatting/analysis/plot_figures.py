"""직접 계산한 값으로 그래프 두 장을 그린다(논문 그림은 쓰지 않는다).
own_alpha_profile.png: 3DGS의 알파 프로파일 대 정확한 부피 알파(arith_results.json 아닌 식으로 직접 계산)
own_rasterizer_memory.png: 래스터라이저 버퍼 크기 대 Gaussian당 복제 타일 수(minimal_impl의 바이트 산술)
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import minimal_impl as m  # noqa: E402

for fam in ["Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"]:
    if any(fam in f.name for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

# 1. 알파 프로파일
q = np.linspace(0, 16, 400)
fig, ax = plt.subplots(figsize=(6.4, 4))
colors = {0.5: "#1b9e77", 2.0: "#d95f02", 5.0: "#7570b3"}
for tau0, c in colors.items():
    o = 1 - math.exp(-tau0)
    ax.plot(np.sqrt(q), 1 - np.exp(-tau0 * np.exp(-0.5 * q)), color=c, label=f"정확한 부피 알파 (중심 광학 깊이 {tau0})")
    ax.plot(np.sqrt(q), o * np.exp(-0.5 * q), color=c, ls="--", label="3DGS 알파 (중심에서 맞춤)" if tau0 == 0.5 else None)
ax.set_xlabel("중심으로부터의 마할라노비스 거리")
ax.set_ylabel("알파")
ax.set_title("실선: 정확한 알파, 점선: 3DGS 알파 프로파일")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_alpha_profile.png"), dpi=140)

# 2. 래스터라이저 메모리
ks = np.arange(1, 21)
P, H, W = 3_110_000, 1080, 1920
geom = np.array([m.rasterizer_bytes(P, int(P * k), H, W)["geometry"] for k in ks]) / 1e6
binning = np.array([m.rasterizer_bytes(P, int(P * k), H, W)["binning"] for k in ks]) / 1e6
img = m.rasterizer_bytes(P, P, H, W)["image"] / 1e6
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.bar(ks, geom, label="Gaussian별 상태 (79 B x 311만)", color="#7570b3")
ax.bar(ks, binning, bottom=geom, label="복제 키·값 + 정렬 보조 (36 B x 복제 수)", color="#d95f02")
ax.bar(ks, np.full_like(geom, img), bottom=geom + binning, label="화소별 상태 (16 B x 1080p)", color="#1b9e77")
ax.axhspan(30, 500, color="gray", alpha=0.15)
ax.text(10.5, 470, "논문 7.4절: 렌더에 추가로 30-500 MB", fontsize=8)
ax.set_xlabel("Gaussian 하나가 겹치는 평균 타일 수")
ax.set_ylabel("MB")
ax.set_title("순전파 래스터라이저 버퍼 (1080p, 311만 Gaussian)")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "own_rasterizer_memory.png"), dpi=140)
print("ok")
