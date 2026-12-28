"""우리가 그리는 그래프 3장. 값은 논문 표(표 4, 12-14, 18, 3, 15)와 우리 검산 결과이고 논문 그림은 쓰지 않았다.
실행: cd analysis && python3 plot_figures.py   (odinw_tables.json, grounding_dino_checks_results.json 이 있어야 한다)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
OD = json.load(open("odinw_tables.json"))
R = json.load(open("grounding_dino_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0504d", "#7f7f7f", "#3a8a4f"


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1. ODinW 35개 데이터셋: Grounding DINO-T 대 GLIP-T (표 18)의 데이터셋별 AP 차이
t18 = OD["table18_GLIPT_vs_GDINOT"]
names = [k.split("_")[0] for k in t18]
d = np.array([v["gdino_t"] - v["glip_t"] for v in t18.values()])
o = np.argsort(-d)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.bar(range(35), d[o], color=[BLUE if x > 0 else RED for x in d[o]])
ax.axhline(0, color="k", lw=0.8)
ax.axhline(d.mean(), color=GREEN, ls="--", lw=1)
ax.text(34.5, d.mean() + 0.8, f"평균 차 +{d.mean():.2f} (표준오차 {R['odinw']['glip_vs_gdino_T_paired']['se_of_mean_diff']})", ha="right", color=GREEN, fontsize=9)
ax.axhline(np.median(d), color=GRAY, ls=":", lw=1)
ax.text(0.3, np.median(d) - 2.2, f"중앙값 차 +{np.median(d):.2f}(회색 점선)", ha="left", color=GRAY, fontsize=9)
ax.set_xlim(-1, 36)
ax.set_xticks(range(35))
ax.set_xticklabels([names[i] for i in o], rotation=90, fontsize=6.5)
ax.set_ylabel("Grounding DINO-T 마이너스 GLIP-T (AP 점)")
ax.set_title("ODinW 35개 데이터셋의 AP 차이 (같은 사전학습 O365+GoldG+Cap4M, 표 18)", fontsize=10)
save(fig, "own_odinw_paired")

# 2. 계산량: 텍스트 토큰 수에 따른 구성별 GMAC (800x1333)
M = R["macs"]
nts = [32, 64, 128, 195, 256]
keys = [f"800x1333_NT{n}" for n in nts]
enh_other = [M[k]["특징 강화기 GMAC"] - M[k]["  그 중 양방향 교차 점수·값 GMAC"] for k in keys]
bi = [M[k]["  그 중 양방향 교차 점수·값 GMAC"] for k in keys]
bb = [M[k]["백본 Swin-T 근사 GMAC"] for k in keys]
dec = [M[k]["디코더 GMAC"] for k in keys]
rest = [M[k]["총 GMAC"] - a - b - c - e for k, a, b, c, e in zip(keys, enh_other, bi, bb, dec)]
fig, ax = plt.subplots(figsize=(7.8, 4.2))
bottom = np.zeros(len(nts))
for lab, vals, col in [("백본 Swin-T(근사)", bb, GRAY), ("특징 강화기: 이미지 FFN·변형 어텐션·교차 투영·텍스트 층", enh_other, BLUE),
                       ("특징 강화기: 양방향 교차(점수·값, NI x NT)", bi, RED), ("디코더", dec, GREEN), ("BERT·헤드·투영", rest, "#d9a441")]:
    ax.bar([str(n) for n in nts], vals, bottom=bottom, label=lab, color=col)
    bottom += np.array(vals)
ax.axhline(464, color="k", ls="--", lw=1)
ax.text(-0.45, 472, "표 20의 464 G", ha="left", fontsize=9)
ax.set_xlabel("텍스트 토큰 수 NT (패딩 포함 길이)")
ax.set_ylabel("GMAC (이미지 800x1333, NI = 22,223)")
ax.set_ylim(0, 640)
ax.legend(fontsize=7.5, loc="upper left", ncol=2)
ax.set_title("텍스트 길이에 따른 순전파 계산량 산술", fontsize=10)
save(fig, "own_flops_vs_text_length")

# 3. LVIS: AP 열이 APr/APc/APf의 고정 가중 평균과 맞는가 (표 3, 17은 맞고 표 15는 어긋남)
L = R["tables"]["lvis_ap_vs_subsets"]
w = L["표 3과 표 17의 12행 합 1 제약 가중치(r,c,f)"]
res = L["행별 잔차"]
fig, ax = plt.subplots(figsize=(8.4, 4.2))
labs = list(res.keys())
ax.barh(range(len(labs)), [res[k] for k in labs], color=BLUE)
pred = L["표 15 행의 표 3 가중치 예측 AP"]
rep = L["표 15 행의 보고 AP"]
base = len(labs)
for i, k in enumerate(pred):
    ax.barh(base + i, rep[k] - pred[k], color=RED)
    labs.append(k)
ax.set_yticks(range(len(labs)))
ax.set_yticklabels(labs, fontsize=7.5)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel(f"보고 AP 마이너스 가중 평균(희귀 {w[0]:.3f}, 보통 {w[1]:.3f}, 빈번 {w[2]:.3f})로 계산한 AP")
ax.set_title("LVIS 표의 AP와 APr/APc/APf 일관성 (파랑: 표 3·17 12행, 빨강: 표 15)", fontsize=10)
save(fig, "own_lvis_consistency")
print("ok")
