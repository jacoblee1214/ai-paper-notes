"""우리가 그리는 그래프 4장. verify_tables_results.json, arch_cost_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open("verify_tables_results.json"))
A = json.load(open("arch_cost_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 그림 15 막대의 37개 차이 (SAM 2 - SAM, 1클릭 mIoU)
fig15 = {"DH OCM": 41.1, "EndoVis": 19.7, "FBMS": 18.1, "TrashCan": 16.9, "OVIS": 16.5, "LVOSv2": 15.5, "DRAM": 11.7,
         "UVO": 10.4, "ESD": 9.5, "LV-VIS": 7.4, "EgoHOS": 6.6, "PIDRay": 6.5, "iShape": 5.2, "STREETS": 5.1,
         "Plittersdorf": 4.7, "VIPSeg": 4.6, "Virtual KITTI": 4.6, "DOORS": 4.5, "ZeroWaste-f": 4.4, "NDD20": 4.0,
         "Ego-Exo4D": 3.6, "CFD": 3.6, "IBD": 3.4, "VISOR": 3.2, "VOST": 3.0, "LCT": 2.6, "GTEA": 2.1, "WoodScape": 1.3,
         "BBBC038v1": 0.9, "ADE20K": 0.6, "Hypersim": 0.1, "LVIS": -0.4, "TimberSeg": -0.6, "Cityscapes": -1.7,
         "HT1080WT": -3.4, "PPDLS": -4.8, "NDISPark": -6.6}
new14 = {"LCT", "VOST", "LV-VIS", "FBMS", "Virtual KITTI", "CFD", "VIPSeg", "DH OCM", "EndoVis", "ESD", "UVO", "Ego-Exo4D", "LVOSv2", "HT1080WT"}
names = list(fig15)
vals = [fig15[n] for n in names]
cols = ["#c0504d" if n in new14 else "#4f81bd" for n in names]
fig, ax = plt.subplots(figsize=(5.6, 6.4))
ax.barh(range(len(names))[::-1], vals, color=cols)
ax.set_yticks(range(len(names))[::-1]); ax.set_yticklabels(names, fontsize=6.5)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("1클릭 mIoU 차이 (SAM 2 - SAM), 논문 그림 15의 값")
ax.set_title("37개 데이터셋 중 31개 양수, 6개 음수 (본문은 29개, 최대 53.9)", fontsize=9)
ax.text(18, 6, "붉은색: 영상 도메인", color="#c0504d", fontsize=8); ax.text(18, 8.5, "파란색: 이미지 도메인", color="#4f81bd", fontsize=8)
save(fig, "own_fig15_deltas")

# 2) 영상 분할 표 6: 격차와 영상 수 기반 근사 2*SE 막대 (sigma_d=12 가정)
rows = V["se_sensitivity"]
labs = list(rows)
gap = [rows[k]["gap"] for k in labs]
nv = [rows[k]["n_videos"] for k in labs]
fig, ax = plt.subplots(figsize=(6.0, 3.4))
for i, (g, n) in enumerate(zip(gap, nv)):
    for sd, c, off in ((8, "#2a7", -0.12), (16, "#a52", 0.12)):
        se = sd / math.sqrt(n)
        ax.errorbar(g, i + off, xerr=2 * se, fmt="o", color=c, capsize=3, label=f"2SE, sigma_d={sd}" if i == 0 else None)
ax.set_yticks(range(len(labs))); ax.set_yticklabels([f"{l} (n={n})" for l, n in zip(labs, nv)], fontsize=8)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("J&F 격차 (SAM 2 B+ - 최고 기존), 막대는 영상 수 기준 2SE (가정)")
ax.legend(frameon=False, fontsize=7)
ax.set_title("DAVIS는 구별 불가, YTVOS는 가정에 따라 갈림, 나머지는 큼", fontsize=9)
save(fig, "own_table6_se")

# 3) 비용 모델: 메모리 어텐션 대 이미지 인코더 (B+), 해상도별, K=7
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2))
res = [512, 768, 1024]
enc = [A["encoder_GMACs"]["B+"][str(r)] for r in res]
mem = [A["memattn_GMACs"][str(r)]["K=7"] for r in res]
axs[0].plot(res, enc, "o-", label="이미지 인코더 Hiera-B+"); axs[0].plot(res, mem, "s-", label="메모리 어텐션 (K=7)")
axs[0].set_xlabel("입력 해상도 r"); axs[0].set_ylabel("GMACs / 프레임 (객체 1개)"); axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("메모리 어텐션은 r^4 로 늘어 1024에서 인코더와 비슷", fontsize=9)
Ks = [1, 3, 7, 11, 15]
for r in res:
    axs[1].plot(Ks, [A["memattn_GMACs"][str(r)][f"K={k}"] for k in Ks], "o-", label=f"r={r}")
axs[1].set_xlabel("메모리 프레임 수 K"); axs[1].set_ylabel("메모리 어텐션 GMACs"); axs[1].legend(frameon=False, fontsize=8)
axs[1].set_title("K에 선형", fontsize=9)
save(fig, "own_cost_model")

# 4) 표 9 속도: 논문 대 비용 모델
t9 = A["table9_speed_model"]
items = [(k.split(" (논문 ")[0], float(k.split(" (논문 ")[1].rstrip("x)")), v) for k, v in t9.items()]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
x = range(len(items))
ax.bar([i - 0.2 for i in x], [o for _, o, _ in items], 0.4, label="논문 표 9 (측정)")
ax.bar([i + 0.2 for i in x], [p for _, _, p in items], 0.4, label="MAC 반비례 모델 (우리)")
ax.set_xticks(list(x)); ax.set_xticklabels([n for n, _, _ in items], rotation=35, ha="right", fontsize=7)
ax.set_ylabel("상대 처리량 (기본=1)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("처리량 변화 방향은 맞고 크기는 모델이 과대(해상도, 인코더 크기)", fontsize=9)
save(fig, "own_table9_speed")
print("ok")
