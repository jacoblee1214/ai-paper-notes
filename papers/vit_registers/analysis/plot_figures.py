"""우리가 그리는 그래프 3개. table_check_results.json을 읽는다."""
import json, os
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
R = json.load(open("table_check_results.json"))
os.makedirs("../publish/blog/images", exist_ok=True)
os.makedirs("../report/figures", exist_ok=True)
def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# 1) register 개수별 FLOPs 오버헤드(224px, 518px)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ns = list(range(0, 17))
def curve(L, d, res):
    T0 = (res//14)**2 + 1
    m = lambda T: L*(12*d*d*T + 2*d*T*T)
    return [100*(m(T0+n)/m(T0)-1) for n in ns]
ax.plot(ns, curve(24, 1024, 224), label="ViT-L/14, 224px (257 토큰)")
ax.plot(ns, curve(24, 1024, 518), label="ViT-L/14, 518px (1370 토큰)")
ax.axhline(2, color="gray", ls=":", lw=1)
ax.set_xlabel("register 수 n"); ax.set_ylabel("FLOPs 증가 (%)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("register 추가 FLOPs (우리 계산)", fontsize=10)
save(fig, "own_flops")

# 2) 그림 8 읽은 값: 개수별 이득
f8 = R["fig8_read_from_plot"]
fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.8))
for ax, k, t in zip(axs, ["imagenet", "seg_miou", "depth_rmse"], ["ImageNet top-1", "분할 mIoU 평균", "깊이 rmse 평균 (낮을수록 좋음)"]):
    ax.plot(f8["n_reg"], f8[k], "o-"); ax.set_title(t, fontsize=9); ax.set_xlabel("register 수")
axs[0].axhline(84.8, color="r", ls="--", lw=1); axs[0].text(5, 84.7, "표 2의 4개 값 84.8", color="r", fontsize=7)
fig.suptitle("그림 8을 눈금으로 읽은 근사값 (오차 막대 없음)", fontsize=9, y=1.03)
save(fig, "own_fig8_values")

# 3) 표 3 corloc 변화와 95% 구간(이미지 수 가정)
fig, ax = plt.subplots(figsize=(5.6, 3.4))
y = 0; ticks = []; labels = []
for k, v in R["table3_corloc"].items():
    c = {"DeiT-III": "C0", "OpenCLIP": "C1", "DINOv2": "C2"}[k.split("/")[1]]
    lo, hi = v["ci95_pp"]
    ax.errorbar(v["delta_pp"], y, xerr=[[v["delta_pp"]-lo], [hi-v["delta_pp"]]], fmt="o", color=c)
    ticks.append(y); labels.append(k); y += 1
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
ax.set_xlabel("corloc 변화 (%p), 이항 95% 구간 (이미지 수 가정, 학습 시드 분산 제외)")
ax.invert_yaxis(); ax.set_title("표 3: register 추가 효과", fontsize=10)
save(fig, "own_table3_ci")
