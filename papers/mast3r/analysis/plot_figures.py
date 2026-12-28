"""우리가 그리는 그래프 3장. mast3r_checks_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py
값은 논문 표(표 2)와 우리 검산 결과이고, 논문 그림은 쓰지 않았다."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open("mast3r_checks_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)
BLUE, RED, GRAY, GREEN = "#1f5fae", "#c0504d", "#7f7f7f", "#3a8a4f"


def save(fig, name):
    for a in fig.axes:
        if a.get_yscale() != "linear":
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1. Map-free 시험 집합 AUC: 깊이 출처별
rows = [("RPR", 0.402, "DPT"), ("SIFT", 0.504, "DPT"), ("SP+SG", 0.602, "DPT"), ("LoFTR", 0.634, "KBR"),
        ("DUSt3R", 0.697, "DPT"), ("MASt3R\n(DPT 깊이)", 0.726, "DPT"), ("MASt3R\n(자체 깊이)", 0.933, "자체"),
        ("MASt3R\n직접 회귀", 0.941, "자체")]
fig, ax = plt.subplots(figsize=(8.2, 3.9))
cols = {"DPT": GRAY, "KBR": "#d9a441", "자체": BLUE}
ax.bar(range(len(rows)), [r[1] for r in rows], color=[cols[r[2]] for r in rows])
for i, r in enumerate(rows):
    ax.text(i, r[1] + 0.012, f"{r[1]:.3f}", ha="center", fontsize=8)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels([r[0] for r in rows], fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel("VCRE(<90px) AUC, Map-free 시험 집합")
ax.axhline(0.634, color=RED, lw=0.8, ls="--")
ax.text(-0.45, 0.645, "논문이 고른 비교 기준 0.634", color=RED, fontsize=7.5, ha="left")
ax.axhline(0.697, color=GREEN, lw=0.8, ls="--")
ax.text(-0.45, 0.707, "같은 표의 DUSt3R 0.697", color=GREEN, fontsize=7.5, ha="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=f"깊이: {k}") for k, c in cols.items()], fontsize=8, loc="upper center")
ax.set_title("30점 향상의 대부분은 깊이 출처가 바뀐 것에서 옵니다 (논문 표 2를 우리가 옮겨 그림)", fontsize=9.5)
save(fig, "own_mapfree_depth_source")

# 2. 고속 매칭: 질의 수 비와 활성 점 감소
r4, r5 = R["4_fast_nn_arithmetic"], R["5_frm_theorem_check"]
fig, axs = plt.subplots(1, 2, figsize=(9.8, 3.5), gridspec_kw={"wspace": 0.35})
ks = [768, 3000, 12000, 49000]
axs[0].bar(range(4), [r4["WH_over_k"][str(k)] for k in ks], color=BLUE)
for i, k in enumerate(ks):
    axs[0].text(i, r4["WH_over_k"][str(k)] * 1.04, f"{r4['WH_over_k'][str(k)]:g}", ha="center", fontsize=8)
axs[0].axhline(64, color=RED, ls="--", lw=0.9)
axs[0].text(3.4, 70, "논문 보고 64배(k=3000)", color=RED, fontsize=7.5, ha="right")
axs[0].set_xticks(range(4))
axs[0].set_xticklabels([f"k={k}" for k in ks], fontsize=8)
axs[0].set_yscale("log")
axs[0].set_ylabel("N/k (N=196,608)")
axs[0].set_title("같은 알고리즘의 이상 속도비 N/k", fontsize=9.5)
act = [x / 3000 for x in r4["fig3_center_read_active"][:6]]
axs[1].plot(range(6), act, "o-", color=BLUE, label="논문 그림 3 가운데에서 읽은 값 (근사)")
for name, c in (("iid", GRAY), ("smooth", GREEN)):
    a = r5[name]["active_counts_all_seeds"]
    a = a + [0] * (6 - len(a))
    axs[1].plot(range(6), [x / a[0] for x in a[:6]], "s--", color=c, ms=4, label=f"우리 한 인스턴스: {name}")
axs[1].set_xlabel("반복 t")
axs[1].set_ylabel("남은 시작점 비율")
axs[1].set_yscale("symlog", linthresh=1e-3)
axs[1].legend(fontsize=7)
axs[1].set_title("활성 점은 몇 번 안에 0으로", fontsize=9.5)
save(fig, "own_fast_nn_arithmetic")

# 3. InLoc에서 MASt3R-DKM 차이가 유의하려면 불일치 쌍이 얼마 이하여야 하는가
fig, ax = plt.subplots(figsize=(6.6, 3.6))
labs, vals, ns = [], [], []
for m in R["3_table4_stats"]["mcnemar"][:4]:
    labs.append(m["비교"].split(":")[0].replace("InLoc ", "") + "\n" + m["비교"].split(": ")[1].split(" vs")[0].replace("MASt3R ", ""))
    vals.append(m["불일치 비율 상한"] * 100)
ax.bar(range(len(vals)), vals, color=BLUE)
for i, v in enumerate(vals):
    ax.text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=8)
ax.axhspan(20, 35, color=RED, alpha=0.12)
ax.text(3.45, 27, "두 방법이 갈리는 질의 비율의\n흔한 범위(가정 20-35%)", color=RED, fontsize=7.5, ha="right", va="center")
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labs, fontsize=7.5)
ax.set_ylabel("유의(z>1.96)하려면 불일치 질의 비율이\n이 값보다 작아야 함 (%)")
ax.set_ylim(0, 40)
ax.set_title("InLoc에서 MASt3R-DKM 차이의 유의 조건 (우리 계산, McNemar 근사)", fontsize=9)
save(fig, "own_inloc_mcnemar")
print("ok")
