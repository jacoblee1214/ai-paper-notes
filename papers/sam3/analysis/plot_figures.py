"""우리가 그리는 그래프 4장. verify_tables_results.json 을 읽는다. 실행: cd analysis && python3 plot_figures.py"""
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
V = json.load(open("verify_tables_results.json"))
os.makedirs("../report/figures", exist_ok=True)
os.makedirs("../publish/blog/images", exist_ok=True)


def save(fig, name):
    for d in ("../report/figures", "../publish/blog/images"):
        fig.savefig(f"{d}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) LVIS 상자 AP 대 cgF1 (표 1, 33)
L = V["lvis_box_AP_vs_cgF1"]
fig, ax = plt.subplots(figsize=(5.2, 4.2))
for n, a, c in zip(L["models"], L["AP"], L["cgF1"]):
    ax.scatter(a, c, color="#c0504d" if n == "SAM 3" else "#4f81bd", s=36)
    ax.annotate(n, (a, c), textcoords="offset points", xytext=(4, 4), fontsize=8)
ax.set_xlabel("LVIS 상자 AP"); ax.set_ylabel("LVIS 상자 cgF1")
ax.set_title(f"AP와 cgF1의 순위 (Spearman {L['spearman']})", fontsize=10)
ax.grid(alpha=.3)
save(fig, "own_ap_vs_cgf1")

# 2) 도메인별 Gold cgF1 (표 30)
G = V["gold_domain_best_baseline"]
dom = list(G)
sam = [G[d]["SAM3"] for d in dom]
base = [G[d]["cgF1"] for d in dom]
human = [64.1, 64.3, 70.4, 78.3, 80.4, 80.2, 71.6]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
x = range(len(dom))
w = 0.27
ax.bar([i - w for i in x], base, w, label="최고 기준선", color="#9bbb59")
ax.bar(list(x), sam, w, label="SAM 3", color="#c0504d")
ax.bar([i + w for i in x], human, w, label="사람(oracle)", color="#4f81bd")
ax.set_xticks(list(x)); ax.set_xticklabels(dom, fontsize=8, rotation=20)
ax.set_ylabel("cgF1"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
ax.set_title("SA-Co/Gold 도메인별 인스턴스 분할 cgF1 (표 30)", fontsize=10)
save(fig, "own_gold_domains")

# 3) 사람 대비 비율: 프로토콜과 지표
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
names = ["Gold\n(oracle)", "사람만 무작위 쌍\n가정 환산\n(참고, 직접\n비교 아님)"]
vals = [54.1 / 72.8 * 100, 54.1 / 53.0 * 100]
axs[0].bar(names, vals, color=["#c0504d", "#e6a0a0"])
for i, v in enumerate(vals):
    axs[0].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
axs[0].set_ylim(0, 120); axs[0].set_ylabel("SAM 3 / 사람 (%)")
axs[0].set_title("Gold: 사람 기준선 프로토콜 민감도", fontsize=9)
H = V["human_ratio"]
labels = ["SA-V", "YT1B", "Smart\nGlasses"]
ph = [H["VEval pHOTA SA-V test (58.0/70.5)"], H["VEval pHOTA YT1B test (69.9/78.4)"], H["VEval pHOTA SmartGlasses test (63.6/72.3)"]]
cf = [H["VEval cgF1 SA-V test (30.3/53.1)"], H["VEval cgF1 YT1B test (50.8/71.2)"], H["VEval cgF1 SmartGlasses test (36.4/58.5)"]]
x = range(3)
axs[1].bar([i - .2 for i in x], [p * 100 for p in ph], .4, label="pHOTA", color="#4f81bd")
axs[1].bar([i + .2 for i in x], [c * 100 for c in cf], .4, label="cgF1", color="#c0504d")
axs[1].set_xticks(list(x)); axs[1].set_xticklabels(labels, fontsize=8)
axs[1].set_ylim(0, 110); axs[1].legend(fontsize=8)
axs[1].set_title("VEval: 지표별 사람 대비", fontsize=9)
fig.tight_layout()
save(fig, "own_human_ratio")

# 4) AI 검증자 처리량 배수 대 음성 비중 (표 15)
S = V["ai_verifier_speedup_vs_negative_share"]
ps = [float(k) for k in S]
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot(ps, list(S.values()), "o-", color="#c0504d")
ax.axvline(0.885, color="gray", ls="--", lw=.8)
ax.text(0.885, 1.2, " 논문 88.5%", fontsize=8, ha="right")
ax.axhline(2.0, color="gray", ls=":", lw=.8)
ax.set_xlabel("음성 NP 비중"); ax.set_ylabel("AI 검증자 처리량 배수")
ax.set_title("엔진(전부 사람) 대 엔진(AI 검증) 처리량, 표 15 재계산", fontsize=9)
ax.grid(alpha=.3)
save(fig, "own_speedup_vs_negatives")
print("ok")
