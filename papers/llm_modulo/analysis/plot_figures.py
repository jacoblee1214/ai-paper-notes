"""우리가 그리는 그래프 3장. recompute_results.json을 읽는다. 실행: cd analysis && python3 -I plot_figures.py"""
import json
import os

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
V = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 검증기 판별력: Youden J = 민감도 + 특이도 - 1 (0이면 기저율만 맞히는 수준)
S2 = V["verifier_discrimination_2402.08115_table2"]
labels = ["Game of 24\n(Stechly)", "그래프 색칠\n(Stechly)", "Mystery BW\n(Stechly)", "Blocksworld\n(Valmeekam, 100문항)"]
js = [S2["Game of 24"]["youden_J"], S2["Graph Coloring"]["youden_J"], S2["Mystery Blocksworld"]["youden_J"],
      V["self_critique_2310.08118"]["verifier_confusion"]["youden_J"]]
fig, ax = plt.subplots(figsize=(7.4, 3.5))
cols = ["#4f81bd" if j > 0.3 else "#c0504d" for j in js]
ax.bar(range(4), js, color=cols, width=0.55)
for i, j in enumerate(js):
    ax.text(i, j + (0.03 if j >= 0 else -0.08), f"{j:.2f}", ha="center", fontsize=9)
ax.axhline(0, color="#222", lw=0.8)
ax.set_xticks(range(4))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("Youden J (TPR + TNR - 1)")
ax.set_ylim(-0.15, 0.85)
ax.set_title("GPT-4 자기 검증의 판별력: 도메인에 따라 0.7에서 0까지", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_verifier_youden")

# 2) 역프롬프트 성공률: 실패 50문항 부분집합 대 모집단 환산 대 iid 예측
B = V["backprompt_VAL_2305.15771_table4"]
doms = ["Blocksworld", "Logistics", "Mystery BW"]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
w = 0.2
series = [("한 번 시도(표 1)", "one_shot_pct", "#9bbb59"),
          ("논문이 쓴 값: 실패한 50문항의 15라운드 성공률", "failed_subset_success_pct", "#f79646"),
          ("전체 문항으로 환산", "population_estimate_pct", "#4f81bd"),
          ("iid 가정 예측", "iid_15_rounds_prediction_pct", "#bbbbbb")]
for i, (lab, key, col) in enumerate(series):
    ys = [B[d][key] for d in doms]
    ax.bar([x + (i - 1.5) * w for x in range(3)], ys, width=w, color=col, label=lab)
    for x, y in zip(range(3), ys):
        ax.text(x + (i - 1.5) * w, y + 1.5, f"{y:.0f}", ha="center", fontsize=7.5)
ax.set_xticks(range(3))
ax.set_xticklabels(doms)
ax.set_ylabel("%")
ax.set_ylim(0, 112)
ax.set_title("VAL 역프롬프트(GPT-4, 15라운드): 82%는 실패한 문항 부분집합의 값", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_backprompt_population")

# 3) 건전성 모형: 비판자의 거짓 수락률 alpha에 따른 "수락된 출력이 틀릴 확률"
fig, ax = plt.subplots(figsize=(7.4, 3.5))
alphas = [i / 200 for i in range(0, 201)]
for q, col in ((0.343, "#4f81bd"), (0.05, "#c0504d")):
    ys = []
    for a in alphas:
        w_ = (1 - q) * a
        s_ = q + w_
        ys.append(100 * w_ / s_)
    ax.plot(alphas, ys, color=col, label=f"후보가 정답일 확률 q = {q}  (β = 0)")
ax.scatter([38 / 45], [V["self_critique_2310.08118"]["verifier_confusion"]["P_invalid_given_accepted_pct"]],
           color="#222", zorder=5, label="관측: GPT-4 검증기(α = 38/45, 수락 중 틀림 38/92)")
ax.set_xlabel("비판자의 거짓 수락률 α (틀린 후보를 통과시킬 확률)")
ax.set_ylabel("수락된 출력이 틀릴 확률 (%)")
ax.set_title("후보가 독립인 모형: 수락된 출력의 오류율은 α와 q로 정해지고 K와 무관", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "own_soundness_alpha")
print("ok")
