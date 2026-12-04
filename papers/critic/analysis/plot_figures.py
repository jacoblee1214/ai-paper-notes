"""우리가 그리는 그래프 4장. recompute_results.json과 curves_results.json을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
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
C = json.load(open("curves_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 초기 답 대비 이득: CRITIC 대 CRITIC w/o Tool (OpenAI 두 모델, QA EM과 수학)
rows = []
byl = {c["label"]: c for c in V["gain_vs_initial"]}
for m, short in (("gpt-3.5-turbo", "ChatGPT"), ("text-davinci-003", "davinci")):
    for s in ("AmbigNQ", "TriviaQA", "HotpotQA"):
        a = byl[f"QA {m} {s} (CoT 대비 CRITIC)"]
        b = byl[f"QA {m} {s} (CoT 대비 w/o Tool)"]
        rows.append((f"{short} {s}", a["d_pp"], b["d_pp"]))
    for s in ("GSM8k", "SVAMP", "TabMWP"):
        a = byl[f"Math {m} {s} (PoT 대비 CRITIC)"]
        b = byl[f"Math {m} {s} (PoT 대비 w/o Tool)"]
        rows.append((f"{short} {s}", a["d_pp"], b["d_pp"]))
fig, ax = plt.subplots(figsize=(8.6, 4.6))
w = 0.38
xs = range(len(rows))
ax.bar([x - w / 2 for x in xs], [r[1] for r in rows], w, color=RED, label="CRITIC (도구 있음)")
ax.bar([x + w / 2 for x in xs], [r[2] for r in rows], w, color=BLUE, label="CRITIC w/o Tool")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(list(xs))
ax.set_xticklabels([r[0] for r in rows], rotation=55, ha="right", fontsize=8)
ax.set_ylabel("초기 답(CoT 또는 PoT) 대비 정확도 변화 (%p)")
ax.set_title("도구가 더한 몫은 QA에서 크고 수학에서 작다 (논문 표 1, 2에서 재계산)", fontsize=10)
ax.legend(fontsize=8)
save(fig, "own_gain_vs_initial")

# 2) 반복 곡선 (PDF 벡터에서 복원): ChatGPT QA EM 3개와 GSM8k ChatGPT
fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0))
for ax, p in zip(axes[:3], C["fig7_QA_chatgpt_EM"]):
    for key, col, lab, ls in (("CRITIC", RED, "CRITIC", "-"), ("CRITIC_oracle", BLUE, "CRITIC* (오라클)", "--"),
                              ("CRITIC_wo_tool", GREY, "w/o Tool", ":")):
        s = p["series"][key]
        ax.plot([int(i) for i in s], list(s.values()), ls, marker="o", ms=3.5, color=col, label=lab)
    ax.set_title(f"ChatGPT {p['panel']} (EM)", fontsize=9)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("반복", fontsize=8)
g = C["fig4_GSM8k_chatgpt_then_davinci"][0]["series"]
ax = axes[3]
for key, col, lab, ls in (("CRITIC", RED, "CRITIC", "-"), ("CRITIC_oracle", BLUE, "CRITIC* (오라클)", "--"),
                          ("CRITIC_wo_tool", GREY, "w/o Tool", ":")):
    s = g[key]
    ax.plot([int(i) for i in s], list(s.values()), ls, marker="o", ms=3.5, color=col, label=lab)
ax.set_title("ChatGPT GSM8k", fontsize=9)
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xlabel("반복", fontsize=8)
axes[0].legend(fontsize=7)
fig.suptitle("반복 곡선(논문 그림 7, 4의 벡터에서 복원): 도구 있는 이득의 약 90%가 1회차에 나온다", fontsize=10, y=1.03)
save(fig, "own_iteration_curves")

# 3) 표 7: GSM8k ChatGPT 전환 분해
t7 = V["table7"]
types = ["intrinsic", "unreasonable", "syntax", "runtime"]
names = ["추론 오류\n(도구가 못 잡음)", "비합리적 출력", "문법 오류", "실행 오류"]
init = [t7["by_error_type"][t]["init_errors"] for t in types]
fixed = [t7["by_error_type"][t]["fixed"] for t in types]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.bar(names, init, color="#cfcfcf", label="초기 오답")
ax.bar(names, fixed, color=GREEN, label="CRITIC이 고침")
for i, (a, b) in enumerate(zip(init, fixed)):
    ax.text(i, a + 4, f"{b}/{a}\n({100 * b / a:.0f}%)", ha="center", fontsize=8)
ax.bar(["정답을\n망침"], [t7["broken(정답->오답)"]], color=RED, label=f"정답->오답 {t7['broken(정답->오답)']}/{t7['init_correct']} (4.3%)")
ax.set_ylabel("문항 수 (GSM8k 1,319)")
ax.set_ylim(0, 330)
ax.legend(fontsize=8, loc="upper right")
ax.set_title("GSM8k ChatGPT: 고침의 64%는 도구가 신호를 줄 수 없는 오류 유형 (표 7)", fontsize=10)
save(fig, "own_gsm8k_transitions")

# 4) 오라클 거부 표집 대 CRITIC* (EM 차이)
cells = V["rejection_vs_critic_star"]["cells"]
labs = [f"{c['model'].replace('text-davinci-003', 'davinci').replace('gpt-3.5-turbo', 'ChatGPT').replace('llama-2-', 'L2-')} {c['set'][:5]}" for c in cells]
diff = [c["CRITIC*_EM"] - c["RejSamp_EM"] for c in cells]
fig, ax = plt.subplots(figsize=(8.6, 3.6))
ax.bar(range(len(cells)), diff, color=[RED if d > 0 else BLUE for d in diff])
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(cells)))
ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("CRITIC* EM - 거부 표집 EM (%p)")
ax.set_title("오라클 대 오라클: 거부 표집이 앞서는 칸은 15칸 중 6칸 (OpenAI 1, LLaMA-2 5)", fontsize=10)
save(fig, "own_rejection_vs_critic_star")
print("ok")
