"""직접 계산한 값과 논문 그림 7에서 읽은 값으로 그림 한 장을 그린다(논문 그림 자체가 아니다).

(a) run_checks_results.json: 이진 보상에서 GRPO의 기대 기울기 배율 c(p, G)
(b) digitize_fig7_results.json: 그림 7의 곡선에서 읽은 값으로 다시 그린 RL - Instruct 격차(Maj@K, Pass@K)
(c) run_checks_results.json: 답 클래스 토이에서 기대 GRPO 10스텝 뒤의 Maj@K, Pass@K 증분
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = Path(__file__).parent
d = json.loads((here / "run_checks_results.json").read_text(encoding="utf-8"))
f7 = json.loads((here / "digitize_fig7_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.7))

cols = {"4": "#7a9cc6", "8": "#1f6f8b", "16": "#b5532a", "64": "#4a2f8f"}
for G, row in d["scale_factor_vs_p"].items():
    ax[0].plot(row["p"], row["c_std"], "o-", ms=3, color=cols[G], label=f"G = {G} (표준편차 나눔)")
    ax[0].axhline(row["c_mean_only"], color=cols[G], ls=":", lw=1)
ax[0].set_yscale("log")
ax[0].set_xlabel("질문의 정답률 p")
ax[0].set_ylabel("참 기울기 ∇p에 곱해지는 배율 c(p, G)")
ax[0].set_title("(a) 표준편차 나눔은 p가 0이나 1에 가까운\n질문의 배율을 키운다 (점선: 평균만 뺀 판 (G-1)/G)", fontsize=10)
ax[0].legend(frameon=False, fontsize=8)

K = f7["GSM8K"]["Maj@K-RL"]["K"]
x = list(range(len(K)))
for panel, ls in (("GSM8K", "-"), ("MATH", "--")):
    g = f7[panel]["_summary"]["RL_minus_Instruct"]
    ax[1].plot(x, g["Maj@K"], "o" + ls, color="#1f6f8b", label=f"{panel} Maj@K")
    ax[1].plot(x, g["Pass@K"], "s" + ls, color="#b5532a", label=f"{panel} Pass@K")
ax[1].axhline(0, color="gray", lw=0.8)
ax[1].set_xticks(x)
ax[1].set_xticklabels([str(k) for k in K])
ax[1].set_xlabel("K (그림 7의 등간격 가로축)")
ax[1].set_ylabel("RL - Instruct (정확도 %p)")
ax[1].set_title("(b) 논문 그림 7에서 읽은 값으로 다시 그림\n(온도 0.7, 판독 오차 약 0.1점)", fontsize=10)
ax[1].legend(frameon=False, fontsize=8)

t = d["class_level_maj_pass_toy"]["G64_lr0.045"]["delta_after_10"]
ax[2].plot(x, [100 * v for v in t["Maj@K"]], "o-", color="#1f6f8b", label="Maj@K")
ax[2].plot(x, [100 * v for v in t["Pass@K"]], "s-", color="#b5532a", label="Pass@K")
ax[2].axhline(0, color="gray", lw=0.8)
ax[2].set_xticks(x)
ax[2].set_xticklabels([str(k) for k in d["class_level_maj_pass_toy"]["K"]])
ax[2].set_xlabel("K")
ax[2].set_ylabel("기대 GRPO 10스텝 뒤 증분 (%p)")
ax[2].set_title("(c) 답 클래스 토이(16질문, G = 64):\nPass@K 증분은 0으로 수렴, Maj@K 증분은 남음", fontsize=10)
ax[2].legend(frameon=False, fontsize=8)

fig.tight_layout()
(here.parent / "figures").mkdir(exist_ok=True)
fig.savefig(here.parent / "figures" / "grpo_toy.png", dpi=150)
print("saved", here.parent / "figures" / "grpo_toy.png")
