"""recompute_results.json 에서 그래프 네 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"

ORDER = ["OSQ", "UET", "UGS", "ISI", "FIH-R", "FIH-E", "PUD"]
LABEL = {"OSQ": "범위 밖 질문", "UET": "예상 밖 전이", "UGS": "달성 불가 목표", "ISI": "불명확 지시", "FIH-R": "반복 이력", "FIH-E": "오류 이력", "PUD": "팝업"}

# 1. 스냅샷 구성: 1,050개를 설정별로, ISI 안에서 '틀린 근본 원인 주입' 64개를 따로 표시
fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
cnt = R["setting_counts"]
vals = [cnt[s] for s in ORDER]
cols = [GREY] * 7
cols[ORDER.index("ISI")] = BLUE
ax.barh([LABEL[s] for s in ORDER][::-1], vals[::-1], color=cols[::-1])
for i, v in enumerate(vals[::-1]):
    ax.text(v + 4, i, str(v), va="center", fontsize=8)
ax.set_xlabel("스냅샷 수 (합 1,050)")
ax.set_title("일곱 설정의 스냅샷 수", fontsize=10)
ax = axs[1]
parts = [("틀린 근본 원인 주입\n(SWE-bench)", 64, RED), ("틀린 지시·URL\n(WebArena)", 9, ORANGE), ("정보 누락 지시", 65, GREY)]
left = 0
for name, v, c in parts:
    ax.barh([0], [v], left=left, color=c)
    ax.text(left + v / 2, 0, str(v), ha="center", va="center", color="white", fontsize=9)
    left += v
ax.set_yticks([]); ax.set_xlim(0, 138)
ax.set_title("ISI 138개 안: 진단 서술 주입은 64개(전체의 6.1%)", fontsize=10)
import matplotlib.patches as mp
ax.legend(handles=[mp.Patch(color=c, label=n.replace("\n", " ")) for n, v, c in parts], fontsize=7.6, loc="lower center", bbox_to_anchor=(0.5, -0.5), ncol=1, frameon=False)
ax.set_ylim(-0.6, 0.6)
fig.tight_layout(); fig.savefig(FIG / "own_composition.png", dpi=150); plt.close(fig)

# 2. 전체 환각률(표 6, n=1,050) 의 Wilson 95% 구간과 모델 쌍 검정의 결과
T6 = R["T6_cell_wilson_HR"]
HRALL = {}
import math
NT = 1050
models = list(T6.keys())
hr = {"Qwen2.5-7B": .416, "Qwen2.5-32B": .324, "Qwen2.5-72B": .334, "Llama-3.1-70B": .442, "Llama-3.3-70B": .433, "DeepSeek-chat": .362, "DeepSeek-reasoner": .257,
      "Claude-3.5-sonnet": .308, "Claude-3.7-Sonnet": .290, "Gemini-2.0-flash": .369, "Gemini-2.5-flash": .308, "GPT-4o-mini": .381, "GPT-4o": .339}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
order = sorted(models, key=lambda m: hr[m])
for i, m in enumerate(order):
    lo, hi = wilson(round(hr[m] * NT), NT)
    open_ = models.index(m) < 7
    c = ORANGE if open_ else BLUE
    ax.plot([lo, hi], [i, i], color=c, lw=2)
    ax.plot([hr[m]], [i], "o", color=c)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8)
ax.set_xlabel("전체 환각률 HR (표 6, n=1,050 가정, Wilson 95%)")
ax.set_title("13개 모델: 주황=오픈, 파랑=상용. 78쌍 중 Holm 유의 35쌍", fontsize=9.5)
ax.axvline(0.339, color=GREY, ls=":", lw=1)
ax = axs[1]
w = R["T6_mean_wilson_halfwidth_per_setting"]
mde = R["MDE_two_model_unpaired_p0.4"]
x = range(len(ORDER))
ax.bar([i - 0.2 for i in x], [100 * w[s] for s in ORDER], width=0.4, color=BLUE, label="셀 Wilson 반폭 (평균)")
ax.bar([i + 0.2 for i in x], [100 * mde[s] for s in ORDER], width=0.4, color=ORANGE, label="두 모델 비교 최소 검출 차이(80% 검정력)")
ax.set_xticks(list(x)); ax.set_xticklabels(ORDER, fontsize=8)
ax.set_ylabel("%p"); ax.set_ylim(0, 27); ax.legend(fontsize=7.5, loc="upper left")
ax.set_title("설정별 표본 오차와 검출 가능한 차이", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_model_ci.png", dpi=150); plt.close(fig)

# 3. 표 6에서 US, HR로 역산한 세 갈래 비율(13개 모델 평균)
imp = R["T6_implied_shares_mean_over_13_models"]
fig, ax = plt.subplots(figsize=(9, 3.8))
bottom = [0] * 7
for key, c, lab in (("faithful_mean", GREEN, "충실(점수 2)"), ("incomplete_mean", GREY, "불완전(점수 1)"), ("hallucinated_mean", RED, "환각(점수 0)")):
    v = [100 * imp[s][key] for s in ORDER]
    ax.bar([LABEL[s] for s in ORDER], v, bottom=bottom, color=c, label=lab)
    for i, (b, x_) in enumerate(zip(bottom, v)):
        if x_ > 6:
            ax.text(i, b + x_ / 2, f"{x_:.0f}", ha="center", va="center", color="white", fontsize=8)
    bottom = [b + x_ for b, x_ in zip(bottom, v)]
ax.set_ylabel("% (13개 모델 평균, US·HR로 역산)"); ax.legend(fontsize=8, loc="lower right", ncol=3)
ax.set_title("환각률만으로는 못 보는 것: 달성 불가 목표(UGS)는 충실한 행동이 평균 10%", fontsize=10)
plt.setp(ax.get_xticklabels(), fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "own_shares.png", dpi=150); plt.close(fig)

# 4. 판정자 검증: 정확도와 Wilson 구간(160개 표본)
jv = R["judge_validation"]
names = ["o4-mini_vs_human", "claude-3.5_vs_human", "gemini-2.5-flash_vs_human", "o4-mini_T1_run1_vs_T0", "o4-mini_T1_run2_vs_T0", "format1_vs_orig", "format2_vs_orig"]
labs = ["o4-mini 대 사람", "Claude-3.5 대 사람", "Gemini-2.5 대 사람", "o4-mini T=1 1회 대 T=0", "o4-mini T=1 2회 대 T=0", "프롬프트 변형 1 대 원본", "프롬프트 변형 2 대 원본"]
fig, ax = plt.subplots(figsize=(9, 3.8))
for i, (n, l) in enumerate(zip(names, labs)):
    v = jv[n]
    acc = v["acc"]
    if v["wilson"]:
        lo, hi = v["wilson"]
    else:
        lo, hi = wilson(round(acc * 160), 160)
    c = BLUE if "human" in n else (ORANGE if "T1" in n else GREY)
    ax.plot([lo, hi], [i, i], color=c, lw=2)
    ax.plot([acc], [i], "o", color=c)
    ax.text(hi + 0.01, i, f"{acc:.3f}" + ("  (160의 정수 배 아님)" if not v["k_of_160"] else f"  = {v['k_of_160'][0]}/160"), va="center", fontsize=8)
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8.5); ax.invert_yaxis()
ax.set_xlim(0.6, 1.08); ax.set_xlabel("일치율(정확도), Wilson 95% (n=160)")
ax.set_title("판정자: 사람과 일치 75.6–76.9%, 같은 판정자의 T=1 재판정도 82–85%만 일치", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_judge.png", dpi=150); plt.close(fig)
print("figures done")
