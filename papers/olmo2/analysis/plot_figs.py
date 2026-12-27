"""직접 그린 그래프 4개를 report/figures/에 저장한다. 입력은 analysis/olmo2_tables.py(논문 표 값)와 recompute_results.json,
config_results.json이다. 실행: python3 analysis/plot_figs.py (olmo2 폴더 안에서)
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
sys.path.insert(0, HERE)
import olmo2_tables as T  # noqa: E402

os.makedirs(OUT, exist_ok=True)
for cand in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic", "Malgun Gothic"):
    if any(f.name == cand for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
C = json.load(open(os.path.join(HERE, "config_results.json")))

BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3261e"


def mean(x):
    return sum(x) / len(x)


# ------------------------------------------------------------ 그림 A: 표 6의 평균 대 FLOPs, 평균 구성별
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=False)
titles = ["10개 과제 평균(그림 1의 척도)", "개발 중에 본 6개 과제 평균", "개발 결정에 쓰지 않았다는 4개 과제 평균"]
sel = [lambda v: mean(v), lambda v: mean(v[:6]), lambda v: mean(v[6:])]
for ax, ttl, f in zip(axes, titles, sel):
    pts = []
    for name, avg, fl, v in T.T6:
        if fl is None:
            continue
        pts.append((name, fl, f(v)))
    for name, fl, y in pts:
        olmo = name.startswith("OLMo 2")
        ax.scatter(fl, y, s=60 if olmo else 28, color=RED if olmo else BLUE, zorder=3, marker="*" if olmo else "o")
        if olmo or name in ("Llama 3.1 8B", "Gemma 2 9B", "Qwen 2.5 7B"):
            ax.annotate(name.replace("OLMo 2 ", "O2-"), (fl, y), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    # 파레토 앞선(최대 y, 같은 계산량 이하에서)
    srt = sorted(pts, key=lambda t: t[1])
    best, front = -1, []
    for name, fl, y in srt:
        if y > best:
            front.append((fl, y)); best = y
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color=GREY, lw=1, ls="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("6ND 근사 FLOPs (x1e23, 표 6 값)")
    ax.set_title(ttl, fontsize=10)
    ax.grid(alpha=0.25)
axes[0].set_ylabel("평균 점수")
q = [p for p in T.T6 if p[0] == "Qwen 2.5 32B"][0]
axes[0].annotate("", xy=(35.1, mean(q[3])), xytext=(16.0, mean(q[3])), arrowprops=dict(arrowstyle="->", color=ORANGE))
axes[0].text(17, mean(q[3]) + 1.2, "Qwen 2.5 32B: 표 6의 16.0이 6ND로는 35.1", fontsize=7.5, color=ORANGE)
fig.suptitle("OLMo 2의 파레토 주장: 평균을 개발 과제와 비개발 과제로 나눠 다시 계산(점선은 계산량이 알려진 모델의 앞선)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_pareto_split.png"), dpi=170)
plt.close(fig)

# ------------------------------------------------------------ 그림 B: 표 14, 소핑 이득
fig, ax = plt.subplots(figsize=(7.4, 3.9))
mixes = list(R["t14_soup_minus_single"].keys())
metrics = ["OLMES MCF", "OLMES Gen", "MMLU MCF", "GSM*(n=200)"]
w = 0.19
for j, m in enumerate(metrics):
    ys = [R["t14_soup_minus_single"][mx][j] for mx in mixes]
    ax.bar([i + (j - 1.5) * w for i in range(len(mixes))], ys, w, label=m, color=[BLUE, "#5b8fd1", "#9db9e0", ORANGE][j])
ax.axhspan(-9.6, 9.6, xmin=0, xmax=1, color=ORANGE, alpha=0.08)
ax.text(5.35, 9.9, "GSM* 차이의 95% 반폭 약 9.6(독립 근사)", ha="right", fontsize=7.5, color=ORANGE)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(len(mixes)))
ax.set_xticklabels([f"믹스 {m}" for m in mixes])
ax.set_ylabel("수프 - 최고 단일 체크포인트 (점수)")
ax.set_title("표 14: 24칸 중 23칸이 0 이상이고, 믹스 E의 GSM*만 -17.5", fontsize=10)
ax.legend(fontsize=8, ncol=2, loc="lower left")
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_soup_gain.png"), dpi=170)
plt.close(fig)

# ------------------------------------------------------------ 그림 C: 표 13 대 공식 설정의 원천별 반복 배수
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, key in zip(axes, ("100B", "300B")):
    rows = C["stage2_repeat_multiples"][key]
    names = list(rows.keys())
    x = range(len(names))
    ax.bar([i - 0.27 for i in x], [rows[n]["table13_source_pct"] for n in names], 0.27, label="표 13 Source %", color=GREY)
    ax.bar([i for i in x], [rows[n]["yaml_source_pct"] for n in names], 0.27, label="공개 설정 파일", color=BLUE)
    ax.bar([i + 0.27 for i in x], [rows[n]["implied_by_table13_mix_pct"] for n in names], 0.27, label="표 13 Mix %가 암시", color=ORANGE)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, fontsize=8)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(f"{key} 믹스의 원천 사용률(원천 토큰 대비 %, 100은 1회)", fontsize=9.5)
    ax.grid(alpha=0.25, axis="y")
axes[0].set_ylabel("원천 토큰 대비 사용률 (%)")
axes[0].legend(fontsize=8)
fig.suptitle("Dolmino 믹스 구성: 100B의 Wiki(100 대 198)와 수학(200 대 232 대 164), 300B의 수학(400 대 303)이 어긋남", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_mix_multiples.png"), dpi=170)
plt.close(fig)

# ------------------------------------------------------------ 그림 D: 표 9, 중간학습 이득의 구성
fig, ax = plt.subplots(figsize=(7.2, 3.9))
sizes = ["1B", "7B", "13B", "32B"]
d6 = [R["t9"][s]["dev6_gain"] for s in sizes]
h3 = [R["t9"][s]["heldout3_gain_no_gsm8k"] for s in sizes]
gs = [R["t9"][s]["gsm8k_gain"] for s in sizes]
w = 0.26
ax.bar([i - w for i in range(4)], d6, w, label="개발 6과제 평균", color=BLUE)
ax.bar([i for i in range(4)], h3, w, label="비개발 3과제(GSM8K 제외) 평균", color="#5b8fd1")
ax.bar([i + w for i in range(4)], gs, w, label="GSM8K", color=ORANGE)
for i, (a, b, c) in enumerate(zip(d6, h3, gs)):
    ax.text(i - w, a + 0.5, f"{a:.1f}", ha="center", fontsize=7.5)
    ax.text(i, b + 0.5, f"{b:.1f}", ha="center", fontsize=7.5)
    ax.text(i + w, c + 0.5, f"{c:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(range(4))
ax.set_xticklabels(sizes)
ax.set_ylabel("중간학습 후 - 전 (점수)")
ax.set_title("표 9 재계산: 이득의 대부분이 GSM8K(학습 믹스에 GSM8K 학습 분할 포함)", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_midtrain_gain.png"), dpi=170)
plt.close(fig)
print("wrote 4 figures to", OUT)
