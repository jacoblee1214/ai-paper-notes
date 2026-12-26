"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: recompute_results.json, digitize_results.json
논문 곡선을 다시 그린 것은 PDF 벡터에서 읽은 점(digitize_figures.py)으로 그린 우리 그림이다.
실행: python3 -I analysis/plot_figures.py -> report/figures/own_*.png
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
D = json.load(open(os.path.join(HERE, "digitize_results.json")))
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7f8c8d", "#2e8b57", "#d98200"


def pts(c):
    a = np.array(c["points"], float)
    return a[:, 0], a[:, 1]


# 1. 그림 1 재작도: 마지막 점 대 최근 10점
fig, ax = plt.subplots(figsize=(6.6, 3.8))
s, v = pts(D["fig1"]["avg@32"])
ax.plot(s, v, "o-", ms=3, lw=1, color=BLUE, label="DAPO avg@32 (논문 그림 1에서 읽은 점)")
ax.axhline(47.0, color=GREY, ls="--", lw=1)
ax.text(300, 47.6, "DeepSeek-R1-Zero-Qwen-32B 47.0 (다른 평가 설정)", fontsize=7.5, color=GREY)
m10 = D["fig1"]["avg@32"]["mean_last10"]
ax.hlines(m10, s[-10], s[-1], color=ORANGE, lw=2, label=f"마지막 10점 평균 {m10:.1f}")
ax.plot(s[-1], v[-1], "*", ms=14, color=RED, label=f"헤드라인 마지막 점 {v[-1]:.1f} (최고점)")
ax.set_xlabel("학습 단계(그래디언트 갱신)")
ax.set_ylabel("AIME 2024 avg@32 (%)")
ax.set_title("헤드라인 50은 마지막이자 최고인 한 점", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_fig1_headline.png"), dpi=150)
plt.close(fig)

# 2. 곡선 최고값 대 마지막 10점 평균
names = [("fig5a_wo_overlong_filtering", "그림 5a\nnaive GRPO"), ("fig5a_w_overlong_filtering", "그림 5a\n+OF"),
         ("fig2a_wo_clip_higher", "그림 2a\n-Clip-Higher"), ("fig2a_w_clip_higher", "그림 2a\n+Clip-Higher"),
         ("fig6_wo_dynamic_sampling", "그림 6\n-DS"), ("fig6_w_dynamic_sampling", "그림 6\n+DS"),
         ("fig1_avg@32", "그림 1\nDAPO")]
B = R["peak_selection_bias"]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
x = np.arange(len(names))
mx = [B[n]["reported_max_pp"] for n, _ in names]
m10 = [B[n]["mean_last10_pp"] for n, _ in names]
infl = [B[n]["expected_peak_inflation_pp"] for n, _ in names]
ax.bar(x - 0.2, mx, 0.4, color=RED, label="곡선 최고값(표 1이 쓴 값)")
ax.bar(x + 0.2, m10, 0.4, color=BLUE, label="마지막 10점 평균")
for i, (a, b, c) in enumerate(zip(mx, m10, infl)):
    ax.text(i - 0.2, a + 0.6, f"{a:.1f}", ha="center", fontsize=7)
    ax.text(i + 0.2, b + 0.6, f"{b:.1f}", ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels([l for _, l in names], fontsize=7.5)
ax.set_ylabel("AIME 2024 avg@32 (%)")
ax.set_title("최고값은 잡음만으로도 3.6-4.7%p 높게 나옴(점당 잡음, 점 수에서 계산)", fontsize=9.5)
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_peak_vs_last10.png"), dpi=150)
plt.close(fig)

# 3. 표 1 증분 대 verl 재현
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
T = R["table1"]["rows"]
lab = ["+Overlong\nFiltering", "+Clip-\nHigher", "+Soft\nOverlong", "+Token-\nlevel", "+Dynamic\nSampling"]
ax = axs[0]
ax.bar(range(5), [r["delta_pp"] for r in T], color=BLUE)
for i, r in enumerate(T):
    ax.text(i, r["delta_pp"] + 0.15, f"+{r['delta_pp']}", ha="center", fontsize=8)
ax.set_xticks(range(5))
ax.set_xticklabels(lab, fontsize=7.2)
ax.set_ylabel("AIME24 avg@32 증분 (%p)")
ax.set_title("논문 표 1: 누적 증분(단일 실행)", fontsize=9)
ax.grid(axis="y", alpha=0.3)
ax = axs[1]
V = R["verl_reproduction_vs_table1"]
ax.bar([0, 1], [V["paper_delta_token_level"], V["repro_delta_token_level"]], 0.35, color=[BLUE, ORANGE])
ax.bar([2.2, 3.2], [V["paper_delta_dynamic_sampling"], V["repro_delta_dynamic_sampling"]], 0.35, color=[BLUE, ORANGE])
for xx, vv in zip([0, 1, 2.2, 3.2], [V["paper_delta_token_level"], V["repro_delta_token_level"], V["paper_delta_dynamic_sampling"], V["repro_delta_dynamic_sampling"]]):
    ax.text(xx, vv + 0.15, f"+{vv}", ha="center", fontsize=8)
ax.set_xticks([0.5, 2.7])
ax.set_xticklabels(["Token-level", "Dynamic Sampling"], fontsize=8)
ax.legend(["논문 표 1", "verl 재현 표(README)"], fontsize=7)
ax.set_title("같은 두 기법의 증분: 논문 대 재현", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table1_vs_repro.png"), dpi=150)
plt.close(fig)

# 4. 토큰 단위 대 표본 단위 가중
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6))
G, k, Lc, Lw = 16, 4, 8000, 14000
tot = k * Lc + (G - k) * Lw
ax = axs[0]
ax.bar([0, 1], [1 / G, 1 / G], 0.35, color=GREY, label="표본 단위(식 5)")
ax.bar([0.4, 1.4], [Lc / tot, Lw / tot], 0.35, color=BLUE, label="토큰 단위(식 8)")
ax.set_xticks([0.2, 1.2])
ax.set_xticklabels([f"정답 표본\n(길이 {Lc})", f"오답 표본\n(길이 {Lw})"], fontsize=8)
ax.set_ylabel("표본 하나의 총 가중")
ax.set_title(f"G={G}, 정답 {k}개: 표본의 총 가중", fontsize=9)
ax.legend(fontsize=7.5)
ax.grid(axis="y", alpha=0.3)
ax = axs[1]
ks = np.arange(1, G)
for (a, b, col) in [(8000, 14000, RED), (8000, 8000, GREY), (14000, 8000, GREEN)]:
    p = ks / G
    s = np.sqrt(p * (1 - p))
    net = np.sqrt(ks) * np.sqrt(G - ks) * (a - b) / (a * ks + b * (G - ks))
    ax.plot(ks, net, "o-", ms=3, color=col, label=f"정답 {a}, 오답 {b} 토큰")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("그룹의 정답 수 k")
ax.set_ylabel("부호 있는 총 가중(표본 단위는 항상 0)")
ax.set_title("토큰 단위의 순 가중 = sqrt(k(G-k))(Lc-Lw)/합길이", fontsize=8.5)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_token_vs_sample.png"), dpi=150)
plt.close(fig)

# 5. Dynamic Sampling: 그림 6 곡선과 표집 비용
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6))
ax = axs[0]
sw, vw = pts(D["fig6"]["w/ Dynamic Sampling"])
so, vo = pts(D["fig6"]["w/o Dynamic Sampling"])
ax.plot(so, vo, color=GREY, lw=1.2, label="DS 없음")
ax.plot(sw, vw, color=BLUE, lw=1.2, label="DS 있음")
ax.axhline(D["fig6"]["threshold"], color=ORANGE, ls=":", lw=1)
ax.axvline(D["fig6"]["first_step_w_ds_reaches"], color=BLUE, ls=":", lw=1)
ax.axvline(D["fig6"]["first_step_wo_ds_reaches"], color=GREY, ls=":", lw=1)
ax.set_xlabel("단계")
ax.set_ylabel("AIME24 avg@32 (%)")
ax.set_title("그림 6 다시 그림: 최고점은 비슷(43.7 대 42.1)", fontsize=9)
ax.legend(fontsize=7.5)
ax.grid(alpha=0.3)
ax = axs[1]
f = R["dynamic_sampling_cost_from_fig3b"]
lab = ["0-1k", "1-2k", "2-4k", "4-6k", "6-9k"]
mult = [f[k_]["sampling_multiplier_lower_bound"] for k_ in ["mean_0_1000", "mean_1000_2000", "mean_2000_4000", "mean_4000_6000", "mean_6000_9000"]]
ax.bar(range(5), mult, color=ORANGE)
for i, m in enumerate(mult):
    ax.text(i, m + 0.03, f"{m:.2f}x", ha="center", fontsize=8)
ax.set_xticks(range(5))
ax.set_xticklabels(lab, fontsize=8)
ax.set_xlabel("학습 단계 구간")
ax.set_ylabel("1단계당 표집량 배수의 하한")
ax.set_title("그림 3b: 정답률 1 프롬프트 비율에서 계산", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_dynamic_sampling.png"), dpi=150)
plt.close(fig)

# 6. 표본 오차: 문항 30개
fig, ax = plt.subplots(figsize=(6.4, 3.6))
sd = np.array([0.05, 0.1, 0.15, 0.2, 0.3])
det = 100 * 1.96 * sd / np.sqrt(30)
ax.plot(sd, det, "o-", color=BLUE)
for t, lab_ in [(6, "표 1 최대 증분 8"), (3, "R1 대비 3"), (1, "토큰 단위 증분 1")]:
    ax.axhline(t if lab_ != "표 1 최대 증분 8" else 8, color=GREY, ls=":", lw=0.9)
ax.text(0.052, 8.2, "표 1 증분 중 최대 8%p", fontsize=7.5, color=GREY)
ax.text(0.052, 3.2, "R1-Zero 대비 3%p", fontsize=7.5, color=GREY)
ax.text(0.052, 1.2, "토큰 단위 손실 증분 1%p", fontsize=7.5, color=GREY)
ax.axhline(3, color=GREY, ls=":", lw=0.9)
ax.axhline(1, color=GREY, ls=":", lw=0.9)
ax.set_xlabel("문항별 정답 확률 차이의 표준편차 s_d (같은 30문항 쌍 비교)")
ax.set_ylabel("양측 5% 검출 한계(%p)")
ax.set_title("30문항으로 잡히는 최소 차이(학습 실행 잡음 제외)", fontsize=9.5)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_aime_detectable.png"), dpi=150)
plt.close(fig)
print("saved figures to", OUT)
