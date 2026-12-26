"""우리가 만드는 그래프(논문 그림은 쓰지 않는다). 입력: recompute_results.json, digitize_results.json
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
BL, RD, GY = "#1f77b4", "#d62728", "#7f7f7f"

# 1. 표 2 평균 열: 방법별 점과 디코딩 잡음 구간, 체크포인트 선택 효과
T5 = {"1.7B": [37.1, 39.53, 41.5, 40.63, 42.5], "4B": [61.17, 61.3, 61.0, 62.77, 61.4], "8B": [61.77, 62.93, 63.17, 64.33, 63.43]}
T2 = {"8B": dict(Base=61.8, SFT=59.8, GRPO_peak=64.0, OPSD_100=63.4, OPSD_peak=64.8), "4B": dict(Base=61.2, SFT=58.6, GRPO_peak=62.7, OPSD_100=61.4, OPSD_peak=63.6),
      "1.7B": dict(Base=37.1, SFT=35.8, GRPO_peak=37.7, OPSD_100=42.5, OPSD_peak=43.4)}
se = R["s3_noise"]["se_avg3_pt"]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4))
for ax, m in zip(axs, ("1.7B", "4B", "8B")):
    names = ["Base", "SFT", "GRPO_peak", "OPSD_100", "OPSD_peak"]
    labs = ["Base", "SFT", "GRPO\n(peak)", "OPSD\n(step 100)", "OPSD\n(peak)"]
    cols = [GY, GY, RD, BL, BL]
    for i, n in enumerate(names):
        ax.errorbar(i, T2[m][n], yerr=1.96 * se, fmt="o", color=cols[i], capsize=3)
    ax.plot([3 - 0.35, 3 + 0.35], [max(T5[m][1:])] * 2, color=BL, lw=1, ls=":")
    ax.annotate("실제 체크포인트 최고 평균", (3.4, max(T5[m][1:])), fontsize=6.5, va="center", color=BL)
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=7)
    ax.set_title(f"Qwen3-{m}", fontsize=9); ax.grid(alpha=0.3)
    ax.set_xlim(-0.5, 5.6)
axs[0].set_ylabel("표 2 평균 열 (3개 벤치마크)")
fig.suptitle(f"표 2 평균과 디코딩 잡음 95% 구간(±{1.96 * se:.1f}점, OP²SD 재평가의 표준오차에서 환산). 점선은 표 5에서 계산한 실제 체크포인트 최고 평균", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_table2_noise.png"), dpi=150)
plt.close(fig)

# 2. 그림 3 가로축 산술: 읽은 값 대 명목 토큰
S = R["s4_token_axis"]
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
st = np.array([0, 25, 50, 75, 100])
ax = axs[0]
ax.plot(st, S["opsd_x_digitized"], "s-", color=BL, label="OPSD 읽은 값")
ax.plot(st, S["opsd_x_nominal_32x1024"], "k--", lw=0.8, label="스텝 x 32 x 1024")
ax.plot(st, S["grpo_x_digitized"], "o-", color=RD, label="GRPO 읽은 값")
ax.plot(st, S["grpo_x_nominal_32x8x1024"], "k:", lw=0.9, label="스텝 x 32 x 8 x 1024")
ax.set_xlabel("학습 스텝"); ax.set_ylabel("그림 3 가로축 (백만 토큰)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax.set_title("읽은 값은 명목 계산과 0.1% 이내로 일치", fontsize=9)
ax = axs[1]
rows = R["s5_cost_model"]["rows"]
for g_, c in zip((1024, 4000, 8000, 16000), ("#2ca02c", "#ff7f0e", RD, "#9467bd")):
    ax.plot([r["S_reference_tokens"] for r in rows], [r[f"ratio_grpo_g{g_}_over_opsd"] for r in rows], "o-", color=c, label=f"GRPO 완성당 {g_} 토큰")
ax.axhline(125, color="k", ls="--", lw=0.8); ax.text(2500, 140, "본문의 상한 비 125 = 8x16k / 1024 (점선)", fontsize=7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("교사 문맥의 참조 풀이 길이 S (토큰, 논문 미보고)"); ax.set_ylabel("문항당 계산 대리량 GRPO / OPSD")
ax.legend(fontsize=6.5); ax.grid(alpha=0.3, which="both"); ax.set_title("교사 순전파를 넣은 비용 비(대리량)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_token_axis.png"), dpi=150)
plt.close(fig)

# 3. 그림 4·5 차이 곡선
F = R["s8_fig4_5"]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2))
x = [0, 25, 50, 75, 100]
axs[0].plot(x, F["fig4_diff_clip_minus_noclip"], "o-", color=BL)
axs[0].set_title("그림 4: 클리핑 있음 - 없음 (1.7B, AIME24)", fontsize=8.5)
axs[1].plot(x, F["fig5_diff_4096_minus_1024_AIME24"], "o-", color=RD)
axs[1].set_title("그림 5: 길이 4096 - 1024 (AIME24)", fontsize=8.5)
axs[2].plot(x, F["fig5_diff_4096_minus_1024_AIME25"], "o-", color=RD)
axs[2].set_title("그림 5: 길이 4096 - 1024 (AIME25)", fontsize=8.5)
band = 1.96 * R["s3_noise"]["se_diff_two_benchmark_cells_pt"]
for a in axs:
    a.axhspan(-band, band, color="k", alpha=0.12)
    a.axhline(0, color="k", lw=0.6); a.set_xlabel("학습 스텝"); a.grid(alpha=0.3)
axs[0].set_ylabel("Avg@12 차이 (점)")
fig.suptitle(f"PDF 벡터에서 읽은 점의 차이. 회색 띠는 디코딩 잡음만의 95% 구간(±{band:.1f}점), 단일 실행", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_clip_length_diff.png"), dpi=150)
plt.close(fig)

# 4. 이득: 논문 대 제3자 재평가
O = R["s10_op2sd"]["rows"]
fig, ax = plt.subplots(figsize=(5.2, 3.3))
b = list(O.keys())
xs = np.arange(len(b))
ax.bar(xs - 0.18, [O[k]["paper_gain_same_step"] for k in b], 0.36, color=BL, label="논문 표 5")
ax.bar(xs + 0.18, [O[k]["op2sd_gain"] for k in b], 0.36, color=GY, label="OP²SD 저장소 재평가(4 디코딩 시드)")
ax.set_xticks(xs); ax.set_xticklabels([f"{k}\n(step {O[k]['op2sd_step']})" for k in b], fontsize=8)
ax.set_ylabel("OPSD - Base (점), Qwen3-1.7B 사고 모드"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
ax.set_title("같은 레시피의 다른 학습 실행: 이득 크기가 다름", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_op2sd_gain.png"), dpi=150)
plt.close(fig)
print("ok")
