"""우리가 그린 그림 세 장 (matplotlib). 입력: token_results.json, data_results.json, bench_results.json. 출력: report/figures/own_*.png
실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = ["Apple SD Gothic Neo", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
T = json.load(open(HERE / "token_results.json"))
D = json.load(open(HERE / "data_results.json"))
B = json.load(open(HERE / "bench_results.json"))
C = ["#4c72b0", "#dd8452", "#55a868"]

# 1. 토큰 수: 영상 프레임 수(왼쪽), 단일 이미지 크기별 코드 토큰 대 논문 상한(오른쪽)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax = axs[0]
fr = [8, 16, 32, 64, 96, 128]
bf = T["video"]["by_frames"]
ax.plot(fr, [bf[str(f)]["tokens_196"] for f in fr], "o-", color=C[0], label="2x2 풀링 (프레임당 196)")
ax.plot(fr, [bf[str(f)]["tokens_729_no_pool"] for f in fr], "s--", color=C[1], label="풀링 없음 (프레임당 729)")
ax.axhline(32768, color="k", lw=1)
ax.text(9, 34500, "문맥 32,768", fontsize=9)
ax.set_yscale("log")
ax.set_xlabel("프레임 수")
ax.set_ylabel("시각 토큰 수")
ax.set_title("영상: 프레임 수와 토큰 수")
ax.legend(fontsize=8)
ax = axs[1]
ex = T["anyres_examples"]
names = ["384x384", "1024x768", "1920x1080", "2304x2304", "4032x3024", "3000x500 (파노라마)"]
ax.bar(range(len(names)), [ex[n]["code_llm_tokens"] for n in names], color=C[0], width=0.6, label="코드 규칙")
ax.plot(range(len(names)), [ex[n]["eq2_tokens"] for n in names], "o", color=C[1], label="논문 식 (2) 글자 그대로")
ax.axhline(7290, color="k", ls="--", lw=1)
ax.text(0.0, 7500, "그림 3 단일 이미지 상한 7,290", fontsize=8)
ax.axhline(T["anyres_scan"]["max_tokens"], color="r", ls=":", lw=1)
ax.text(0.0, T["anyres_scan"]["max_tokens"] + 200, f"스캔 최대 {T['anyres_scan']['max_tokens']:,}", fontsize=8, color="r")
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.split(" ")[0] for n in names], rotation=25, fontsize=8)
ax.set_ylim(0, 10200)
ax.set_ylabel("LLM 입력 시각 토큰 수")
ax.set_title("단일 이미지: 해상도별 토큰 수")
ax.set_ylim(0, 11000)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "own_token_counts.png", dpi=150)
plt.close(fig)

# 2. SI 대 OV 차이 (정확도 벤치마크 9개) + 독립 2SE 막대
rows = [r for r in B["si_vs_ov_image"] if r["benchmark"] in B["si_vs_ov_image_summary_acc_only"]["benchmarks"]]
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for i, r in enumerate(rows):
    for j, k in enumerate(["0.5B", "7B", "72B"]):
        y = i + (j - 1) * 0.22
        ax.errorbar(r["delta"][j], y, xerr=2 * r["se_indep"][j], fmt="o", color=C[j], capsize=2, label=k if i == 0 else None)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["benchmark"] for r in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("OV - SI (점), 막대는 독립 표본 2 SE")
ax.set_title("OneVision 단계가 단일 이미지 점수에 준 차이 (모델 크기별 1회 실행)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_si_vs_ov.png", dpi=150)
plt.close(fig)

# 3. 데이터: 그림 5 범례 합 대 본문 수치, 공개 yaml 추정
f5 = D["fig5_vs_text"]
fig, ax = plt.subplots(figsize=(8, 4.3))
cats = ["단일 이미지", "다중 이미지", "영상"]
listed = [f5["listed"]["single_image_listed"], f5["listed"]["multi_image_listed"], f5["listed"]["video_listed"]]
text = [800e3, 560e3, 350e3]
y = D["yaml_onevision"]["by_group_known_only"]
yml = [y["single_image"], y["multi_image"], y["video"]]
x = range(3)
ax.bar([i - 0.27 for i in x], [t / 1e3 for t in text], 0.27, color=C[0], label="본문 4.2절")
ax.bar(list(x), [v / 1e3 for v in listed], 0.27, color=C[1], label="그림 5 범례 합")
ax.bar([i + 0.27 for i in x], [v / 1e3 for v in yml], 0.27, color=C[2], label="공개 onevision.yaml 추정(알려진 파일만)")
ax.set_xticks(list(x))
ax.set_xticklabels(cats)
ax.set_ylabel("표본 수 (K)")
ax.set_title("OneVision 단계 데이터: 본문, 그림, 공개 설정이 다르다")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_data_counts.png", dpi=150)
plt.close(fig)
print("ok")
