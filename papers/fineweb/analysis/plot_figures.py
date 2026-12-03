"""results.json로 우리 그래프 세 장을 그린다(논문 그림 없음). 실행: python3 -I plot_figures.py (CPU, 수 초)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(here, "results.json")))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
out = os.path.join(os.path.dirname(here), "figures"); os.makedirs(out, exist_ok=True)
C1, C2, C3, G = "#1f5fae", "#d1603d", "#2a9d8f", "#888888"

# ---- 1. 처리 단계별 증가량과 잡음 폭
F = R["figs"]; csv = R["csv"]
t9 = F["fig9_tail250_350"]; t15 = F["fig15_tail250_350"]
steps = [("덤프별 MinHash", t9["individual_minhash"] - t9["base_filtering"]),
         ("C4 필터", t9["c4_filters"] - t9["individual_minhash"]),
         ("맞춤 필터 3개", t9["FineWeb"] - t9["c4_filters"])]
mde = csv["mde_agg_vs_rho"]; se1 = csv["se_single_agg_mean"] * 100
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1, 1.25]})
a = ax[0]; xs = np.arange(3)
a.bar(xs, [v for _, v in steps], color=[C1, C1, C1], width=0.55)
for i, (_, v) in enumerate(steps): a.text(i, v + 0.05, f"{v:+.2f}", ha="center", fontsize=9)
for rho, ls in [(0.0, "-"), (0.5, "--")]:
    thr = 1.96 * se1 * np.sqrt(2 * (1 - rho))
    a.axhline(thr, color=C2, ls=ls, lw=1, label="유의 경계 1.96 SE(차이), 문항 상관 ρ=%.1f (%.2f점)" % (rho, thr))
a.axhline(0, color="k", lw=0.6)
a.set_xticks(xs); a.set_xticklabels([s for s, _ in steps], fontsize=9)
a.set_ylabel("집계 점수 증가 (점, 그림 9에서 읽음, 마지막 100B 토큰 평균)", fontsize=8.5)
a.set_title("350B 실행의 단계별 증가 (그림 9)", fontsize=10); a.legend(fontsize=7, loc="upper right"); a.set_ylim(-0.2, 2.4)
b = ax[1]
names = [("individual", "덤프별 MinHash (기준)"), ("global", "전역 MinHash"), ("line_dedup", "줄 중복 제거"), ("3line", "3줄 중복 제거"), ("url_dedup", "URL 중복 제거"), ("line_minwords", "줄 중복(최소 단어)")]
vals = [t15[k] - t15["individual"] for k, _ in names]
ys = np.arange(len(names))[::-1]
b.barh(ys, vals, color=[G] + [C2] * 5, height=0.55)
for y, v in zip(ys, vals): b.text(v - 0.04 if v < 0 else v + 0.04, y, f"{v:+.2f}", va="center", ha="right" if v < 0 else "left", fontsize=9)
b.axvline(0, color="k", lw=0.6)
thr5 = 1.96 * se1 * np.sqrt(2 * 0.5)
b.axvspan(-thr5, thr5, color=C3, alpha=0.15, label="±1.96 SE(차이), ρ=0.5 (±%.2f점)" % thr5)
b.set_yticks(ys); b.set_yticklabels([n for _, n in names], fontsize=9); b.set_xlim(-1.7, 0.5)
b.set_xlabel("덤프별 MinHash 대비 점수 (점, 그림 15, 350B)", fontsize=8.5); b.set_title("추가 전역 중복 제거는 모두 낮음 (그림 15)", fontsize=10); b.legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(out, "own_pipeline_steps.png"), dpi=140); plt.close(fig)

# ---- 2. 공개 CSV 최종 점수와 벤치마크별 신호 대 잡음
fin = csv["final"]; se = csv["se_binomial"]
order = sorted(fin, key=lambda n: -fin[n]["agg"])
label = {"FineWeb (ours)": "FineWeb", "RefineWeb": "RefinedWeb", "Dolma": "Dolma 1.6"}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]; ys = np.arange(len(order))[::-1]
m = [fin[n]["agg"] * 100 for n in order]; e = [1.96 * se[n]["agg"] * 100 for n in order]
a.errorbar(m, ys, xerr=e, fmt="o", color=C1, capsize=3)
a.set_yticks(ys); a.set_yticklabels([label.get(n, n) for n in order], fontsize=9)
a.set_xlabel("350B 토큰 최종 집계 정확도 (%), 막대는 ±1.96 이항 SE (문항 표본)", fontsize=8.5)
a.set_title("공개 평가 결과 (eval_results.csv, 167k 스텝)", fontsize=10); a.grid(alpha=0.3, axis="x")
b = ax[1]; snr = csv["task_snr"]
ts = list(snr); lab = {"commonsense_qa": "CSQA", "hellaswag": "HellaSwag", "openbookqa": "OBQA", "piqa": "PIQA", "siqa": "SIQA", "winogrande": "Winogrande", "arc": "ARC", "mmlu": "MMLU"}
rat = [snr[t]["ratio"] for t in ts]; ordr = np.argsort(rat)
b.barh(range(len(ts)), [rat[i] for i in ordr], color=[C1 if rat[i] > 1.3 else G for i in ordr], height=0.6)
b.set_yticks(range(len(ts))); b.set_yticklabels([lab[ts[i]] for i in ordr], fontsize=9)
b.axvline(1, color=C2, ls="--", lw=1); b.set_xlabel("데이터셋 간 SD / 표본 SE (1 이하면 문항 표본 잡음과 구별 안 됨)", fontsize=8.5)
b.set_title("벤치마크별 변별력 (7개 데이터셋)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_csv_final.png"), dpi=140); plt.close(fig)

# ---- 3. FineWeb-Edu 분류기: 혼동행렬과 "F1 82%"의 정체
cl = R["classifier"]
C = np.array([[2791, 2858, 45, 0, 0, 0], [919, 22343, 3180, 69, 1, 0], [3, 3225, 6330, 757, 7, 0], [1, 66, 1473, 1694, 173, 0], [0, 4, 98, 420, 283, 2], [0, 0, 18, 85, 21, 1]])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1, 1]})
a = ax[0]; Cn = C / C.sum(1, keepdims=True)
im = a.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
for i in range(6):
    for j in range(6): a.text(j, i, f"{Cn[i, j]*100:.0f}", ha="center", va="center", fontsize=8, color="white" if Cn[i, j] > 0.5 else "black")
a.set_xticks(range(6)); a.set_yticks(range(6)); a.set_xlabel("분류기 예측 (반올림)"); a.set_ylabel("Llama-3 주석 (정답으로 취급)")
a.axhline(2.5, color=C2, lw=1.2); a.axvline(2.5, color=C2, lw=1.2)
a.set_title("보류 집합 46,867개, 행 정규화(%)", fontsize=10)
b = ax[1]; bn = cl["binary"]
labs = ["정밀도(양성)", "재현율(양성)", "F1(양성)", "F1(두 클래스 평균)", "F1(가중)", "Cohen κ(이진)", "가중 κ(6단계)"]
vs = [bn["precision_pos"], bn["recall_pos"], bn["f1_pos"], bn["f1_macro"], bn["f1_weighted"], bn["kappa"], cl["kappa_quadratic"]]
cols = [C1, C1, C2, C3, G, G, G]
b.barh(range(len(vs))[::-1], vs, color=cols, height=0.6)
for y, v in zip(range(len(vs))[::-1], vs): b.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9)
b.set_yticks(range(len(vs))[::-1]); b.set_yticklabels(labs, fontsize=9); b.set_xlim(0, 1.1)
b.set_title("임계값 3 이진화 (모델 카드의 'F1 82%'는 두 클래스 평균 F1과 일치)", fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(out, "own_edu_classifier.png"), dpi=140); plt.close(fig)
print("ok")
