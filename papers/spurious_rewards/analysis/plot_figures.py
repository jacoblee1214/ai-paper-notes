"""분석 결과 JSON으로 report/figures/own_*.png 다섯 장을 그린다(논문 그림이 아니라 읽은 값과 계산한 값으로 다시 그린 차트).

  own_family.png    : 모델 10개 x 보상 5개의 MATH-500 증분(그림 2·3 곡선의 끝값 - 시작값, 그림에서 읽은 값)
  own_curves.png    : Qwen2.5-Math-7B와 1.5B의 MATH-500 곡선(그림 2에서 읽은 값)과 절반 증분 단계
  own_seeds.png     : 무작위 보상, 시드 9개의 200단계 MATH-500(그림 10에서 읽은 값)
  own_clip_drift.png: 클리핑 편향의 평균 방향(전수 열거)
  own_mv_labels.png : 다수결 라벨 정확도(저자 자료 계산) 대 다수결 보상의 증분

실행: python -I analysis/plot_figures.py   (matplotlib, numpy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GRAY = "#1b1b1a", "#8a8a85"
COL = {"ground_truth": "#4d8f3f", "majority_vote": "#3f7fbf", "format": "#d9a23f", "incorrect": "#c25a4a", "random": "#8a6fbf"}
LAB = {"ground_truth": "정답", "majority_vote": "다수결", "format": "형식", "incorrect": "틀린 라벨", "random": "무작위"}

F = json.load(open(HERE / "digitize_figs_results.json"))
S = json.load(open(HERE / "digitize_seeds_results.json"))
C = json.load(open(HERE / "clip_bias_enumeration_results.json"))
D = json.load(open(HERE / "data_checks_results.json"))
ST = json.load(open(HERE / "stats_checks_results.json"))

# ---------------------------------------------------------------- 1 모델 x 보상 증분
panels = [("Qwen2.5-Math-7B", F["fig2"]["Qwen2.5-Math-7B MATH-500"]), ("Qwen2.5-Math-1.5B", F["fig2"]["Qwen2.5-Math-1.5B MATH-500"])]
for k in ("Qwen2.5-7B", "Qwen2.5-1.5B", "OLMo2-7B", "OLMo2-7B-SFT", "Llama3.1-8B", "Llama3.2-3B", "Llama3.1-8B-Instruct", "Llama3.2-3B-Instruct"):
    panels.append((k, F["fig3"][k + " MATH-500"]))
rws = ["ground_truth", "majority_vote", "format", "incorrect", "random"]
M = np.array([[100 * (p[r]["end"] - p[r]["start"]) for r in rws] for _, p in panels])
fig, ax = plt.subplots(figsize=(7.6, 5.6))
im = ax.imshow(M, cmap="RdBu", vmin=-35, vmax=35, aspect="auto")
ax.set_xticks(range(5), [LAB[r] for r in rws])
ax.set_yticks(range(len(panels)), [n for n, _ in panels])
ax.xaxis.tick_top()
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        weak = abs(v) < 3.2
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=9.5, color=(GRAY if weak else ("white" if abs(v) > 25 else INK)), fontweight=("normal" if weak else "bold"))
ax.axhline(1.5, color="white", lw=2.5)
ax.axhline(3.5, color="white", lw=1.2)
ax.set_title("MATH-500 증분(점, 300단계 끝 - 시작, 그림 2·3에서 읽은 값)\n회색 글자는 |증분| < 3.2점(측정 도구 잡음 범위)", fontsize=10.5, pad=30)
cb = fig.colorbar(im, ax=ax, fraction=0.04)
cb.set_label("증분(점)")
fig.tight_layout()
fig.savefig(FIG / "own_family.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 2 곡선
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
x = np.arange(0, 301, 5)
for ax, (name, key) in zip(axes, [("Qwen2.5-Math-7B", "Qwen2.5-Math-7B MATH-500"), ("Qwen2.5-Math-1.5B", "Qwen2.5-Math-1.5B MATH-500")]):
    for r in rws:
        e = F["fig2"][key][r]
        ax.plot(x, 100 * np.array(e["smooth_every5"]), color=COL[r], lw=1.8, label=f"{LAB[r]} (절반 증분 {e['step_half_gain']:.0f}단계)")
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("학습 단계")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right", frameon=False)
axes[0].set_ylabel("MATH-500 정확도(%), 10단계 평활")
fig.suptitle("그림 2(a)(b)에서 읽은 값으로 다시 그린 곡선: 무작위 보상만 절반 증분까지 40단계 이상 걸림", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "own_curves.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 3 시드
fig, ax = plt.subplots(figsize=(7.6, 4.2))
names = [("default_clip", "클리핑 켬(기본)\n8갱신/단계"), ("no_clip_impl", "클리핑 끔(구현)\n8갱신/단계"), ("minibatch_1024", "미니배치 1024\n1갱신/단계"), ("rollout_8", "롤아웃 8\n1갱신/단계")]
rng = np.linspace(-0.18, 0.18, 9)
for i, (k, lab) in enumerate(names):
    v = 100 * np.array(S["MATH-500"][k]["end_per_seed"])
    ax.scatter(i + rng, v, s=34, color="#8a6fbf" if k == "default_clip" else "#6b6b66", zorder=3)
    ax.hlines(v.mean(), i - 0.27, i + 0.27, color=INK, lw=2)
ax.axhline(49.4, color=GRAY, ls="--", lw=1)
ax.text(-0.45, 50.3, "시작 49.4", ha="left", color=GRAY, fontsize=9)
ax.set_xticks(range(4), [l for _, l in names], fontsize=9)
ax.set_ylabel("200단계 MATH-500(%)")
ax.set_title("무작위 보상, 시드 9개(그림 10에서 읽은 값): 굵은 선은 평균", fontsize=10.5)
ax.grid(alpha=0.25, axis="y")
fig.tight_layout()
fig.savefig(FIG / "own_seeds.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 4 클리핑 편향 방향
fig, ax = plt.subplots(figsize=(7.2, 4.2))
sty = {"A": ("#c25a4a", "-"), "B": ("#3f7fbf", "--"), "C": ("#4d8f3f", "-."), "D": (GRAY, ":")}
lab = {"A": "A 표준(최상위 0.85)", "B": "B 로그 대칭 임계", "C": "C 최상위 0.5(상한 효과 없음)", "D": "D 균등(특별한 토큰 없음)"}
for key, v in C["drift_on_top_token"].items():
    a = np.array([float(t) for t in v])
    d = np.array([v[t]["mean_d_pi_top"] for t in v])
    c, ls = sty[key[0]]
    ax.plot(a, 1000 * d, ls, color=c, lw=2, marker="o", ms=4, label=lab[key[0]])
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("로짓 섭동 크기 a (각 로짓을 -a, 0, +a로 3^K점 전수)")
ax.set_ylabel("최상위 토큰 확률의 평균 1차 변화(x 10^-3)")
ax.set_title("클리핑 편향의 평균 방향: 정책이 대칭으로 흔들리면 확률 높은 토큰 쪽", fontsize=10.5)
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "own_clip_drift.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- 5 다수결 라벨 정확도
pts = [("Qwen2.5-Math-7B", "qwen2.5_math_7b", 27.1), ("Qwen2.5-7B", "qwen2.5_7b", 31.9), ("Llama3.1-8B-Instruct", "llama3.1_8b_instruct", 7.2), ("OLMo2-7B", "olmo_2_1124_7b", -6.4)]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for name, key, g in pts:
    acc = 100 * D["mv_label_sets"][key]["label_accuracy_if_incorrect_subset_is_exactly_the_wrong_labels"]
    ax.scatter(acc, g, s=70, color=COL["majority_vote"], zorder=3)
    ax.annotate(name, (acc, g), textcoords="offset points", xytext=(6, 6), fontsize=9)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xlabel("다수결 라벨 정확도(%) = 100 - 틀린 라벨 부분집합 비율")
ax.set_ylabel("다수결 보상의 MATH-500 증분(점, 그림 1)")
ax.set_xlim(0, 75)
ax.set_title("라벨이 더 정확한 모델일수록 다수결 보상이 더 듣는다(점 4개, 기술 통계)", fontsize=10)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "own_mv_labels.png", dpi=160)
plt.close(fig)
print("ok")
