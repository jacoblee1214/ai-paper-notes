"""분석 결과 JSON으로 report/figures/own_*.png 다섯 장을 그린다(논문 그림이 아니라 우리가 읽은 값·계산한 값으로 다시 그린 차트).

  own_crossing.png   : 그림 2의 16 패널을 읽은 값으로 다시 그림(교차 k 표시)
  own_gap_problems.png: 마지막 k에서 기반 - RL 격차를 문항 수로 환산, 쌍 비교 정확 검정 범위
  own_noncross.png   : 교차하지 않는 경우(그림 3, 9, 10)
  own_table3.png     : 표 3의 RL - 기반 pass@256 와 ΔSE
  own_tilt.png       : 로그 오즈 변환 토이의 적합(같은 양을 더하는 이동만으로는 교차가 없음)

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
BASE, RL, INK, GRAY = "#1b8a8a", "#ef6f6c", "#1b1b1a", "#8a8a85"

F2 = json.load(open(HERE / "digitize_fig2_results.json"))
EX = json.load(open(HERE / "digitize_extra_results.json"))
CA = json.load(open(HERE / "curves_analysis_results.json"))
PK = json.load(open(HERE / "passk_checks_results.json"))
PANELS = {p["name"]: p for p in CA["panels"]}

# ---------------------------------------------------------------- 1
fig, axes = plt.subplots(4, 4, figsize=(12, 9.6), sharex=False)
MODELS = ["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "LLaMA-3.1-8B"]
BENCH = ["AIME24", "MATH500", "Minerva", "Olympiad"]
for r, b in enumerate(BENCH):
    for c, m in enumerate(MODELS):
        ax = axes[r, c]
        v = F2[f"{b}|{m}"]
        k = np.array(v["k"])
        ax.plot(k, v["base"], "-", color=BASE, lw=1.6, label="Base")
        ax.plot(k, v["rl"], "-", color=RL, lw=1.6, label="RLVR")
        st = PANELS[f"그림 2 {b} {m}"]
        if st["first_cross_k"]:
            ax.axvline(st["first_cross_k"], color=GRAY, ls=":", lw=1)
            ax.text(st["first_cross_k"] * 1.08, ax.get_ylim()[0] + 0.03, f"교차 k≈{st['first_cross_k']:.0f}", fontsize=7.5, color=INK, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_title(f"{b} · {m}\n끝 격차 {st['last_gap_points']:+.1f}점 = {st['gap_problems']}문항 (N={st['N']})", fontsize=8.6)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7.5)
        if r == 3:
            ax.set_xlabel("k", fontsize=8.5)
        if c == 0:
            ax.set_ylabel("pass@k", fontsize=8.5)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, fontsize=9, loc="upper right", ncol=2)
fig.suptitle("그림 2의 곡선을 PDF 벡터에서 읽은 값으로 다시 그림(청록 = Base, 분홍 = RLVR)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(FIG / "own_crossing.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 2
rows = []
for p in CA["panels"]:
    if p.get("N") and ("그림 2" in p["name"] or "Fig10" in p["name"] or "Fig11" in p["name"] or "Fig9" in p["name"]):
        label = p["name"].replace("그림 2 ", "").replace("Fig10 ", "").replace("Fig11 ", "").replace("Fig9 ", "")
        tag = "(그림 2)" if "그림 2" in p["name"] else ("(그림 10)" if "Fig10" in p["name"] else ("(그림 11)" if "Fig11" in p["name"] else "(그림 9)"))
        rows.append((f"{label} {tag}", p))
rows.sort(key=lambda t: -t[1]["gap_problems"])
fig, ax = plt.subplots(figsize=(8.6, 10.6))
for i, (lab, p) in enumerate(rows):
    y = len(rows) - 1 - i
    g = p["gap_problems"]
    ax.hlines(y, 0, g, color=GRAY, lw=1)
    if p["sign_p_mid"] < 0.05:
        ax.plot(g, y, "o", color=INK, ms=6)
    elif p["sign_p_best"] < 0.05:
        ax.plot(g, y, "D", color="#c98a1b", ms=6)
    else:
        ax.plot(g, y, "o", mfc="white", mec=INK, ms=6)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([lab for lab, _ in rows][::-1], fontsize=7.5)
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("마지막 k에서 (기반이 푼 문항 수 - RL이 푼 문항 수)")
ax.set_title("끝 격차가 몇 문항인가와 쌍 비교 정확 검정의 범위", fontsize=11)
ax.plot([], [], "o", color=INK, label="p(중간) < 0.05")
ax.plot([], [], "D", color="#c98a1b", label="최선의 경우에만 p < 0.05")
ax.plot([], [], "o", mfc="white", mec=INK, label="최선의 경우에도 p >= 0.05")
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "own_gap_problems.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3
cases = [
    ("Fig3 LiveCodeBench DeepCoder-14B", "LiveCodeBench\nDeepCoder-14B (그림 3)"),
    ("Fig9 Magistral AIME24", "Magistral-Medium\nAIME24 (그림 9)"),
    ("Fig9 Magistral AIME25", "Magistral-Medium\nAIME25 (그림 9)"),
    ("Fig10 AMC23 Qwen2.5-7B", "AMC23 · Qwen2.5-7B\n(그림 10)"),
    ("Fig10 AMC23 Qwen2.5-14B", "AMC23 · Qwen2.5-14B\n(그림 10)"),
    ("Fig10 AMC23 Qwen2.5-32B", "AMC23 · Qwen2.5-32B\n(그림 10)"),
]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
for ax, (key, title) in zip(axes.ravel(), cases):
    v = EX[key]
    ax.plot(v["base"]["k"], v["base"]["v"], "-", color=BASE, lw=1.6, label="Base")
    ax.plot(v["rl"]["k"], v["rl"]["v"], "-", color=RL, lw=1.6, label="RLVR")
    ax.set_xscale("log", base=2)
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("k", fontsize=8.5)
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle("교차가 없거나(그림 3, 9) 끝에서 둘 다 천장(그림 10 AMC23)에 닿는 곡선, 읽은 값", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "own_noncross.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 4
T3 = PK["B3_B4_tables_3_4"]["table3_delta_se"]
algos = ["GRPO", "PPO", "ReMax", "RLOO", "Reinforce++", "DAPO"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
w = 0.26
for j, ds in enumerate(("Omni-MATH-Train", "Omni-MATH-Test", "MATH500")):
    axes[0].bar(np.arange(6) + (j - 1) * w, [T3[ds]["pass256_rl_minus_base_points"][a] for a in algos], w, label=ds, color=[BASE, RL, "#c98a1b"][j])
    axes[1].bar(np.arange(6) + (j - 1) * w, [T3[ds]["delta_se_points"][a] for a in algos], w, label=ds, color=[BASE, RL, "#c98a1b"][j])
axes[0].axhline(0, color=INK, lw=0.8)
axes[0].set_title("표 3: pass@256(RL) - pass@256(기반), 점", fontsize=10)
axes[1].axhline(40, color=GRAY, ls="--", lw=1)
axes[1].text(5.45, 40.6, "40점", fontsize=8, color=GRAY, ha="right")
axes[1].set_title("표 3: ΔSE = pass@256(기반) - pass@1(RL), 점", fontsize=10)
for ax in axes:
    ax.set_xticks(range(6))
    ax.set_xticklabels(algos, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "own_table3.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 5
picks = ["Minerva Qwen2.5-7B", "MATH500 Qwen2.5-7B", "Olympiad Qwen2.5-32B", "MATH500 LLaMA-3.1-8B"]
T = {t["name"]: t for t in CA["C3_tilt"]}
fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
for ax, name in zip(axes, picks):
    t = T[name]
    k = np.array(t["k"])
    ax.plot(k, t["base"], "-", color=BASE, lw=1.5, label="Base(읽은 값)")
    ax.plot(k, t["rl"], "-", color=RL, lw=1.5, label="RLVR(읽은 값)")
    ax.plot(k, t["pred_shift"], "--", color=INK, lw=1.2, label="같은 양을 더하는 이동 (g=1)")
    ax.plot(k, t["pred_tilt2"], ":", color="#6a3fb5", lw=1.8, label=f"(g, d) 적합 g={t['tilt2']['gamma']:.2f}")
    ax.set_xscale("log", base=2)
    ax.set_title(name, fontsize=9)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("k", fontsize=8.5)
axes[0].legend(fontsize=6.8, loc="lower right")
fig.suptitle("문항별 성공 확률의 로그 오즈 변환 토이: 이동만으로는 교차가 없고, 기울기 g > 1 이 필요합니다", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIG / "own_tilt.png", dpi=150)
plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("own_*.png")))
