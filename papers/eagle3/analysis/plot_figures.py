"""EAGLE-3 분석의 자체 그림 다섯 장을 그린다(논문 그림 아님). report/figures/ 에 저장.

  own_scaling.png      : 그림 1(래스터에서 읽은 값)과 로그선형·포화 적합, 16배·64배 외삽
  own_confound.png     : 표 1의 EAGLE-3 대 EAGLE-2 비교에서 데이터 규모와 구조의 몫(L31 8B, MT-bench, T=0)
  own_gain_cells.png   : 표 1 40칸의 EAGLE-3 / EAGLE-2 속도 향상 비율
  own_alpha.png        : 그림 4와 7(래스터에서 읽은 값)의 수락률
  own_throughput.png   : 표 3(SGLang, H100)과 표 5(vLLM) 처리량 배수

실행(저장소 루트에서): python3 -I eagle3/analysis/plot_figures.py   (recompute_results.json 필요, matplotlib 필요)
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
res = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
INK, GREY, BLUE, ORANGE, GREEN, RED = "#1b1b1a", "#8a8981", "#1f5fae", "#c8641e", "#3a8a5a", "#b03030"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


# ---- 1. 스케일링
f1 = res["fig1_digitized"]
sc = res["scaling"]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=200)
xs = [math.log2(s) for s in f1["scale"]]
grid = [i / 20 for i in range(0, 6 * 20 + 1)]
for ax, key, ek, title in ((axes[0], "e3_speedup", "e2_speedup", "속도 향상"), (axes[1], "e3_tau", "e2_tau", "평균 생성 길이 τ")):
    s = sc[key]
    ll, sat = s["loglinear"], s["saturating_3param"]
    ax.plot(xs, f1[key], "o", color=BLUE, label="EAGLE-3 (그림 1에서 읽음)")
    ax.plot(xs, f1[ek], "s", color=ORANGE, label="EAGLE-2")
    ax.plot(grid, [ll["intercept"] + ll["slope_per_doubling"] * g for g in grid], "-", color=BLUE, lw=1, alpha=0.7,
            label=f'로그선형(R²={ll["r2"]:.3f}, 배당 +{ll["slope_per_doubling"]:.2f})')
    ax.plot(grid, [sat["y_inf"] - sat["A"] * (2 ** g) ** (-sat["k"]) for g in grid], "--", color=GREEN, lw=1,
            label=f'포화형(상한 {sat["y_inf"]:.2f})')
    ax.axvspan(3.05, 6.05, color=GREY, alpha=0.12)
    ax.text(4.6, max(f1[key]) * 1.17, "외삽(데이터 없음)", ha="center", fontsize=7.5, color=GREY)
    ax.set_xticks(range(0, 7))
    ax.set_xticklabels([str(2 ** i) for i in range(0, 7)])
    ax.set_xlabel("ShareGPT 대비 학습 데이터 규모", fontsize=8)
    ax.set_title(title, fontsize=9, color=INK)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    clean(ax)
fig.suptitle("그림 1 재구성: L31 8B, MT-bench, T=0. 점 4개, 단일 실행, 구간 없음", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "own_scaling.png")
plt.close(fig)

# ---- 2. 교락
c = res["data_confound_speedup_mtbench_l31"]
labels = ["표 1의 비교\nEAGLE-3(8배 데이터)\n대 EAGLE-2(1배)", "같은 데이터 1배\n(그림 1)", "같은 데이터 8배\n(그림 1)"]
vals = [c["headline_e3_8x_over_e2_1x"], c["same_data_1x"], c["same_data_8x"]]
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
bars = ax.bar(range(3), [v - 1 for v in vals], bottom=1, color=[RED, BLUE, BLUE], width=0.55)
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.2f}배", ha="center", fontsize=9, color=INK)
ax.axhline(1.0, color=GREY, lw=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(1.0, 1.5)
ax.set_ylabel("EAGLE-3 / EAGLE-2 속도 향상", fontsize=8)
ax.set_title("L31 8B, MT-bench, T=0: 헤드라인 1.39배의 몫", fontsize=9.5, color=INK)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "own_confound.png")
plt.close(fig)

# ---- 3. 칸별 비율
fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
# 칸별 비율은 recompute 결과에 요약만 있어 표 1을 다시 읽는다
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("recompute", HERE / "recompute.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
t1 = rc.read_table1()
idx = {(r["temp"], r["model"], r["method"]): r for r in t1}
order = [(0, "V13B"), (0, "L31-8B"), (0, "L33-70B"), (0, "DSL-8B"), (1, "V13B"), (1, "L31-8B"), (1, "L33-70B"), (1, "DSL-8B")]
for gi, (temp, model) in enumerate(order):
    e2, e3 = idx[(temp, model, "EAGLE-2")], idx[(temp, model, "EAGLE-3")]
    ys = [b / a for a, b in zip(e2["speedup"], e3["speedup"])]
    ax.scatter([gi] * 5, ys, s=14, color=BLUE, alpha=0.8, zorder=3)
    ax.plot([gi - 0.25, gi + 0.25], [e3["mean_speedup"] / e2["mean_speedup"]] * 2, color=ORANGE, lw=2)
ax.axhspan(1.2, 1.4, color=GREEN, alpha=0.12)
ax.axhline(1.0, color=GREY, lw=0.8)
ax.text(7.45, 1.3, "논문의\n'20-40%'", fontsize=7.5, color=GREEN, va="center")
ax.set_xticks(range(8))
ax.set_xticklabels([f"T={t}\n{m}" for t, m in order], fontsize=7.5)
ax.set_ylabel("EAGLE-3 / EAGLE-2 속도 향상", fontsize=8)
ax.set_xlim(-0.6, 8.2)
ax.set_title("표 1 40칸(점)과 평균 열(주황): 1.00배(DSL 8B CNN/DM, T=0)에서 1.66배까지", fontsize=9.2, color=INK)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "own_gain_cells.png")
plt.close(fig)

# ---- 4. 수락률
f4, f7 = res["fig4_digitized"], res["fig7_digitized"]
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5), dpi=200)
ax = axes[0]
ax.plot(range(8), f7["EAGLE"], "o-", color=ORANGE, label="EAGLE")
ax.plot(range(8), f7["EAGLE3"], "s-", color=BLUE, label="EAGLE-3")
ax.set_xticks(range(8))
ax.set_xticklabels([f"{i}-α" for i in range(8)], fontsize=7)
ax.set_ylim(0.45, 0.85)
ax.set_title("그림 7: 자기 예측 입력 수 n에 따른 수락률", fontsize=8.5, color=INK)
ax.legend(fontsize=7.5, frameon=False)
clean(ax)
for ax, k, ttl in ((axes[1], "a0", "그림 4: 0-α (데이터 규모별)"), (axes[2], "a1", "그림 4: 1-α (데이터 규모별)")):
    ax.plot(range(4), f4[f"{k}_EAGLE"], "o-", color=ORANGE, label="EAGLE")
    ax.plot(range(4), f4[f"{k}_EAGLE_wo_fea"], "^-", color=GREEN, label="특징 손실 뺀 EAGLE")
    ax.plot(range(4), f4[f"{k}_EAGLE3"], "s-", color=BLUE, label="EAGLE-3")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlabel("ShareGPT 대비 데이터 규모", fontsize=7.5)
    ax.set_title(ttl, fontsize=8.5, color=INK)
    clean(ax)
axes[1].legend(fontsize=6.8, frameon=False, loc="lower right")
fig.suptitle("수락률(래스터 그림에서 읽은 값, ±0.01). 그림 7의 EAGLE 0-α 0.71은 그림 4의 어느 규모와도 다름", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT / "own_alpha.png")
plt.close(fig)

# ---- 5. 처리량
bs3 = [2, 4, 8, 16, 24, 32, 48, 56, 64]
t3 = {"EAGLE": [1.40, 1.38, 1.23, 1.02, 0.93, 0.94, 0.88, 0.99, 0.99], "EAGLE-3": [1.81, 1.82, 1.62, 1.48, 1.39, 1.32, 1.38, 1.34, 1.38]}
bs5 = [2, 4, 8, 16, 24, 32, 48, 56]
t5 = {"EAGLE": [1.30, 1.25, 1.21, 1.10, 1.03, 0.93, 0.82, 0.71], "EAGLE-3": [1.75, 1.68, 1.58, 1.49, 1.42, 1.36, 1.21, 1.01]}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=200, sharey=True)
for ax, bs, t, ttl in ((axes[0], bs3, t3, "표 3: SGLang, H100, 체인 길이 3"), (axes[1], bs5, t5, "표 5: vLLM, 체인 길이 2 (캡션 A100, 본문 RTX3090)")):
    ax.plot(bs, t["EAGLE"], "o-", color=ORANGE, label="EAGLE")
    ax.plot(bs, t["EAGLE-3"], "s-", color=BLUE, label="EAGLE-3")
    ax.axhline(1.0, color=GREY, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs], fontsize=7)
    ax.set_xlabel("배치 크기", fontsize=8)
    ax.set_title(ttl, fontsize=8.5, color=INK)
    clean(ax)
axes[0].set_ylabel("처리량 배수(추측 디코딩 없는 기준선 = 1)", fontsize=8)
axes[0].legend(fontsize=7.5, frameon=False)
fig.suptitle("L31 8B, MT-bench. 점마다 단일 측정, 구간 없음", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(OUT / "own_throughput.png")
plt.close(fig)
print("wrote 5 figures to", OUT)
