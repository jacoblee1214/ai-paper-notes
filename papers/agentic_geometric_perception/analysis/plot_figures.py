"""재계산 결과로 차트 여섯 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 차트, 사진·렌더·세션 기록 없음).

  own_factor_fair.png   : 최강 기존 대비 개선 배수(로그): 오라클(실제 선택인 12칸), 고정 프로그램, 에이전트
  own_effort_cost.png   : 추론 노력(낮음-중간-최고)에 따른 개선 배수와 세션 중앙값 시간
  own_egoxtreme_cells.png : EgoXtreme 10개 조건별 ADD(-S) 회수율, 에이전트(GPT-6) 대 PicoPose+refiner
  own_dvs_scenes.png    : 동적 NVS 장면 7개 짝지은 PSNR 차이와 95% 구간
  own_cost_ratio.png    : 에이전트 세션 시간 / 기존 최강 방법 시간 (로그)
  own_error_net.png     : 에이전트가 제공 도구 출력에서 제거한 오차와 더한 오차(그림 6에 적힌 값)

먼저 python3 -I analysis/agp_recompute.py 로 agp_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "agp_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b3412f", "#3d8b5a"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def factor(x, prior, d):
    return prior / x if d < 0 else x / prior


# 1. 오라클, 고정 프로그램, 에이전트 -----------------------------------------------
fig, ax = plt.subplots(figsize=(8.6, 5.4))
rows = R["table3"]["rows"]
dirs = [-1, +1, -1, +1, +1, +1, +1, +1, +1, +1, -1, -1, +1, +1, +1]
y = np.arange(len(rows))[::-1]
for yi, r, d in zip(y, rows, dirs):
    p = r["prior_t3"]
    fa, ff, fo = factor(r["agent"], p, d), factor(r["fixed"], p, d), factor(r["oracle"], p, d)
    ax.plot([min(fa, ff, fo), max(fa, ff, fo)], [yi, yi], color="#cfcdc6", lw=1.2, zorder=1)
    ax.scatter(ff, yi, color=GREY, marker="s", s=34, zorder=3, label="고정 프로그램" if yi == y[0] else None)
    ax.scatter(fo, yi, facecolor="white" if not r["oracle_is_selection"] else ORANGE, edgecolor=ORANGE, marker="D", s=40, zorder=3,
               label="오라클(상위 3개 중 사후 선택)" if yi == y[0] else None)
    ax.scatter(fa, yi, color=BLUE, s=48, zorder=4, label="에이전트(GPT-6 Astra)" if yi == y[0] else None)
ax.axvline(1, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 2, 4, 8])
ax.set_xticklabels(["0.5x", "1x", "2x", "4x", "8x"])
ax.set_yticks(y)
ax.set_yticklabels([r["name"] for r in rows], fontsize=8.5)
ax.set_xlabel("표 3의 최강 기존 방법 대비 개선 배수 (오차는 기존/값, 정확도는 값/기존, 1보다 크면 좋음)")
ax.set_title("오라클 비교: 속이 빈 마름모는 오라클이 사실상 단일 방법(NVS 세 칸)", fontsize=10)
ax.legend(fontsize=8, loc="lower right", frameon=False)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_factor_fair.png", dpi=150)
plt.close(fig)

# 2. 추론 노력 ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.4, 5.2))
mono_bad = set(R["table5"]["nonmonotone"])
dir5 = {"상대 회전": -1, "시각 오도메트리": -1, "사람 동작": -1, "스테레오": -1, "광학 흐름": -1}
for r in R["table5"]["rows"]:
    d = dir5.get(r["name"], +1)
    fs = [factor(a, r["prior"], d) for a in r["acc"]]
    col = ORANGE if r["name"] in mono_bad else "#9db7d9"
    ax.plot(r["minutes"], fs, marker="o", ms=3.5, lw=1.3, color=col, alpha=0.95)
    if r["name"] in mono_bad:
        ax.annotate(r["name"], (r["minutes"][2], fs[2]), fontsize=7.5, color=ORANGE, xytext=(3, 3), textcoords="offset points")
ax.axhline(1, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_yticks([0.5, 1, 2, 4, 8])
ax.set_yticklabels(["0.5x", "1x", "2x", "4x", "8x"])
ax.set_xticks([2, 5, 10, 20, 40])
ax.set_xticklabels(["2", "5", "10", "20", "40"])
ax.set_xlabel("세션 시간 중앙값 (분, 낮음-중간-최고 추론 노력)")
ax.set_ylabel("최강 기존 대비 개선 배수")
ax.set_title("추론 노력을 올려도 단조롭지 않은 칸(주황) 5개: 한 번만 돌린 결과", fontsize=10)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_effort_cost.png", dpi=150)
plt.close(fig)

# 3. EgoXtreme 조건별 ---------------------------------------------------------------
# 표 S9의 PicoPose+refiner 열과 GPT-6 열(조건별 n은 10, 11, 27, 30, 30, 29, 17, 18, 21, 19)
lab = ["스포츠 표준 n=10", "스포츠 극한 11", "정비 표준 27", "정비 극한 30", "정비 표준+연기 30", "정비 극한+연기 29",
       "응급 표준 17", "응급 극한 18", "응급 표준+연기 21", "응급 극한+연기 19"]
pico_box = [50.0, 27.3, 92.6, 76.7, 76.7, 58.6, 70.6, 16.7, 66.7, 26.3]
gpt_box = [70.0, 63.6, 96.3, 96.7, 93.3, 100.0, 76.5, 27.8, 76.2, 42.1]
pico_nob = [30.0, 18.2, 51.9, 36.7, 63.3, 17.2, 47.1, 5.6, 47.6, 0.0]
gpt_nob = [70.0, 72.7, 96.3, 96.7, 86.7, 69.0, 76.5, 22.2, 61.9, 21.1]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.8), sharey=True)
for ax, pb, gb, ttl in ((axs[0], pico_box, gpt_box, "2D 박스 제공"), (axs[1], pico_nob, gpt_nob, "박스 없음(검출기 사용)")):
    yy = np.arange(10)[::-1]
    for yi, a, b in zip(yy, pb, gb):
        ax.plot([a, b], [yi, yi], color="#cfcdc6", lw=1.4, zorder=1)
    ax.scatter(pb, yy, color=GREY, s=36, zorder=3, label="PicoPose+refiner")
    ax.scatter(gb, yy, color=BLUE, s=40, zorder=3, label="에이전트(GPT-6)")
    ax.set_title(ttl, fontsize=10)
    ax.set_xlabel("ADD(-S) 0.3d 회수율 (%)")
    clean(ax)
axs[0].set_yticks(yy)
axs[0].set_yticklabels(lab, fontsize=8)
axs[0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("조건 10개 중 10개에서 에이전트가 앞섭니다(조건당 이미지 10장), 조건 안 표본은 8-30개", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_egoxtreme_cells.png", dpi=150)
plt.close(fig)

# 4. 동적 NVS 장면별 ----------------------------------------------------------------
tests = {(t["ref"], t["agent"]): t for t in R["tableS14_dvs"]["tests"]}
scenes = ["Balloon1", "Balloon2", "Jumping", "Playground", "Skating", "Truck", "Umbrella"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
for ax, ref in zip(axs, ("SplineGS(논문 값)", "MoSca(저자 재평가)")):
    t = tests[(ref, "GPT-6 Astra")]
    d = np.array(t["per_scene_diff"])
    yy = np.arange(7)[::-1]
    ax.barh(yy, d, color=[BLUE if v > 0 else RED for v in d], height=0.55)
    ax.axvline(0, color="black", lw=0.8)
    ax.axvspan(t["ci95"][0], t["ci95"][1], color=ORANGE, alpha=0.18)
    ax.axvline(t["mean_diff"], color=ORANGE, lw=1.4)
    ax.set_title(f"{ref}\n평균 {t['mean_diff']:+.2f} dB, 95% [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}], 7장면 중 {t['scenes_better']}개", fontsize=9)
    ax.set_xlabel("에이전트(GPT-6) PSNR - 기준 PSNR (dB)")
    clean(ax)
axs[0].set_yticks(yy)
axs[0].set_yticklabels(scenes, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "own_dvs_scenes.png", dpi=150)
plt.close(fig)

# 5. 시간 비율 ---------------------------------------------------------------------
rows = [r for r in R["tableS2_cost"]["rows"] if "gpt_over_baseline_x" in r]
rows.sort(key=lambda r: r["gpt_over_baseline_x"])
fig, ax = plt.subplots(figsize=(8.2, 5.0))
vals = [r["gpt_over_baseline_x"] for r in rows]
ax.barh([r["name"] for r in rows], vals, color=[GREEN if v < 1 else BLUE for v in vals], height=0.6)
ax.axvline(1, color="black", lw=0.8)
ax.set_xscale("log")
for i, v in enumerate(vals):
    ax.text(v * 1.12, i, f"{v:,.1f}x" if v < 100 else f"{v:,.0f}x", va="center", fontsize=8)
ax.set_xlim(0.25, 4e5)
ax.set_xlabel("GPT-6 Astra 세션 시간 중앙값 / 기존 최강 방법 시간 중앙값 (로그)")
ax.set_title("같은 시간 예산의 비교가 아닙니다: 한 표본당 수십 배에서 만 배", fontsize=10)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_cost_ratio.png", dpi=150)
plt.close(fig)

# 6. 제거한 오차와 더한 오차 ---------------------------------------------------------
rows = R["fig6_net"]
fig, ax = plt.subplots(figsize=(8.0, 4.8))
yy = np.arange(len(rows))[::-1]
ax.barh(yy, [r["removed"] for r in rows], color=GREEN, height=0.55, label="제거한 오차")
ax.barh(yy, [-r["added"] for r in rows], color=RED, height=0.55, label="더한 오차")
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(yy)
ax.set_yticklabels([r["name"] for r in rows], fontsize=9)
ax.set_xlabel("제공 도구 출력의 오차 합 대비 비율 (%), 그림 6에 적힌 값")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("순 제거량이 음수인 칸(HAMMER)과 더한 오차가 큰 칸(DIODE, 상대 회전, VO)", fontsize=10)
clean(ax)
fig.tight_layout()
fig.savefig(FIG / "own_error_net.png", dpi=150)
plt.close(fig)
print("wrote 6 figures to", FIG)
