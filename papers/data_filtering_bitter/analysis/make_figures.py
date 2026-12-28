"""직접 그린 그래프 4개를 report/figures/에 쓴다. 입력은 filtering_checks_results.json과 fig56_reads.json.

실행: 저장소 루트에서 python3 data_filtering_bitter/analysis/make_figures.py   (수 초)
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import filtering_checks as W  # noqa: E402

FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
res = json.load(open(os.path.join(HERE, "filtering_checks_results.json")))
reads = json.load(open(os.path.join(HERE, "fig56_reads.json")))

fam = "DejaVu Sans"
for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        fam = name
        break
plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = {"blue": "#1f5fae", "red": "#b5402a", "gold": "#8c6d1f", "grey": "#55544f", "green": "#2f7d4f"}


def fig_extrap():
    f6 = res["fig6"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xs = np.linspace(8.7, 14.6, 100)
    for key, col, lab in (("blue_4epoch", C["blue"], "4에폭 선"), ("orange_600tok_per_param", C["red"], "토큰/매개변수 600 선")):
        r = f6[key]
        pts = np.array(r["points"])
        lx, ly = np.log10(pts[:, 0]), np.log10(pts[:, 1])
        ax.plot(lx, ly, "o", color=col, label=f"{lab}: 읽은 점 4개")
        fit = r["fit4"]
        ax.plot(xs, fit["intercept"] + fit["slope"] * xs, "-", color=col, lw=1.2)
        # 95% 예측 구간 띠
        n = 4
        s2 = fit["resid_sd"] ** 2
        sxx = float(((lx - lx.mean()) ** 2).sum())
        se = np.sqrt(s2 * (1 + 1 / n + (xs - lx.mean()) ** 2 / sxx))
        mid = fit["intercept"] + fit["slope"] * xs
        ax.fill_between(xs, mid - fit["t"] * se, mid + fit["t"] * se, color=col, alpha=0.10, lw=0)
        c2 = np.array(r["quad_coeffs"])
        ax.plot(xs, np.polyval(c2, xs), "--", color=col, lw=1.0, alpha=0.8)
        ax.plot([math.log10(2.4e14)], [math.log10(r["paper_star"])], "*", color=col, ms=11, mec="k")
    ax.axvline(math.log10(2.4e14), color=C["grey"], lw=0.7, ls=":")
    ax.text(math.log10(2.4e14) - 0.08, 18.4, "240T 풀", rotation=90, ha="right", color=C["grey"], fontsize=9)
    ax.axhline(26.7, color=C["grey"], lw=0.7, ls=":"); ax.text(8.8, 26.9, "현재 최대 학습 5e26", fontsize=8, color=C["grey"])
    ax.axhline(29, color=C["grey"], lw=0.7, ls=":"); ax.text(8.8, 29.2, "2030 예상 1e29", fontsize=8, color=C["grey"])
    ax.set_ylim(17, 36)
    ax.set_xlabel("필요한 풀 크기 log10(토큰)"); ax.set_ylabel("계산 목표 log10(FLOPs)")
    ax.set_title("그림 6에서 읽은 점의 선형 외삽(실선, 띠는 95% 예측 구간)과 2차 외삽(점선)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_fig6_extrap.png"), dpi=170); plt.close(fig)


def fig_gaps():
    t = res["tables"]
    models = ["15M", "80M", "330M", "1B"]
    gap = [t["fig1_gaps"][m]["pool_minus_best_filter"] for m in models]
    same = [abs(t["same_pool_fig1_vs_fig3"][m]["diff"]) for m in models]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    x = np.arange(4)
    ax.bar(x - 0.18, gap, 0.36, color=[C["red"] if g > 0 else C["green"] for g in gap], label="풀 − 최고 필터(그림 1), 양수면 필터가 우세")
    ax.bar(x + 0.18, same, 0.36, color=C["grey"], alpha=0.75, label="같은 풀 실행의 그림 1과 그림 3 차이(절댓값)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("평균 NLL 차이"); ax.legend(fontsize=8)
    ax.set_title("330M에서 풀이 이기는 폭 0.02는 같은 풀 값이 그림마다 달라지는 폭(0.01–0.06) 안", fontsize=9.5)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_gaps.png"), dpi=170); plt.close(fig)


def fig_down():
    d = res["downstream"]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    labels, vals, errs = [], [], []
    for model in ("1B",):
        for task in ("SIQA", "ARC-E", "PIQA"):
            row = d[f"{model}/{task}"]
            for k in ("SW", "EN", "RP", "RW", "DB"):
                z = row["cc_minus"][k]
                n = row["n"]
                se = (z["diff"] / z["z"]) if z["z"] != 0 else 0
                labels.append(f"{task} vs {k}"); vals.append(z["diff"] * 100); errs.append(1.96 * se * 100)
    y = np.arange(len(vals))[::-1]
    cols = [C["red"] if abs(v) > e else C["grey"] for v, e in zip(vals, errs)]
    ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor=C["grey"], lw=1)
    ax.scatter(vals, y, c=cols, zorder=3, s=22)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("풀(CC) − 해당 필터 정확도 (%p), 95% 구간(독립 가정)")
    ax.set_title("1B 모델 하류 정확도: 풀 대 필터(그림 8, 문항 수는 하네스 기본 분할 가정)", fontsize=9.5)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_downstream.png"), dpi=170); plt.close(fig)


def fig_repeat():
    E = np.logspace(0, 2.3, 200)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for rs, col, lab in ((15.39, C["blue"], "R*=15.39(논문 적합값)"), (6.0, C["red"], "R*=6(구간 하한)")):
        ax.plot(E, [W.g(e, rs) / e for e in E], color=col, label=lab)
    marks = [("1B 0.67B 풀", 0.93), ("1B 10B 풀", 7.22), ("80M 1.5B 풀", 121.7), ("7B 목표 100B", 31.9), ("4에폭 선", 4.0)]
    for name, e in marks:
        if e < 1:
            continue
        ax.plot([e], [W.g(e) / e], "o", color="k", ms=4)
        ax.annotate(name, (e, W.g(e) / e), textcoords="offset points", xytext=(5, 5), fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("교차점의 풀 에폭 수 N*/풀 크기")
    ax.set_ylabel("유효 고유 데이터 / 원 토큰")
    ax.set_title("반복 가치 식(식 5)으로 본 교차점의 풀 반복 가치", fontsize=10)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.25, which="both")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "own_repeat.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_extrap(); fig_gaps(); fig_down(); fig_repeat()
    print("ok")
