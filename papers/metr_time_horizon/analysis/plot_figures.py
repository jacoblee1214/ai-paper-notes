"""재계산 결과 그래프 세 장을 report/figures/ 에 그린다.
own_trend.png, own_doubling_sensitivity.png, own_composition.png
실행: python3 analysis/plot_figures.py (matplotlib; refit/doubling/sensitivity/baseline 결과 JSON 필요)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, GREEN, RED = "#1f5fae", "#d9822b", "#8a8984", "#3a8a4f", "#b23a3a"
J = lambda n: json.loads((HERE / n).read_text())
D = J("doubling_results.json")
S = J("sensitivity_results.json")
B = J("baseline_results.json")


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)


def dates_from_release():
    return {k: pd.Timestamp(v) for k, v in D["release_dates"].items()}


def fig_trend():
    ds = dates_from_release()
    p = D["point_p50_all"]
    A = D["sota_sets"]["A 논문 시점까지(2019~o3, 2025-04-16)"]
    C = D["sota_sets"]["C 전체(~2025-11, Codex-Max·Opus 4.5 포함)"]
    E = D["sota_sets"]["E 2024-01-01~전체"]
    t0 = pd.Timestamp("2019-01-01")
    td = lambda k: (ds[k] - t0).days
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ci = D["individual_ci"]
    # 점: A는 파랑, 이후 최고 기록은 주황, 이외 모델은 회색
    for k, v in p.items():
        if k in ds:
            ax.plot(ds[k], v, "o", color=GREY, alpha=0.45, ms=4)
    for k in A:
        ax.plot(ds[k], p[k], "o", color=BLUE, ms=7)
    for k in [c for c in C if c not in A]:
        ax.plot(ds[k], p[k], "o", color=ORANGE, ms=7)
    for k in ["o3", "GPT-4o", "GPT-2", "GPT-4 0314", "GPT-5.1-Codex-Max", "Claude Opus 4.5", "GPT-5"]:
        ax.annotate(k, (ds[k], p[k]), textcoords="offset points", xytext=(5, -11), fontsize=7.5, color="#444")
    # 추세선
    xs = pd.date_range("2019-01-01", "2026-03-01", freq="30D")
    tt = np.array([(d - t0).days for d in xs], float)
    for names, col, lab in ((A, BLUE, "A(~o3) 적합: 배가 212일"), (E, GREEN, "E(2024~) 적합: 배가 131일")):
        s, i = np.polyfit([td(k) for k in names], np.log([p[k] for k in names]), 1)
        ax.plot(xs, np.exp(i + s * tt), "-", color=col, lw=1.6, label=f"{lab}")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 1200)
    ax.set_yticks([0.05, 0.5, 1, 5, 10, 30, 60, 120, 240, 600])
    ax.set_yticklabels(["3초", "30초", "1분", "5분", "10분", "30분", "1시간", "2시간", "4시간", "10시간"])
    ax.set_xlabel("출시일")
    ax.set_ylabel("50% 시간 지평 (재적합, 공개 runs.jsonl)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("논문 시점까지의 추세(파랑)는 이후 최고 기록(주황)을 1.4-2.2배 과소 예측", fontsize=10)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_trend.png", dpi=170)
    plt.close(fig)


def fig_sensitivity():
    rows = []
    for v in D["sota_variants"]:
        short = {"A": "A 2019~o3(논문 시점)", "B": "B 2019~2025-02-25", "C": "C 전체(~Opus 4.5)", "D": "D GPT-4 이후~전체",
                 "E": "E 2024~전체", "F": "F 2024~o3", "G": "G 2025~전체"}[v["label"][0]]
        rows.append((short, v["doubling_days"], v["ci95"], BLUE))
    a = D["A_without_pre_gpt4"]
    rows.append(("A에서 GPT-2/3/3.5 제거", a["doubling_days"], a["ci95"], BLUE))
    al = D["all_models"]
    rows.append(("모든 모델(필터 없음)", al["doubling_days"], al["ci95"], BLUE))
    for v in S["variants"][1:]:
        if v["dbl_A"]:
            rows.append((v["label"].replace("SWAA 제외(104과제), 초기 3모델 뺀 집합 -> 기준은 199.1", "SWAA 제외(104과제, 초기 3모델 빼고)")[:34], v["dbl_A"], None, GREEN))
    bt = S["baseline_time_bootstrap"]
    rows.append(("기준시간 부트스트랩(A)", bt["dbl_A_median"], bt["dbl_A_ci95"], RED))
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, pt, ci, col) in zip(y, rows):
        if ci:
            ax.plot(ci, [yy, yy], "-", color=col, lw=2.2, alpha=0.6)
        ax.plot([pt], [yy], "o", color=col, ms=6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.axvline(207, color=GREY, ls="--", lw=1)
    ax.text(208, y[0] + 0.35, "논문 207일", fontsize=8, color=GREY)
    ax.set_xlabel("배가 시간 (일)  — 파랑: SOTA 집합·기간(95% 부트스트랩), 초록: 분석 선택(점추정, A 집합), 빨강: 기준시간 재추출")
    ax.xaxis.label.set_size(8)
    clean(ax)
    ax.set_title("배가 시간은 기간 선택에 민감하고 분석 선택에는 둔감", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_doubling_sensitivity.png", dpi=170)
    plt.close(fig)


def fig_composition():
    comp = B["composition"]
    labs = list(comp)
    sw = np.array([comp[k]["SWAA"] for k in labs]); hc = np.array([comp[k]["HCAST"] for k in labs]); re_ = np.array([comp[k]["RE"] for k in labs])
    est = np.array([comp[k]["estimate"] for k in labs])
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0))
    a = ax[0]
    x = np.arange(len(labs))
    a.bar(x, sw, color=GREEN, label="SWAA")
    a.bar(x, hc, bottom=sw, color=BLUE, label="HCAST")
    a.bar(x, re_, bottom=sw + hc, color=ORANGE, label="RE-Bench")
    a.bar(x, est, bottom=0, color="none", edgecolor="black", hatch="///", label="빗금: 연구자 추정 시간(성공한 사람 없음)")
    a.set_xticks(x)
    a.set_xticklabels(labs, rotation=35, fontsize=8)
    a.set_ylabel("과제 수")
    a.set_ylim(0, 56)
    a.set_title("과제 길이 분포: 1-4분에 6개, 256분 이상 22개 중 12개가 추정", fontsize=9)
    a.legend(frameon=False, fontsize=7.5)
    clean(a)
    b = ax[1]
    H = B["human_horizon"]
    names = ["실패한 과제 시도\n포함(115분)", "성공 과제만\n(296분)"]
    b.bar([0, 1], [H[0]["p50_min"], H[1]["p50_min"]], color=[BLUE, ORANGE], width=0.55)
    b.axhline(90, color=GREY, ls="--", lw=1)
    b.text(-0.42, 70, "논문 약 1.5시간", fontsize=8, color=GREY, ha="left")
    b.set_xticks([0, 1])
    b.set_xticklabels(names, fontsize=8.5)
    b.set_ylabel("사람 50% 시간 지평 (분)")
    b.set_title("사람 시간 지평은 '성공 과제만 세는가'로 2.6배 바뀜", fontsize=9)
    clean(b)
    fig.tight_layout()
    fig.savefig(FIG / "own_composition.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_trend()
    fig_sensitivity()
    fig_composition()
    print("wrote", [p.name for p in FIG.glob("own_*.png")])
