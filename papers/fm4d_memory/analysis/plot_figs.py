"""fm4d_checks_results.json·scores.csv 로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (먼저 fm4d_checks.py를 실행; numpy, matplotlib)
논문 그림은 쓰지 않고, 표 1 수치와 저자 공개 유효 사례 수로 직접 그린다.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"

rows = list(csv.DictReader(open(ROOT / "data/leaderboard/scores.csv", encoding="utf-8")))
R = {(r["model"], r["subset"]): r for r in rows}
MODELS = ["CUT3R", "4DGT", "CogNVS", "NeoVerse", "ReCamMaster", "TrajectoryCrafter", "GEN3C", "HyDRA", "ViewPoint", "Imagine360", "Argus", "CubeComposer"]


def fig_valid():
    """안 보이는 구간 Perm(전체 2000)과 Cont·App이 정의되는 사례 비율."""
    perm, frac = [], []
    for m in MODELS:
        s, d = R[(m, "static")], R[(m, "dynamic")]
        perm.append(float(R[(m, "all")]["object_permanence_invisible"]))
        frac.append(100 * (int(s["motion_continuity_invisible_valid_cases"]) + int(d["motion_continuity_invisible_valid_cases"])) / 2000)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.scatter(perm, frac, color=BLUE, s=36)
    for m, x, y in zip(MODELS, perm, frac):
        ax.annotate(m, (x, y), textcoords="offset points", xytext=((-6, -14) if m == "GEN3C" else (5, 4)), fontsize=8)
    ax.set_xlabel("안 보이는 구간 Perm, 전체 2000 사례 (%)")
    ax.set_ylabel("Cont·App이 정의된 사례 비율 (%)")
    ax.set_title("Cont·App은 추적에 성공한 사례만으로 평균을 낸다 (CUT3R 45%)")
    ax.set_ylim(20, 105)
    ax.grid(color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "own_valid_cases.png", dpi=170)
    plt.close(fig)


def fig_ci():
    """안 보이는 구간 Perm 순위와 분산 상한 기준 95% 반폭(±3.1 %p)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8), sharex=True)
    for ax, sub, ttl in zip(axes, ("static", "dynamic"), ("정적 물체", "동적 물체")):
        v = sorted(((float(R[(m, sub)]["object_permanence_invisible"]), m) for m in MODELS))
        y = np.arange(len(v))
        ax.errorbar([a for a, _ in v], y, xerr=3.1, fmt="o", color=BLUE, ecolor=GREY, capsize=3, ms=5)
        ax.set_yticks(y)
        ax.set_yticklabels([m for _, m in v], fontsize=8)
        ax.set_title(f"{ttl} (n=1000)")
        ax.set_xlabel("안 보이는 구간 Perm (%)")
        ax.grid(axis="x", color="#ddd", lw=0.6)
    fig.suptitle("Perm 순위와 분산 상한 95% 반폭 ±3.1 %p (사례 수준 분산 미공개)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_perm_ci.png", dpi=170)
    plt.close(fig)


def fig_static_dynamic():
    """정적 대비 동적 Perm 하락(안 보이는 구간). 360 모델만의 현상인지 확인."""
    d = json.loads((HERE / "fm4d_checks_results.json").read_text())["M_perm_static_minus_dynamic_invisible"]
    items = sorted(d.items(), key=lambda kv: kv[1])
    three60 = {"Argus", "CubeComposer", "ViewPoint", "Imagine360"}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=[RED if k in three60 else BLUE for k, _ in items])
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("정적 Perm - 동적 Perm, 안 보이는 구간 (%p)")
    ax.set_title("정적→동적 하락은 360° 모델(빨강)만의 현상이 아니다")
    ax.grid(axis="x", color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "own_static_dynamic.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_valid()
    fig_ci()
    fig_static_dynamic()
