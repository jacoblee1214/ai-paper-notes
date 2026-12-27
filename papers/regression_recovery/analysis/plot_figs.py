"""pcrr_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "pcrr_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
COL = {"SUCCESS": "#2e8b57", "TARGET_ONLY": "#1f5fae", "REGRESSION_ONLY": "#d98c1f", "FAIL": "#c0392b", "INVALID": "#b9b8b0"}
LAB = {"SUCCESS": "성공", "TARGET_ONLY": "표적만 유지", "REGRESSION_ONLY": "회귀만 수리", "FAIL": "실패", "INVALID": "무효 편집"}
SETS = [f"{m}_{a}" for m in ("Qwen", "Gemini", "MiniMax") for a in ("G", "EA")]


def fig_outcomes():
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for i, s in enumerate(SETS):
        left = 0
        for c in COL:
            v = R["table"][s]["counts"][c]
            ax.barh(i, v, left=left, color=COL[c], label=LAB[c] if i == 0 else None)
            if v >= 3:
                ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white" if c != "INVALID" else "black", fontsize=8)
            left += v
    ax.set_yticks(range(6)); ax.set_yticklabels([s.replace("_G", " Generic").replace("_EA", " Effect-Aware") for s in SETS], fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("상태 수 (총 67)"); ax.set_xlim(0, 67)
    ax.set_title("회복 결과 분포 (공개 결과 파일 재계산, 논문 그림 3과 같은 양)", fontsize=10)
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "own_outcomes.png", dpi=170); plt.close(fig)


def fig_paired():
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    for a, mod in zip(ax, ("Qwen", "Gemini", "MiniMax")):
        for j, k in enumerate(("Recovery@1", "TFP", "RRR")):
            d = R["paired"][mod][k]
            lo, hi = d["cluster_ci_pp"]
            a.errorbar(d["diff_pp"], j, xerr=[[d["diff_pp"] - lo], [hi - d["diff_pp"]]], fmt="o", color="#1f5fae", capsize=3)
            a.text(hi + 1, j, f"p={d['p']:.2f}", va="center", fontsize=7.5)
        a.axvline(0, color="#7a7a75", lw=0.8)
        a.set_yticks(range(3)); a.set_yticklabels(["Recovery@1", "TFP", "RRR"] if mod == "Qwen" else [])
        a.invert_yaxis(); a.set_title(mod, fontsize=10); a.set_xlabel("Effect-Aware 빼기 Generic (%p)")
        a.set_xlim(-26, 38)
    fig.suptitle("짝 비교: 이슈 군집 부트스트랩 95% 구간과 정확 McNemar p (Holm 보정 전)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_paired.png", dpi=170); plt.close(fig)


def fig_divergence():
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    w = 0.38
    for i, s in enumerate(SETS):
        d = R["rq3_pair_divergence"][s]
        ax.bar(i - w / 2, 100 * d["within_valid_rate"], w, color="#1f5fae", label="같은 이슈 상태쌍" if i == 0 else None)
        ax.bar(i + w / 2, 100 * d["between_valid_rate"], w, color="#b9b8b0", label="다른 이슈 상태쌍" if i == 0 else None)
        ax.text(i - w / 2, 100 * d["within_valid_rate"] + 1, f"{d['within_valid_pairs'][0]}/{d['within_valid_pairs'][1]}", ha="center", fontsize=7)
    ax.set_xticks(range(6)); ax.set_xticklabels([s.replace("_G", "\nGeneric").replace("_EA", "\nEffect-Aware") for s in SETS], fontsize=8)
    ax.set_ylabel("결과가 다른 쌍 비율 (%)"); ax.set_ylim(0, 85)
    ax.set_title("두 편집이 모두 유효한 쌍만: 같은 이슈 안이 다른 이슈 사이보다 낮다 (쌍은 독립이 아님)", fontsize=9.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "own_divergence.png", dpi=170); plt.close(fig)


fig_outcomes(); fig_paired(); fig_divergence()
print("ok")
