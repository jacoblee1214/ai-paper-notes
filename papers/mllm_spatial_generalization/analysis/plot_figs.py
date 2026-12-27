"""mllm_spatial_checks.py 의 데이터와 결과로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

그림 6의 값은 논문 그림 6의 데이터 라벨에서 읽은 값이다(캡션에 명시).
실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, scipy, matplotlib)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mllm_spatial_checks as M  # noqa: E402

OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "mllm_spatial_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
S = np.array(M.SCALES)


def fig_retention():
    """그림 6에서 읽은 값을 보유율(F(s)/F(1.0))로 다시 그린다."""
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    titles = {"a_single_frame_det_F1": "(a) 단일 프레임 3D 검출 F1", "b_video_det_F1": "(b) 비디오 3D 검출 F1", "c_video_grounding_Acc": "(c) 비디오 3D 시각 접지 Acc"}
    styles = {"Qwen2.5-VL-3B": (ORANGE, "o", "-"), "VG-LLM-4B": (GREEN, "s", "-"), "Ours-4B": (BLUE, "^", "-"), "Ours-4B (intrinsics unknown)": ("#8fb6e3", "d", "--")}
    for a, (panel, series) in zip(ax, M.FIG6.items()):
        for name, v in series.items():
            v = np.array(v)
            c, mk, ls = styles[name]
            a.plot(S, v / v[5], color=c, marker=mk, ls=ls, ms=4.5, label=name)
        a.plot(S, 1 / S**2 * (S > 1) + np.where(S <= 1, np.nan, 0), color=GREY, ls=":", lw=1.3, label="영상 면적비 1/s² (s>1)")
        a.axvline(1.0, color="#bbb", lw=0.8)
        a.set_title(titles[panel], fontsize=10)
        a.set_xlabel("리사이즈 배율 s")
        a.grid(alpha=0.25)
        a.set_ylim(0, 1.1)
    ax[0].set_ylabel("보유율 = F(s) / F(1.0)")
    ax[2].legend(fontsize=7.2, loc="lower center")
    fig.tight_layout()
    fig.savefig(OUT / "own_retention.png", dpi=160)
    plt.close(fig)


def fig_shift_model():
    """x=|1/s-1| 에 대한 보유율: 깊이만 Z/s 로 어긋난다는 모형은 한쪽씩은 맞지만 두 쪽이 같은 곡선이 아니다."""
    from scipy import stats

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    series = {"Qwen2.5-VL-3B": (ORANGE, "o"), "VG-LLM-4B": (GREEN, "s")}
    fits = R["B3_lognormal_retention_fit"]
    xs = np.linspace(0.02, 1.05, 200)
    for name, (c, mk) in series.items():
        v = np.array(M.FIG6["a_single_frame_det_F1"][name])
        ret = v / v[5]
        for side, mask, fc in (("s<1 (축소, 검은 패딩)", S < 1, "#555"), ("s>1 (확대, 중앙 자르기)", S > 1, RED)):
            ax[0].scatter(np.abs(1 / S[mask] - 1), ret[mask], color=c, marker=mk, s=26, facecolors="none" if S[mask][0] < 1 else c, label=f"{name}, {side}")
        for side, key, fc in (("s<1", "s<1", "#555"), ("s>1", "s>1", RED)):
            p = fits[f"a_single_frame_det_F1|{name}"][key]
            ax[0].plot(xs, 1 - stats.norm.cdf((np.log(xs / 0.6) - p["mu"]) / p["sigma"]), color=fc, lw=1, alpha=0.7)
    ax[0].set_xlabel("깊이 어긋남 |1/s - 1|  (Z_pred = Z/s)")
    ax[0].set_ylabel("보유율 F(s)/F(1.0), 그림 6a")
    ax[0].set_title("한쪽씩 맞추면 맞지만 두 쪽의 곡선이 다름", fontsize=10)
    ax[0].legend(fontsize=6.4, loc="upper right")
    ax[0].grid(alpha=0.25)
    t = np.linspace(0, 1.2, 400)
    ax[1].plot(t, np.where(t < 1, (1 - t) / (1 + t), 0), color=BLUE)
    ax[1].axhline(0.25, color=RED, ls="--", lw=1)
    ax[1].axvline(0.6, color=RED, ls="--", lw=1)
    ax[1].set_xlabel("t = |깊이 어긋남| / (물체 깊이 길이)")
    ax[1].set_ylabel("3D IoU")
    ax[1].set_title("깊이 방향 어긋남의 IoU = (1-t)/(1+t), IoU≥0.25 ⇔ t≤0.6", fontsize=10)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "own_shift_model.png", dpi=160)
    plt.close(fig)


def fig_table5():
    rows = R["B4_table5"]["rows"]
    labels = ["기준", "광선\n임베딩", "증강", "3D 사전\n(UniDepth)", "광선+사전", "세 가지\n모두"]
    delta = [r["delta_vs_base"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    cols = [GREY, BLUE, BLUE, BLUE, BLUE, RED]
    ax.bar(range(6), delta, color=cols)
    for i, d in enumerate(delta):
        ax.text(i, d + 0.3, f"+{d}", ha="center", fontsize=9)
    ax.plot([4 - 0.4, 4 + 0.4], [6.1, 6.1], color=ORANGE, lw=2)
    ax.text(4, 6.1 + 0.9, "가산 예측 +6.1", ha="center", color=ORANGE, fontsize=8)
    ax.plot([5 - 0.4, 5 + 0.4], [9.0, 9.0], color=ORANGE, lw=2)
    ax.text(5, 9.0 + 0.9, "가산 예측 +9.0", ha="center", color=ORANGE, fontsize=8)
    ax.set_xticks(range(6))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("F1@0.25 변화 (기준 39.1 대비, x1.2)")
    ax.set_title("표 5: 8개 조합 중 6개만 있음 (광선+증강, 증강+사전 칸 없음)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "own_table5.png", dpi=160)
    plt.close(fig)


def fig_ours_vs_vgllm():
    v, g = M.VSI["Ours-4B"][1:], M.VSI["VG-LLM-4B"][1:]
    t = M.T4
    labels = ["VSI 개수", "VSI 절대거리", "VSI 크기", "VSI 방 크기", "VSI 상대거리", "VSI 상대방향", "VSI 경로계획", "VSI 등장순서", "BLINK 깊이", "BLINK 공간관계", "BLINK 다시점", "CV3D 평균"]
    d = [a - b for a, b in zip(v, g)] + [t["Ours-4B"][4] - t["VG-LLM-4B"][4], t["Ours-4B"][5] - t["VG-LLM-4B"][5], t["Ours-4B"][6] - t["VG-LLM-4B"][6], t["Ours-4B"][0] - t["VG-LLM-4B"][0]]
    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    ax.bar(range(len(d)), d, color=[BLUE if x >= 0 else RED for x in d])
    for i, x in enumerate(d):
        ax.text(i, x + (1 if x >= 0 else -2.6), f"{x:+.1f}", ha="center", fontsize=8)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Ours-4B - VG-LLM-4B (점수 차)")
    ax.set_title("표 3, 4: 하위 점수 차(평균 이득은 소수 하위 과제에 몰림)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "own_ours_vs_vgllm.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_retention()
    fig_shift_model()
    fig_table5()
    fig_ours_vs_vgllm()
    print("ok")
