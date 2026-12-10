"""재계산 결과로 그래프 다섯 장을 report/figures/ 에 그린다 (논문 그림이 아니라 우리가 그린 것, 메시·렌더 없음).

  own_overlap.png : PostMesh의 기반 모델 대비 상대 변화를 지표별로, 보상과의 겹침 정도에 따라 색을 나눠 표시
  own_wins.png    : 표 1의 10개 품질 지표에서 PostMesh가 각 기준선보다 나은지(칸 색)
  own_vlm.png     : VLM 선호율과 95% 구간(객체 60개 단위, 순서 두 번을 독립으로 센 구간)
  own_loss.png    : 손실의 기울기 척도(승자 쪽 DPO 기울기 대 RPO, 잡음 수준 밀도)
  own_ablation.png: 표 2의 변화량을 표본 오차 띠와 함께

먼저 python3 -I analysis/pm_recompute.py 로 pm_results.json 을 만든다.
실행: python3 -I analysis/plot_figures.py  (matplotlib, numpy)
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "pm_results.json").read_text(encoding="utf-8"))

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


def fig_overlap():
    rel = R["postmesh_vs_meshflow_relative_change_pct"]
    # 개선 방향으로 부호를 맞춘다(양수가 좋아짐). TS, QS는 오를수록, 나머지는 내릴수록 좋음.
    good = {k: (v if k in ("TS", "QS") else -v) for k, v in rel.items()}
    groups = [
        ("보상 항에 직접 들어감", ["QS", "TS", "Frag"], RED),
        ("보상과 일부 겹침", ["DFF"], ORANGE),
        ("보상에 없음(정답 메시 대비)", ["CD", "HD", "ECD"], BLUE),
        ("보상에 없음(후처리 지표)", ["SI", "NME", "UVd"], GREEN),
    ]
    labels, vals, cols = [], [], []
    for gname, ms, c in groups:
        for m in ms:
            labels.append(m)
            vals.append(good[m])
            cols.append(c)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, vals, color=cols, width=0.65)
    for xi, v in zip(x, vals):
        ax.text(xi, v + (2 if v >= 0 else -2), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_ylabel("MeshFlow 대비 개선율 (%, 양수가 좋아짐)")
    ax.set_title("PostMesh의 개선은 보상과 겹치는 지표에서 크고, 정답 메시 대비 지표에서 작다", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups]
    ax.legend(handles, [g for g, _, _ in groups], fontsize=7.5, frameon=False, loc="upper right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_overlap.png", dpi=170)
    plt.close(fig)


def fig_wins():
    wins = R["table_consistency"]["wins_of_PostMesh_over_baseline_10_metrics"]
    metrics = ["TS", "QS", "DFF", "Frag", "CD", "HD", "ECD", "SI", "NME", "UVd"]
    bases = ["FastMesh V4K", "MeshAnything", "MeshAnything V2", "Mesh Silksong", "MeshFlow"]
    mat = np.zeros((len(bases), len(metrics)))
    for i, b in enumerate(bases):
        for j, m in enumerate(metrics):
            mat[i, j] = 1 if m in wins[b]["win"] else -1
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.imshow(mat, cmap=matplotlib.colors.ListedColormap([RED, GREEN]), vmin=-1, vmax=1, aspect="auto")
    for i in range(len(bases)):
        for j in range(len(metrics)):
            ax.text(j, i, "이김" if mat[i, j] > 0 else "짐", ha="center", va="center", color="white", fontsize=8)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics)
    ax.set_yticks(range(len(bases)))
    ax.set_yticklabels([f"{b} ({wins[b]['n_win']}/10)" for b in bases])
    ax.set_title("표 1 평균값 기준 PostMesh의 승패 (차이의 크기·유의성은 보지 않음)", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "own_wins.png", dpi=170)
    plt.close(fig)


def fig_vlm():
    v = R["vlm_preference"]
    names = list(v)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    y = np.arange(len(names))[::-1]
    for yi, nm in zip(y, names):
        d = v[nm]
        lo, hi = d["wilson95_object_n60"]
        lo2, hi2 = d["wilson95_trial_n120"]
        ax.plot([lo * 100, hi * 100], [yi, yi], color=ORANGE, lw=5, alpha=0.55, solid_capstyle="butt")
        ax.plot([lo2 * 100, hi2 * 100], [yi, yi], color=BLUE, lw=1.6)
        ax.plot(d["rate"] * 100, yi, "o", color="#222", ms=5)
        ax.text(max(hi, hi2) * 100 + 1.2, yi, f"{d['rate']*100:.1f}%", va="center", fontsize=8)
    ax.axvline(50, color=RED, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(40, 102)
    ax.set_xlabel("PostMesh를 고른 비율 (%)")
    ax.set_title("VLM 선호율: 굵은 주황 = 객체 60개 기준 95% 구간, 가는 파랑 = 순서 120번을 독립으로 센 구간", fontsize=9)
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_vlm.png", dpi=170)
    plt.close(fig)


def fig_loss():
    beta, gamma = 2000.0, 1.0
    d = np.linspace(-0.03, 0.01, 800)
    sig = 1 / (1 + np.exp(-beta * d / 2))
    g_dpo = beta / 2 * sig
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    a1.plot(d * 1e3, g_dpo, color=BLUE, label="DPO 쪽 승자 기울기 (beta/2) sigmoid(beta d/2)")
    a1.axhline(gamma, color=RED, ls="--", label="RPO 기울기 gamma = 1")
    dstar = (2 / beta) * math.log(2 * gamma / (beta - 2 * gamma))
    a1.axvline(dstar * 1e3, color=GREY, ls=":")
    a1.text(dstar * 1e3 - 0.5, 0.003, f"d* = {dstar*1e3:.1f}e-3", fontsize=8, ha="right")
    a1.set_yscale("log")
    a1.set_ylim(1e-4, 5e3)
    a1.set_xlabel("마진 d (x1e-3, 오차 평균 제곱 단위)")
    a1.set_ylabel("승자 오차에 걸리는 기울기")
    a1.set_title("RPO는 마진이 충분히 커진 뒤에야 지배", fontsize=9)
    a1.legend(fontsize=7, frameon=False, loc="lower right")
    clean(a1)
    s = np.linspace(0.0, 1.0, 400)
    pdf = 3 / (2 * s - 3) ** 2
    a2.plot(s, pdf, color=GREEN, label="shift 3: 3 / (3 - 2 sigma)^2")
    a2.plot(s, np.ones_like(s), color=GREY, ls="--", label="균일(shift 1)")
    a2.set_xlabel("잡음 수준 sigma (1이 순수 잡음)")
    a2.set_ylabel("밀도")
    a2.set_title("표본 sigma는 높은 잡음 쪽으로 치우침 (중앙값 0.75)", fontsize=9)
    a2.legend(fontsize=7, frameon=False)
    clean(a2)
    fig.tight_layout()
    fig.savefig(FIG / "own_loss.png", dpi=170)
    plt.close(fig)


def fig_ablation():
    ab = R["table2_frag_noise"]
    se = ab["SE_difference_uncorrelated"]
    rows = {
        "-tess/sliv/val": -0.045, "-strips/tess": 0.047, "-silhouette": -0.025, "-depth": 0.035, "-tiny/stray": 0.017,
        "SFT only": 0.137, "RAFT": 0.205, "Flow-GRPO": 0.145,
    }
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    names = list(rows)
    y = np.arange(len(names))[::-1]
    ax.axvspan(-1.96 * se, 1.96 * se, color=GREY, alpha=0.2, label="표본 오차 +-1.96 SE (무대응, 재학습 변동 제외)")
    cols = [BLUE] * 5 + [RED] * 3
    ax.barh(y, [rows[n] for n in names], color=cols, height=0.6)
    for yi, n in zip(y, names):
        ax.text(rows[n] + (0.004 if rows[n] >= 0 else -0.004), yi, f"{rows[n]:+.3f}", va="center",
                ha="left" if rows[n] >= 0 else "right", fontsize=8)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("Frag 변화 (full 설정 대비, 양수가 나빠짐)")
    ax.set_title("표 2의 Frag 변화: 항 제거 5개는 띠 안, 다른 목적함수 3개는 밖", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "own_ablation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_overlap()
    fig_wins()
    fig_vlm()
    fig_loss()
    fig_ablation()
    print("wrote 5 figures to", FIG)
