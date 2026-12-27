"""mot_arith_results.json과 논문 그림에서 읽은 s 값으로 우리 그래프를 그린다 (report/figures/own_*.png).

  own_params.png   : 층당 추가 파라미터(D^2 단위), MoT(K=2,3) 대 MoE(E=2,3,4), FFN 두 규약
  own_scale.png    : Chameleon 규모별 step-matching 비율 s (MoT, MoE-4x), 그림 6의 라벨에서 읽음
  own_wall.png     : 7B 헤드라인 수치: FLOPs(스텝) 비율과 벽시계 비율, 단계당 시간비 1.355
  own_fid.png      : 그림 11과 그림 12의 같은 모델 FID가 5.4 어긋남
  own_headline.png : 같은 "FLOPs" 헤드라인이 어떤 통계인지(훈련·검증·모달리티별 s)

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (matplotlib)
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
R = json.loads((HERE / "mot_arith_results.json").read_text())

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98324"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)


def fig_params():
    C = R["C_params_per_layer"]
    labels = ["MoE-2x", "MoE-3x", "MoE-4x", "MoT K=2", "MoT K=3"]
    keys = ["MoE_E2", "MoE_E3", "MoE_E4", "MoT_K2", "MoT_K3"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (variant, title) in zip(axes, (("paper_D4096", "논문 §6.1의 FFN = 3D²"), ("swiglu_D4096", "공개 저장소 SwiGLU 규칙(7B에서 FFN ≈ 8.06D²)"))):
        vals = [C[variant]["added_over_D2"][k] for k in keys]
        cols = [GREY] * 3 + [RED] * 2
        b = ax.bar(labels, vals, color=cols)
        for r_, v in zip(b, vals):
            ax.text(r_.get_x() + r_.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_ylabel("층당 추가 파라미터 (D² 단위)")
    fig = axes[0].figure
    fig.suptitle("밀집 층 대비 추가 파라미터: MoT(K=3)는 논문 식에서는 MoE-4x보다 많고, 실제 SwiGLU 규칙에서는 같음", fontsize=10.5)
    save(fig, "own_params.png")


def fig_scale():
    sizes = ["37M", "94M", "443M", "1.5B", "7B"]
    mot_i = [.260, .199, .271, .350, .348]
    mot_t = [.546, .530, .610, .662, .558]
    moe_i = [.496, .358, .490, .745, 1.012]
    moe_t = [.591, .531, .731, .713, .635]
    tpp = R["E_step_matching"]["chameleon_tokens_per_param"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = range(5)
    ax.plot(x, mot_i, "o-", color=RED, label="MoT 이미지")
    ax.plot(x, mot_t, "s-", color=BLUE, label="MoT 텍스트")
    ax.plot(x, moe_i, "o--", color=RED, alpha=.45, label="MoE-4x 이미지")
    ax.plot(x, moe_t, "s--", color=BLUE, alpha=.45, label="MoE-4x 텍스트")
    ax.axhline(1.0, color=GREY, lw=1)
    ax.text(4.05, 1.0, "밀집(s=1)", va="center", fontsize=8, color=GREY)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{s}\n토큰/파라미터 {tpp[s]:,}" for s in sizes], fontsize=8)
    ax.set_ylabel("밀집의 최종 손실에 닿는 스텝 비율 s (낮을수록 이득)")
    ax.set_title("Chameleon 훈련 손실 step-matching(그림 6의 범례에서 읽음): 이미지 s는 94M 이후 규모와 함께 커짐", fontsize=10)
    ax.legend(fontsize=8.5, ncol=2)
    ax.set_ylim(0, 1.1)
    save(fig, "own_scale.png")


def fig_wall():
    E = R["E_step_matching"]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    names = ["이미지 훈련", "텍스트 훈련", "이미지 검증", "텍스트 검증"]
    step = [.348, .558, .431, .553]
    wall = [.472, .756, .584, .749]
    import numpy as np
    xs = np.arange(4)
    ax.bar(xs - 0.2, step, 0.4, color=BLUE, label="FLOPs 비율(= 스텝 비율 s)")
    ax.bar(xs + 0.2, wall, 0.4, color=ORANGE, label="벽시계 비율(그림 19)")
    for i, (s, w) in enumerate(zip(step, wall)):
        ax.text(i - 0.2, s + 0.015, f"{s:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, w + 0.015, f"{w:.3f}", ha="center", fontsize=8.5)
        ax.text(i, 0.04, f"x{w / s:.3f}", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("밀집과 같은 손실에 닿는 비율 (7B Chameleon)")
    ax.set_title(f"벽시계 비율은 FLOPs 비율에 상수(MoT 1.355)를 곱한 값: 단계당 {E['mot_per_step_overhead_pct']}% 느림, MoE-4x는 {E['moe4x_per_step_overhead_pct']}%", fontsize=10)
    ax.legend(fontsize=9)
    save(fig, "own_wall.png")


def fig_fid():
    names = ["163M MoT", "760M MoT", "1.4B 밀집"]
    f11 = [26.920, 21.145, 24.688]
    f12 = [21.586, 15.749, 19.318]
    import numpy as np
    xs = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(xs - 0.2, f11, 0.4, color=ORANGE, label="그림 10-11 (§3.4.2가 인용)")
    ax.bar(xs + 0.2, f12, 0.4, color=BLUE, label="그림 12 (§3.4.3이 인용)")
    for i, (a, b) in enumerate(zip(f11, f12)):
        ax.text(i - 0.2, a + 0.3, f"{a:.2f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, b + 0.3, f"{b:.2f}", ha="center", fontsize=8.5)
        ax.text(i, 2, f"차 {a - b:.2f}", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs)
    ax.set_xticklabels(names)
    ax.set_ylabel("COCO-30k FID (낮을수록 좋음)")
    ax.set_title("같은 세 모델의 FID가 두 그림에서 약 5.4 어긋남(순서와 차이는 같음)", fontsize=10)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 31)
    save(fig, "own_fid.png")


def fig_headline():
    rows = [
        ("Chameleon 7B 텍스트 훈련 (그림 6t)", .558, RED),
        ("Chameleon 7B 훈련 전체 (그림 5b)", .455, BLUE),
        ("Chameleon 7B 이미지 훈련 (그림 5d)", .348, BLUE),
        ("+음성 7B PPL30K 검증 (그림 8f)", .372, RED),
        ("+음성 7B LL60K 검증 (그림 8d)", .313, BLUE),
        ("+음성 7B 음성 훈련 (그림 8b)", .229, BLUE),
        ("Transfusion 7B 이미지 검증 (그림 10e)", .374, RED),
        ("Transfusion 7B 이미지 훈련 (그림 10c)", .309, BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ys = list(range(len(rows)))[::-1]
    for y, (n, v, c) in zip(ys, rows):
        ax.barh(y, v, color=c)
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.axvline(1 / 3, color=GREY, ls=":", lw=1)
    ax.text(1 / 3 + 0.005, len(rows) - 0.45, "1/3", fontsize=8, color=GREY)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("밀집의 최종 손실에 닿는 FLOPs 비율 s (빨강: 같은 실험 안에서 가장 불리한 값, 파랑: 다른 값)")
    ax.set_title("헤드라인 55.8%와 37.2%는 같은 실험의 값 중 가장 불리한 쪽(빨강), 3분의 1은 두 값 사이", fontsize=10)
    save(fig, "own_headline.png")


if __name__ == "__main__":
    fig_params()
    fig_scale()
    fig_wall()
    fig_fid()
    fig_headline()
    print("saved", sorted(p.name for p in OUT.glob("own_*.png")))
