"""sam3d_checks_results.json으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).
실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib; 먼저 sam3d_checks.py 실행)
그림 8, 10에서 읽은 값은 막대를 픽셀로 잰 것이다(read_fig8.py, read_fig10.py)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = json.loads((HERE / "sam3d_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_pref():
    f8 = C["fig8"]
    keys = list(f8)
    labels = [k.replace("scene/", "장면 ").replace("object/", "물체 ") for k in keys]
    share = [f8[k]["share_pct"] for k in keys]
    imp = [100 * f8[k]["model_implied_pairwise_p"] for k in keys]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    y = np.arange(len(keys))
    ax.barh(y + 0.19, share, height=0.36, color=BLUE, label="그림 8의 막대(토너먼트 승자 비율)")
    ax.barh(y - 0.19, imp, height=0.36, color=ORANGE, label="순차 토너먼트를 가정한 일대일 승률(우리 추정)")
    for i, (s, p) in enumerate(zip(share, imp)):
        ax.text(s + 0.5, i + 0.19, f"{s:.1f}", va="center", fontsize=8)
        ax.text(p + 0.5, i - 0.19, f"{p:.1f}", va="center", fontsize=8)
    ax.axvline(100 * 5 / 6, color=RED, lw=1, ls="--")
    ax.text(100 * 5 / 6 + 0.4, len(keys) - 0.45, "5:1", color=RED, fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlim(40, 104); ax.set_xlabel("퍼센트")
    ax.set_title("선호 평가: 그림에서 읽은 승자 비율과 일대일 승률 환산")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1); ax.grid(axis="x", color="#ddd", lw=0.6)
    fig.tight_layout(); fig.savefig(OUT / "own_pref_shares.png", dpi=150); plt.close(fig)


def fig_elo():
    a, b = C["fig10a"], C["fig10b"]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
    x = np.arange(7)
    axs[0].plot(x, a["elo"], "o-", color=BLUE)
    sl = a["slope_per_checkpoint"]
    ic = np.polyfit(x, a["elo"], 1)[1]
    axs[0].plot(x, sl * x + ic, "--", color=GREY, label=f"직선 적합 기울기 {sl:.0f}/체크포인트, R2 {a['R2']:.3f}")
    axs[0].set_xticks(x); axs[0].set_xticklabels(["Pre", "v1", "v2", "v3", "v4", "v5", "v6"])
    axs[0].set_title("(a) 체크포인트별 Elo (그림 10a에서 읽은 값)"); axs[0].legend(fontsize=7.5)
    axs[0].set_ylabel("Shape Elo"); axs[0].grid(color="#ddd", lw=0.6)
    xb = np.arange(6)
    cols = [BLUE] * 4 + ["#9bc9c3", BLUE]
    axs[1].bar(xb, b["elo"], color=cols)
    axs[1].set_ylim(1300, 1640)
    axs[1].axhline(b["retrieval_baseline_approx"], color=GREY, ls="--", lw=1)
    axs[1].set_xticks(xb); axs[1].set_xticklabels(["Pre", "Set1", "Set2", "Set3", "+2x pre", "Set4"], fontsize=8)
    inc = b["increments_Set1_to_Set4_excl_2xpre"]
    axs[1].set_title("(b) 정렬 데이터 늘리기: 증가분 %s" % " / ".join(f"+{v:.0f}" for v in inc), fontsize=9)
    axs[1].grid(axis="y", color="#ddd", lw=0.6)
    fig.tight_layout(); fig.savefig(OUT / "own_elo_scaling.png", dpi=150); plt.close(fig)


def fig_scale():
    A = C["annotation"]
    items = [("선호 쌍 (A.5, 전체)", 7e6), ("학습 가능 형상 (A.5)", 3.14e6), ("배치 표본 (A.5)", 1.23e6), ("본문의 주석 영상 수 (3.2.1, 거의 100만)", 1.0e6),
             ("물체 인스턴스 (A.1)", 8.5e5), ("SFT 메시 (표 5)", 6.0e5), ("SFT 컷오프 유지 (C.7)", 5.0e5), ("A.1 영상 수", 3.6e5), ("질감 학습 가능 (A.5)", 1.0e5), ("DPO 표본 (표 5)", 4.4e4)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    y = np.arange(len(items))
    ax.barh(y, [v for _, v in items], color=BLUE)
    ax.set_xscale("log")
    for i, (_, v) in enumerate(items):
        ax.text(v * 1.08, i, f"{v:,.0f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in items], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(2e4, 3e7)
    ax.set_title("논문 안에서 서로 다른 주석 규모 수치 (로그 축)")
    ax.grid(axis="x", color="#ddd", lw=0.6)
    fig.tight_layout(); fig.savefig(OUT / "own_scale_audit.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_pref(); fig_elo(); fig_scale()
    print("ok")
