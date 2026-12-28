"""base_thinking_checks_results.json 으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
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
R = json.loads((HERE / "base_thinking_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"
GC = {"RL": RED, "SFT": BLUE, "MIX": GREEN}
ORDER = ["orz-0.5b", "orz-1.5b", "orz-7b", "orz-32b", "r1-math1.5b", "r1-llama8b", "r1-14b", "r1-32b", "qwq-32b"]
LAB = {"orz-0.5b": "ORZ-0.5B", "orz-1.5b": "ORZ-1.5B", "orz-7b": "ORZ-7B", "orz-32b": "ORZ-32B", "r1-math1.5b": "R1-Math-1.5B",
       "r1-llama8b": "R1-Llama-8B", "r1-14b": "R1-14B", "r1-32b": "R1-32B", "qwq-32b": "QwQ-32B"}


def fig_recovery():
    cells = R["cells"]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    off = {"GSM8K": -0.25, "MATH500": 0.0, "Hendrycks": 0.25}
    mk = {"GSM8K": "o", "MATH500": "s", "Hendrycks": "^"}
    for c in cells:
        x = ORDER.index(c["pair"]) + off[c["ds"]]
        lo, hi = c["rec_ci95_unpaired"]
        ax.errorbar(x, c["rec_file"], yerr=[[c["rec_file"] - lo], [hi - c["rec_file"]]], fmt=mk[c["ds"]], color=GC[c["group"]],
                    ms=5, lw=1, capsize=2)
    ax.axhline(0, color="k", lw=0.6); ax.axhline(100, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(9)); ax.set_xticklabels([LAB[k] for k in ORDER], rotation=20)
    ax.set_ylabel("회복률 Rec.% (막대: 95% 구간, 짝 무시)"); ax.set_ylim(-50, 160)
    for m, l in mk.items():
        ax.plot([], [], l, color=GREY, label=m)
    ax.legend(title="벤치마크(색: 빨강 RL, 파랑 SFT, 초록 혼합)", ncol=3, loc="upper right", fontsize=8)
    ax.set_title("표 1 회복률 27칸과 문항 표본 오차(GSM8K 1,319, MATH500 500, Hendrycks 1,000문항)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_recovery.png", dpi=170); plt.close(fig)


def fig_holdout():
    S = R["holdout_selection"]
    fig, ax = plt.subplots(figsize=(10.5, 3.9))
    for i, k in enumerate(ORDER):
        v = S[k]
        ax.scatter([i]*3, v["runs"], color=GC[v["group"]], s=28, alpha=0.7)
        ax.scatter([i], [v["selected"]], marker="*", s=130, color=GC[v["group"]], edgecolor="k", zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(9)); ax.set_xticklabels([LAB[k] for k in ORDER], rotation=20)
    ax.set_ylabel("보류 혼합 회복률 %"); ax.set_title("범주 벡터 세트 3개(시드)의 보류 혼합 회복률, 별이 선택된 세트", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_holdout_seeds.png", dpi=170); plt.close(fig)


def fig_ablation():
    A = R["ablations"]
    vars_ = [("full", "전체"), ("randcat", "무작위 범주"), ("randcat_excludetop3", "무작위 범주\n(상위 3개 제외)*"), ("randV", "무작위 벡터"),
             ("mlponly", "MLP 크기만"), ("randpos", "무작위 위치"), ("mincos", "최소 코사인 범주*")]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    w = 0.38
    for j, (cfg, col) in enumerate((("orz-1.5b", BLUE), ("orz-32b", RED))):
        ys = [A[f"{cfg}-{v}"]["avg_rec_pct_with_main_base"] if v != "full" else A[f"{cfg}-full"]["avg_rec_pct"] for v, _ in vars_]
        ax.bar(np.arange(len(vars_)) + (j - 0.5) * w, ys, w, color=col, label=cfg.upper().replace("ORZ-", "ORZ-"))
        for x, y in zip(np.arange(len(vars_)) + (j - 0.5) * w, ys):
            ax.text(x, y + (2 if y >= 0 else -2), f"{y:.0f}", ha="center", va="bottom" if y >= 0 else "top", fontsize=8)
    ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-48, 95)
    ax.set_xticks(range(len(vars_))); ax.set_xticklabels([l for _, l in vars_], fontsize=8.5)
    ax.set_ylabel("회복률 % (GSM8K·MATH500 평균)"); ax.legend(fontsize=8)
    ax.set_title("그림 4 소거 재계산(공개 결과 파일). *는 논문 그림 4에 없고 저장소에만 있는 소거", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_ablation.png", dpi=170); plt.close(fig)


def fig_scatter():
    P = R["pair_mean_rec"]
    T2 = {"r1-math1.5b": (15.8, 12.0, 12.1), "r1-llama8b": (17.6, 12.5, 13.4), "r1-14b": (15.0, 12.9, 13.5), "r1-32b": (23.3, 23.4, 23.7),
          "orz-0.5b": (7.1, 5.9, 5.3), "orz-1.5b": (8.8, 4.9, 5.0), "orz-7b": (6.9, 5.9, 6.0), "orz-32b": (11.5, 12.2, 12.2), "qwq-32b": (28.6, 22.7, 22.0)}
    grp = {k: ("RL" if k.startswith("orz") else "MIX" if k == "qwq-32b" else "SFT") for k in ORDER}
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for k in ORDER:
        x = np.mean(T2[k]); ax.scatter(x, P[k], color=GC[grp[k]], s=45)
        ax.annotate(LAB[k], (x, P[k]), textcoords="offset points", xytext={"r1-32b": (-8, 8), "qwq-32b": (-14, -12), "r1-llama8b": (4, -10), "r1-math1.5b": (-30, 6)}.get(k, (4, 3)), fontsize=7.5)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("조향된 토큰 비율 % (표 2 세 벤치마크 평균)"); ax.set_ylabel("회복률 % (표 1 세 벤치마크 평균)")
    ax.set_title(f"스피어만 {R['spearman_steered_frac_vs_pairmeanrec_9pairs']:.2f} (9쌍)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "own_steered_vs_rec.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_recovery(); fig_holdout(); fig_ablation(); fig_scatter()
    print("saved", sorted(p.name for p in OUT.glob("own_*.png")))
