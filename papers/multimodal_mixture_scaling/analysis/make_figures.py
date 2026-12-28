"""직접 그린 그래프 4개를 report/figures/에 쓴다. 입력은 analysis/*_results.json.

실행: 논문 폴더에서 python3 analysis/make_figures.py   (수 초)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
J = lambda n: json.load(open(os.path.join(HERE, n)))
main, prof, rob, ext, los, held = (J("mm_fit_main_results.json"), J("mm_fit_profile_results.json"), J("mm_robust_results.json"),
                                   J("mm_extrap_results.json"), J("mm_loso_results.json"), J("mm_heldout_results.json"))
fam = "DejaVu Sans"
for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        fam = name
        break
plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = {"blue": "#1f5fae", "red": "#b5402a", "gold": "#8c6d1f", "grey": "#55544f", "green": "#2f7d4f"}


def fig_paired():
    P = rob["paired"]
    names = list(P)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for i, nm in enumerate(names):
        d = P[nm]["rel_change_pct_by_scale"]
        ax.scatter(d, [i] * len(d), color=C["blue"], s=22, zorder=3)
        ax.plot([np.mean(d)] * 2, [i - 0.3, i + 0.3], color=C["red"], lw=2, zorder=4)
    ax.axvline(0, color=C["grey"], lw=0.8)
    ax.axvline(0.3, color=C["gold"], lw=0.8, ls="--")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("대상 모달리티 검증 손실의 상대 변화 (%), 점은 모델 6개 크기")
    ax.set_title("고정 대상 토큰에서 다른 데이터를 더한 짝 비교 (모든 점이 0보다 위)", fontsize=10)
    ax.text(0.32, len(names) - 0.4, "시드 변동 0.3%(논문 3.1절)", color=C["gold"], fontsize=7.5)
    fig.text(0.01, 0.005, "출처: 저자 공개 손실 CSV(CC BY 4.0)에서 계산. 붉은 막대는 6개 크기의 평균.", fontsize=7, color=C["grey"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIG, "own_paired.png"), dpi=170)
    plt.close(fig)


def fig_extrap():
    regs = ["R1", "R2", "R3", "R4"]
    xs = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    paper_full = [8.27, 6.91, 4.06, 2.46]
    paper_nt = [10.55, 7.94, 3.71, 2.22]
    ax.plot(xs, paper_full, "o--", color=C["grey"], label="논문 표 9, 전체 식")
    ax.plot(xs, paper_nt, "s--", color=C["gold"], label="논문 표 9, 전이 항 제거")
    for nm, col, lab in (("full", C["blue"], "우리 재적합, 전체 식"), ("no_transfer", C["red"], "우리 재적합, 전이 항 제거"),
                         ("chinchilla_only", C["green"], "우리 재적합, 모달리티별 Chinchilla만")):
        ax.plot(xs, [100 * ext[r][nm]["test"]["max_rel"] for r in regs], "o-", color=col, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(["R1\n(M1–2, 80점)", "R2\n(M1–3)", "R3\n(M1–4)", "R4\n(M1–5, 200점)"])
    ax.set_ylabel("M6(8.3B) 최대 상대 오차 (%)")
    ax.set_title("가장 큰 규모로의 외삽 오차: 전이 항이 낫게 하지 않습니다", fontsize=10)
    ax.legend(fontsize=7.6)
    ax.grid(alpha=0.25)
    fig.text(0.01, 0.005, "출처: 논문 표 9 수치와 공개 손실 CSV 재적합(우리 계산). 점 수는 런 수, 우리 점은 모달리티별 손실 기준.", fontsize=7, color=C["grey"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIG, "own_extrap.png"), dpi=170)
    plt.close(fig)


def fig_coef():
    keys = ["v_V->T", "v_T->V", "v_A->T", "v_A->V", "v_T->A", "v_V->A"]
    labs = ["V→T", "T→V", "A→T", "A→V", "T→A", "V→A"]
    paper = [-0.558, -0.583, 0.146, 0.130, -0.102, -0.795]
    loso_m = [-0.635, -0.651, 0.009, 0.104, -0.411, -0.798]
    loso_s = [0.245, 0.088, 0.366, 0.231, 0.327, 0.093]
    ours = [main["full"]["theta"][k] for k in keys]
    se = [main["se_gauss_newton"][k]["se"] for k in keys]
    tok = [rob["token_only_refit"]["theta"][k] for k in keys]
    y = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.errorbar(loso_m, y - 0.24, xerr=loso_s, fmt="s", color=C["gold"], capsize=3, label="논문 표 4, 크기 하나 뺀 평균 ± 표준편차")
    ax.scatter(paper, y - 0.08, marker="o", color=C["grey"], s=36, label="논문 표 4, 전체 적합")
    ax.errorbar(ours, y + 0.08, xerr=[1.96 * s for s in se], fmt="o", color=C["blue"], capsize=3, label="우리 재적합(합성 손실) ± 1.96 SE(근사)")
    ax.scatter(tok, y + 0.24, marker="D", color=C["red"], s=30, label="우리 재적합(토큰별 손실)")
    ax.axvline(0, color=C["grey"], lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel("전이 계수 v (원천→대상)")
    ax.set_title("같은 자료, 거의 같은 적합 오차에서 전이 계수의 부호가 바뀝니다", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(alpha=0.25)
    fig.text(0.01, 0.005, "출처: 논문 표 4와 공개 손실 CSV 재적합. SE는 가우스–뉴턴 근사(독립 잔차 가정).", fontsize=7, color=C["grey"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIG, "own_coef.png"), dpi=170)
    plt.close(fig)


def fig_heldout():
    labels = ["스크래치 12.6B\n텍스트", "비전", "오디오", "CPT 10/20/20\n텍스트", "비전", "오디오", "CPT 40/5/5\n텍스트", "비전", "오디오"]
    paper = held["paper_table10"]["rel_err_pct"]
    r = held["cpt_text_total"]["full"]["rows"]
    # 우리 행 순서: CPT(10/20/20), CPT(40/5/5), 스크래치 -> 논문 순서(스크래치, CPT1, CPT2)로 재배열
    ours = [100 * x[4] for x in r[6:9] + r[0:3] + r[3:6]]
    chin = [100 * x[4] for x in held["cpt_text_total"]["chinchilla_only"]["rows"][6:9] + held["cpt_text_total"]["chinchilla_only"]["rows"][0:3] + held["cpt_text_total"]["chinchilla_only"]["rows"][3:6]]
    x = np.arange(9)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    w = 0.27
    ax.bar(x - w, paper, w, color=C["grey"], label="논문 표 10")
    ax.bar(x, ours, w, color=C["blue"], label="우리 재적합(전체 식)")
    ax.bar(x + w, chin, w, color=C["green"], label="우리 재적합(Chinchilla만)")
    ax.axhline(0, color="black", lw=0.6)
    ax.axhspan(-1.1, 1.1, color=C["gold"], alpha=0.12)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("예측의 상대 오차 (%)")
    ax.set_title("남겨 둔 3런 9개 예측: 연한 띠는 ±1.1%", fontsize=10)
    ax.legend(fontsize=7.6)
    ax.grid(alpha=0.25, axis="y")
    fig.text(0.01, 0.005, "출처: 논문 표 10과 공개 손실 CSV 재적합(CPT 텍스트 토큰은 사전학습 100B 합산).", fontsize=7, color=C["grey"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIG, "own_heldout.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_paired(); fig_extrap(); fig_coef(); fig_heldout()
    print("wrote 4 figures to", os.path.normpath(FIG))
