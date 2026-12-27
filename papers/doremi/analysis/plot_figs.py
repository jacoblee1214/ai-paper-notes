"""doremi_checks_results.json, fig_reads.json 과 논문 표 값으로 우리 그래프 네 장을 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다(arXiv 비독점 배포 라이선스). 그림 3(a)는 래스터에서 읽은 값으로 직접 다시 그렸다.

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (numpy, matplotlib)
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
R = json.loads((HERE / "doremi_checks_results.json").read_text())
FR = json.loads((HERE / "fig_reads.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"

# 표 8 (논문 값)
DOM = ["Pile-CC", "PubMed Central", "Books3", "OpenWebText2", "ArXiv", "Github", "FreeLaw", "StackExchange",
       "USPTO Backgrounds", "PubMed Abstracts", "Gutenberg (PG-19)", "OpenSubtitles", "Wikipedia (en)",
       "DM Mathematics", "Ubuntu IRC", "BookCorpus2", "EuroParl", "HackerNews", "YoutubeSubtitles", "PhilPapers",
       "NIH ExPorter", "Enron Emails"]
BASE = [0.1121, 0.1071, 0.0676, 0.1247, 0.1052, 0.0427, 0.0386, 0.0929, 0.0420, 0.0845, 0.0199, 0.0124, 0.0919, 0.0198,
        0.0074, 0.0044, 0.0043, 0.0075, 0.0042, 0.0027, 0.0052, 0.0030]
D280 = [0.6057, 0.0046, 0.0224, 0.1019, 0.0036, 0.0179, 0.0043, 0.0153, 0.0036, 0.0113, 0.0072, 0.0047, 0.0699, 0.0018,
        0.0093, 0.0061, 0.0062, 0.0134, 0.0502, 0.0274, 0.0063, 0.0070]
D1B = [0.1199, 0.0149, 0.0739, 0.3289, 0.0384, 0.0129, 0.0148, 0.0452, 0.0260, 0.1461, 0.0250, 0.0017, 0.0962, 0.0004,
       0.0044, 0.0029, 0.0078, 0.0058, 0.0159, 0.0063, 0.0094, 0.0033]


def fig_weights():
    order = np.argsort(D280)
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    y = np.arange(22)
    h = 0.27
    ax.barh(y + h, [BASE[i] for i in order], h, color=GREY, label="기준선 (Pile 기본)")
    ax.barh(y, [D280[i] for i in order], h, color=BLUE, label="DoReMi 280M 프록시 (표 1)")
    ax.barh(y - h, [D1B[i] for i in order], h, color=ORANGE, label="DoReMi 1B 프록시 (표 8)")
    ax.set_yticks(y)
    ax.set_yticklabels([DOM[i] for i in order], fontsize=8)
    ax.set_xlabel("도메인 가중치")
    ax.set_title("프록시 크기에 따라 가중치가 크게 달라집니다 (표 1, 표 8 값)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_weights.png", dpi=170)
    plt.close(fig)


def fig_scatter():
    v3 = R["V3_perplexity_tables"]
    lw = np.log(np.array(D280) / np.array(BASE))
    dl = np.array([v3["delta_logppl_280_8B"][d] for d in DOM])
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.scatter(lw, dl, color=BLUE, s=28)
    for i, d in enumerate(DOM):
        if d in ("ArXiv", "PubMed Central", "Pile-CC", "YoutubeSubtitles", "Gutenberg (PG-19)", "DM Mathematics", "OpenWebText2"):
            ax.annotate(d, (lw[i], dl[i]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    sl, ic = v3["linreg"]["slope"], v3["linreg"]["intercept"]
    xs = np.linspace(lw.min(), lw.max(), 10)
    ax.plot(xs, ic + sl * xs, color=RED, lw=1.2, label=f"직선 적합: 기울기 {sl:.3f} (SE {v3['linreg']['se']:.3f}, p={v3['linreg']['p']:.2f})")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("ln(DoReMi 가중치 / 기준선 가중치)  (표 1)")
    ax.set_ylabel("8B 로그 퍼플렉시티 변화 (표 4, DoReMi 280M→8B 빼기 기준선)")
    ax.set_title("가중치를 29배 줄인 도메인도 비슷하게 좋아집니다", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_logppl_vs_weight.png", dpi=170)
    plt.close(fig)


def fig_3a():
    a = FR["fig3a"]
    st = np.array(a["steps"]) / 1000
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(st, a["baseline"], "o-", color=RED, ms=4, label="기준선 8B (그림 3a에서 읽은 값)")
    ax.plot(st, a["doremi"], "o-", color=BLUE, ms=4, label="DoReMi 280M→8B (그림 3a에서 읽은 값)")
    bf = a["baseline"][-1]
    ax.axhline(bf, color=GREY, ls="--", lw=0.9)
    cross = R["V7_figure_reads"]["fig3a"]["linear_interp_cross"] / 1000
    ax.axvline(cross, color=GREEN, ls=":", lw=1)
    ax.annotate(f"선형 보간 교차 약 {cross:.0f}k 스텝\n(논문 본문 75k, 2.6배)", (cross, bf), xytext=(cross + 8, bf - 5.5), fontsize=8,
                arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_xlabel("스텝 (천)")
    ax.set_ylabel("5개 과제 평균 정확확도 (%)".replace("정확확도", "정확도"))
    ax.set_title("기준선의 최종값에 도달하는 스텝 (10k 간격 격자)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "own_fig3a.png", dpi=170)
    plt.close(fig)


def fig_appd():
    E = R["V6_appendixD"]["expected_param_error_exact_binomial"]
    C = R["V6_appendixD"]["expected_log_ppl_exact"]
    ws, e3 = [], []
    for k, v in E.items():
        if k == "uniform":
            base = v[2]
        else:
            ws.append(float(k.split(",")[-1].rstrip("]")))
            e3.append(v[2])
    wl = {"w3=0": 0.0, "w3=1e-4": 1e-4, "w3=c/k=3.3e-4": 1e-3 / 3, "w3=1e-3": 1e-3, "w3=1e-2": 1e-2}
    xl = [max(wl[k], 1e-5) for k in wl]
    yl = [C[k]["excess_over_entropy"][2] for k in wl]
    base_l = C["uniform"]["excess_over_entropy"][2]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, x, y, b0, yl_ in ((axs[0], np.maximum(np.array(ws), 1e-5), e3, base, "기대 모수 오차 (보조정리 1)"),
                              (axs[1], xl, yl, base_l, "기대 로그 퍼플렉시티 초과분 (교차 엔트로피 - 엔트로피)")):
        ax.plot(x, y, "o-", color=RED, label="DoReMi가 준 도메인 3 가중치")
        ax.axhline(b0, color=BLUE, ls="--", label=f"균등 가중치 기준선 {b0:.4f}")
        ax.set_xscale("log")
        ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        ax.set_xticklabels(["0(표시 위치)", "1e-4", "1e-3", "1e-2", "1e-1"], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("도메인 3 가중치 w3")
        ax.set_ylabel(yl_, fontsize=8.5)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axs[0].set_title("모수 오차: w3가 1e-4만 돼도 기준선의 2배", fontsize=9.5)
    axs[1].set_title("로그 퍼플렉시티: w3가 약 5e-5를 넘으면 기준선보다 나쁨", fontsize=9.5)
    fig.suptitle("부록 D 예(n=500, n_z는 이항분포): 정확한 기댓값, 표본 추출 없음", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_appendixD.png", dpi=170)
    plt.close(fig)


fig_weights()
fig_scatter()
fig_3a()
fig_appd()
print("ok")
