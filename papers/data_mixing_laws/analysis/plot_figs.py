"""mixing_law_checks_results.json, fig9_reads.json, repo/data(저자 손실 파일)로 우리 그래프를 그린다 (report/figures/own_*.png).
논문 그림은 쓰지 않는다(arXiv 라이선스 CC BY-NC-SA 4.0).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
"""
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "mixing_law_checks_results.json").read_text())
VW = json.loads((ROOT / "repo" / "pipeline" / "valid_weight.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_table1():
    t = R["S2 표 1"]["표 1 재계산 [학습 MAE, 평가 MAE]"]
    paper = R["S2 표 1"]["논문 표 1"]
    nb = R["S2 표 1"]["노트북 출력(mix_3_domains.ipynb, law_2)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, dom in zip(axes, ["Github", "Pile-CC", "Books3"]):
        names = ["M1", "M4 최소제곱", "M4 Huber", "곱 꼴"]
        keys = ["M1", "M4(최소제곱 전역 최적)", "M4(Huber 다중시작)", "곱 꼴(노트북 law_2, 10계수)"]
        tr = [t[dom][k][0] for k in keys]
        ev = [t[dom][k][1] for k in keys]
        x = np.arange(len(names))
        ax.bar(x - 0.2, tr, 0.4, color=BLUE, label="학습 24점(재계산)")
        ax.bar(x + 0.2, ev, 0.4, color=ORANGE, label="평가 8점(재계산)")
        ax.axhline(paper["M4"][dom][0], color=RED, ls="--", lw=1.2, label="논문 표 1 M4 학습")
        ax.axhline(paper["M4"][dom][1], color=GREEN, ls=":", lw=1.4, label="논문 표 1 M4 평가")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="y", which="minor", labelsize=6)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8, rotation=15)
        ax.set_title(dom)
        ax.set_ylabel("MAE (로그 눈금)" if dom == "Github" else "")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("표 1: 식 7(M4)을 최적화해도 보고된 오차에 못 미침. 노트북의 곱 꼴이 보고 수치와 같은 수준", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_table1.png", dpi=150)
    plt.close(fig)


def load_1b():
    d = collections.defaultdict(dict)
    for line in open(ROOT / "repo" / "data" / "RedPajama" / "1B.txt"):
        p, dm, loss = line.split()
        parts = p.strip("/").split("/")
        d[parts[-2]].setdefault(int(parts[-1]), {})[dm.split("/")[-1].split(".")[-2]] = float(loss)
    return d


def fig_curves():
    d = load_1b()
    cur = {}
    for run, v in d.items():
        if run.startswith("1B_RP_999") or run.startswith("1B_RP_997"):
            st = sorted(s for s in v if len(v[s]) == 22)
            cur["기본" if "999" in run else "최적"] = (np.array(st), np.array([sum(VW[k] * v[s][k] for k in VW) for s in st]))
    c = R["S4 RedPajama 파이프라인"]["(d) 0.73·1.48 재계산(1B 관측 곡선 거듭제곱 적합)"]["적합 시작 10k"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    S = np.linspace(10, 160, 300)
    for nm, col, (a, E) in (("기본", BLUE, c["기본 alpha,E"]), ("최적", RED, c["최적 alpha,E"])):
        st, y = cur[nm]
        xs = st / 1e3
        u = xs ** (-a)
        A = np.polyfit(u, y, 1)[0]
        ax.plot(xs, y, "o", color=col, label=f"{nm} 혼합(관측)")
        ax.plot(S, E + A * S ** (-a), "-" if nm == "기본" else "-", color=col, lw=1.2, alpha=0.8)
    Ld, Lo = cur["기본"][1][-1], cur["최적"][1][-1]
    ax.axhline(Ld, color=BLUE, ls=":", lw=0.8)
    ax.axhline(Lo, color=RED, ls=":", lw=0.8)
    ax.axvline(100, color=GREY, ls="--", lw=0.8)
    ax.annotate(f"최적이 기본 100k 손실에 닿는 지점 {c['최적이 기본 100k 손실에 닿는 스텝(k)']}k (논문 0.73배)",
                (c["최적이 기본 100k 손실에 닿는 스텝(k)"], Ld), (28, 2.93), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.annotate(f"기본이 최적 100k 손실에 닿는 지점 {c['기본이 최적 100k 손실에 닿는 스텝(k)']}k (논문 1.48배)",
                (c["기본이 최적 100k 손실에 닿는 스텝(k)"], Lo), (60, 2.82), arrowprops=dict(arrowstyle="->"), fontsize=8)
    ax.set_xlabel("스텝(천), 배치 1M 토큰")
    ax.set_ylabel("Pile 검증 손실(1B 모델)")
    ax.set_title("1B 관측 곡선에 E + B·S^-α를 적합(10k 이후 전 점). 0.73·1.48 재현", fontsize=9.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_curves_1b.png", dpi=150)
    plt.close(fig)


def fig_decomp():
    imp = R["S4 RedPajama 파이프라인"]["(e) 개선 분해(5개 거친 도메인, 관측)"]
    doms = ["academic", "symbolic", "dialogue", "prose", "internet"]
    w = [imp[k]["검증 가중치"] for k in doms]
    obs = [imp[k]["기본-최적(관측)"] for k in doms]
    pre = [imp[k]["예측된 기본-최적"] for k in doms]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    x = np.arange(len(doms))
    axes[0].bar(x - 0.2, pre, 0.4, color=GREY, label="예측(중첩 법칙)")
    axes[0].bar(x + 0.2, obs, 0.4, color=BLUE, label="관측(1B, 100k)")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{k}\n(가중 {wi:.2f})" for k, wi in zip(doms, w)], fontsize=8)
    axes[0].set_ylabel("기본 - 최적 손실(양수면 최적이 좋음)")
    axes[0].set_title("도메인별 개선: 예측 대 관측", fontsize=10)
    axes[0].legend(fontsize=8)
    contrib = [wi * o for wi, o in zip(w, obs)]
    axes[1].bar(x, contrib, color=[GREEN if v > 0 else RED for v in contrib])
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(doms, fontsize=8)
    axes[1].set_ylabel("가중 기여(검증 가중치 x 개선)")
    axes[1].set_title(f"합 = {sum(contrib):.4f} (전체 관측 개선 0.0346, 예측 0.0820)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_decomposition.png", dpi=150)
    plt.close(fig)


def fig_mlp_cost():
    m = R["S3 다섯 도메인(식 8)"]["공개 MLP(mix5mlp.pt)를 26개 혼합 전체에 평가한 절대 오차"]
    nb = R["S3 다섯 도메인(식 8)"]["노트북 출력(평가 6개로 보고)"]
    Ks = ["1", "3", "5", "10", "30"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    ax.plot(range(5), [m[k]["전체 26개 평균"] for k in Ks], "o-", color=BLUE, label="공개 가중치, 26개 전체 평균(재계산)")
    ax.plot(range(5), [nb[f"K={k}"] for k in Ks], "s--", color=ORANGE, label="노트북 출력(평가 6개)")
    ax.axhline(R["S3 다섯 도메인(식 8)"]["명시적 식 8(식 7 x5): 26점 전체로 적합"]["전체 평균"], color=GREY, ls=":", label="명시적 식 8, 26점 적합(재계산)")
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"K={k}\n({m[k]['계수 수']}계수)" for k in Ks], fontsize=8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(axis="y", which="minor", labelsize=7)
    ax.set_ylabel("평균 절대 오차")
    ax.set_title("암시적 도메인 수 K와 오차(70M, 30k, 혼합 26개, 학습 20개)", fontsize=9.5)
    ax.legend(fontsize=7.5)
    c = R["S5 비용"]
    labels = ["논문 F.3\n(1/5-1/50)", "매개변수 x 스텝", "상대 FLOPs", "A100 시간"]
    vals = [0.2, c["같은 기준, 혼합 선택용 70M 40개 포함"], c["같은 기준, 70M 40개 포함"], c["시간 기준 비율"]]
    ax2 = axes[1]
    ax2.bar(range(4), vals, color=[GREY, BLUE, BLUE, BLUE])
    ax2.axhline(0.48, color=GREEN, ls="--", lw=1.2, label="얻은 이득: 1B 한 번의 0.48배")
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.1, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", fontsize=8)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("법칙 적합용 소형 실행 비용 / 1B 100k 한 번")
    ax2.set_title("파이프라인 비용(적합 20개 + 선택 70M 40개)", fontsize=9.5)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_mlp_cost.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_table1()
    fig_curves()
    fig_decomp()
    fig_mlp_cost()
    print("figures ok")
