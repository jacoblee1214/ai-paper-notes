"""직접 그린 그래프 세 장(report/figures/own_*.png). nemotron_checks_results.json을 읽는다.

  own_gain.png     : 표 5의 과제별 이득(HQ - DCLM, Nemotron-CC - DCLM)과 문항 표본 오차 95% 구간
  own_epochs.png   : 1T 실험과 15T 실험에서 데이터셋을 몇 번 보게 되는지(산술)
  own_ensemble.png : 표 2의 max 앙상블 버킷 분포 대 독립 가정·완전 상관

실행: python3 analysis/plot_figs.py   (matplotlib)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
R = json.loads((ROOT / "analysis" / "nemotron_checks_results.json").read_text())

for name in ["Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#3a8f4f"


def gain():
    tasks = ["ARC-E", "ARC-C", "HS", "W", "RACE", "PIQA", "SIQA", "CSQA", "OBQA", "MMLU"]
    hq, nc = R["t5_HQ_vs_DCLM"]["tasks"], R["t5_NCC_vs_DCLM"]["tasks"]
    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=200)
    x = range(len(tasks))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [hq[t]["diff"] for t in tasks], w, yerr=[1.96 * hq[t]["se"] for t in tasks],
           color=BLUE, label="Nemotron-CC-HQ - DCLM", capsize=2, error_kw={"lw": 0.9})
    ax.bar([i + w / 2 for i in x], [nc[t]["diff"] for t in tasks], w, yerr=[1.96 * nc[t]["se"] for t in tasks],
           color=ORANGE, label="Nemotron-CC - DCLM", capsize=2, error_kw={"lw": 0.9})
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(tasks, fontsize=9)
    ax.set_ylabel("정확도 차이 (%p)")
    ax.set_title("표 5, 1T 토큰 8B: 과제별 이득과 문항 표본 오차 95% 구간", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "문항 수는 lm-evaluation-harness 기본 분할 가정, 비짝 정규 근사(시드 분산 제외)", fontsize=7.5, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "own_gain.png")
    plt.close(fig)


def epochs():
    e1 = R["epochs_1T_run"]
    r15 = R["run_15T"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=200, gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    labels = ["DCLM\n(고유 1.0T)", "FineWeb-Edu-2\n(고유 1.1T)", "Nemotron-CC-HQ\n(1.1T)", "Nemotron-CC\n(6.3T)"]
    vals = [e1["DCLM(1.0T unique)"], e1["FWE2(1.1T unique)"], e1["Nemotron-CC-HQ(1.1T)"], e1["Nemotron-CC(6.3T)"]]
    ax.bar(labels, vals, color=[ORANGE, BLUE, GREEN, GREEN])
    ax.axhline(1, color="#333", lw=0.8, ls="--")
    ax.set_ylim(0, 8)
    ax.set_title("1T 실험(CC 부분 730B): 모두 1에폭 미만", fontsize=10)
    ax.set_ylabel("데이터셋 1회 통과 대비 횟수")
    ax.tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    ax = axes[1]
    labels = ["DCLM만으로\n(고유 1.0T)", "FineWeb-Edu-2만으로\n(고유 1.1T)", "Nemotron-CC\n(6.3T, 평균)", "2단계\n(고품질 풀 2.09T)"]
    vals = [r15["epochs_if_DCLM_alone(1.0T unique)"], r15["epochs_if_FWE2_alone(1.1T unique)"], r15["avg_epochs_over_6.3T"], r15["phase2_epochs_over_that_pool"]]
    ax.bar(labels, vals, color=[ORANGE, BLUE, GREEN, GREEN])
    ax.axhline(4, color="#b03030", lw=0.9, ls="--")
    ax.text(3.45, 4.1, "4에폭(수확 체감 시작)", color="#b03030", fontsize=7.5, ha="right")
    ax.set_ylim(0, 8)
    ax.set_title("15T 실험: CC 7.17T를 채우는 데 필요한 횟수(산술)", fontsize=10)
    ax.tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "표 4, 12와 부록 E의 값으로 계산. 15T 쪽 DCLM, FineWeb-Edu-2 열은 가정(그 데이터만 썼다면)이고 논문은 실행하지 않았다", fontsize=7.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "own_epochs.png")
    plt.close(fig)


def ensemble():
    d = R["table2_ensemble_vs_independence"]
    keys = ["P(max=19)", "P(max>=18)", "P(max<=11)", "P(max<=6)"]
    labels = ["최상 버킷(19)", "버킷 18 이상", "버킷 11 이하", "버킷 6 이하"]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=200)
    x = range(len(keys))
    w = 0.26
    ax.bar([i - w for i in x], [d[k]["perfectly_correlated_pct"] for k in keys], w, color=GREY, label="분류기 셋이 같은 점수(완전 상관)")
    ax.bar(list(x), [d[k]["paper_token_pct"] for k in keys], w, color=BLUE, label="표 2(토큰 비율)")
    ax.bar([i + w for i in x], [d[k]["independent_pct"] for k in keys], w, color=ORANGE, label="셋이 독립")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("전체 대비 비율 (%)")
    ax.set_title("max 앙상블의 버킷 분포: 표 2는 독립과 완전 상관 사이", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "각 분류기가 20분위(5%씩)를 낸다고 가정한 산술. 표 2는 문서가 아니라 토큰 비율", fontsize=7.5, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "own_ensemble.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    gain()
    epochs()
    ensemble()
    print("wrote", FIG)
