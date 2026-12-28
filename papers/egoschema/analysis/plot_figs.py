"""egoschema_check_results.json 으로 우리 그래프를 그린다 (report/figures/own_*.png).
실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
논문 그림은 쓰지 않는다. 모든 값은 공개 메타데이터 재계산 결과이고 논문 표 전사 값이다."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "egoschema_check_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_bias():
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    ap = R["answer_position"]
    ax[0].bar(range(5), ap["counts"], color=BLUE)
    ax[0].axhline(100, color=RED, ls="--", lw=1)
    ax[0].set_xticks(range(5), [f"보기 {i}" for i in range(5)])
    ax[0].set_ylim(60, 130)
    ax[0].set_title(f"정답 위치 (공개 500문항)\nχ²(4)={ap['chi2_df4']:.2f}, p={ap['chi2_p']:.2f}: 치우침 없음")
    ax[0].set_ylabel("문항 수 (균등이면 100)")
    rk = R["option_surface_baselines"]["correct_len_rank_counts_(1=longest)"]
    ax[1].bar(range(5), rk, color=[GREY, GREY, GREY, ORANGE, GREY])
    ax[1].axhline(100, color=RED, ls="--", lw=1)
    ax[1].set_xticks(range(5), ["가장 김", "2번째", "3번째", "4번째\n(2번째로 짧음)", "가장 짧음"], fontsize=8)
    ax[1].set_title(f"정답 보기의 글자 수 순위\nχ²(4)={R['option_surface_baselines']['rank_chi2_df4']:.0f}: 균등과 크게 다름")
    for i, v in enumerate(rk):
        ax[1].text(i, v + 4, str(v), ha="center", fontsize=9)
    labels = ["무작위", "가장 긴 보기\n고르기", "2번째로 짧은 보기\n(글자 수, 교차검증)", "논문 최고 모델\n(InternVideo 32%)", "사람(제약 없음)\n75.1%"]
    vals = [20, R["option_surface_baselines"]["heuristics"]["longest_by_chars"]["acc"] * 100,
            R["length_rank_rule"]["chars"]["cv_2fold_by_source_video"]["heldout_acc"] * 100, 32.0, 75.1]
    cis = [None, [x * 100 for x in R["option_surface_baselines"]["heuristics"]["longest_by_chars"]["wilson95"]],
           [x * 100 for x in R["length_rank_rule"]["chars"]["cv_2fold_by_source_video"]["heldout_wilson95"]],
           None, None]
    cols = [GREY, GREY, ORANGE, BLUE, GREEN]
    ax[2].barh(range(5), vals, color=cols)
    for i, (v, c) in enumerate(zip(vals, cis)):
        if c:
            ax[2].plot(c, [i, i], color="k", lw=1.5)
        ax[2].text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=9)
    ax[2].set_yticks(range(5), labels, fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlim(0, 90)
    ax[2].set_title("영상 없이 보기 글자 수만 쓰는 규칙(공개 500문항)\n선은 Wilson 95% 구간")
    ax[2].set_xlabel("정확도 (%)")
    fig.tight_layout()
    fig.savefig(OUT / "own_bias.png", dpi=150)
    plt.close(fig)


def fig_power():
    t6 = R["table6_vs_chance"]
    keys = list(t6)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for i, k in enumerate(keys):
        for n, off, col in (("5031", -0.15, BLUE), ("500", 0.15, ORANGE)):
            lo, hi = t6[k][n]["wilson95_pct"]
            mid = (lo + hi) / 2
            ax[0].plot([lo, hi], [i + off, i + off], color=col, lw=2)
            ax[0].plot([mid], [i + off], "o", color=col, ms=3)
    ax[0].axvline(20, color=RED, ls="--", lw=1)
    ax[0].set_yticks(range(len(keys)), keys, fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("정확도 (%), 논문 표 6의 값을 중심으로 한 Wilson 95% 구간")
    ax[0].set_title("표 6: 전체 5,031문항(파랑) 대 공개 500문항(주황). 빨간선은 우연 20%")
    p = R["power"]
    names = ["Wilson 반폭\n(p=0.5)", "독립 두 모델\n차이 검출", "짝 자료\n(불일치 20%)", "짝 자료\n(불일치 40%)"]
    v5031 = [p["5031"]["wilson_half_width_p0.5"], p["5031"]["mde_unpaired_80power"], p["5031"]["mde_paired_disc_0.2"], p["5031"]["mde_paired_disc_0.4"]]
    v500 = [p["500"]["wilson_half_width_p0.5"], p["500"]["mde_unpaired_80power"], p["500"]["mde_paired_disc_0.2"], p["500"]["mde_paired_disc_0.4"]]
    x = range(4)
    ax[1].bar([i - 0.2 for i in x], [100 * v for v in v5031], 0.4, color=BLUE, label="5,031문항")
    ax[1].bar([i + 0.2 for i in x], [100 * v for v in v500], 0.4, color=ORANGE, label="500문항")
    ax[1].set_xticks(list(x), names, fontsize=8)
    ax[1].set_ylabel("%p")
    ax[1].set_title("구분 가능한 최소 차이 (양측 5%, 검정력 80%)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "own_power.png", dpi=150)
    plt.close(fig)


def fig_funnel():
    s = R["survival_binomial"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ks = ["1", "2", "3"]
    ax[0].bar([i - 0.2 for i in range(3)], [100 * s["obs_share"][k] for k in ks], 0.4, color=BLUE, label="관측(3,964클립)")
    ax[0].bar([i + 0.2 for i in range(3)], [100 * s["pred_share"][k] for k in ks], 0.4, color=GREY, label=f"독립 채택 p={s['fitted_p_per_generated_question']:.3f}")
    ax[0].set_xticks(range(3), ["클립당 1문항", "2문항", "3문항"])
    ax[0].set_ylabel("클립 비율 (%)")
    ax[0].set_title(f"한 클립에서 살아남은 문항 수\nχ²(1)={s['chi2_df1_(3 cells, 1 fitted p)']:.1f}, p={s['chi2_p']:.0e}")
    ax[0].legend()
    sr = R["subset_representativeness"]["order_stat_ks"]
    xs = range(5)
    ax[1].plot(xs, [r["mean_sub"] for r in sr], "o-", color=ORANGE, label="정답 공개 500문항")
    ax[1].plot(xs, [r["mean_hidden"] for r in sr], "o-", color=BLUE, label="비공개 4,531문항")
    ax[1].set_xticks(list(xs), ["가장 짧은 보기", "2번째", "3번째", "4번째", "가장 긴 보기"], fontsize=8)
    ax[1].set_ylabel("보기 글자 수 평균")
    ax[1].set_title("보기 길이 순서통계량: 두 집단이 다름 (KS p < 1e-9)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "own_structure.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_bias()
    fig_power()
    fig_funnel()
    print("wrote", [p.name for p in OUT.glob("own_*.png")])
