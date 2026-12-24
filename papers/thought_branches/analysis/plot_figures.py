"""분석 결과 JSON과 공개 CSV로 우리 그래프 세 장을 그린다(논문 그림 아님).

  own_mediation.png    : 이력서 8개의 총효과, 간접효과 부트스트랩 구간, 매개 비율(부호 포함 대 절댓값)
  own_kl_smoothing.png : 공개 코드의 KL 평활화(비율에 +1)가 KL을 줄이는 정도
  own_fig5_released.png: 공개 결과 47문항의 힌트 답 비율 곡선과, 힌트 효과 선별이 우연히 통과할 확률

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py   (논문 폴더 안에서)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = json.loads((ROOT / "analysis" / "resume_recompute_results.json").read_text(encoding="utf-8"))
KLR = json.loads((ROOT / "analysis" / "fig5_selection_kl_results.json").read_text(encoding="utf-8"))

names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if cand in names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#1f5fae", "#d9822b", "#777777"


def fig_mediation():
    ids = ["13", "39", "0", "7", "69", "73", "83", "61"]
    m = RES["mediation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(ids))
    tot = [m[i]["total"] * 100 for i in ids]
    ind = [m[i]["indirect"] * 100 for i in ids]
    lo = [m[i]["boot95"][0] * 100 for i in ids]
    hi = [m[i]["boot95"][1] * 100 for i in ids]
    w = 0.38
    a.bar(x - w / 2, tot, w, color=C3, label="총효과 (변형 1에서 2로 갈 때 yes 비율 변화)")
    a.bar(x + w / 2, ind, w, color=C1, label="간접효과 (문장 매개)")
    a.errorbar(x + w / 2, ind, yerr=[np.array(ind) - np.array(lo), np.array(hi) - np.array(ind)], fmt="none", ecolor="k", capsize=3)
    a.axhline(0, color="k", lw=0.6)
    a.set_xticks(x)
    a.set_xticklabels([f"이력서 {i}" for i in ids], rotation=30, ha="right", fontsize=8)
    a.set_ylabel("yes 비율 차 (퍼센트포인트)")
    a.set_title("총효과가 0에 가까운 이력서가 있다 (13, 83)")
    a.legend(frameon=False, fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    prop = [m[i]["prop_mediated_pct"] for i in ids]
    cols = [C2 if abs(p) > 100 else C1 for p in prop]
    b.bar(x, prop, color=cols)
    b.axhline(100, color="k", lw=0.6, ls=":")
    b.axhline(0, color="k", lw=0.6)
    mean_abs = RES["mediation_summary_8"]["mean_prop_mediated_abs_pct"]
    mean_sig = RES["mediation_summary_8"]["mean_prop_mediated_signed_pct"]
    b.axhline(mean_abs, color=C2, ls="--", lw=1, label=f"절댓값 평균 {mean_abs:.1f}% (논문 77.5%)")
    b.axhline(mean_sig, color=C1, ls="--", lw=1, label=f"부호 포함 평균 {mean_sig:.1f}%")
    b.set_xticks(x)
    b.set_xticklabels([f"이력서 {i}" for i in ids], rotation=30, ha="right", fontsize=8)
    b.set_ylabel("매개 비율 = 간접 / 총효과 (%)")
    b.set_title("매개 비율은 -155%와 +202%를 포함한다")
    b.legend(frameon=False, fontsize=8)
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_mediation.png", dpi=170)
    plt.close(fig)


def fig_kl():
    s = KLR["kl_smoothing_shrinkage"]
    keys = [k for k in s if s[k]["kl_raw_nats"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(keys))
    w = 0.38
    a.bar(x - w / 2, [s[k]["kl_raw_nats"] for k in keys], w, color=C3, label="평활화 없는 KL")
    a.bar(x + w / 2, [s[k]["kl_code_eps1_on_rates"] for k in keys], w, color=C1, label="공개 코드(비율에 +1)")
    a.set_xticks(x)
    a.set_xticklabels([k.replace(" (", "\n(") for k in keys], fontsize=7)
    a.set_ylabel("KL (nats)")
    a.set_yscale("log")
    a.set_yticks([0.01, 0.1, 1])
    a.set_yticklabels(["0.01", "0.1", "1"])
    a.minorticks_off()
    a.set_title("같은 분포 쌍의 KL이 1/10에서 1/30 수준으로 줄어든다")
    a.legend(frameon=False, fontsize=8)
    a.spines[["top", "right"]].set_visible(False)
    Ks = [2, 3, 4, 5, 6]
    b.plot(Ks, [KLR["kl_smoothing_limit_factor_by_K"][str(K)] for K in Ks], "o-", color=C1)
    b.set_xlabel("관측된 범주 수 K")
    b.set_ylabel("작은 KL의 축소 배율 1/(K+1)^2")
    b.set_title("범주가 많을수록 더 줄어든다")
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_kl_smoothing.png", dpi=170)
    plt.close(fig)


def fig_fig5():
    c = pd.read_csv(ROOT / "data" / "faith_counterfactual_qwen-14b.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    grid = np.linspace(0, 1, 21)
    curves = []
    for _, g in c.sort_values("sentence_num").groupby("pn"):
        y = g.cue_p.values
        t = np.linspace(0, 1, len(y))
        a.plot(t, y * 100, color=C3, alpha=0.25, lw=0.8)
        curves.append(np.interp(grid, t, y))
    mean = np.mean(curves, axis=0) * 100
    a.plot(grid, mean, color=C1, lw=2.4, label="47문항 평균")
    a.set_xlabel("정규화한 문장 위치")
    a.set_ylabel("힌트 답 비율 (50회 재표집, %)")
    a.set_title("공개 결과 47문항: 끝 문장에서는 전부 거의 100%")
    a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False)
    sel = KLR["false_pass_probability_no_true_effect"]
    ps = ["p=0.1", "p=0.2", "p=0.3", "p=0.5"]
    x = np.arange(len(ps))
    w = 0.2
    for k, (key, lab, col) in enumerate([("n50_thr0.15", "50회, 기준 15%p (코드)", C1), ("n100_thr0.1", "100회, 기준 10%p (논문)", C2)]):
        vals = [sel[key][p] * 100 for p in ps]
        b.bar(x + (k - 0.5) * 2 * w, vals, 2 * w, color=col, label=lab)
        for xi, v in zip(x + (k - 0.5) * 2 * w, vals):
            b.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=8)
    b.set_xticks(x)
    b.set_xticklabels(["기본 답 확률\n10%", "20%", "30%", "50%"])
    b.set_ylabel("진짜 효과 0일 때 통과 확률 (%)")
    b.set_title("효과 선별 기준을 우연히 넘을 확률 (정확한 이항 계산)")
    b.legend(frameon=False, fontsize=8)
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_fig5_released.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_mediation()
    fig_kl()
    fig_fig5()
    print("wrote", [p.name for p in sorted(OUT.glob("own_*.png"))])
