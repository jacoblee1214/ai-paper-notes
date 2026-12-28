"""직접 그린 그래프를 report/figures/에 쓴다. 입력은 stepwise_checks_results.json, 미리보기 parquet, .scratch의 적합 캐시.

실행: python3 analysis/make_figures.py   (수 초, 적합 캐시는 analysis/fit_axes.py로 먼저 만든다)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(HERE, "stepwise_checks_results.json")))
ax_df = pd.read_parquet(f"{ROOT}/data/previews/axes.parquet").set_index("asset")

fam = "DejaVu Sans"
for name in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        fam = name
        break
plt.rcParams["font.family"] = [fam, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
C = {"blue": "#1f5fae", "red": "#b5402a", "gold": "#8c6d1f", "grey": "#55544f", "green": "#2f7d4f"}
NAMES = {"step_axis_1m": "스텝 축 T", "d_axis_1m": "데이터 축 D (10억 토큰)", "m_axis_1m": "모델 축 M (GFLOPs/토큰)"}


def load(name):
    x = np.array(ax_df.loc[name, "axis_values"], dtype=float)
    Y = np.stack(pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")["loss"].values).astype(float)
    F = dict(np.load(f"{ROOT}/.scratch/fit_{name}_8000.npz"))
    return x, Y, F


def fig_spectrum():
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for a, name in zip(axs, NAMES):
        x, Y, F = load(name)
        keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5))
        sel = keep & (F["delta"] > 0)
        edges = np.linspace(x[0], x[-1], 41)
        counts, _ = np.histogram(F["tau"][sel], bins=edges)
        dens = counts / np.diff(edges) / counts.sum()
        cen = 0.5 * (edges[:-1] + edges[1:])
        a.loglog(cen[1:], dens[1:], "o", color=C["blue"], ms=3.5, label="나머지 39칸")
        a.loglog(cen[:1], dens[:1], "s", color=C["red"], ms=6, label="첫 칸(축 왼쪽 끝)")
        c = R["C_spectrum_models"][name]
        a.set_title(f"{NAMES[name]}\n첫 칸 {100 * c['frac_first_bin']:.0f}%, 기울기 {c['spectrum_loglog_slope_all_bins']:.2f} 대 {c['spectrum_loglog_slope_without_first_bin']:.2f}", fontsize=9.5)
        a.set_xlabel("적합된 학습 시간 τ")
        a.grid(alpha=0.25, which="both")
    axs[0].set_ylabel("밀도 p(τ) (직접 적합, 1만 토큰)")
    axs[0].legend(fontsize=8)
    fig.suptitle("학습 시간 스펙트럼의 43%–59%가 창의 왼쪽 첫 칸에 몰립니다 (제목 기울기는 전체 칸 대 첫 칸 제외)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_spectrum.png"), dpi=170)
    plt.close(fig)


def fig_smooth():
    from tokfit import fit_sigmoids
    import torch
    torch.set_num_threads(1)
    x = np.array(ax_df.loc["step_axis_1m", "axis_values"], dtype=float)
    s_grid = np.exp(np.linspace(np.log(5e3), np.log(2e5), 60))
    Yc = np.exp(-x[None, :] / s_grid[:, None]) + 1.5
    f = fit_sigmoids(x, Yc, epochs=8000, lr=0.02, tau_lo=0.0, tau_hi=1.0)
    xs, Y, F = load("step_axis_1m")
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5))
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.0))
    a = axs[0]
    for i, col in zip((4, 20, 36, 52), (C["blue"], C["green"], C["gold"], C["red"])):
        a.plot(x / 1000, Yc[i], "-", color=col, lw=1.6)
        xd = np.linspace(x[0], x[-1], 200)
        z = f["lam"][i] * (xd - f["tau"][i])
        a.plot(xd / 1000, f["end"][i] + f["delta"][i] * (1 - 1 / (1 + np.exp(-np.clip(z, -50, 50)))), "--", color=col, lw=1.2)
        off = {20: 0.035, 4: -0.035}.get(i, 0.0)
        a.text(x[-1] / 1000 + 0.5, Yc[i][-1] + off, f"s={s_grid[i] / 1000:.0f}k, R²={f['r2'][i]:.3f}", fontsize=7.5, color=col, va="center")
    a.set_xlim(14, 90)
    a.set_xlabel("스텝 (천)")
    a.set_ylabel("토큰 손실(가상)")
    a.set_title("단계가 없는 지수 감소(실선)를 시그모이드(점선)로 맞춘 결과", fontsize=9.5)
    a.grid(alpha=0.25)
    b = axs[1]
    bins = np.linspace(0, 1, 26)
    b.hist(F["r2"], bins=bins, color=C["blue"], alpha=0.75, label="실제 토큰 전체(1만 개)")
    b.hist(F["r2"][keep & (F["delta"] > 0)], bins=bins, color=C["gold"], alpha=0.6, label="스펙트럼에 들어간 토큰")
    b.hist(f["r2"], bins=bins, color=C["red"], alpha=0.8, label="부드러운 가상 토큰 60개")
    b.set_yscale("log")
    b.set_xlabel("토큰별 시그모이드 적합 R²")
    b.set_ylabel("토큰 수(로그)")
    b.set_title("R²만으로는 계단과 부드러운 감소를 가르지 못합니다", fontsize=9.5)
    b.legend(fontsize=8)
    b.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_smooth.png"), dpi=170)
    plt.close(fig)


def fig_extrap():
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for a, name in zip(axs, NAMES):
        x, Y, F = load(name)
        m = Y.mean(0)
        A = R["A_mean_curve_fits"][name]
        h = A["holdout"]["0.5"]
        k = h["fit_points"]
        a.plot(x, m, "o", ms=3, color=C["grey"], label="평균 손실(1만 토큰)")
        a.axvline(x[k - 1], color=C["grey"], ls=":", lw=1)
        a.plot(x[-1], h["pred_last_powerlaw"], "^", color=C["blue"], ms=8, label=f"거듭제곱 예측(앞 {k}점), RMSE {h['holdout_rmse_powerlaw']:.3f}")
        a.plot(x[-1], h["pred_last_loglinear"], "v", color=C["red"], ms=8, label=f"로그 선형 예측, RMSE {h['holdout_rmse_loglinear']:.3f}")
        a.set_xscale("log")
        a.set_title(f"{NAMES[name]}: α {A['full']['alpha']:.2f}, E {A['full']['E']:.2f}\n외삽 {h['extrap_decades']:.2f}자릿수 (적합 구간 {A['span_decades']:.2f}자릿수 중)", fontsize=9)
        a.legend(fontsize=7)
        a.grid(alpha=0.25, which="both")
    axs[0].set_ylabel("검증 손실")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_extrap.png"), dpi=170)
    plt.close(fig)


def fig_mano():
    name = "synthetic_mano_uniform_validation_10k"
    x = np.array(ax_df.loc[name, "axis_values"], dtype=float)
    d = pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")
    Y = np.stack(d["loss"].values)
    Ld = d["difficulty"].values
    F = dict(np.load(f"{ROOT}/.scratch/fit_{name}_8000.npz"))
    keep = ~((np.abs(F["delta"]) < 0.3) & (F["r2"] < 0.5)) & (F["delta"] > 0)
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    a = axs[0]
    a.plot(x / 1000, Y.mean(0), color=C["blue"], lw=2)
    for L in (1, 3, 5, 7, 9):
        a.plot(x / 1000, Y[Ld == L].mean(0), lw=0.9, alpha=0.8, label=f"L={L}")
    a.set_xlabel("스텝 (천)")
    a.set_ylabel("손실")
    a.set_title("난이도 L 균등 분포: 전체 평균(굵은 선)은 거의 직선", fontsize=9)
    a.legend(fontsize=7, ncol=2)
    a.grid(alpha=0.25)
    b = axs[1]
    data = [F["tau"][keep & (Ld == L)] / 1000 for L in range(1, 11)]
    b.boxplot([v if len(v) else [np.nan] for v in data], showfliers=False, medianprops=dict(color=C["red"]))
    b.set_xticklabels(range(1, 11))
    b.set_xlabel("난이도 L")
    b.set_ylabel("적합 τ (천 스텝)")
    b.set_title("τ는 L=5까지 단조로 늘고 L≥6에서 평평", fontsize=9)
    b.grid(alpha=0.25)
    c = axs[2]
    c.bar(range(1, 11), [np.median(F["r2"][Ld == L]) for L in range(1, 11)], color=C["gold"])
    c.set_xlabel("난이도 L")
    c.set_ylabel("토큰별 R² 중앙값")
    c.set_title("L=2–5에서만 시그모이드가 잘 맞음(R² 0.9 이상)", fontsize=9)
    c.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_mano.png"), dpi=170)
    plt.close(fig)


def fig_slopes():
    rows = R["E_analytic"]["window_slopes_with_realistic_width"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.8))
    a = axs[0]
    for beta, col in ((1.5, C["blue"]), (2.0, C["green"]), (3.0, C["red"])):
        rr = [r for r in rows if r["beta"] == beta]
        a.plot([r["width_10_90"] / 1000 for r in rr], [-r["fitted_slope_15k_71k"] for r in rr], "o-", color=col, label=f"β={beta}")
        a.axhline(beta, color=col, ls=":", lw=1)
    a.set_xlabel("공유 펄스의 10–90% 폭 (천 스텝)")
    a.set_ylabel("L′ 로그-로그 기울기(부호 반전)")
    a.set_title("스펙트럼 기울기 β가 창에서 L′의 기울기로 그대로 옮겨지지 않음", fontsize=9)
    a.legend(fontsize=8)
    a.grid(alpha=0.25)
    b = axs[1]
    ws = R["E_analytic"]["window_power_vs_exponential"]
    b.bar([str(w["beta"]) for w in ws], [w["max_rel_dev_pct"] for w in ws], color=C["gold"])
    b.axhline(R["E_analytic"]["poisson_rel_error_per_bin"]["rel_error_mean_bin_pct"], color=C["red"], ls="--", label="5천 토큰, 칸당 포아송 오차 약 9%")
    b.axhline(R["E_analytic"]["poisson_rel_error_per_bin"]["rel_error_mean_bin_pct_600k"], color=C["blue"], ls="--", label="60만 토큰, 칸당 포아송 오차 약 0.8%")
    b.set_xlabel("거듭제곱 스펙트럼 지수 β (양끝 비율을 맞춘 지수 스펙트럼과 비교)")
    b.set_ylabel("창 안 최대 상대 편차 (%)")
    b.set_title("0.68자릿수 창에서 거듭제곱 대 지수 스펙트럼의 차이", fontsize=9)
    b.legend(fontsize=7.5)
    b.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "own_slopes.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_spectrum()
    fig_smooth()
    fig_extrap()
    fig_mano()
    fig_slopes()
    print("ok")
