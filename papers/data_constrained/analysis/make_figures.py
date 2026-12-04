"""우리가 그린 그래프. analysis/*_results.json, runs_182.csv를 읽는다. 논문 그림은 쓰지 않는다.
실행(저장소 루트): .venv/bin/python -I data_constrained/analysis/make_figures.py  -> report/figures/own_*.png
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import dc_law as dc  # noqa: E402
from refit_dc import huber  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for p in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(p):
        fm.fontManager.addfont(p); plt.rcParams["font.family"] = fm.FontProperties(fname=p).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
J = lambda n: json.loads((HERE / n).read_text())
rf, rb, dd, ds = J("refit_dc_results.json"), J("refit_dc_robust_results.json"), J("derivation_check_results.json"), J("downstream_recompute_results.json")
BLUE, ORANGE, RED, GREY = "#1f5fae", "#e67e22", "#c0392b", "#7f8c8d"

rows = list(csv.DictReader(open(HERE / "runs_182.csv")))
p = np.array([float(r["params"]) for r in rows]); t = np.array([float(r["total_tokens"]) for r in rows])
u = np.array([float(r["unique_tokens"]) for r in rows]); y = np.array([float(r["val_loss"]) for r in rows])

# 1) R*_D, R*_N 손실 지형
gd = np.geomspace(1, 1000, 80); gn = np.geomspace(0.05, 100, 80)
land = np.array([[huber(np.log(dc.loss(p, t, u, dc.COEF, rd_star=a, rn_star=b)) - np.log(y)).sum() for b in gn] for a in gd])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
im = ax[0].contourf(gn, gd, np.clip(land, land.min(), 0.0185), levels=np.linspace(land.min(), 0.0185, 14), cmap="Blues_r")
ax[0].contour(gn, gd, land, levels=[land.min() + 1e-4, land.min() + 5e-4, land.min() + 1e-3], colors="k", linewidths=0.6)
ax[0].plot(5.31, 15.39, "o", color=ORANGE, label="논문 (15.4, 5.3)")
ax[0].plot(rf["table1"]["eq14"]["RN"], rf["table1"]["eq14"]["RD"], "*", color=RED, ms=11, label="재적합 전역 최솟값 (95.5, 1.7)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("R*_N"); ax[0].set_ylabel("R*_D"); ax[0].legend(fontsize=7, loc="lower left")
ax[0].set_title("적합 손실 지형 (검은 선: 최솟값+1e-4, 5e-4, 1e-3)", fontsize=9)
plt.colorbar(im, ax=ax[0], label="Huber 합")
prof = rf["profile_RD"]
ax[1].semilogx([q["RD"] for q in prof], [q["fit_loss"] for q in prof], "-o", color=BLUE, ms=4)
ax[1].axvline(15.39, color=ORANGE, ls="--", lw=1); ax[1].text(16, 0.0172, "논문 15.4", color=ORANGE, fontsize=8)
ax[1].set_xlabel("R*_D를 고정 (R*_N은 다시 적합)"); ax[1].set_ylabel("적합 손실"); ax[1].set_title("프로파일: R*_D=6 이상에서 거의 평평", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "own_rstar_landscape.png", dpi=170); plt.close()

# 2) 부트스트랩 R*_D
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
bins = np.geomspace(1, 9000, 30)
for key, col, lab in (("run", BLUE, "실행 단위"), ("cluster_by_N_U", ORANGE, "(N, U) 묶음 단위"), ("run_plus_chinchilla_points", GREY, "실행 + 기준선 54점")):
    ax[0].hist(rf["bootstrap"][key]["samples_RD"], bins=bins, histtype="step", color=col, label=lab, lw=1.4)
ax[0].axvline(15.39, color=RED, ls="--", lw=1); ax[0].set_xscale("log"); ax[0].set_xlabel("R*_D (부트스트랩 300회, 상한 e^9=8103)"); ax[0].set_ylabel("빈도")
ax[0].legend(fontsize=7); ax[0].set_title("R*_D 부트스트랩 분포", fontsize=9)
fb = rb["free_baseline_fit"]
labels = ["실행 단위\n(계수 고정)", "(N,U) 묶음\n(계수 고정)", "계수 7모수\n자유"]
lo = [rf["bootstrap"]["run"]["RD"]["p2_5"], rf["bootstrap"]["cluster_by_N_U"]["RD"]["p2_5"], fb["bootstrap_RD_pct"][0]]
hi = [rf["bootstrap"]["run"]["RD"]["p97_5"], rf["bootstrap"]["cluster_by_N_U"]["RD"]["p97_5"], fb["bootstrap_RD_pct"][2]]
md = [rf["bootstrap"]["run"]["RD"]["p50"], rf["bootstrap"]["cluster_by_N_U"]["RD"]["p50"], fb["bootstrap_RD_pct"][1]]
for i in range(3):
    ax[1].plot([lo[i], hi[i]], [i, i], "-", color=BLUE, lw=3); ax[1].plot(md[i], i, "o", color="k")
ax[1].axvline(15.39, color=RED, ls="--", lw=1); ax[1].set_xscale("log"); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(labels, fontsize=8)
ax[1].set_xlabel("R*_D 95% 구간 (점: 중앙값)"); ax[1].set_title("구간이 한 자릿수 이상으로 넓음", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "own_rstar_bootstrap.png", dpi=170); plt.close()

# 3) 같은 N, D에서 고유 토큰만 줄였을 때의 손실 증가: 실측 대 법칙
inc = rb["loss_increase_vs_1epoch"]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=False)
for a, (k, v) in zip(ax, inc.items()):
    e = [r["epochs"] for r in v]
    a.plot(e, [r["measured"] for r in v], "ko-", label="실측")
    a.plot(e, [r["paper_RD15.4_RN5.3"] for r in v], "s--", color=ORANGE, label="논문 (15.4, 5.3)")
    a.plot(e, [r["fit_RD95.5_RN1.7"] for r in v], "^--", color=RED, label="재적합 (95.5, 1.7)")
    a.plot(e, [r["free_baseline_7param"] for r in v], "v--", color=BLUE, label="7모수 자유")
    a.set_xscale("log"); a.set_title(k + " (N, 총 토큰 고정)", fontsize=9); a.set_xlabel("에폭 = 총 토큰 / 고유 토큰")
ax[0].set_ylabel("1에폭 대비 손실 증가"); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "own_loss_increase.png", dpi=170); plt.close()

# 4) 하위 과제 평균: 에폭별 차이(±SE), 코드 비율, 필터링 z
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
for key, col, lab, off in (("C4 2.8B/55B", BLUE, "C4 2.8B", -0.06), ("C4 4.2B/84B", ORANGE, "C4 4.2B", 0.06)):
    cs = ds[key]["comparisons"]
    x = np.arange(len(cs)) + off
    ax[0].errorbar(x, [c["diff"] for c in cs], yerr=[c["se_diff"] for c in cs], fmt="o", color=col, label=lab, capsize=2)
ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xticks(range(7)); ax[0].set_xticklabels([str(c["epochs"]) for c in ds["C4 2.8B/55B"]["comparisons"]])
ax[0].set_xlabel("에폭"); ax[0].set_ylabel("19과제 평균의 1에폭 대비 차이 (±SE)"); ax[0].legend(fontsize=7); ax[0].set_title("반복: 4.2B는 표준오차가 커서 14에폭까지 구분 불가", fontsize=8)
cc = ds["table10_code_4p2B"]["comparisons"]
ax[1].plot([c["python_pct"] for c in cc], [c["z_if_SE"] for c in cc], "o-", color=BLUE, label="평균 (bAbI 포함)")
ax[1].plot([c["python_pct"] for c in cc], [c["z_no_babi_if_SE"] for c in cc], "s--", color=ORANGE, label="bAbI 제외")
ax[1].axhline(0, color="k", lw=0.6); ax[1].axhline(1.96, color=GREY, ls=":"); ax[1].axhline(-1.96, color=GREY, ls=":")
ax[1].set_xlabel("파이썬 비율 (%)"); ax[1].set_ylabel("0%와의 차이 z (표의 ±를 SE로 읽음)"); ax[1].legend(fontsize=7); ax[1].set_title("코드 보충 4.2B: bAbI 포함은 |z|<2, 제외는 90%에서만 2.3", fontsize=8)
fl = ds["filtering"]
ax[2].barh(range(len(fl)), [f["z_if_SE"] for f in fl], color=[BLUE if f["z_if_SE"] > 0 else RED for f in fl])
ax[2].set_yticks(range(len(fl))); ax[2].set_yticklabels([f["setting"].replace("퍼플렉시티", "PPL").replace("중복 제거", "dedup") for f in fl], fontsize=6)
ax[2].axvline(1.96, color=GREY, ls=":"); ax[2].axvline(-1.96, color=GREY, ls=":"); ax[2].axvline(0, color="k", lw=0.6)
ax[2].set_xlabel("z (단일 실행 대 5시드 평균)"); ax[2].set_title("필터링: 13개 비교 모두 |z|<2", fontsize=8); ax[2].invert_yaxis()
plt.tight_layout(); plt.savefig(OUT / "own_downstream.png", dpi=170); plt.close()

# 5) 유효 데이터 D'/D 곡선과 N 쪽 항을 고정한다고 가정한 상한
ep = np.geomspace(1, 100, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for rs, col in ((6, GREY), (15.39, ORANGE), (33.5, BLUE), (95.5, RED)):
    ax.plot(ep, dc.effective(1.0, ep - 1, rs) / ep, color=col, label=f"R*_D={rs}")
for (k, v), mk in zip(rb["empirical_effective_data"].items(), "osd"):
    ax.plot([r["epochs"] for r in v], [r["emp_Dprime_over_D"] for r in v], mk, color="k", ms=4, mfc="none", label=f"실측 역산(상한) {k}")
ax.set_xscale("log"); ax.set_xlabel("에폭"); ax.set_ylabel("D'/D"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6.5)
ax.set_title("유효 데이터 비율: 곡선은 식 13, 점은 N쪽 항이 변하지 않는다고 가정한 역산", fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "own_effective_data.png", dpi=170); plt.close()
print("ok", sorted(os.listdir(OUT)))
