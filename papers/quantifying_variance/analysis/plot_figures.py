"""직접 그린 그림 3장. 입력은 analysis/variance_checks_results.json. 출력은 report/figures/own_*.png"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_tables import T1

OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#7a7a7a", "#c0392b"
R = json.load(open(HERE / "variance_checks_results.json"))

# 1. 시드 표준편차 E 대 이항 표준오차(= 표의 분석적 CI / 1.96)
rows = sorted(R["t1_ci"], key=lambda r: r["E_over_se"])
fig, ax = plt.subplots(figsize=(7.6, 4.6))
names = [r["bench"] for r in rows]
vals = [r["E_over_se"] for r in rows]
ax.barh(names, vals, color=[RED if v > 1 else BLUE for v in vals])
ax.axvline(1, color="k", lw=1)
ax.axvline(1 / 1.96, color=GRAY, lw=1, ls="--")
ax.text(1 / 1.96 - 0.01, 12.6, "논문의 비교 기준(E 대 95% CI)", fontsize=7, color=GRAY, ha="right")
lo, hi = R["std_ci_factor_n10"]
ax.set_xlabel("시드 표준편차 E / 이항 표준오차 (분석적 95% CI 반폭 / 1.96)")
ax.set_title(f"시드 잡음이 문항 표본 오차보다 큰 벤치마크 (E 자체의 95% 구간 배율 x{lo:.2f}-{hi:.2f})", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_seed_vs_binomial.png", dpi=150); plt.close(fig)

# 2. 보고된 SNR 대 우연 수준을 뺀 SNR (정확도형 지표)
rows = [r for r in R["t2_snr"] if "snr_disc_chance_adj" in r]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
x = range(len(rows)); w = 0.4
ax.bar([i - w / 2 for i in x], [r["snr_disc_table"] for r in rows], w, color=GRAY, label="표 2 보고값 (평균/표준편차)")
ax.bar([i + w / 2 for i in x], [r["snr_disc_chance_adj"] for r in rows], w, color=BLUE, label="(평균 - 우연 수준)/표준편차")
ax.set_yscale("log"); ax.set_xticks(list(x)); ax.set_xticklabels([r["bench"] for r in rows], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("정확도형 지표의 SNR (로그)"); ax.legend(fontsize=8)
ax.set_title("MMLU의 SNR 52는 우연 수준(25%) 위의 신호로는 1.8", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_snr_chance.png", dpi=150); plt.close(fig)

# 3. 단조성: 연속 대 이산
fig, ax = plt.subplots(figsize=(5.4, 5.0))
for k, v in T1.items():
    if v[6] is None:
        continue
    bad = v[6] <= v[5]
    ax.scatter(v[5], v[6], color=RED if bad else BLUE, s=30)
    ax.annotate(k, (v[5], v[6]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.plot([0, 1], [0, 1], color=GRAY, lw=1)
ax.set_xlabel("mon_disc (표 1)"); ax.set_ylabel("mon_cont (표 1)")
ax.set_title("대각선 아래(빨강)는 '모든 벤치마크에서 cont > disc'의 반례", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_monotonicity.png", dpi=150); plt.close(fig)
print("ok")
