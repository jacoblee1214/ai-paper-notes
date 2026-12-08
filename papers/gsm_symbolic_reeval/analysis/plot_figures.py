"""그래프 네 장(우리가 그림, 논문 그림은 쓰지 않음). 입력: recompute_results.json, dataset_audit_results.json
실행: 논문 폴더에서  python3 -I analysis/plot_figures.py  -> report/figures/own_*.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
rc = json.load(open(os.path.join(HERE, "recompute_results.json")))
da = json.load(open(os.path.join(HERE, "dataset_audit_results.json")))
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"

# 1. 재평가 20개 모델: 하락 폭과 95% 구간(세트 SD), 검출 가능 최소 효과
pm = rc["B_z_vs_glmm"]["per_model"]
sdv = {r["model"]: r["observed_set_sd_pp"] for r in rc["B_glmm_implied_sd"]["per_model"]}
order = sorted(pm, key=lambda r: r["delta"])
fig, ax = plt.subplots(figsize=(7.6, 6.2))
for i, r in enumerate(order):
    se = sdv[r["model"]]
    col = RED if r["p_glmm"] < 0.05 else GREY
    ax.errorbar(r["delta"], i, xerr=1.96 * se, fmt="o", color=col, ms=4, lw=1.2, capsize=2)
ax.axvline(0, color="#222", lw=1)
mde = rc["B_power"]["mde80_pp_alpha05"]; mean = rc["B_pooled"]["mean_delta_pp"]
ax.axvline(mean, color=BLUE, ls="--", lw=1.2); ax.text(mean + 0.3, 0.2, f"평균 하락 {mean:.1f} pp", color=BLUE, fontsize=8)
ax.axvline(mde, color=ORG, ls=":", lw=1.5); ax.text(mde + 0.3, 3.5, f"검정력 80% 최소 효과\n{mde:.1f} pp", color=ORG, fontsize=8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([r["model"] for r in order], fontsize=8)
ax.set_xlabel("기준 100문항 대비 변형 5,000문항 정확도 하락 (pp, 재평가 논문 Table 2·4)")
ax.set_title("모델별 하락은 대부분 한 문항 세트의 잡음 폭(±6 pp)과 같은 크기\n빨강 = GLMM p<0.05 (8개), 회색 = 비유의 (12개)", fontsize=10)
ax.grid(alpha=0.25, axis="x"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_forest_reeval.png"), dpi=170); plt.close(fig)

# 2. GLMM이 함의하는 세트 SD 대 관측 SD
g = rc["B_glmm_implied_sd"]["per_model"]
fig, ax = plt.subplots(figsize=(5.4, 4.8))
x = [r["implied_set_sd_pp"] for r in g]; y = [r["observed_set_sd_pp"] for r in g]; b = [r["binom_sd_pp"] for r in g]
ax.plot([1.5, 5.2], [1.5, 5.2], color="#222", lw=1)
ax.scatter(b, y, color=GREY, s=22, label="이항 기대치 √(p(1-p)/100)")
ax.scatter(x, y, color=BLUE, s=26, label="GLMM 함의 SD (Table 3의 σ²)")
ax.set_xlabel("예측 SD (pp)"); ax.set_ylabel("50개 세트 정확도의 관측 SD (pp, Table 4)")
ax.set_title(f"템플릿 효과 σ²가 SD를 거의 정확히 설명 (관측/함의 중앙값 {rc['B_glmm_implied_sd']['median_ratio_obs_over_implied']:.2f})", fontsize=9)
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25); fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_implied_sd.png"), dpi=170); plt.close(fig)

# 3. 원 논문 25개 모델: 하락 z (SD로 나눈 값), 짝 복사 의심 행 표시
pmo = rc["A_original_table1"]["per_model"]
dup = {"Gemma2b", "Gemma2b-it", "Gemma-7b", "Gemma-7b-it", "Gemma2-2b", "Gemma2-2b-it", "Gemma2-9b", "Gemma2-9b-it", "Llama3-8b", "Llama3-8b-inst"}
fig, ax = plt.subplots(figsize=(7.6, 6.2))
o2 = sorted(pmo, key=lambda r: r["z"])
for i, r in enumerate(o2):
    ax.barh(i, r["z"], color=(ORG if r["model"] in dup else BLUE))
ax.axvline(1.96, color="#222", ls="--", lw=1); ax.axvline(0, color="#222", lw=1)
ax.set_yticks(range(len(o2))); ax.set_yticklabels([r["model"] for r in o2], fontsize=8)
ax.set_xlabel("z = (GSM8K 100문항 정확도 - Symbolic 평균) / Symbolic SD  (원 논문 Table 1)")
ax.set_title("원 논문 Table 1을 z로 다시 보면: 파랑 = 정상 행, 주황 = 짝과 Symbolic 값이 같은 행(복사 의심)\n점선 = 1.96", fontsize=9)
ax.grid(alpha=0.25, axis="x"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_original_z.png"), dpi=170); plt.close(fig)

# 4. 숫자 이동: 템플릿별 γ 이동과 기준 γ의 변형 내 백분위
pt = da["per_template"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
a1.hist(pt["delta_gamma"], bins=24, color=BLUE, alpha=0.85)
a1.axvline(0, color="#222", lw=1); a1.axvline(da["gamma_shift"]["mean_shift"], color=RED, ls="--", lw=1.3)
a1.set_xlabel("템플릿별 γ 이동 (변형 평균 - 원문항)"); a1.set_ylabel("템플릿 수 (100)")
a1.set_title(f"88개 템플릿에서 변형의 숫자 부하가 큼 (평균 +{da['gamma_shift']['mean_shift']:.2f}, 구간 {da['gamma_shift']['shift_ci95_cluster_boot'][0]:.2f}~{da['gamma_shift']['shift_ci95_cluster_boot'][1]:.2f})", fontsize=8.5)
a2.hist(pt["base_percentile"], bins=10, range=(0, 1), color=ORG, alpha=0.85)
a2.axhline(10, color="#222", ls="--", lw=1)
a2.set_xlabel("원문항 γ의 변형 50개 내 백분위"); a2.set_title(f"귀무(교환 가능)면 균등. 평균 {da['gamma_shift']['mean_base_percentile_in_variants']:.2f} (균등이면 0.50)", fontsize=8.5)
for a in (a1, a2): a.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_gamma_shift.png"), dpi=170); plt.close(fig)
print("figures written")
