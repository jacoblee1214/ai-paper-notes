"""직접 그린 그림 3장. 입력은 analysis/helm_checks_results.json. 출력은 report/figures/own_*.png"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#7a7a7a", "#c0392b"
R = json.load(open(HERE / "helm_checks_results.json"))

# 1. 정확도 순위와 시나리오 부트스트랩 95% 구간
rows = R["ranking_bootstrap"]["rows"]
fig, ax = plt.subplots(figsize=(7.6, 7.2))
for i, r in enumerate(rows):
    lo, hi = r["rank_ci95"]
    ax.plot([lo, hi], [i, i], color=BLUE, lw=3, alpha=0.55, solid_capstyle="butt")
    ax.plot(r["point_rank"], i, "o", color=RED, ms=4)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["model"] for r in rows], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("정확도 평균 승률 순위 (점: 점추정, 막대: 16개 시나리오 부트스트랩 95% 구간)")
ax.set_title(f"28개 모델 중 이웃 순위를 95%로 가르는 쌍은 {R['ranking_bootstrap']['n_adjacent_distinguishable_95']}/{R['ranking_bootstrap']['n_adjacent_pairs']}쌍", fontsize=9)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "own_rank_ci.png", dpi=150); plt.close(fig)

# 2. 정확도와 다른 지표의 상관(시나리오 평균과 모델 부트스트랩 구간, 시나리오별 점)
labels = {"calibration_error": "보정 오차(ECE-10)", "robustness": "로버스트니스", "fairness": "공정성",
          "bias_gender_repr": "편향(성별 표현)", "toxicity": "독성 비율", "denoised_time": "추론 시간(denoised)"}
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for i, (k, name) in enumerate(labels.items()):
    c = R["correlations"][f"accuracy|{k}"]
    for v in c["per_scenario"].values():
        if v is not None:
            ax.plot(v, i, ".", color=GRAY, alpha=0.5, ms=5)
    lo, hi = c["boot95_over_models"]
    ax.plot([lo, hi], [i, i], color=BLUE, lw=3, alpha=0.7)
    ax.plot(c["mean_pearson"], i, "o", color=RED, ms=6)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(list(labels.values()))
ax.invert_yaxis()
ax.set_xlim(-1, 1)
ax.set_xlabel("정확도와의 Pearson 상관 (빨간 점: 시나리오 평균, 파란 막대: 모델 부트스트랩 95%, 회색: 시나리오별)")
ax.set_title("로버스트니스·공정성은 정확도를 변형 입력에서 잰 값이라 상관이 높고, 나머지는 약하거나 시나리오마다 부호가 갈린다", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_corr.png", dpi=150); plt.close(fig)

# 3. 모델별 시드 범위 중앙값(Figure 31 시나리오 9개) 대 논문 기준 0.03
sr = R["seed_range"]["median_range_by_model"]
items = sorted(sr.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(7.6, 6.2))
ax.barh([k for k, _ in items], [v for _, v in items], color=[RED if v >= 0.03 else BLUE for _, v in items])
ax.axvline(0.03, color="k", lw=1, ls="--")
ax.tick_params(axis="y", labelsize=7)
ax.set_xlabel("문맥 예시 3종(시드) 사이 정확도 범위의 시나리오 중앙값 (공개 집계표)")
ax.set_title(f"범위 중앙값 < 0.03인 모델은 {R['seed_range']['n_models_median_range_lt_0.03']}/28 (논문은 24/28이라고 보고)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_seed_range.png", dpi=150); plt.close(fig)
print("figures saved")
