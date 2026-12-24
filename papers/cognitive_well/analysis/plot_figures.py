"""우리가 만드는 그래프 네 장. 입력: recompute_results.json, release_run_extract.json
실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py -> report/figures/own_*.png
(논문 그림은 report/crop_figures.py 가 따로 자른다)
"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "report", "figures")
os.makedirs(OUT, exist_ok=True)
for fam in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "recompute_results.json")))
EX = json.load(open(os.path.join(HERE, "release_run_extract.json")))
P = EX["problems"]
BLUE, RED, GREY, GOLD = "#1f5fae", "#c0392b", "#8a8984", "#d9a400"

# 1. 비용 대 점수와 문항 30개의 이항 구간 -------------------------------------------------
pts = [  # (이름, 점수%, 문항당 비용, 색)
    ("우리 3.1 Pro", 91.4, 9.40, BLUE), ("우리 Opus 4.6", 85.7, 34.0, BLUE), ("우리 DeepSeek V3.2", 66.7, 1.13, BLUE),
    ("우리 3.0 Pro 결합", 64.8, 31.12, BLUE), ("우리 3.0 Pro 단일", 57.9, 15.56, BLUE),
    ("우리 2.5 Pro 결합", 55.2, 40.87, BLUE), ("우리 3.0 Flash 단일", 52.6, 3.06, BLUE),
    ("우리 2.5 Pro 단일", 49.8, 20.44, BLUE), ("Huang-Yang", 44.3, 371.0, RED),
]
from scipy import stats  # noqa: E402


def cp(p):
    k = round(p * 30 / 100)
    lo = 0 if k == 0 else stats.beta.ppf(0.025, k, 30 - k + 1)
    hi = 1 if k == 30 else stats.beta.ppf(0.975, k + 1, 30 - k)
    return lo * 100, hi * 100


fig, ax = plt.subplots(figsize=(9.2, 5.4))
for name, s, c, col in pts:
    lo, hi = cp(s)
    ax.errorbar(c, s, yerr=[[s - lo], [hi - s]], fmt="o", color=col, ms=6, capsize=3, lw=1.2, alpha=0.9)
    ax.annotate(name, (c, s), textcoords="offset points", xytext=(6, 5), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("문항당 비용 (USD, 로그 축, 논문 그림 2의 값)")
ax.set_ylabel("PB-Adv 자동 채점 점수 (%)")
ax.set_title("논문 그림 2의 점에 문항 30개의 정확한 이항 95% 구간을 붙임 (문항별 점수 없는 값은 정수 문항 수로 환산)", fontsize=9)
ax.grid(alpha=0.25)
ax.text(0.99, 0.02, "구간은 문항 표집 오차만(전부 맞음 또는 전부 틀림 가정)", transform=ax.transAxes, ha="right", fontsize=8, color=GREY)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_cost_ci.png"), dpi=160)
plt.close(fig)

# 2. Flash 10회 실행의 변동과 스윕, 저자 공개 실행 -------------------------------------------
F = R["flash_10trials"]
fig, ax = plt.subplots(figsize=(9.2, 4.6))
ax.axhspan(F["pred_interval95_single_run"][0], F["pred_interval95_single_run"][1], color="#e8eef7", label="단일 실행 95% 예측 구간 (41.0–64.2)")
ax.axhspan(F["ci95"][0], F["ci95"][1], color="#b9cde8", label="평균의 95% 구간 (49.1–56.1)")
ax.axhline(F["mean"], color=BLUE, lw=1)
items = [("L=1,K=4", 52.4), ("L=3,K=4", 58.1), ("L=6,K=4", 47.6), ("L=3,K=2", 59.6), ("L=3,K=8", 60.5)]
for i, (n_, v) in enumerate(items):
    ax.scatter(i, v, color=BLUE, zorder=3)
    ax.annotate(f"{v}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
rel = R["release_run"]["pct_of_210"]
ax.scatter(len(items), rel, color=RED, marker="D", zorder=3, s=45)
ax.annotate(f"{rel:.1f} (공개 실행 1회)", (len(items), rel), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=RED)
ax.set_xticks(range(len(items) + 1))
ax.set_xticklabels([n for n, _ in items] + ["공개 결과\n(3 Flash, L=3,K=4)"], fontsize=8)
ax.set_ylabel("PB-Adv 자동 채점 점수 (%)")
ax.set_title("3.0 Flash 파이프라인: 10회 실행 평균 52.6, 표 8·9 스윕은 단일 실행 값", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
ax.set_ylim(38, 75)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_flash_noise.png"), dpi=160)
plt.close(fig)

# 3. 공개 실행의 문항별 점수, 토큰 비용, 내부 수락 ---------------------------------------------
price = R["release_cost"]["assumed_price_usd_per_Mtok"]
usd = []
for p in P:
    usd.append(((p["prompt_tokens"] - p["cached_tokens"]) * price["input_per_M"] + p["cached_tokens"] * price["cached_per_M"]
                + (p["output_tokens"] + p["thinking_tokens"]) * price["output_per_M"]) / 1e6)
order = np.argsort(usd)
hi_ids = set(R["internal_vs_external"]["internal_perfect_ids"]) | {i for i, _ in R["internal_vs_external"]["extra_from_post_enhancement"]}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axs[0]
for rank, j in enumerate(order):
    p = P[j]
    col = BLUE if p["points"] >= 6 else RED
    ax.bar(rank, usd[j], color=col, alpha=0.85)
    if p["id"] in hi_ids:
        ax.scatter(rank, usd[j] + 0.25, marker="v", color="black", s=14)
ax.set_xticks(range(30))
ax.set_xticklabels([f"{P[j]['id']}" for j in order], fontsize=7)
ax.set_xlabel("문항 번호 (비용 오름차순). 파랑: 외부 채점 6점 이상, 빨강: 2점 이하, 검은 삼각형: 내부 채점기가 수락(평균 6 이상)")
ax.set_ylabel("추정 비용 (USD, 단가는 가정)")
ax.set_title(f"공개 3.0 Flash 실행 1회: 점수 {R['release_run']['total_points']}/210, 합계 추정 ${R['release_cost']['usd_total_estimate']}", fontsize=10)
ax.grid(alpha=0.25, axis="y")
ax = axs[1]
cells = {"내부 수락\n외부 6점 이상": R["internal_vs_external"]["external_ge6_among_hi"],
         "내부 수락\n외부 0–1점": len(R["internal_vs_external"]["false_accept_ids_hi"]),
         "내부 미수락\n외부 6점 이상": len(R["internal_vs_external"]["external_ge6_not_internally_high"]),
         "내부 미수락\n외부 2점 이하": 30 - len(hi_ids) - len(R["internal_vs_external"]["external_ge6_not_internally_high"])}
ax.bar(range(4), list(cells.values()), color=[BLUE, RED, BLUE, "#9aa5b5"])
for i, v in enumerate(cells.values()):
    ax.text(i, v + 0.3, str(v), ha="center", fontsize=10)
ax.set_xticks(range(4))
ax.set_xticklabels(list(cells.keys()), fontsize=7)
ax.set_ylim(0, 21)
ax.set_title("내부 채점기 수락 대 외부 자동 채점", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_release_run.png"), dpi=160)
plt.close(fig)

# 4. 부록 B.8 문맥 오염: 짝 칸 수와 잡음 기대값 --------------------------------------------------
C = R["context_contamination_B8"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axs[0]
vals = [C["cells"]["both"], C["cells"]["iso_only"], C["cells"]["ctx_only"], C["cells"]["neither"]]
ax.bar(range(4), vals, color=[GREY, RED, BLUE, "#cfcfcf"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.5, str(v), ha="center")
ax.set_xticks(range(4))
ax.set_xticklabels(["둘 다\n성공", "고립에서만\n성공", "문맥 포함에서만\n성공", "둘 다\n실패"], fontsize=8)
ax.set_title(f"73개 추측의 짝 칸 (논문 수치에서 유도), 정확 McNemar p = {C['mcnemar_exact_p_two_sided']}", fontsize=9)
ax = axs[1]
ax.bar([0, 1], [20, C["null_expected_fail_among_30_if_no_context_effect"]], color=[RED, "#cfcfcf"])
ax.text(0, 20.5, "20", ha="center")
ax.text(1, C["null_expected_fail_among_30_if_no_context_effect"] + 0.5, f"{C['null_expected_fail_among_30_if_no_context_effect']}", ha="center")
ax.set_xticks([0, 1])
ax.set_xticklabels(["관측: 고립 성공 30개 중\n문맥에서 실패", "문맥 효과 없음 가정의\n기대 실패 수"], fontsize=8)
ax.set_ylim(0, 30)
ax.set_title(f"'67% 실패'는 잡음만으로도 기대되는 수준 (P(≥20) = {C['p_ge20_fail_of_30_under_null']})", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_context_ablation.png"), dpi=160)
plt.close(fig)
print("ok")
