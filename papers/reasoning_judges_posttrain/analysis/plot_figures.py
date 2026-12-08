"""우리가 그린 그래프 네 장(논문 그림은 쓰지 않음). 입력: recompute_results.json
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
BLUE, GREY, ORG, RED, GRN = "#1f5fae", "#9aa3ad", "#e08a3c", "#c0392b", "#2e8b57"

# 1. 정적 alpha 대 동적 결과
sd = rc["static_vs_dynamic"]
fig, ax = plt.subplots(figsize=(11.5, 4.8))
ylab = {0: "gold 점수 붕괴·개선 없음", 1: "제한적·혼재", 2: "세 정책 모두 뚜렷한 상승"}
jit = {}
for i, j in enumerate(sd["judges"], start=1):
    y = j["outcome"]
    col = BLUE if j["name"].startswith("R ") else (ORG if j["name"].startswith("NR") else GREY)
    key = (y, round(j["alpha"] * 2) / 2)
    off = jit.get(key, 0)
    jit[key] = off + 1
    ax.scatter(j["alpha"], y + 0.16 * off, color=col, s=70, zorder=3)
    ax.annotate(str(i), (j["alpha"], y + 0.16 * off), fontsize=7, ha="center", va="center", color="white", zorder=4)
ax.set_yticks([0, 1, 2])
ax.set_yticklabels([ylab[k] for k in (0, 1, 2)], fontsize=8)
ax.set_xlabel("정적 평가: gold 판정자와의 Krippendorff alpha x100 (738문항)")
ax.axvspan(sd["min_success_alpha"], sd["max_fail_alpha"], color="#f2e3b8", alpha=0.5, zorder=0)
legend_txt = "\n".join(f"{i}. {j['name']} ({j['alpha']:.2f})" for i, j in enumerate(sd["judges"], start=1))
ax.text(1.02, 1.0, legend_txt, transform=ax.transAxes, fontsize=7, va="top")
ax.text(sd["min_success_alpha"] - 0.2, 2.45, "음영: 성공 판정자의 최저 alpha 이상인 실패 판정자 5개가 이 띠에 있음", fontsize=7, ha="right")
ax.set_ylim(-0.3, 2.6)
ax.set_title(f"정적 alpha와 정책 학습 결과(판정자 13개): Spearman {sd['spearman']['rho']:+.2f}, 부트스트랩 95% {sd['spearman']['boot95']}", fontsize=9)
ax.scatter([], [], color=BLUE, label="추론형")
ax.scatter([], [], color=ORG, label="비추론형")
ax.scatter([], [], color=GREY, label="미조정")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_static_vs_dynamic.png"), dpi=150)
plt.close(fig)

# 2. 미세조정 판정자의 alpha와 근사 구간
st = rc["static"]["alpha_ci_approx"]
fig, ax = plt.subplots(figsize=(8, 4))
x = {"1.7B": 0, "4B": 1, "8B": 2, "14B": 3}
for key, (v, ci) in st.items():
    size, kind = key.split("_ft_")
    xx = x[size] + (0.12 if kind == "R" else -0.12)
    ax.errorbar(xx, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=BLUE if kind == "R" else ORG, capsize=3)
ax.errorbar([], [], fmt="o", color=BLUE, label="추론형(미세조정)")
ax.errorbar([], [], fmt="o", color=ORG, label="비추론형(미세조정)")
ax.set_xticks(list(x.values()))
ax.set_xticklabels(list(x.keys()))
ax.set_ylabel("alpha x100")
ax.set_ylim(78, 93)
ax.set_title("정적 격차는 1점 안팎이고 구간(Fisher z 근사, n=738)이 겹침. 14B 추론형은 없음", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_alpha_ci.png"), dpi=150)
plt.close(fig)

# 3. 곡선별 최종 gold 점수(그림 판독)
cv = rc["curve_replication"]["curves"]
order = ["NR_4B", "NR_8B", "NR_14B", "NR14B_rubric", "RLonly_4B", "RLonly_8B", "R8B_low", "R8B_medium", "R_distill_4B", "R_distill_8B"]
lab = {"NR_4B": "비추론 4B", "NR_8B": "비추론 8B", "NR_14B": "비추론 14B", "NR14B_rubric": "비추론 14B+루브릭", "RLonly_4B": "추론 4B RL-only", "RLonly_8B": "추론 8B RL-only",
       "R8B_low": "추론 8B low effort", "R8B_medium": "추론 8B medium", "R_distill_4B": "추론 4B distill+RL", "R_distill_8B": "추론 8B distill+RL"}
fig, ax = plt.subplots(figsize=(9.5, 4.8))
cols = {"Llama": BLUE, "Qwen2.5": ORG, "Qwen3": GRN}
for i, k in enumerate(order):
    for pol, v in cv[k].items():
        ax.scatter(i + {"Llama": -0.15, "Qwen2.5": 0, "Qwen3": 0.15}[pol], v, color=cols[pol], s=34, zorder=3)
ax.axhline(rc["curve_replication"]["threshold_final_gold_score"], color="k", ls="--", lw=0.9)
ax.axhspan(5.2, 6.4, color="#e6e6e6", alpha=0.7, zorder=0)
ax.text(len(order) - 0.5, 5.8, "시작 점수 5.2-6.4", fontsize=7.5, ha="right", va="center")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([lab[k] for k in order], rotation=28, ha="right", fontsize=8)
ax.set_ylabel("마지막 체크포인트의 gold(gpt-oss-120b) 점수 (0-9)")
for pol, c in cols.items():
    ax.scatter([], [], color=c, label=f"기본 정책 {pol}")
ax.legend(fontsize=8, loc="center left")
ax.set_title("곡선별 최종 gold 점수(그림 판독, 오차 약 0.3). 시드 반복 없음, 같은 판정자의 세 곡선은 독립이 아님", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_curve_outcomes.png"), dpi=150)
plt.close(fig)

# 4. Arena-Hard 스타일 제어 효과와 정책 점수
ah = rc["arena_hard"]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
rng = np.random.default_rng(1)
for ax, key, title in zip(axes, ("creative", "hard"), ("창작 글쓰기(250문항)", "어려운 프롬프트(500문항)")):
    d = ah["style_control_delta"][key]
    cd = np.array(d["competitor_deltas"])
    ax.scatter(cd, rng.uniform(-0.15, 0.15, len(cd)), color=GREY, s=22, label=f"경쟁 모델 {len(cd)}개")
    ax.axvline(d["competitors_mean"], color=GREY, lw=1)
    ax.scatter([d["delta_pairwise"]], [0.6], color=BLUE, s=70, label=f"쌍별 정책 {d['delta_pairwise']:+.1f} (z {d['z_pairwise']:+.1f})")
    ax.scatter([d["delta_pointwise"]], [-0.6], color=ORG, s=70, label=f"점수형 정책 {d['delta_pointwise']:+.1f} (z {d['z_pointwise']:+.1f})")
    ax.set_ylim(-1.2, 1.4)
    ax.set_yticks([])
    ax.set_xlabel("스타일 제어 점수 - 제어 없는 점수 (점)")
    ax.set_title(f"{title}: 경쟁 평균 {d['competitors_mean']:+.1f}, SD {d['competitors_sd']:.1f}", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper left")
fig.suptitle("스타일 제어 효과: 두 정책 모두 경쟁 모델 분포 안(|z| < 1.5). 길이·서식 해킹의 증거로 쓰기 어려움", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_arena_style.png"), dpi=150)
plt.close(fig)
print("figures written")
