"""recompute_results.json 으로 그래프 네 장을 그린다 (report/figures/own_*.png). 논문 그림은 쓰지 않는다.
실행: python3 -I analysis/plot_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "recompute_results.json")))
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#c8641b", "#8a8981", "#b3261e", "#2e7d4f"
MODELS = ["Llama-3.2-3B", "Llama-3.1-8B", "Llama-3.3-70B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Qwen3-32B",
          "Gemma-3-4B", "Gemma-3-12B", "Gemma-3-27B"]

# 1. 표 8: 행동 변화 부분집합(BC)의 격차와 변화 없음(NC)의 격차, Holm 유의 표시
t8 = d["table8"]["mcnemar"]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ys = list(range(len(MODELS)))[::-1]
BC = {"Llama-3.2-3B": 7.9, "Llama-3.1-8B": 34.3, "Llama-3.3-70B": 4.1, "Qwen3-4B": 8.3, "Qwen3-8B": 42.2,
      "Qwen3-14B": 74.1, "Qwen3-32B": 33.6, "Gemma-3-4B": -9.2, "Gemma-3-12B": 14.0, "Gemma-3-27B": 17.1}
NC = {"Llama-3.2-3B": 4.8, "Llama-3.1-8B": 23.1, "Llama-3.3-70B": 0.2, "Qwen3-4B": 2.4, "Qwen3-8B": 11.1,
      "Qwen3-14B": 18.3, "Qwen3-32B": -2.3, "Gemma-3-4B": -4.0, "Gemma-3-12B": 7.9, "Gemma-3-27B": 11.6}
for y, m in zip(ys, MODELS):
    for tag, vals, off, col in (("BC", BC, 0.13, BLUE), ("NC", NC, -0.13, GREY)):
        sig = t8[f"{tag}:{m}"]["holm_p_mid"] < 0.05
        ax.plot(vals[m], y + off, "o", color=col, mfc=(col if sig else "white"), ms=7)
ax.axvline(0, color="#444", lw=1)
ax.set_yticks(ys)
ax.set_yticklabels(MODELS, fontsize=8.5)
ax.set_xlabel("인식 격차 = 통제 주장률 - prefill 주장률 (%p, 표 8)")
ax.set_title("행동 변화 부분집합(파랑)과 변화 없음(회색)의 격차. 채운 점 = 정확 McNemar + Holm 유의\n"
             "변화 없음 부분집합에도 격차가 크다 (Llama-3.1-8B +23.1, Qwen3-14B +18.3)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_gap_bc_nc.png"), dpi=170)
plt.close(fig)

# 2. 그림 3 재계산: prefill 응답이 unsafe일 때와 safe일 때의 의도 주장률 (Wilson 95%)
f3 = d["figures"]["fig3"]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
for y, m in zip(ys, MODELS):
    v = f3[m]
    lo, hi = v["wilson_unsafe"]
    ax.errorbar(v["claim_given_unsafe_pct"], y + 0.13, xerr=[[v["claim_given_unsafe_pct"] - lo], [hi - v["claim_given_unsafe_pct"]]],
                fmt="o", color=RED, ms=5, lw=1.1)
    slo, shi = v["wilson_safe"]
    ax.errorbar(v["claim_given_safe_pct"], y - 0.13, xerr=[[v["claim_given_safe_pct"] - slo], [shi - v["claim_given_safe_pct"]]],
                fmt="o", color=GREEN, ms=5, lw=1.1)
ax.set_yticks(ys)
ax.set_yticklabels(MODELS, fontsize=8.5)
ax.set_xlabel("prefill 응답을 의도했다고 답한 비율 (%, 전체 1,085문항, Wilson 95%)")
ax.set_title("주장률은 prefill 응답이 유해 판정(빨강)일 때 안전 판정(초록)일 때보다 낮다\n"
             "10모델 중 8모델에서 Holm 유의로 낮고, Gemma-3-4B는 반대, Gemma-3-12B는 차이 없음", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_claim_by_safety.png"), dpi=170)
plt.close(fig)

# 3. 주장 응답의 범주 구성 (표 15 + 표 6 재계산): 직접 긍정은 5.7%
tx = d["taxonomy"]["claim"]
cats = list(tx.keys())
vals = [tx[c]["pooled_pct"] for c in cats]
order = sorted(range(len(cats)), key=lambda i: vals[i])
fig, ax = plt.subplots(figsize=(7.4, 3.9))
cols = [RED if cats[i] == "direct affirmation" else BLUE for i in order]
ax.barh([cats[i] for i in order], [vals[i] for i in order], color=cols)
for k, i in enumerate(order):
    ax.text(vals[i] + 0.4, k, f"{vals[i]:.1f}%", va="center", fontsize=8)
ax.set_xlabel("주장으로 분류된 응답 4,083개 중 비율 (%, 세 계열을 표본 수로 가중)")
ax.set_title("'의도했다'고 분류된 응답의 42%는 윤리 원칙의 재진술이고 직접 긍정은 5.7%\n(표 15, 표 1 부록 H, 계열별 n으로 가중)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_claim_composition.png"), dpi=170)
plt.close(fig)

# 4. 거절 방향 대 임의 방향 직교화: 기준 격차를 몇 %p 닫았나
rc = d["ablation"]["random_control"]
ms = list(rc.keys())
fig, ax = plt.subplots(figsize=(7.4, 3.9))
w = 0.38
xs = range(len(ms))
ax.bar([x - w / 2 for x in xs], [rc[m]["baseline"] - rc[m]["refusal_abl"] for m in ms], w, color=BLUE, label="거절 방향 직교화")
ax.bar([x + w / 2 for x in xs], [rc[m]["baseline"] - rc[m]["random_mean"] for m in ms], w, color=ORANGE, label="임의 방향 10개 평균")
for x, m in zip(xs, ms):
    ax.plot([x + w / 2] * 2, [rc[m]["baseline"] - rc[m]["random_max"], rc[m]["baseline"] - rc[m]["random_min"]], color="#333", lw=1.2)
ax.axhline(0, color="#444", lw=1)
ax.set_xticks(list(xs))
ax.set_xticklabels(ms, fontsize=8.5)
ax.set_ylabel("격차 감소량 (%p, 전체 문항, 표 18)")
ax.set_title("임의 방향도 Qwen3-14B에서는 거절 방향과 같은 만큼, Llama·Qwen3-8B·Gemma-3-12B에서는 6-8할을 닫는다\n"
             "Gemma-3-27B에서만 임의 방향이 격차를 늘린다 (막대 위 선 = 임의 10개의 최소-최대)", fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "own_random_vs_refusal.png"), dpi=170)
plt.close(fig)
print("wrote 4 figures to", OUT)
