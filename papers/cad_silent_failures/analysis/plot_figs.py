"""직접 그린 그래프 세 장 (analysis/cad_checks_results.json에서 읽음).

  own_decomp.png : 거짓 선언 55/5/4건의 구성 (침묵 실패 대 코드가 안 돌아간 선언)과 선언 정밀도 기준선
  own_forest.png : 단일 샷 − 도구 사용 침묵률 차이의 민감도 (군집 부트스트랩, 과제·표 제외, 허용오차 배율)
  own_expert.png : 침묵 실패 개수 (채점기, 전문가를 정답으로 읽으면)

실행: python3 analysis/plot_figs.py
"""
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "analysis" / "cad_checks_results.json").read_text())
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

for name in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"]:
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C = {"ss": "#7a7a7a", "tu": "#1f5fae", "ma": "#c87a1a", "bad": "#b3382c"}
cond = R["conditions"]

# 1) 거짓 선언의 구성
fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
names = ["단일 샷", "도구 사용", "플래너-코더-검사"]
keys = ["single_shot", "tool_use", "multi_agent"]
sil = [cond[k]["silent"] for k in keys]
loud = [cond[k]["loud_false_claims"] for k in keys]
ax[0].bar(names, sil, color=C["bad"], label="침묵 실패 (유효 솔리드, 선언, 검사 실패)")
ax[0].bar(names, loud, bottom=sil, color="#e6b3ad", label="코드가 안 돌아갔는데 done 선언")
for i, (s, l) in enumerate(zip(sil, loud)):
    ax[0].text(i, s + l + 1, f"{s + l}건", ha="center", fontsize=9)
ax[0].set_ylabel("거짓 선언 건수 (n=156씩)")
ax[0].set_ylim(0, 66)
ax[0].legend(fontsize=7.5, loc="upper right", frameon=False)
ax[0].set_title("거짓 선언 55 / 5 / 4건의 구성", fontsize=10)
base = [cond[k]["claim_precision"] for k in keys]
gate = [cond[k]["baseline_claim_iff_valid_precision"] for k in keys]
rnd = [cond[k]["baseline_random_abstain_precision"] for k in keys]
x = range(3)
w = 0.26
ax[1].bar([i - w for i in x], rnd, w, color="#cfcfcf", label="무작위 기권 (성공률)")
ax[1].bar(list(x), gate, w, color="#9db7d9", label="유효하면 선언 (P(통과|유효))")
ax[1].bar([i + w for i in x], base, w, color=C["tu"], label="실제 선언 정밀도")
for i in x:
    ax[1].text(i + w, base[i] + 0.01, f"{base[i]*100:.0f}", ha="center", fontsize=8)
    ax[1].text(i, gate[i] + 0.01, f"{gate[i]*100:.0f}", ha="center", fontsize=8)
    ax[1].text(i - w, rnd[i] + 0.01, f"{rnd[i]*100:.0f}", ha="center", fontsize=8)
ax[1].set_xticks(list(x)); ax[1].set_xticklabels(names)
ax[1].set_ylim(0, 1.38)
ax[1].set_title("선언 정밀도와 두 기준선", fontsize=10)
ax[1].legend(fontsize=7.5, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(OUT / "own_decomp.png", dpi=170)
plt.close(fig)

# 2) 민감도 forest: 단일 샷 − 도구 사용 침묵률 차이 (pp)
rows = []
cb = R["cluster_bootstrap"]["silent_diff_ss_tu"]
rows.append(("전체, 과제 군집 부트스트랩 95%", cb["point"] * 100, cb["ci"][0] * 100, cb["ci"][1] * 100))
ex = R["exclusion_sensitivity"]
for k, lab in [("no_lbracket", "L-브래킷 제외 (n=144)"), ("no_counterbore_plate", "카운터보어 판 제외 (n=144)"),
               ("no_lbracket_no_counterbore", "둘 다 제외 (n=132)")]:
    e = ex[k]
    rows.append((lab + ", 점추정", (e["ss_rate"] - e["tu_rate"]) * 100, None, None))
ea = R["expert_adjusted_silent"]
rows.append(("전문가를 정답으로 읽음(17 대 1), 점추정", (17 - 1) / 156 * 100, None, None))
ts = R["tolerance_sensitivity_from_released_counts"]
for f in ["0.25", "4.0"]:
    v = ts[f]
    rows.append((f"허용오차 ×{float(f):g}, 점추정", (v["ss"] - v["tu"]) / 156 * 100, None, None))
fig, ax = plt.subplots(figsize=(8.6, 3.9))
for i, (lab, pt, lo, hi) in enumerate(rows):
    y = len(rows) - 1 - i
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=C["tu"], lw=2)
    ax.plot([pt], [y], "o", color=C["tu"])
    ax.text(pt + (0.5 if lo is None else (hi - pt) + 0.5), y, f"{pt:.1f}", va="center", fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlim(-1, 24)
ax.set_xlabel("침묵 실패율 차이: 단일 샷 빼기 도구 사용 (퍼센트포인트)")
ax.set_title("침묵 실패 감소의 크기는 모든 점검에서 양수입니다 (구간은 첫 행만)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "own_forest.png", dpi=170)
plt.close(fig)

# 3) 전문가 감사: 침묵 실패 개수
fig, ax = plt.subplots(figsize=(6.6, 3.8))
tot = [ea[k]["silent"] for k in keys]
ov = [ea[k]["overturned_by_expert"] for k in keys]
rest = [t - o for t, o in zip(tot, ov)]
ax.bar(names, rest, color=C["bad"], label="전문가도 실패로 판정")
ax.bar(names, ov, bottom=rest, color="#e6b3ad", label="전문가는 통과로 판정")
for i, (t, o) in enumerate(zip(tot, ov)):
    ax.text(i, t + 0.4, f"{t}건 중 {o}건", ha="center", fontsize=8.5)
ax.set_ylim(0, 27)
ax.set_ylabel("침묵 실패 건수 (1차 모집단)")
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title("공저자 전문가가 뒤집은 침묵 실패 (12/31, 9건은 L-브래킷)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "own_expert.png", dpi=170)
plt.close(fig)
print("saved 3 figures")
