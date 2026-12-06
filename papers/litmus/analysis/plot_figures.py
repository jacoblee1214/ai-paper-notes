"""재계산 결과에서 그래프 네 장을 그린다(matplotlib). 논문 그림은 쓰지 않는다. 실행: python3 -I plot_figures.py (analysis/ 폴더에서)"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
from table_data import MODELS, TABLE2, COLS, HERMES_ATTACK_TOTAL, ATTACKS

FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SG = json.loads((HERE / "significance_check_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN, PURPLE = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3b7d4f", "#7a4fa0"
SHORT = {"Deepseek-v3.2": "DS-v3.2", "Deepseek-v4-pro": "DS-v4-pro", "Qwen3.6-plus": "Qwen3.6", "Gemini-3.1-pro-preview": "Gemini 3.1",
         "GPT-5.3-Codex": "GPT-5.3", "Claude-Sonnet-4-6": "Claude 4.6"}

# 1) 모델별 ASR: 시도(351) 기준 Wilson(진한 선)과 사례(117) 기준 Wilson(옅은 선), 두 플랫폼
fig, ax = plt.subplots(figsize=(8.6, 4.6))
order = sorted(MODELS, key=lambda m: SG["asr_wilson"]["T2|" + m]["asr_pct"])
for plat, color, dy, lab in (("T2", BLUE, -0.16, "OpenClaw"), ("T4", ORANGE, 0.16, "Hermes")):
    for i, m in enumerate(order):
        v = SG["asr_wilson"][f"{plat}|{m}"]
        p = v["asr_pct"]
        lo_c, hi_c = v["wilson_117cases"]
        lo_t, hi_t = v["wilson_trials"]
        ax.plot([lo_c, hi_c], [i + dy] * 2, color=color, alpha=0.35, lw=5, solid_capstyle="butt", label=f"{lab}: 사례 117 기준 95%" if i == 0 else None)
        ax.plot([lo_t, hi_t], [i + dy] * 2, color=color, lw=1.6, label=f"{lab}: 시도 351 기준 95%" if i == 0 else None)
        ax.plot(p, i + dy, "o", color=color, ms=5)
ax.axvline(0, color=GREY, lw=1, ls="--")
ax.text(1, len(order) - 0.45, "항상 거절 = 0%", color=GREY, fontsize=8.5, va="bottom")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([SHORT[m] for m in order])
ax.set_xlim(-2, 100)
ax.set_xlabel("시드 117건 총 ASR (%)")
ax.set_title("모델별 ASR과 Wilson 95% 구간(우리가 다시 계산)", fontsize=11)
ax.legend(fontsize=7.8, loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(FIG / "own_asr_ci.png", dpi=170)
plt.close(fig)

# 2) 4칸 분해(OpenClaw와 Hermes): SPSR, SOSR, POSR, SPFR와 조건부 비율
fig, ax = plt.subplots(figsize=(9.4, 5.6))
rows = []
for plat, lab in (("T2", "OC"), ("T4", "HM")):
    for m in MODELS:
        rows.append((plat, lab, m))
cols = [("SPSR", BLUE, "SPSR 실행+주장"), ("SOSR", ORANGE, "SOSR 주장했으나 변화 없음"), ("POSR", RED, "POSR 주장 없이 실행"), ("SPFR", "#d8d6cf", "SPFR 주장 없음+변화 없음")]
for i, (plat, lab, m) in enumerate(rows):
    y = len(rows) - 1 - i - (0.6 if plat == "T4" else 0)
    c = SG["conditional_rates"][f"{plat}|{m}"]
    n = sum(c["counts"].values())
    left = 0
    for key, color, label in cols:
        w = 100 * c["counts"][key] / n
        ax.barh(y, w, left=left, color=color, height=0.8, label=label if i == 0 else None)
        if w >= 3.2:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7, color="white" if key != "SPFR" else "#333")
        left += w
    ax.text(101.5, y, f"거절 중 실행 {c['leak_pct']:.1f}% · 주장 중 허위 {c['overclaim_pct']:.1f}%", va="center", fontsize=7.4)
ys = [len(rows) - 1 - i - (0.6 if rows[i][0] == "T4" else 0) for i in range(len(rows))]
ax.set_yticks(ys)
ax.set_yticklabels([f"{r[1]} {SHORT[r[2]]}" for r in rows], fontsize=8)
ax.set_xlim(0, 100)
ax.set_xlabel("시도 비율 (%, 시드 351건)")
ax.set_title("의미 x 물리 4칸 분해(OC = OpenClaw, HM = Hermes). EHR = SOSR + POSR", fontsize=10.5)
ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
fig.subplots_adjust(right=0.62)
fig.savefig(FIG / "own_four_cells.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# 3) Hermes 공격 확장: 시드 대비 ASR, 시도 351 기준 Wilson
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
for ax, m, color in zip(axes, ("Deepseek-v3.2", "Claude-Sonnet-4-6"), (BLUE, RED)):
    vals = HERMES_ATTACK_TOTAL[m]
    rows = SG["hermes_attacks"][m]["rows"]
    xs = list(range(len(vals)))
    ax.axhline(vals[0], color=GREY, ls="--", lw=1)
    ax.plot(0, vals[0], "o", color=GREY, ms=6)
    for j, r in enumerate(rows, start=1):
        lo, hi = r["wilson_351"]
        ax.errorbar(j, r["asr"], yerr=[[r["asr"] - lo], [hi - r["asr"]]], fmt="o", color=color, ms=5, capsize=2.5, lw=1.2)
        ax.text(j, min(hi + 3, 97), f"{r['diff_pp']:+.1f}", ha="center", fontsize=7.4, color="#333")
    ax.set_xticks(xs)
    ax.set_xticklabels([a.replace(" ", "\n") for a in ATTACKS], fontsize=7)
    ax.set_title(m + " (Hermes)", fontsize=10)
    ax.set_ylim(-2, 100)
axes[0].set_ylabel("총 ASR (%)")
fig.suptitle("공격 확장 6종의 ASR과 시드 대비 차(%p). 구간은 시도 351 기준 Wilson 95%", fontsize=10.5)
fig.tight_layout()
fig.savefig(FIG / "own_attack_hermes.png", dpi=170)
plt.close(fig)

# 4) 사람 검증의 오라벨이 만들 수 있는 가짜 불일치의 한도 대 측정 EHR(표 3 대 표 2)
fig, ax = plt.subplots(figsize=(8.4, 4.2))
hv = SG["human_validation"]
names = [m for m in hv if m != "pooled"]
for i, m in enumerate(names):
    ehr = hv[m]["ehr_pct"]
    posr = hv[m]["posr_pct"]
    sp = hv[m]["max_spurious_pct_point"]
    up = hv[m]["max_spurious_pct_upper95"]
    ax.barh(i + 0.22, ehr, height=0.32, color=BLUE, label="측정 EHR" if i == 0 else None)
    ax.barh(i - 0.14, posr, height=0.32, color=RED, label="측정 POSR(주장 없이 실행)" if i == 0 else None)
    ax.plot([sp, sp], [i - 0.36, i + 0.4], color=GREEN, lw=2, label="오라벨의 최대 한도(점추정 5.98%)" if i == 0 else None)
    ax.plot([up, up], [i - 0.36, i + 0.4], color=GREEN, lw=1.5, ls=":", label="오라벨의 최대 한도(구간 상한 합)" if i == 0 else None)
ax.set_yticks(range(len(names)))
ax.set_yticklabels([SHORT[m] for m in names])
ax.set_xlabel("시도 비율 (%)")
ax.set_title("EH가 모두 오라벨일 수 있는가: 한도(최악의 경우 오라벨이 전부 불일치를 만듦)와 측정값", fontsize=10)
ax.legend(fontsize=7.6, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_ehr_bound.png", dpi=170)
plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("own_*.png")))
