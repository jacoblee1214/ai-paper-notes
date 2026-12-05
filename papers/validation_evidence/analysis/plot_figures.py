"""recount_results.json과 논문 표 3의 인쇄값으로 그래프 세 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recount_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"

# 1) 표 3(인쇄값): 확증 실험의 이벤트 역할 분포
roles = [("회귀 전용 (B 통과, G 통과)", 1141, RED), ("정답 정렬 버그 판별 (B 실패, G 통과)", 1007, GREEN),
         ("진단 부정 (보고된 결과가 양성 아님)", 797, GREY), ("비교 불가", 370, GREY),
         ("후보 특화 (B 실패, G 실패)", 370, ORANGE), ("오도 (B 통과, G 실패)", 30, RED), ("불안정", 15, GREY)]
fig, ax = plt.subplots(figsize=(8.6, 4.0))
for i, (lab, n, c) in enumerate(roles):
    ax.barh(i, n, color=c)
    ax.text(n + 12, i, f"{n:,} ({100 * n / 3730:.1f}%)", va="center", fontsize=8.5)
ax.set_yticks(range(len(roles))); ax.set_yticklabels([r[0] for r in roles], fontsize=8.5); ax.invert_yaxis()
ax.set_xlim(0, 1450); ax.set_xlabel("이벤트 수 (총 3,730, 인쇄된 표 3)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("검증 이벤트의 증거 역할: 양성 비교 가능 2,548 중 회귀 전용+오도 1,171 (46.0%)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_role_distribution.png", dpi=160); plt.close(fig)

# 2) 팔 사이 대비의 숲 그림 (과제 단위 등가중 추정, 우리 재계산)
tc = RT["table4_contrasts"]
items = []
for key, lab in (("EIC", "증거 부적합 종결(EIC)"), ("bd_any", "버그 판별 증거 보유"), ("official_resolved", "공식 해결")):
    for nm, nl in (("BCF-Static", "BCF - 리마인더"), ("Static-Baseline", "리마인더 - 기준선"), ("BCF-Baseline", "BCF - 기준선")):
        items.append((f"{lab}: {nl}", tc[f"{key}|{nm}"], key, nm))
fig, ax = plt.subplots(figsize=(8.8, 5.0))
for i, (lab, r, key, nm) in enumerate(items):
    lo, hi = r["ci95"]; m = r["diff_pp"]
    good = (m < 0) if key == "EIC" else (m > 0)
    sig = not (lo <= 0 <= hi)
    col = BLUE if (sig and nm == "BCF-Static") else (GREY if not sig else ORANGE)
    ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=3, ms=5, mfc=col if sig else "white")
ax.axvline(0, color=GREY, lw=0.8)
ax.axvline(-10, color=RED, lw=0.7, ls=":"); ax.axvline(10, color=RED, lw=0.7, ls=":")
ax.text(10.3, len(items) - 0.6, "SESOI +-10", fontsize=7.5, color=RED)
ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items], fontsize=8.2); ax.invert_yaxis()
ax.set_xlabel("과제 단위 등가중 차이 (%p), 95% Welch 구간. 채운 점: 구간이 0을 제외")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("확증 실험(110과제, 643 실행): 리마인더 단독 효과는 구간이 0을 포함", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_arm_contrasts.png", dpi=160); plt.close(fig)

# 3) EIC 여부별 공식 해결률
e = RT["EIC_vs_resolved"]["all_643"]
fig, ax = plt.subplots(figsize=(5.6, 3.9))
vals = [(f"EIC (n={e['EIC&resolved'] + e['EIC&unresolved']})", e["resolved_pct_EIC"], e["wilson_EIC"], RED),
        (f"EIC 아님 (n={e['nonEIC&resolved'] + e['nonEIC&unresolved']})", e["resolved_pct_nonEIC"], e["wilson_nonEIC"], GREEN)]
for i, (lab, p, ci, c) in enumerate(vals):
    ax.bar(i, p, color=c, width=0.55)
    ax.errorbar(i, p, yerr=[[p - ci[0]], [ci[1] - p]], color="black", capsize=4)
    ax.text(i, 5, f"{p:.1f}%", ha="center", color="white", fontsize=10)
ax.set_xticks(range(2)); ax.set_xticklabels([v[0] for v in vals])
ax.set_ylim(0, 100); ax.set_ylabel("공식 해결 비율 (%), Wilson 95%")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"EIC 여부와 공식 해결 (643 실행, Fisher p={e['fisher_p']})", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_eic_vs_resolved.png", dpi=160); plt.close(fig)
print("ok")
