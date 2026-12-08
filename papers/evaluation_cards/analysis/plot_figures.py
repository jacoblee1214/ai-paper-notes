"""우리 그래프 세 장: report/figures/own_*.png (matplotlib, 결과 JSON만 읽음)."""
import json
import pathlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(ROOT / "analysis" / "recompute_signals_results.json"))

for name in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#1f77b4", "#d55e00", "#7f7f7f"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


# 1. 논문 본문 대 카메라레디 스냅샷
rows = [
    ("재현성 공백\n(삼중쌍 비율)", 96.5, 100 * R["A_repro"]["headline_json"]["rate"]),
    ("교차 출처 발산\n(다기관 묶음 중)", 51.9, 100 * R["D_comparability"]["flag_rate"]),
    ("한 기관만 보고\n(모델·벤치마크 쌍)", 98.2, 100 * R["C_provenance"]["single_org_share"]),
    ("1자 보고가 채우는\n재현성 필드(쌍 평균)", 0.0, 100 * R["B_first_vs_third"]["first_party_mean_base_populated"]),
]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = range(len(rows))
w = 0.38
ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, color=C1, label="arXiv v2 본문 (2026-06-04 스냅샷)")
ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, color=C2, label="카메라레디 스냅샷 (2026-10-26)")
for i, r in enumerate(rows):
    ax.text(i - w / 2, r[1] + 1.5, f"{r[1]:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, r[2] + 1.5, f"{r[2]:.1f}", ha="center", fontsize=8)
ax.set_xticks(list(x))
ax.set_xticklabels([r[0] for r in rows], fontsize=8)
ax.set_ylabel("%")
ax.set_ylim(0, 112)
ax.legend(fontsize=8, loc="upper right", frameon=False)
ax.set_title("같은 신호의 헤드라인 수치가 스냅샷에 따라 움직임", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "own_snapshot_drift.png")

# 2. 완결성 분포
E = R["E_completeness"]
vc = E["value_counts_top"]
vals = [("3/28\n(카드 없음)", vc["0.1071"]), ("26/28\n(카드 있음)", vc["0.9286"]), ("그 밖", E["benchmarks"] - vc["0.1071"] - vc["0.9286"])]
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.bar([v[0] for v in vals], [v[1] for v in vals], color=[C3, C1, "#bbbbbb"])
for i, v in enumerate(vals):
    ax.text(i, v[1] + 15, str(v[1]), ha="center", fontsize=9)
ax.set_ylabel("벤치마크 수 (전체 %d)" % E["benchmarks"])
ax.set_title("완결성 점수는 사실상 \"카드가 있나\"의 두 값", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "own_completeness.png")

# 3. 1자 대 3자: 같은 쌍, 기록 유형별
B = R["B_first_vs_third"]
groups = [("전체 쌍\n(n=%d)" % B["paired_model_benchmark"], B["first_party_mean_base_populated"], B["third_party_mean_base_populated"]),
          ("문서형 기록\n(n=%d)" % B["paired_same_source_type"]["documentation"]["pairs"], B["paired_same_source_type"]["documentation"]["first"], B["paired_same_source_type"]["documentation"]["third"]),
          ("실행형 기록\n(n=%d)" % B["paired_same_source_type"]["evaluation_run"]["pairs"], B["paired_same_source_type"]["evaluation_run"]["first"], B["paired_same_source_type"]["evaluation_run"]["third"])]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
x = range(len(groups))
ax.bar([i - w / 2 for i in x], [100 * g[1] for g in groups], w, color=C2, label="1자(개발자) 보고")
ax.bar([i + w / 2 for i in x], [100 * g[2] for g in groups], w, color=C1, label="3자 보고")
for i, g in enumerate(groups):
    ax.text(i - w / 2, 100 * g[1] + 1.5, f"{100*g[1]:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, 100 * g[2] + 1.5, f"{100*g[2]:.1f}", ha="center", fontsize=8)
ax.axhline(16.6, color=C3, ls="--", lw=0.8)
ax.text(1.5, 18, "논문 3자 16.6 (쌍 180개)", fontsize=7, color=C3, ha="center")
ax.set_xticks(list(x))
ax.set_xticklabels([g[0] for g in groups], fontsize=8)
ax.set_ylabel("temperature·max_tokens 채움 비율 (%)")
ax.legend(fontsize=8, frameon=False)
ax.set_title("같은 모델·벤치마크 쌍에서 1자가 덜 채움 (카메라레디)", fontsize=10)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "own_first_third.png")
print("ok")
