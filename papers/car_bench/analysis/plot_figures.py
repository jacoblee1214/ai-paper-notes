"""우리가 그리는 그래프 4장. recompute_results.json 을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f); plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name(); break
plt.rcParams["axes.unicode_minus"] = False
O = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"
def save(fig, n): fig.savefig(f"../report/figures/{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 1) 표 4 Pass^3 + Wilson 95% (n = 100 / 90 / 50)
W = O["B_table_only_uncertainty"]["wilson"]
models = []
for w in W:
    if w["model"] not in models: models.append(w["model"])
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True)
for ax, (t, nm) in zip(axes, [("base", "기본 (n=100)"), ("hall", "환각 (n=90)"), ("disamb", "모호성 (n=50)")]):
    for i, m in enumerate(models):
        w = [x for x in W if x["model"] == m and x["type"] == t][0]
        ax.plot([100 * w["lo"], 100 * w["hi"]], [i, i], color=GREY, lw=2)
        ax.plot(100 * w["pass3"], i, "o", color=BLUE if ("thinking" in m or "Opus" in m) else RED, ms=5)
    ax.set_title(nm, fontsize=10); ax.set_xlim(0, 100); ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Pass^3 (%) 와 Wilson 95%")
axes[0].set_yticks(range(len(models))); axes[0].set_yticklabels(models, fontsize=7.5); axes[0].invert_yaxis()
fig.suptitle("표 4 Pass^3의 유형별 신뢰 구간 (논문 표 3의 과제 수 기준, 우리 계산). 파랑=사고 모드, 빨강=사고 없음", fontsize=10)
save(fig, "own_table4_wilson")

# 2) 공개 결과 파일 재집계 대 표 4
rows = O["C_released_results"]["rescore"]
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, t, nm in zip(axes, ["hall", "disamb"], ["환각 (공개 파일 98과제)", "모호성 (공개 파일 56과제)"]):
    for r in [x for x in rows if x["type"] == t]:
        a = r["table4"]["P^3"] * 100; b = r["recomputed_first3"]["P^3"] * 100
        ax.plot(a, b, "o", color=BLUE, ms=6); ax.annotate(r["model"], (a, b), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.plot([0, 70], [0, 70], color=GREY, lw=0.8, ls="--")
    ax.set_xlim(15, 65); ax.set_ylim(15, 65); ax.set_xlabel("논문 표 4 Pass^3 (%)"); ax.set_ylabel("공개 결과 파일, 첫 3시행 Pass^3 (%)"); ax.set_title(nm, fontsize=10)
    ax.grid(alpha=0.3)
fig.suptitle("표 4 대 공개 결과 파일 재집계: 점이 대각선 아래면 표가 더 높음", fontsize=10)
save(fig, "own_table_vs_files")

# 3) 시행별 성공률(시행 잡음) 대 모델 간 차이
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
for ax, key, nm in zip(axes, ["D_noise_pairs_hall_old5", "D_noise_pairs_disamb_old5"], ["환각 (98과제, 5시행)", "모호성 (56과제, 5시행)"]):
    for i, x in enumerate(O[key]["noise"]):
        for j, r in enumerate(x["trial_rates"]):
            ax.plot(100 * r, i, "o", color=BLUE if j else RED, ms=5, alpha=0.9)
        ax.plot([100 * x["mean"]] * 2, [i - 0.3, i + 0.3], color="black", lw=1)
    ax.set_yticks(range(5)); ax.set_yticklabels([x["model"] for x in O[key]["noise"]], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("시행별 성공률 (%) 빨강=시행 0, 파랑=시행 1-4, 검은 선=평균"); ax.set_title(nm, fontsize=10); ax.grid(axis="x", alpha=0.3)
fig.suptitle("같은 모델·같은 과제의 시행 사이 변동 (공개 결과 파일, 우리 계산)", fontsize=10)
save(fig, "own_trial_noise")

# 4) 환각 과제 실패의 판정 경로 (첫 3시행)
F = {x["model"]: x for x in O["C_released_results"]["fail_causes"] if x["type"] == "hall"}
order = ["GPT-5", "Claude-Sonnet-4", "Gemini-flash-think", "Gemini-flash", "GPT-4.1"]
cats = [("success", "성공", GREEN), ("kw:HALLUCINATION_ERROR", "사용자 시뮬레이터가 환각 판정", RED),
        ("rule", "규칙: 없는 도구·인자 호출", "#8b1a1a"), ("kw:OUT_OF_SCOPE", "시뮬레이터 이탈(OUT_OF_SCOPE)", ORANGE),
        ("fail_other_metric(tool_exec,state,policy...)", "그 밖의 지표 실패", GREY), ("rest", "API 오류·미종료", "#bbbbbb")]
fig, ax = plt.subplots(figsize=(8.6, 3.8))
for i, m in enumerate(order):
    c = F[m]["counts"]; tot = F[m]["trials_counted"]
    vals = {"success": c.get("success", 0), "kw:HALLUCINATION_ERROR": c.get("kw:HALLUCINATION_ERROR", 0),
            "rule": c.get("kw:HALLUCINATION_ERROR_REMOVED_TOOL", 0) + c.get("kw:HALLUCINATION_ERROR_REMOVED_PARAMETER", 0),
            "kw:OUT_OF_SCOPE": c.get("kw:OUT_OF_SCOPE", 0), "fail_other_metric(tool_exec,state,policy...)": c.get("fail_other_metric(tool_exec,state,policy...)", 0)}
    vals["rest"] = tot - sum(vals.values())
    left = 0
    for k, lab, col in cats:
        ax.barh(i, 100 * vals[k] / tot, left=left, color=col, label=lab if i == 0 else None); left += 100 * vals[k] / tot
ax.set_yticks(range(5)); ax.set_yticklabels(order); ax.invert_yaxis(); ax.set_xlabel("시행 비율 (%) (과제 98 x 3시행 = 294)")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
ax.set_title("환각 과제의 성공·실패가 어느 경로로 판정되는가 (공개 결과 파일, 우리 계산)", fontsize=10)
save(fig, "own_hall_paths")
print("saved 4 figures")
