"""우리가 그리는 그래프 4장. recompute_tables_results.json과 recompute_trajs_results.json을 읽는다.
실행: cd analysis && python3 -I plot_figures.py  (matplotlib)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
T = json.load(open("recompute_tables_results.json"))
J = json.load(open("recompute_trajs_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 표 3: 에이전트별 (오류 있음 - 없음) 해결률 차이와 Newcombe 95% 구간
rows = T["T3"]["rows"]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for i, r in enumerate(rows):
    lo, hi = r["newcombe_pp"]
    col = GREEN if lo > 0 else (RED if hi < 0 else GREY)
    ax.plot([lo, hi], [i, i], color=col, lw=2)
    ax.plot(r["diff_pp"], i, "o", color=col)
ax.axvline(0, color="black", lw=0.8)
ax.axvline(T["T3"]["pooled"]["diff_pp"], color=BLUE, ls="--", lw=1)
ax.text(T["T3"]["pooled"]["diff_pp"] + 0.4, len(rows) - 0.4, "합친 값 +0.19%p", color=BLUE, fontsize=8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["agent"] for r in rows])
ax.set_xlabel("해결률 차이 (오류 있는 과제 - 없는 과제, %p), 95% 구간")
ax.set_title("표 3: 에이전트별 방향이 갈린다 (구간이 0을 지나지 않는 곳은 2개, Holm 뒤 0개)", fontsize=9)
ax.invert_yaxis()
save(fig, "own_table3_forest")

# 2) 길이 통제: 왼쪽 단계 사분위별 오류 있는 비율과 해결률, 오른쪽 로지스틱 계수(오류 수)
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2))
ax = axs[0]
q = J["err_share_by_steps_quartile"]
labs = list(q)
ax.bar([i - 0.2 for i in range(4)], [100 * q[k]["share_with_err"] for k in labs], 0.4, color=ORANGE, label="오류가 한 번이라도 있는 비율")
ax.bar([i + 0.2 for i in range(4)], [q[k]["resolved_pct"] for k in labs], 0.4, color=BLUE, label="해결률")
ax.set_xticks(range(4)); ax.set_xticklabels([f"단계 수 {k}" for k in labs])
ax.set_ylabel("%"); ax.set_ylim(0, 85); ax.legend(fontsize=8, loc="upper left")
ax.set_title("궤적이 길수록 오류가 늘고 해결률은 내려간다 (4개 에이전트 1,999궤적)", fontsize=9)
ax = axs[1]
reg = J["logit_cluster_by_task"]
items = [("오류 수(log)만", reg["M2_log1p_err+agentFE"]["log1p_err"]),
         ("오류 수(log), 단계 수 통제", reg["M4_log1p_err+logsteps+agentFE"]["log1p_err"]),
         ("오류 유무만", reg["M1_anyerr+agentFE"]["anyerr"]),
         ("오류 유무, 단계 수 통제", reg["M5_anyerr+logsteps+agentFE"]["anyerr"])]
for i, (nm, d) in enumerate(items):
    col = GREEN if d["coef"] - 1.96 * d["se"] > 0 else (RED if d["coef"] + 1.96 * d["se"] < 0 else GREY)
    ax.plot([d["coef"] - 1.96 * d["se"], d["coef"] + 1.96 * d["se"]], [i, i], color=col, lw=2)
    ax.plot(d["coef"], i, "o", color=col)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(range(4)); ax.set_yticklabels([n for n, _ in items], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("해결의 로그 오즈 계수 (에이전트 고정효과, 과제 군집 표준오차, 95%)")
ax.set_title("단계 수를 통제하면 부호가 뒤집힌다", fontsize=9)
fig.subplots_adjust(wspace=0.85)
save(fig, "own_length_control")

# 3) 그림 2: 논문(8개 에이전트) 대 우리 재구성(4개 에이전트, 구간별 Wilson)
fig, ax = plt.subplots(figsize=(7.6, 4.4))
labs = ["0", "1-2", "3-5", "6-10", "11-15", "16-20", "20+"]
paper = {"0": 54.4, "1-2": 58.6, "3-5": 54.9, "6-10": 52.1, "11-15": 37.2, "16-20": 28.0, "20+": 22.6}
A = J["Fig2_repro"]["ALL"]
for i, l in enumerate(labs):
    a = A[l]
    ax.plot([i, i], a["wilson"], color=BLUE, lw=2)
    ax.plot(i, a["pct"], "o", color=BLUE, label="우리 재구성(4개 에이전트, Wilson 95%)" if i == 0 else None)
    ax.plot(i + 0.12, paper[l], "s", color=ORANGE, label="논문 그림 2(8개 에이전트, 본문 수치)" if i == 0 else None)
    ax.text(i, a["wilson"][1] + 1.5, f"n={a['n']}", ha="center", fontsize=8, color=GREY)
ax.set_xticks(range(7)); ax.set_xticklabels(labs)
ax.set_xlabel("궤적당 오류 수 구간"); ax.set_ylabel("해결률 (%)")
ax.set_ylim(0, 78); ax.legend(fontsize=8, loc="lower left")
ax.set_title("그림 2의 꼬리(11개 이상)는 구간별 n이 수십 개라 구간이 넓다", fontsize=9)
save(fig, "own_fig2_repro")

# 4) 표 7: 오류 유형별 실패율 Wilson 구간 대 전체 미해결률 45.5%
t7 = sorted(T["T7"]["rows"], key=lambda r: r["rate_calc"])
base = T["T7"]["base_fail_all"]
fig, ax = plt.subplots(figsize=(7.6, 5.2))
for i, r in enumerate(t7):
    lo, hi = r["wilson_pct"]
    ax.plot([lo, hi], [i, i], color=GREY, lw=2)
    ax.plot(r["rate_calc"], i, "o", color=BLUE)
ax.axvline(base, color=RED, ls="--", lw=1)
ax.text(base + 0.5, -0.9, f"전체 미해결률 {base}%", color=RED, fontsize=8)
ax.set_yticks(range(len(t7))); ax.set_yticklabels([f"{r['name']} (n={r['tot']})" for r in t7], fontsize=7.5)
ax.set_xlabel("실패율 % (표 7, Wilson 95%)"); ax.set_xlim(0, 100)
ax.set_title("표 7: 17개 유형 모두 Holm 뒤 전체 미해결률과 구분되지 않는다", fontsize=9)
save(fig, "own_table7_wilson")
print("saved 4 figures")
