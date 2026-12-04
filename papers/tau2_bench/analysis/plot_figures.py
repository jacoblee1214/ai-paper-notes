"""우리가 그리는 그래프 6장. recompute_results.json, audit_results.json과 .scratch/compact(보상)를 읽는다. 논문 그림은 쓰지 않는다.
실행: python3 -I analysis/plot_figures.py  (matplotlib)"""
import json, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import *

for f in ["/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
V = json.load(open(HERE / "recompute_results.json"))
AU = json.load(open(HERE / "audit_results.json"))
A = load_all()
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) 텔레콤 pass^1: 네 모드 (원본 정책), 과제 부트스트랩 95% 구간
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
modes = [("default", "default\n(사용자와 대화)"), ("no-user", "no-user\n(티켓+전 도구)"), ("op", "oracle plan\n(+사용자)"), ("no-user-op", "oracle plan\n(사용자 없음)")]
for ax, m, col in zip(axes, ("gpt-4.1", "o4-mini"), (BLUE, ORANGE)):
    ys, lo, hi = [], [], []
    for mode, _ in modes:
        _, M = reward_matrix(A[(m, "telecom", mode)])
        per = M.mean(1)
        l, h = boot_ci(per, B=4000)
        ys.append(per.mean()); lo.append(per.mean() - l); hi.append(h - per.mean())
    ax.bar(range(4), ys, yerr=[lo, hi], color=[col, col, GREY, GREY], capsize=3, alpha=0.9)
    for i, y in enumerate(ys): ax.text(i, y + hi[i] + 0.02, f"{y:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in modes], fontsize=8)
    ax.set_title(f"{m}: telecom pass^1 (114과제 x 4회, 막대 = 과제 부트스트랩 95%)", fontsize=9)
    ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 1.15)
axes[0].set_ylabel("pass^1")
save(fig, "own_modes")

# 2) 수정 가능한 과제에서 시행의 결말 (성공 / 이관하고 실패 / 그 밖의 실패)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
T = AU["telecom_transfer_behavior"]
for ax, m in zip(axes, ("gpt-4.1", "o4-mini")):
    succ, tf, ot = [], [], []
    for mode, _ in modes:
        r = T[f"{m}|telecom|{mode}"]
        n = r["fixable_sims"]
        s = r["pass_fixable"]; f_ = r["fail_with_transfer"] / n
        succ.append(s); tf.append(f_); ot.append(1 - s - f_)
    x = np.arange(4)
    ax.bar(x, succ, color=GREEN, label="통과")
    ax.bar(x, tf, bottom=succ, color=RED, label="에이전트가 human 이관을 부르고 실패")
    ax.bar(x, ot, bottom=np.array(succ) + np.array(tf), color=GREY, label="그 밖의 실패")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in modes], fontsize=8)
    ax.set_title(f"{m}: 수정 가능한 94과제(376시행)의 결말", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("시행 비율"); axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(1.1, -0.18), ncol=3)
save(fig, "own_outcomes")

# 3) 과제 구성: 모집단 2,285 대 표본 114 (이관 과제 비율, 부분과제 의도)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
pop = V["population"]
fr_pop = [pop["by_intent"][k] / pop["n"] for k in ("service_issue", "mobile_data_issue", "mms_issue")]
fr_s = [29 / 114, 36 / 114, 49 / 114]
x = np.arange(3); w = 0.38
axes[0].bar(x - w / 2, fr_pop, w, color=GREY, label="모집단 2,285")
axes[0].bar(x + w / 2, fr_s, w, color=BLUE, label="표본 114 (평가에 쓰임)")
for i, (a, b) in enumerate(zip(fr_pop, fr_s)):
    axes[0].text(i - w / 2, a + 0.01, f"{a:.0%}", ha="center", fontsize=8); axes[0].text(i + w / 2, b + 0.01, f"{b:.0%}", ha="center", fontsize=8)
axes[0].set_xticks(x); axes[0].set_xticklabels(["service", "mobile_data", "mms"]); axes[0].set_title("의도별 비중: 구간(의도 x 부분과제 수 x 페르소나)별 최대 3개 표집", fontsize=9)
axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)
tr = V["transfer_share"]
axes[1].bar([0, 1], [tr["pop_rate"], tr["sample_rate"]], color=[GREY, RED])
axes[1].text(0, tr["pop_rate"] + 0.005, f"{tr['pop_ge2']}\n= {tr['pop_rate']:.1%}", ha="center", fontsize=9)
axes[1].text(1, tr["sample_rate"] + 0.005, f"{tr['sample']}\n= {tr['sample_rate']:.1%}", ha="center", fontsize=9)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels(["모집단(부분과제 2개 이상)", "표본 114"]); axes[1].set_ylim(0, 0.25)
axes[1].set_title("'이관이 정답'인 과제의 비중", fontsize=9); axes[1].grid(axis="y", alpha=0.3)
save(fig, "own_task_composition")

# 4) 무동작·상수 정책 기준선
fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
for ax, dom in zip(axes[:2], ("airline", "retail")):
    ms = ["gpt-4.1", "o4-mini", "claude-3.7", "gpt-4.1-mini"]
    p_no = [AU["baselines"][f"{dom}_{m}"]["pass1_noop_tasks"] for m in ms]; p_ot = [AU["baselines"][f"{dom}_{m}"]["pass1_other"] for m in ms]
    x = np.arange(4)
    ax.bar(x - 0.2, p_no, 0.4, color=ORANGE, label="쓰기·전달 정보가 필요 없는 과제")
    ax.bar(x + 0.2, p_ot, 0.4, color=BLUE, label="그 밖의 과제")
    ax.axhline(AU["baselines"][f"{dom}_paper_time"]["rate"], color=GREY, ls="--", label=f"무동작 통과 {AU['baselines'][dom + '_paper_time']['noop_pass']}/{AU['baselines'][dom + '_paper_time']['n']}")
    ax.set_xticks(x); ax.set_xticklabels(ms, fontsize=7.5, rotation=15); ax.set_title(f"{dom}(논문 시점 과제) pass^1", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7)
tb = AU["baselines"]["telecom"]
axes[2].bar([0, 1], [0.0, tb["always_transfer_rate"]], color=[GREY, RED])
axes[2].text(0, 0.01, "0/94", ha="center", fontsize=9); axes[2].text(1, tb["always_transfer_rate"] + 0.01, "20/114", ha="center", fontsize=9)
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["무동작", "항상 즉시 이관"]); axes[2].set_title("telecom 상수 정책 통과율(소스 정독)", fontsize=9); axes[2].grid(axis="y", alpha=0.3)
axes[0].set_ylabel("pass^1")
save(fig, "own_noop_baselines")

# 5) 정정이 건드린 과제와 그렇지 않은 과제의 pass^1
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, dom in zip(axes, ("airline", "retail")):
    sub = AU["task_fixes"][dom]["subset"]
    ms = list(sub)
    ch = [sub[m]["pass1_changed"] for m in ms]; un = [sub[m]["pass1_unchanged"] for m in ms]
    x = np.arange(len(ms))
    ax.bar(x - 0.2, ch, 0.4, color=RED, label=f"정정된 과제 (n={sub[ms[0]]['n_changed']})")
    ax.bar(x + 0.2, un, 0.4, color=BLUE, label=f"정정 없음 (n={sub[ms[0]]['n_unchanged']})")
    ax.set_xticks(x); ax.set_xticklabels(ms, fontsize=8); ax.set_title(f"{dom}: 논문 시점 결과를 현재 과제와 대조", fontsize=9); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7.5)
axes[0].set_ylabel("pass^1 (과제 평균)")
save(fig, "own_task_fixes")

# 6) 사용자가 끝냈다(STOP)고 했는데 상태 오라클은 실패인 비율
fig, ax = plt.subplots(figsize=(8.5, 4.0))
rows = [r for r in AU["user_stop_vs_oracle"] if r["domain"] in ("airline", "retail", "telecom")]
ms = ["gpt-4.1", "o4-mini", "claude-3.7", "gpt-4.1-mini"]
w = 0.26
for j, (dom, col) in enumerate((("airline", RED), ("retail", ORANGE), ("telecom", GREEN))):
    ys = []; es = []
    for m in ms:
        r = [x for x in rows if x["agent"] == m and x["domain"] == dom]
        if r: ys.append(r[0]["p_reward0_given_stop"]); es.append(r[0]["wilson"])
        else: ys.append(np.nan); es.append([np.nan, np.nan])
    ys = np.array(ys); es = np.array(es)
    ax.bar(np.arange(4) + (j - 1) * w, ys, w, color=col, label=dom, yerr=[ys - es[:, 0], es[:, 1] - ys], capsize=2)
ax.set_xticks(np.arange(4)); ax.set_xticklabels(ms, fontsize=8)
ax.set_ylabel("P(보상 0 | 사용자 STOP)"); ax.set_title("사용자 시뮬레이터가 '끝났다'고 한 시행 중 상태 오라클이 실패시킨 비율 (Wilson 95%)", fontsize=9)
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
save(fig, "own_stop_vs_oracle")
print("ok")
