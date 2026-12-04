"""우리가 그리는 그래프 4장. recompute_results.json을 읽는다. 실행: cd analysis && python3 plot_figures.py"""
import json
import os
from math import sqrt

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
V = json.load(open("recompute_results.json"))
os.makedirs("../report/figures", exist_ok=True)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) HumanEval-Py: 실행별 정확도와 논문의 두 수치
he = V["humaneval_py"]["runs"]
labels = [("기준선 A\n(simple_test_run)", "baseline_A_simple_test_run", "#9bbb59"),
          ("기준선 B\n(simple_human_eval_py_logging)", "baseline_B_simple_human_eval_py_logging", "#9bbb59"),
          ("Reflexion\n(main)", "reflexion_main", "#c0504d"),
          ("Reflexion\n(ucs_with_output)", "reflexion_ucs_with_output", "#c0504d"),
          ("Reflexion\n(random_sampling)", "reflexion_ucs_random_sampling", "#c0504d")]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for i, (lab, key, col) in enumerate(labels):
    r = he[key]
    lo, hi = r["wilson"]
    ax.errorbar(i, r["pct"], yerr=[[r["pct"] - lo], [hi - r["pct"]]], fmt="o", color=col, capsize=4)
    ax.annotate(f"{r['k']}/164", (i, r["pct"]), textcoords="offset points", xytext=(8, -3), fontsize=8)
ax.axhline(80.1, ls="--", color="#4f81bd", lw=1)
ax.text(4.45, 80.4, "논문 표 1의 GPT-4 80.1", ha="right", fontsize=8, color="#4f81bd")
ax.axhline(91.0, ls="--", color="#c0504d", lw=1)
ax.text(-0.4, 91.4, "논문의 Reflexion 91.0", ha="left", fontsize=8, color="#c0504d")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels([l[0] for l in labels], fontsize=7)
ax.set_ylabel("HumanEval 통과율 (%, 164문항, Wilson 95%)")
ax.set_ylim(72, 97)
ax.grid(axis="y", alpha=.3)
ax.set_title("HumanEval Python: 공개 로그의 실행별 정확도", fontsize=10)
save(fig, "own_humaneval_runs")

# 2) ALFWorld: 환경별 누적 성공
A = V["alfworld"]["curves"]
fig, ax = plt.subplots(figsize=(6.0, 3.9))
for name, key, col in [("기준선(메모리 없음)", "base_k", "#4f81bd"), ("Reflexion", "reflexion_k", "#c0504d")]:
    ks = A[key]
    xs = list(range(len(ks)))
    ys = [100 * k / 134 for k in ks]
    lo = [wilson(k, 134)[0] for k in ks]
    hi = [wilson(k, 134)[1] for k in ks]
    ax.plot(xs, ys, "-o", color=col, label=name, ms=3.5)
    ax.fill_between(xs, lo, hi, color=col, alpha=.12)
ax.set_xlabel("시행 번호(0이 첫 시행)")
ax.set_ylabel("누적 해결 환경 비율 (%, 134개)")
ax.set_ylim(55, 101)
ax.grid(alpha=.3)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("ALFWorld 134개: 시행별 누적 성공 (시행 0은 두 로그가 같음)", fontsize=10)
save(fig, "own_alfworld_curves")

# 3) HotPotQA: 통제 조건 곡선
C = V["hotpotqa"]["curves"]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.5), sharey=False)
panels = [
    ("ReAct", [("기준선(재시도)", "react_base", "#4f81bd"), ("Reflexion", "react_reflexion", "#c0504d")]),
    ("CoT, 문맥 없음", [("기준선(재시도)", "cot_nocontext_base", "#4f81bd"), ("직전 시도만", "cot_nocontext_lasttrial", "#9bbb59"),
                      ("Reflexion", "cot_nocontext_reflexion", "#c0504d"), ("직전+반성", "cot_nocontext_lasttrial_reflexion", "#8064a2")]),
    ("CoT(GT), 정답 문맥 제공", [("직전 시도만", "cot_gt_lasttrial", "#9bbb59"), ("Reflexion", "cot_gt_reflexion", "#c0504d"),
                              ("직전+반성", "cot_gt_lasttrial_reflexion", "#8064a2")]),
]
for ax, (title, lines) in zip(axes, panels):
    for lab, key, col in lines:
        ys = C[key]
        ax.plot(range(1, len(ys) + 1), ys, "-o", ms=3, color=col, label=lab)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("시행", fontsize=8)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
axes[0].set_ylabel("누적 정답 수 (100문항)", fontsize=8)
fig.suptitle("HotPotQA 100문항: 반성 대 재시도 대 직전 시도 기억", fontsize=10)
fig.tight_layout()
save(fig, "own_hotpotqa_controls")

# 4) 표 2 재현: 반복 상한 도달 여부로 나눈 정답률
T = V["table2_reproduction"]
names = list(T)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
w = 0.36
for j, (lab, key, col) in enumerate([("상한 전에 끝남(자기 테스트 통과로 해석)", "not_at_cap", "#9bbb59"), ("상한 도달(자기 테스트 실패로 해석)", "at_cap", "#c0504d")]):
    for i, n in enumerate(names):
        k = T[n][f"{key}_correct"]
        m = T[n][f"{key}_n"]
        p = 100 * k / m
        lo, hi = wilson(k, m)
        x = i + (j - 0.5) * w
        ax.bar(x, p, w, color=col, label=lab if i == 0 else None, alpha=.85)
        ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], fmt="none", color="black", capsize=3, lw=1)
        ax.text(x, hi + 1.5, f"{k}/{m}", ha="center", fontsize=7)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
ax.set_ylabel("최종 풀이가 숨은 테스트를 통과한 비율 (%)")
ax.set_ylim(0, 112)
ax.legend(fontsize=7, loc="lower left")
ax.grid(axis="y", alpha=.3)
ax.set_title("표 2 재현: 자기 테스트의 통과 여부별 정답률 (Wilson 95%)", fontsize=10)
save(fig, "own_table2_cap")
print("ok")
