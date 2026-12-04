"""우리가 그리는 그래프 5장. recompute_results.json, audit_results.json, fig4_results.json을 읽는다.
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
V = json.load(open("recompute_results.json"))
A = json.load(open("audit_results.json"))
F4 = json.load(open("fig4_results.json"))
os.makedirs("../report/figures", exist_ok=True)
RED, BLUE, GREY, GREEN, ORANGE = "#d95319", "#007acc", "#7f7f7f", "#5a9a3a", "#e69f00"


def save(fig, name):
    fig.savefig(f"../report/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# 1) pass^k 곡선: 공개 궤적 두 실행 + 논문 그림 4(gpt-4o)에서 읽은 값 + Jensen 하한
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, dom in zip(axes, ("retail", "airline")):
    for m, col in (("gpt-4o", BLUE), ("sonnet-3.5-new", RED)):
        c = V["passk_curves"][f"{m}/{dom}"]["curve"]
        ks = sorted(int(k) for k in c)
        y = [c[str(k)]["pass_hat"] for k in ks]
        lo = [c[str(k)]["ci95"][0] for k in ks]
        hi = [c[str(k)]["ci95"][1] for k in ks]
        n = V["passk_curves"][f"{m}/{dom}"]["n"]
        ax.plot(ks, y, "-o", color=col, label=f"{m} (공개 궤적, n={n})", ms=4)
        ax.fill_between(ks, lo, hi, color=col, alpha=0.15)
        p1 = y[0]
        ax.plot(ks, [p1**k for k in ks], ":", color=col, lw=1)
    if dom == "retail":
        g = F4["gpt-4o"]
        ks = sorted(int(k) for k in g["pass_hat_k"])
        ax.plot(ks, [g["pass_hat_k"][str(k)] / 100 for k in ks], "--", color=GREEN, label="논문 그림 4 gpt-4o (벡터에서 읽음)")
    else:
        ax.axhline(A["grading"]["gpt-4o/airline"]["no_op_baseline_pass1"], color=GREY, ls="-.", label="항상 human 이관(무동작) 기준선 0.38")
    ax.set_title(f"τ-{dom}: pass^k  (점선 = (pass^1)^k, 과제가 같은 난이도일 때)")
    ax.set_xlabel("k")
    ax.set_ylabel("pass^k")
    ax.set_ylim(0, 0.8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
save(fig, "own_passk_curves")

# 2) 무동작 기여 분해
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, dom in zip(axes, ("retail", "airline")):
    labels, noop, write = [], [], []
    for m in ("gpt-4o", "sonnet-3.5-new"):
        dec = A["grading"][f"{m}/{dom}"]["pass_hat_k_decomposition"]
        for k in ("1", "2", "4"):
            labels.append(f"{m.replace('sonnet-3.5-new', 'sonnet')}\npass^{k}")
            noop.append(dec[k]["noop_task_contribution"])
            write.append(dec[k]["write_task_contribution"])
    x = range(len(labels))
    ax.bar(x, noop, color=GREY, label="쓰기가 필요 없는 과제에서 얻은 몫(무동작도 통과)")
    ax.bar(x, write, bottom=noop, color=BLUE, label="쓰기가 필요한 과제에서 얻은 몫")
    ax.axhline(A["grading"][f"gpt-4o/{dom}"]["no_op_baseline_pass1"], color=RED, ls="--", lw=1, label="항상 이관 기준선")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 0.8)
    ax.set_title(f"τ-{dom}: pass^k를 두 몫으로 분해")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7)
save(fig, "own_noop_decomposition")

# 3) 과제별 성공 분포
import numpy as np  # noqa: E402

fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for ax, (m, dom) in zip(axes.flat, [("gpt-4o", "retail"), ("sonnet-3.5-new", "retail"), ("gpt-4o", "airline"), ("sonnet-3.5-new", "airline")]):
    h = A_h = V["heterogeneity"][f"{m}/{dom}"]
    n = h["n"]
    vals = [h["c_hist"][str(i)] for i in range(n + 1)]
    ax.bar(range(n + 1), vals, color=[RED if i == 0 else (GREEN if i == n else BLUE) for i in range(n + 1)])
    ax.set_xticks(range(n + 1))
    ax.set_xticklabels([f"{i}/{n}" for i in range(n + 1)], fontsize=7)
    ax.set_title(f"{m} τ-{dom}: 과제 {h['T']}개의 성공 횟수 c/n", fontsize=9)
    ax.set_ylabel("과제 수")
    ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
save(fig, "own_task_hist")

# 4) 표준오차가 n에 따라 어떻게 변하나 (retail, EB 모형)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, m in zip(axes, ("gpt-4o", "sonnet-3.5-new")):
    proj = V["variance"][f"{m}/retail"]["_projection_by_n"]
    ns = [3, 4, 8, 16, 32]
    for k, col in ((1, BLUE), (2, GREEN), (4, ORANGE), (8, RED)):
        ys = [proj[str(n)][str(k)]["se"] for n in ns if str(k) in proj[str(n)]]
        xs = [n for n in ns if str(k) in proj[str(n)]]
        ax.plot(xs, ys, "-o", color=col, label=f"pass^{k}", ms=4)
        ax.axhline(proj["32"][str(k)]["se_floor_n_inf"], color=col, ls=":", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.set_xlabel("과제당 시행 수 n")
    ax.set_ylabel("표준오차")
    ax.set_title(f"{m} τ-retail(T=115): n을 늘려도 점선(과제 표집 하한) 아래로 못 내려감", fontsize=8.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
save(fig, "own_se_vs_n")

# 5) 모델 비교 forest
fig, ax = plt.subplots(figsize=(7.5, 3.8))
tests = V["model_comparison"]["tests"]
for i, t in enumerate(tests):
    col = RED if t["p_holm"] < 0.05 else GREY
    ax.errorbar(t["diff"], i, xerr=[[t["diff"] - t["ci95"][0]], [t["ci95"][1] - t["diff"]]], fmt="o", color=col, capsize=3)
    ax.text(0.205, i, f"Holm p={t['p_holm']:.2f}", va="center", fontsize=8, color=col)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(tests)))
ax.set_yticklabels([f"τ-{t['domain']} pass^{t['k']}" for t in tests], fontsize=8)
ax.set_xlim(-0.2, 0.32)
ax.set_xlabel("sonnet-3.5-new − gpt-4o (같은 과제 짝 부트스트랩 95% 구간)")
ax.invert_yaxis()
ax.grid(alpha=0.3, axis="x")
save(fig, "own_model_compare")
print("figures written")
