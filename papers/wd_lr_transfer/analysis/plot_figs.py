"""직접 그린 그래프 4장 (논문 그림이 아니라 fig_reads.json, wd_checks_results.json, transfer_metrics_results.json의 값으로 다시 그림).
논문 그림 1, 4, 5에서 읽은 값을 쓰므로 캡션에 "그림에서 읽은 값"을 적는다.
실행: MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python -I analysis/plot_figs.py  (matplotlib, 수 초)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
fr = json.load(open(os.path.join(HERE, "fig_reads.json")))
wc = json.load(open(os.path.join(HERE, "wd_checks_results.json")))
tm = json.load(open(os.path.join(HERE, "transfer_metrics_results.json")))
W = ["128", "256", "512", "1024", "2048"]
COL = ["#4c78c8", "#3aa6a0", "#6aa84f", "#e69138", "#c0392b"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=140, bbox_inches="tight")
    plt.close(fig)


# 1) LR 전이 곡선 (그림 1에서 읽은 값) + 최적 점 표시
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, (pn, title) in zip(axs, (("independent", "Independent WD"), ("standard", "Standard WD"), ("no_wd", "No weight decay"))):
    for w, c in zip(W, COL):
        cv = fr["fig1"]["panels"][pn]["curves"][w]["loss_by_grid_index"]
        xs = [1e-3 * 2 ** int(i) for i in cv]
        ys = [cv[i] for i in cv]
        ax.plot(xs, ys, "-o", ms=3, color=c, label=f"width {w}")
        i = min(cv, key=cv.get)
        ax.plot([1e-3 * 2 ** int(i)], [cv[i]], "k*", ms=9)
    ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("base learning rate")
    ax.set_ylim(2.7, 4.3)
axs[0].set_ylabel("final val loss (read from paper Fig. 1)")
axs[0].legend(fontsize=7)
fig.tight_layout()
save(fig, "own_transfer_curves.png")

# 2) 후회(가장 좁은 폭의 최적 LR을 그대로 쓸 때)와 격자 한 칸 비용, 잡음 대리
fig, ax = plt.subplots(figsize=(6.2, 3.4))
names = [("independent", "Independent WD"), ("standard", "Standard WD"), ("no_wd", "No WD")]
xw = np.arange(1, 5)
for k, (pn, lab) in enumerate(names):
    r = [tm["fig1"][pn]["regret_from_smallest"][w] for w in W[1:]]
    ax.bar(xw + (k - 1) * 0.26, r, 0.26, label=lab)
noise = tm["noise_proxy_quadratic_residual_sd"]["median"]
ax.axhline(noise, color="gray", ls="--", lw=1)
ax.text(4.45, noise + 0.002, f"curve-roughness proxy {noise:.3f}", ha="right", fontsize=7, color="gray")
ax.set_xticks(xw); ax.set_xticklabels(["256", "512", "1024", "2048"])
ax.set_xlabel("target width (LR tuned at width 128)"); ax.set_ylabel("loss regret of transferred LR")
ax.legend(fontsize=8)
save(fig, "own_regret.png")

# 3) 암묵적 warmup 배율 s_t: 그림 5에서 읽은 값 대 식 (28) 재귀(실제 일정) 대 식 (13)
s6 = wc["sec6_warmup_effect"]["fig5_setup"]
st = np.array(fr["fig5"]["s_t"])
T = 20000
tt = np.arange(T)
warm = 2000
sched = np.where(tt < warm, tt / warm, (T - tt) / (T - warm))
eta, lam, m = 4e-3, 0.1, 16
rho0 = 1 / np.sqrt(2048)


def rho2(etas, lam_):
    r = np.empty(len(etas) + 1); r[0] = rho0 ** 2
    for t in range(len(etas)):
        a = 1 - etas[t] * lam_
        r[t + 1] = a * a * r[t] + etas[t] ** 2
    return r


etab, etao = eta * sched, eta / m * sched
rb, ro = rho2(etab, lam), rho2(etao, m * lam)
with np.errstate(divide="ignore", invalid="ignore"):
    s_model = (etao / np.sqrt(ro[:-1])) / (etab / np.sqrt(rb[:-1]))
logprod = np.concatenate([[0.0], np.cumsum(2 * np.log(1 - etab * lam))])[:-1]
s13 = 1 / np.sqrt(1 + (m * m - 1) * np.exp(logprod))
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(st[:, 0], st[:, 1], color="#c0392b", lw=1, label="measured (read from paper Fig. 5, right)")
ax.plot(tt[50:], s_model[50:], color="k", lw=1.4, label="Eq. (28) recurrence, real LR schedule")
ax.plot(tt[50:], s13[50:], color="#3a7ca5", lw=1.2, ls="--", label="Eq. (13) decay-away factor")
ax.set_yscale("log", base=2); ax.set_xlabel("step"); ax.set_ylabel("s_t (relative update ratio)")
ax.set_xlim(0, 12000); ax.legend(fontsize=7, loc="lower right")
save(fig, "own_warmup_effect.png")

# 4) 정렬 비: 폭 128 대 2048 (그림 4에서 읽은 값), mu P 가정 sqrt(C)
f4 = fr["fig4"]["alignment_ratio"]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
for lab, c in (("fan_in_128", "#4c78c8"), ("fan_in_2048", "#e67e22")):
    a = np.array(f4[lab])
    axs[0].plot(a[:, 0], 2.0 ** a[:, 1], color=c, lw=0.9, label=lab.replace("fan_in_", "fan_in="))
axs[0].axhline(np.sqrt(128), color="#4c78c8", ls=":", lw=1); axs[0].axhline(np.sqrt(2048), color="#e67e22", ls=":", lw=1)
axs[0].set_yscale("log", base=2); axs[0].set_xscale("symlog", linthresh=100); axs[0].set_xlim(0, 20000)
axs[0].set_xlabel("step"); axs[0].set_ylabel("alignment ratio"); axs[0].legend(fontsize=7)
axs[0].set_title("dotted: muP assumption sqrt(C)", fontsize=8)
cells = [c for c in wc["sec4_alignment"]["one_step_sgd_alignment_phi0"]]
for C_, mk in ((256, "o"), (2048, "s")):
    cc = [c for c in cells if c["C"] == C_]
    B = [c["B"] for c in cc]
    axs[1].plot(B, [c["measured_mean"] for c in cc], mk, color="k", ms=4, label=f"C={C_} SGD one step (3 draws)")
    axs[1].plot(B, [c["adam_first_step_sign_update_alignment_mean"] for c in cc], mk, mfc="none", color="gray", ms=5, label=f"C={C_} sign update")
    Bs = np.logspace(0, 4.2, 60)
    axs[1].plot(Bs, np.sqrt(1 / C_ + 1 / Bs + 1 / (C_ * Bs)), "-", lw=0.8, label=f"C={C_} Eq. (25), phi=0")
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("batch size B"); axs[1].set_ylabel("update alignment")
axs[1].legend(fontsize=6)
fig.tight_layout()
save(fig, "own_alignment.png")
print("saved figures")
