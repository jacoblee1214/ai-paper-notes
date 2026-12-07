"""recompute_results.json, figs_points.json에서 그래프 네 장을 그린다(../report/figures/own_*.png). CPU, 수 초."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
from matplotlib import font_manager
_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic") if f in _have] + ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(HERE / "recompute_results.json"))
F = json.load(open(HERE / "figs_points.json"))
BS = [1, 16, 64, 128]
C = {"8B": "#1f77b4", "70B": "#d62728", "Q": "#2ca02c"}


def fig_decay():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    allv = []
    for p in F["fig1"]:
        for name, pts in p["series"].items():
            y = [pts[str(b)] for b in BS]
            allv.append(y)
            ax[0].plot(BS, y, color="#999999", lw=0.7, alpha=0.6)
    m = np.mean(allv, axis=0)
    ax[0].plot(BS, m, color="black", lw=2.4, marker="o", label=f"39개 계열 평균 ({m[0]:.2f} → {m[-1]:.2f})")
    ax[0].axhline(1.0, color="red", ls=":", lw=1)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(BS); ax[0].set_xticklabels(BS)
    ax[0].set_xlabel("배치 크기"); ax[0].set_ylabel("속도 향상 (처리량 비)")
    ax[0].set_title("논문 Fig. 1 점 39계열(PDF 벡터에서 읽음)"); ax[0].legend(loc="upper right")
    # (b) 8B와 70B EAGLE의 S(B)/S(1)과 roofline 모형 ρ(1)/ρ(B)
    ret = {"8B": [], "70B": []}
    for p in F["fig1"]:
        if "EAGLE" in p["series"] and p["panel"].split()[0] in ("Llama3.1-8B", "Llama3-70B"):
            k = "8B" if p["panel"].startswith("Llama3.1-8B") else "70B"
            s = p["series"]["EAGLE"]
            ret[k].append([s[str(b)] / s["1"] for b in BS])
    for k in ret:
        ax[1].plot(BS, np.mean(ret[k], axis=0), color=C[k], marker="o", lw=2, label=f"측정 EAGLE, Llama {k} (4개 데이터셋 평균)")
    A_FIX, B_TOK, A_KV, D_FIX, OVH = 5.88590713e-03, 2.10103129e-05, 3.92645679e-08, 2.13526175e-03, 1.20683946e-03
    a70, b70, c70 = R["D_roofline"]["70B_extrapolated"]["a_ms"] / 1e3, R["D_roofline"]["70B_extrapolated"]["b_us"] / 1e6, R["D_roofline"]["70B_extrapolated"]["c_per_kv_token"]
    Bs = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    def rho(a, b, c, B, L=300, k=3):
        return (a + b * B * (k + 1) + c * B * L + D_FIX + OVH) / (a + b * B + c * B * L + OVH)
    for k, (a, b, c) in {"8B": (A_FIX, B_TOK, A_KV), "70B": (a70, b70, c70)}.items():
        ax[1].plot(Bs, rho(a, b, c, 1) / rho(a, b, c, Bs), color=C[k], ls="--", lw=1.5, label=f"roofline 모형 ρ(1)/ρ(B), {k}")
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(BS); ax[1].set_xticklabels(BS)
    ax[1].set_xlabel("배치 크기"); ax[1].set_ylabel("S(B) / S(1)")
    ax[1].set_title("가속 유지율: 측정(실선) 대 모형(점선, E 고정)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_batch_decay.png", dpi=160); plt.close(fig)


def fig_sim():
    f20 = {p["panel"]: p["series"] for p in F["fig1"]}
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), sharey=False)
    for a, ds in zip(ax, ("GSM8K", "CNN/DailyMail", "ShareGPT", "InstructCoder")):
        sim = R["B_sim"][ds]
        xs = [1, 8, 16, 32, 64, 128]
        a.plot(xs, [sim["eagle_k3"][str(b)] for b in xs], "o-", color="#ff7f0e", label="모형(저자 시뮬레이터 재현), 고정 k=3")
        a.plot(xs, [sim["eagle_oracle"][str(b)] for b in xs], "*:", color="#d62728", label="모형 오라클")
        meas = f20[f"Llama3.1-8B {ds}"]["EAGLE-3"]
        a.plot(BS, [meas[str(b)] for b in BS], "^-", color="#2ca02c", label="측정 EAGLE-3 (Fig. 1)")
        a.axhline(1, color="gray", ls=":", lw=1)
        a.set_xscale("log", base=2); a.set_xticks(xs); a.set_xticklabels(xs, fontsize=7)
        a.set_title(ds, fontsize=10); a.set_xlabel("배치 크기")
    ax[0].set_ylabel("속도 향상"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "own_sim_vs_measured.png", dpi=160); plt.close(fig)


def fig_oracle():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    dss = ["InstructCoder", "ShareGPT", "GSM8K", "CNN/DailyMail"]
    x = np.arange(len(dss)); w = 0.2
    for i, (key, lab, col) in enumerate([("combined_oracle", "공개 시뮬레이터 코드(n-gram 초안 비용만), v2 Fig. 12", "#d62728"),
                                         ("combined_oracle_winner_auth", "EAGLE가 이기는 위치에 EAGLE 초안 비용(우리 재현)", "#ff7f0e"),
                                         ("eagle_oracle", "Oracle EAGLE3", "#2ca02c")]):
        ax[0].bar(x + (i - 1) * w, [R["B_sim"][d][key]["1"] for d in dss], w, label=lab, color=col)
    for d, xi in zip(dss, x):
        for c in R["B_combined_vs_fig10"]:
            if c["dataset"] == d and c["bs"] == 1:
                ax[0].plot([xi], [c["fig10_proceedings"]], marker="*", ms=13, color="black", ls="none",
                           label="proceedings Fig. 10의 별(bs=1)" if d == "InstructCoder" else None)
    ax[0].set_xticks(x); ax[0].set_xticklabels(dss, fontsize=8); ax[0].set_ylabel("속도 향상 (bs=1)")
    ax[0].set_title("결합 오라클 상한(bs=1): 초안 비용 모형에 따른 차이"); ax[0].legend(fontsize=7)
    by = R["E_adaptive"]["by_bs"]
    xs = [1, 8, 16, 32, 64, 128]
    ax[1].bar(range(len(xs)), [by[str(b)]["mean_adaptive_minus_k3"] for b in xs], color="#9467bd")
    ax[1].set_xticks(range(len(xs))); ax[1].set_xticklabels(xs)
    ax[1].set_xlabel("배치 크기"); ax[1].set_ylabel("적응 휴리스틱 − 고정 k=3 (8개 패널 평균)")
    ax[1].set_title("적응 제안 길이(Fig. 8, 17)의 이득은 작은 배치에서만")
    fig.tight_layout(); fig.savefig(OUT / "own_oracle_checks.png", dpi=160); plt.close(fig)


def fig_roofline():
    A_FIX, B_TOK, A_KV = 5.88590713e-03, 2.10103129e-05, 3.92645679e-08
    Bs = np.logspace(0, np.log10(512), 60)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for tok, col in ((1, "#1f77b4"), (4, "#ff7f0e"), (6, "#2ca02c"), (21, "#d62728")):
        share = B_TOK * Bs * tok / (A_FIX + B_TOK * Bs * tok)
        ax[0].plot(Bs, share, color=col, label=f"검증 {tok}토큰/요청" + (" (기준선)" if tok == 1 else ""))
    ax[0].axhline(0.5, color="gray", ls=":", lw=1)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("배치 크기 B"); ax[0].set_ylabel("연산 항 / (가중치 읽기 + 연산)")
    ax[0].set_title("Llama3.1-8B, H100: 적합 계수로 본 연산 한계 진입"); ax[0].legend(fontsize=8)
    for L, col in ((300, "#1f77b4"), (2000, "#ff7f0e"), (8000, "#2ca02c")):
        S = R["G_scope"]["S_model_E2.394_by_context_L"][str(L)]
        ax[1].plot(BS, [S[str(b)] for b in BS], "o-", color=col, label=f"문맥 L={L}")
    ax[1].axhline(1, color="gray", ls=":", lw=1)
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(BS); ax[1].set_xticklabels(BS)
    ax[1].set_xlabel("배치 크기"); ax[1].set_ylabel("모형 속도 향상 (E = 2.394)")
    ax[1].set_title("긴 문맥에서는 KV 읽기가 완충(모형 상한, 미검증)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_roofline.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_decay(); fig_sim(); fig_oracle(); fig_roofline()
    print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
