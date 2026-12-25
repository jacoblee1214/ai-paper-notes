"""recompute_results.json 에서 우리가 그리는 그래프 세 장을 report/figures/ 에 쓴다 (matplotlib 필요).

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text(encoding="utf-8"))
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(cand == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
C_INT, C_SEN, C_REF = "#1f5fae", "#d9822b", "#555555"


def fig_general():
    g = R["general_capability_table14"]
    labels = ["VideoMME", "MVBench", "MMMU", "VM 지각", "VM 이해", "VM 적응", "6열 평균"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, col, title in ((axes[0], "Intern", C_INT, "InternVL3.5-8B -> SpatioLM"), (axes[1], "Sense", C_SEN, "SenseNovaSI-8B -> SpatioLM")):
        rows = g[key]["per_column"]
        ds = [r["diff"] for r in rows] + [g[key]["avg_diff"]]
        se0 = [r["se_rho0.0"] for r in rows] + [g[key]["avg_se_rho0.0"]]
        se5 = [r["se_rho0.5"] for r in rows] + [g[key]["avg_se_rho0.5"]]
        ys = list(range(len(ds)))[::-1]
        ax.axvspan(-g[key]["paper_margin_pts_4pct"], g[key]["paper_margin_pts_4pct"], color="#cfe8cf", alpha=0.6, label="논문 '4% 이내'를 점으로 환산한 한계")
        for y, d, s0, s5 in zip(ys, ds, se0, se5):
            ax.plot([d - 1.645 * s0, d + 1.645 * s0], [y, y], color=col, lw=2, alpha=0.35)
            ax.plot([d - 1.645 * s5, d + 1.645 * s5], [y, y], color=col, lw=3.5)
            ax.plot(d, y, "o", color=col)
        ax.axvline(0, color=C_REF, lw=0.8)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels)
        ax.set_xlabel("SpatioLM - 기반 모델 (점)")
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-18, 28)
        ax.grid(axis="x", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("표 14 일반 능력: 90% 구간(연한 선 = 문항 상관 0, 진한 선 = 0.5). 초록 띠 안에 구간이 들어가야 동등", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "own_general.png", dpi=150)
    plt.close(fig)


def fig_domain():
    d = R["depth_domain_split"]
    items = [("Sense_MD-S", ["SUN RGB-D", "NYU-v2", "Waymo"]), ("Sense_MD-M", ["NRGBD", "ScanNet", "KITTI"]),
             ("Intern_MD-S", ["SUN RGB-D", "NYU-v2", "Waymo"]), ("Intern_MD-M", ["NRGBD", "ScanNet", "KITTI"])]
    colors = {"unseen": "#1f5fae", "train": "#c0392b", "near(vKITTI2, Waymo)": "#d9822b"}
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, (k, names) in zip(axes, items):
        v = d[k]
        for i, n in enumerate(names):
            ax.bar(i, v["gains"][n], color=colors[v["domain"][n]])
            ax.text(i, v["gains"][n] + 1.5, f"{v['gains'][n]:+.1f}", ha="center", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=8, rotation=15)
        ax.set_title(k.replace("_", " ") + f"  (평균 {v['avg_gain']:+.1f})", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("delta<1.25 증가 (점)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, ["학습에 쓰지 않은 데이터셋", "학습에 쓴 데이터셋", "학습 도메인과 가까움(주행)"], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("표 10: 기반 모델 대비 증가량을 데이터셋별로 분해. 평균 증가의 약 78%가 한 데이터셋(SenseNova 변형)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(FIG / "own_domain.png", dpi=150)
    plt.close(fig)


def fig_vsi():
    v = R["vsi_bench_diffs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    cols = ["count", "abs_dist", "obj_size", "room_size", "rel_dist", "rel_dir", "route", "order"]
    nm = ["개수", "절대거리", "물체크기", "방크기", "상대거리", "상대방향", "경로", "출현순서"]
    for off, (k, c, lab) in zip((-0.15, 0.15), (("SenseNovaSI-8B(base)|SpatioLM-SenseNovaSI-8B", C_SEN, "SenseNovaSI -> SpatioLM"),
                                              ("InternVL3.5-8B(base)|SpatioLM-InternVL3.5-8B", C_INT, "InternVL3.5 -> SpatioLM"))):
        pt = v[k]["rho0.0"]["per_task"]
        xs = [i + off for i in range(8)]
        ax.errorbar(xs, [pt[x]["diff"] for x in cols], yerr=[1.96 * pt[x]["se"] for x in cols], fmt="o", color=c, capsize=3, label=lab)
    ax.axhline(0, color=C_REF, lw=0.8)
    ax.set_xticks(range(8))
    ax.set_xticklabels(nm, fontsize=8)
    ax.set_ylabel("VSI-Bench 과제별 변화 (점), 95% 구간(상관 0)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("표 2: 과제별 개선", fontsize=10)
    ax = axes[1]
    ab = R["ablations"]
    steps = ab["table5_steps"][:4] + ab["lora"] + ab["attention"]
    labs = ["SV 모듈만", "+VTS", "+DGS", "DGS -> +VTS", "LoRA -> 전체", "self -> alt attn"]
    ds = [s["diff"] for s in steps]
    se = [abs(s["diff"] / s["z_rho0.0"]) for s in steps]
    ys = list(range(len(ds)))[::-1]
    ax.errorbar(ds, ys, xerr=[1.96 * s for s in se], fmt="o", color=C_INT, capsize=3)
    ax.axvline(0, color=C_REF, lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labs, fontsize=8)
    ax.set_xlabel("VSI-Bench 평균 변화 (점), 95% 구간(상관 0)")
    ax.set_title("표 5, 12, 7: 절제 한 단계", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "own_vsi.png", dpi=150)
    plt.close(fig)


fig_general()
fig_domain()
fig_vsi()
print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
