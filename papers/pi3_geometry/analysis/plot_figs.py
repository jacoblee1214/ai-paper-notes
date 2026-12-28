"""pi3_checks_results.json, equivariance_toy_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib; 먼저 pi3_checks.py와 equivariance_toy.py를 실행)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
C = json.loads((HERE / "pi3_checks_results.json").read_text())
E = json.loads((HERE / "equivariance_toy_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_cd():
    """표 10의 CD 평균을 (Acc 평균 + Comp 평균)/2 와 비교한 상대 편차 (30칸 중 허용 오차 0.001 초과 10칸)."""
    rows = C["V1_cd_definition_table10_vs_tables2_3"]["mismatch_mean_gt_0.001"]
    labels = [f'{r["model"]} {r["dataset"].replace("(", "").replace(")", "").replace(chr(39), "")}' for r in rows]
    vals = [100 * r["rel_dev"] for r in rows]
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.barh([labels[i] for i in order], [vals[i] for i in order], color=[RED if abs(vals[i]) > 5 else ORANGE for i in order])
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("표 10 CD 평균 / ((Acc 평균 + Comp 평균)/2) - 1 (%)")
    ax.set_title("표 10과 표 2·3이 어긋나는 칸 (30칸 중 10칸, 허용 오차 0.001)")
    ax.grid(axis="x", color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "own_cd_check.png", dpi=170)
    plt.close(fig)


def fig_protocol():
    """같은 pi3 수치(85.90, 88.41)에 대해 VGGT 행을 pi3 논문의 재측정값으로 쓰는가, VGGT 논문 자기 보고로 쓰는가."""
    v = C["V2_table1_vs_table9_and_vggt_own"]["vggt_row_vs_vggt_paper"]
    cols = ["RealEstate10K AUC@30", "CO3Dv2 AUC@30"]
    own = [v["RE10K_AUC@30"]["VGGT_paper_own"], v["CO3Dv2_AUC@30"]["VGGT_paper_own"]]
    rerun = [v["RE10K_AUC@30"]["pi3_paper_rerun_of_VGGT"], v["CO3Dv2_AUC@30"]["pi3_paper_rerun_of_VGGT"]]
    pi3 = [v["RE10K_AUC@30"]["pi3_paper_pi3"], v["CO3Dv2_AUC@30"]["pi3_paper_pi3"]]
    x = np.arange(2)
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    b1 = ax.bar(x - w, rerun, w, color=GREY, label="VGGT (pi3 논문 표 1의 재측정)")
    b2 = ax.bar(x, own, w, color=BLUE, label="VGGT (VGGT 논문 표 1의 자기 보고)")
    b3 = ax.bar(x + w, pi3, w, color=RED, label="pi3 (표 1)")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cols)
    ax.set_ylim(60, 95)
    ax.set_ylabel("AUC@30")
    ax.set_title("같은 pi3 수치, 다른 VGGT 행: 격차 +8.28 대 +0.60 (RealEstate10K)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "own_protocol_gap.png", dpi=170)
    plt.close(fig)


def fig_equiv():
    """토이: 모든 24개 순열에서 등변 오차(상대, 로그). 순열 등변 구조와 기준 토큰 구조, 정밀도별."""
    e = E["E1_equivariance_error_all_24_perms"]
    dts = ["float64", "float32", "bfloat16"]
    x = np.arange(3)
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    eq = [max(e["pi3_equivariant"][d]["max_rel_err_pose"], e["pi3_equivariant"][d]["max_rel_err_points"], 1e-18) for d in dts]
    rf = [max(e["ref_based"][d]["max_rel_err_pose"], e["ref_based"][d]["max_rel_err_points"]) for d in dts]
    ax.bar(x - w / 2, eq, w, color=BLUE, label="순열 등변 (프레임 번호·기준 토큰 없음)")
    ax.bar(x + w / 2, rf, w, color=RED, label="기준 시점 방식 (첫 뷰에 기준 토큰·임베딩)")
    for xi, v in zip(x - w / 2, eq):
        ax.text(xi, v * 1.8, f"{v:.1e}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, rf):
        ax.text(xi, v * 1.8, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 20)
    ax.set_yticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1])
    ax.set_yticklabels(["1e-18", "1e-15", "1e-12", "1e-9", "1e-6", "1e-3", "1"])
    ax.set_xticks(x)
    ax.set_xticklabels(dts)
    ax.set_ylabel("phi(P x) 대 P phi(x) 최대 상대 오차")
    ax.set_title("무작위 가중치 토이(N=4, 24개 순열 전부): 식 2의 성립 여부")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(axis="y", color="#ddd", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "own_equivariance_toy.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_cd()
    fig_protocol()
    fig_equiv()
    print("ok")
