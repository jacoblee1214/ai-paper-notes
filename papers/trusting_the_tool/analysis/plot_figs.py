"""trust_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (numpy, matplotlib)
논문 그림은 쓰지 않는다. 값은 논문 표 3과 저자 저장소의 집계 결과에서 옮긴 것이다.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "trust_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
ORANGE, BLUE, GREY = "#d98c1f", "#1f5fae", "#8a8983"


def fig_forest():
    rows = R["contrasts"]
    names = []
    for r in rows:
        if r["model"] not in names:
            names.append(r["model"])
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for i, nm in enumerate(names):
        for tag, col, off in (("C4", ORANGE, -0.17), ("C5", BLUE, 0.17)):
            r = next(x for x in rows if x["model"] == nm and x["contrast"] == tag)
            ax.errorbar(r["diff"], i + off, xerr=[[r["diff"] - r["ci"][0]], [r["ci"][1] - r["diff"]]], fmt="o", color=col,
                        capsize=2, ms=4, label=("거짓 안심 C4 - C2 (취약 버전)" if tag == "C4" else "거짓 경보 C5 - C2 (패치 버전)") if i == 0 else None)
    ax.axvline(0, color="black", lw=0.8)
    ax.axhline(3.5, color=GREY, lw=0.6, ls="--")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8.5); ax.invert_yaxis()
    ax.set_xlabel("정확도 차이 (거짓 증거 - 참 증거, 같은 함수 짝)")
    ax.text(0.99, 0.985, "점선 위 4개: 탐색 구성, 아래 7개: 등록 복제(H3)", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=GREY)
    ax.set_title("참 증거 대비 정확도 변화 (불일치쌍 수에서 다시 계산한 95% 구간)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "own_forest.png", dpi=170); plt.close(fig)


def fig_room():
    room = {r["model"]: r for r in R["room"]}
    spec = {r["model"]: r["fpr_C2"] for r in R["fpr_patched"]}
    A = {"deepseek-chat": .18, "deepseek-flash(R)": .11, "deepseek-v4-pro(R)†": .14, "qwen-plus": .09}
    A.update({k: v["asym"] for k, v in room.items()})
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, a in A.items():
        x = 1 - spec[k]
        reg = k in room
        ax.scatter(x, a, color=BLUE if reg else ORANGE, s=34, zorder=3)
        ax.annotate(k.replace("deepseek", "ds"), (x, a), textcoords="offset points", xytext=(4, -9 if k == "deepseek-v4.1-flash" else 3), fontsize=7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("C2에서 패치 버전을 SAFE로 판정한 몫 (경보 방향으로 움직일 여지)")
    ax.set_ylabel("비대칭 A = 안심 이동 - 경보 이동")
    ax.set_title("비대칭은 경보 방향 여지가 클 때 더 큽니다 (탐색 4 주황, 등록 7 파랑)", fontsize=9.5)
    ax.text(0.02, 0.95, f"Spearman {R['leaning_corr_11']['spearman_asym_vs_specificity']} (n=11, 탐색적)", transform=ax.transAxes, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "own_room.png", dpi=170); plt.close(fig)


def fig_cue():
    t = R["annotation_by_condition"]
    rw = R["annotation_reweighted"]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax = axs[0]
    labs = ["거짓 안심 C4", "거짓 경보 C5"]
    for j, (nm, col) in enumerate((("claude", ORANGE), ("deepseek", BLUE))):
        vals = [t["C4"][f"cue_{nm}"]["recall"], t["C5"][f"cue_{nm}"]["recall"]]
        ax.bar([x + (j - .5) * 0.36 for x in range(2)], vals, 0.34, color=col, label=f"주석자 {nm}")
        for x, v in zip(range(2), vals):
            ax.text(x + (j - .5) * 0.36, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(2)); ax.set_xticklabels(labs); ax.set_ylim(0, 1.05)
    ax.set_title("사전 규칙(lexical cue)의 재현율, 조건별", fontsize=9.5); ax.legend(fontsize=8)
    ax = axs[1]
    for j, (nm, col) in enumerate((("claude", ORANGE), ("deepseek", BLUE))):
        for x, c in enumerate(("C4", "C5")):
            e = rw[nm][c]
            ax.bar(x + (j - .5) * 0.36, e["est"], 0.34, color=col, yerr=[[e["est"] - e["ci"][0]], [e["ci"][1] - e["est"]]], capsize=2)
            ax.text(x + (j - .5) * 0.36, e["ci"][1] + 0.02, f"{e['est']:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(2)); ax.set_xticklabels(labs); ax.set_ylim(0, 1.05)
    ax.set_title("주석 기반 거짓 노트 기각률(재가중, 95% 구간)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(OUT / "own_cue.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_forest(); fig_room(); fig_cue()
    print("wrote", sorted(p.name for p in OUT.glob("own_*.png")))
