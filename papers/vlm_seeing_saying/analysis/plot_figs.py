"""vlm_seeing_saying_checks_results.json 으로 우리 그래프 세 장을 그린다 (report/figures/own_*.png).

  own_probe_pairs.png : 15개 모델의 Base 대 Probe 정확도(Wilson 95% 구간, n = 800)와 Instruct 대 Thinking 짝
  own_length.png      : 표 13(유지한 추론 비율별 probe 정확도)의 평균을 다시 그리고, Ra 토큰 수를 맞춘 지점을 표시
  own_attention.png   : 표 5의 "개입 뒤 100 토큰 / 앞 100 토큰" 시각 주의 비율, Probe 대 Multi-turn
실행: OMP_NUM_THREADS=1 python3 analysis/plot_figs.py   (matplotlib)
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
R = json.loads((HERE / "vlm_seeing_saying_checks_results.json").read_text())
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98c1f"


def fig_pairs():
    rows = R["A_table2_recompute"]["rows"]
    names = list(rows)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    y = list(range(len(names)))[::-1]
    for yi, m in zip(y, names):
        r = rows[m]
        thinking = "Thinking" in m
        col = RED if thinking else BLUE
        lo, hi = r["probe_wilson95"]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2)
        ax.plot(r["probe_avg"], yi, "o", color=col)
        ax.plot(r["base_avg"], yi, "|", color=GREY, ms=12, mew=2)
        ax.text(r["base_avg"] + 1.2, yi, f"Δ {r['delta_avg']:.1f}", va="center", fontsize=8, color=GREY)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("평균 정확도 (%, 800문항)  점: Probe(Wilson 95% 구간), 회색 막대: Base\n파랑 Instruct, 빨강 Thinking")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Probe 정확도는 Thinking이 낮은 짝이 많지만 Kimi와 Qwen2.5 계열은 다름", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "own_probe_pairs.png", dpi=170)


def fig_length():
    D = R["D_table13_context"]
    M = R["M_matched_length"]["rows"]
    ratios = [0, 0.25, 0.5, 0.75, 1.0]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    style = {"Qwen3-VL-8B Instruct": (BLUE, "o", "--"), "Qwen3-VL-8B Thinking": (RED, "s", "--"),
             "Qwen3-VL-235B-A22B Instruct": (GREEN, "^", "-"), "Qwen3-VL-235B-A22B Thinking": (ORANGE, "D", "-")}
    for m, (col, mk, ls) in style.items():
        ax.plot(ratios, D[m]["avg_by_ratio"], color=col, marker=mk, ls=ls, label=m)
    for fam, col in (("Qwen3-VL-8B", RED), ("Qwen3-VL-235B-A22B", ORANGE)):
        pt = M[fam]["thinking_acc_at_instruct_length_shift0"]
        inst = M[fam]["instruct_acc_at_full_ra"]
        ax.plot(pt["ratio"], pt["acc"], marker="*", ms=16, color=col, mec="k")
        ax.annotate(f"Thinking을 Instruct의 Ra 길이로 맞춘 지점 {pt['acc']}\n(Instruct 전체 Ra: {inst})", (pt["ratio"], pt["acc"]),
                    textcoords="offset points", xytext=((-225, -52) if fam.endswith("8B") else (10, 14)), fontsize=7.5, arrowprops=dict(arrowstyle='-', color=GREY, lw=0.8))
    ax.set_xlabel("유지한 추론 비율 (표 13, 4과제 평균)")
    ax.set_ylabel("Probe 정확도 (%)")
    ax.set_ylim(30, 92)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Ra 길이를 맞추면 Thinking과 Instruct의 차이가 줄어듦(길이는 그림 2, 3 사례 한 건에서 읽음)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "own_length.png", dpi=170)


def fig_attention():
    A = R["I_table5_attention"]["rows"]
    names = list(A)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    w = 0.38
    for i, m in enumerate(names):
        ax.bar(i - w / 2, A[m]["mean_probe_ratio"], w, color=RED, label="Probe(자기 성찰 문장)" if i == 0 else None)
        ax.bar(i + w / 2, A[m]["mean_mt_ratio"], w, color=BLUE, label="Multi-turn(사용자 지시)" if i == 0 else None)
        ax.text(i - w / 2, A[m]["mean_probe_ratio"] + 0.05, f"{A[m]['mean_probe_ratio']:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, A[m]["mean_mt_ratio"] + 0.05, f"{A[m]['mean_mt_ratio']:.2f}", ha="center", fontsize=8)
    ax.axhline(1.0, color=GREY, lw=1, ls=":")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("Qwen3-VL-", "").replace(" ", "\n") for n in names], fontsize=8)
    ax.set_ylabel("개입 뒤 100토큰 / 앞 100토큰 시각 주의 (표 5, 4개 층 평균)")
    ax.legend(fontsize=8)
    ax.set_title("Probe에서도 시각 주의는 약 1.7-1.9배 올라가고 Multi-turn은 2.7-4.0배", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "own_attention.png", dpi=170)


if __name__ == "__main__":
    fig_pairs()
    fig_length()
    fig_attention()
    print("wrote", [p.name for p in OUT.glob("own_*.png")])
