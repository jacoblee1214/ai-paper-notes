"""우리가 계산한 값으로 그래프 두 장을 그린다(논문 그림 없음). 저장 위치: ../figures/ (이 파일 기준)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from arith_checks import R50, R101, detr_macs

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
for name in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
res = json.loads((HERE / "arith_results.json").read_text())
size = res["table1_fit_one_size_param"]["size"]


def fig_flops():
    labels, paper, pred = [], [], []
    for k, v in res["table1_fit_one_size_param"].items():
        if isinstance(v, dict):
            labels.append(k), paper.append(v["paper"]), pred.append(v["pred"])
    for L, v in res["table2_at_fit_size"].items():
        if L != "6":
            labels.append(f"인코더 {L}층"), paper.append(v["paper"]), pred.append(v["pred"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = range(len(labels))
    ax.bar([x - 0.2 for x in xs], paper, 0.4, label="논문 표 1·2 (GFLOPS)", color="#4c78a8")
    ax.bar([x + 0.2 for x in xs], pred, 0.4, label=f"재계산 (영상 {size[0]}x{size[1]} 하나, G-MAC)", color="#f58518")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("G")
    ax.legend(fontsize=8)
    ax.set_title("영상 크기 모수 하나로 표 1·2의 FLOPs 7개 행 재현 (R50 행에 맞춤)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "own_flops_recompute.png", dpi=130)


def fig_breakdown():
    cfgs = [("R50", R50, False), ("R50-DC5", R50, True), ("R101", R101, False), ("R101-DC5", R101, True)]
    parts = ["backbone", "input_proj", "encoder_lin", "encoder_scores", "decoder", "heads"]
    names = ["백본", "입력 투영", "인코더(선형)", "인코더(점수 행렬 S²)", "디코더", "예측 헤드"]
    data = {p: [] for p in parts}
    for _, blk, dc5 in cfgs:
        m = detr_macs(size[0], size[1], blk, dc5)
        for p in ("backbone", "input_proj", "decoder", "heads"):
            data[p].append(m[p] / 1e9)
        data["encoder_scores"].append(m["encoder_attn_scores"] / 1e9)
        data["encoder_lin"].append((m["encoder"] - m["encoder_attn_scores"]) / 1e9)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bottom = [0] * len(cfgs)
    for p, n, c in zip(parts, names, ["#9ecae9", "#bab0ac", "#4c78a8", "#e45756", "#72b7b2", "#eeca3b"]):
        ax.bar([c_[0] for c_ in cfgs], data[p], bottom=bottom, label=n, color=c)
        bottom = [b + v for b, v in zip(bottom, data[p])]
    ax.set_ylabel("G-MAC")
    ax.legend(fontsize=7)
    ax.set_title("DC5는 토큰이 3.9배라 점수 행렬 항이 약 15.5배", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "own_flops_breakdown.png", dpi=130)


if __name__ == "__main__":
    fig_flops()
    fig_breakdown()
    print("ok")
