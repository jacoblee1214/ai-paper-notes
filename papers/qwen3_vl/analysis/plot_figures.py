"""우리가 그린 그림 세 장 (matplotlib). 입력: arith_results.json, bench_results.json. 출력: report/figures/own_*.png
실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
A = json.load(open(HERE / "arith_results.json"))
B = json.load(open(HERE / "bench_results.json"))
COL = {"t": "#4c72b0", "h": "#dd8452", "w": "#55a868"}

# 1. 축별 주파수 배정: 회전쌍 번호(0이 고주파)와 log10 주파수
import sys
sys.path.insert(0, str(HERE))
import arith  # noqa: E402

fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=False)
for ax, (title, layout, section, theta) in zip(axs, [
    ("Qwen2.5-VL: 덩어리 [16,24,24], θ=1e6", "chunk", [16, 24, 24], 1e6),
    ("Qwen3-VL: 인터리브 [24,20,20], θ=5e6", "interleaved", [24, 20, 20], 5e6),
]):
    sets = arith.axis_index_sets(layout, section)
    om = np.log10(arith.spectrum(theta))
    for ax_name, idx in sets.items():
        ax.scatter(idx, om[idx], s=22, color=COL[ax_name], label={"t": "시간 t", "h": "높이 h", "w": "너비 w"}[ax_name])
    ax.set_xlabel("회전쌍 번호 (0 = 가장 빠른 회전)")
    ax.set_ylabel("log10 ω")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "own_rope_spectrum.png", dpi=150)
plt.close(fig)

# 2. 영상 토큰 예산: 길이에 따른 프레임 묶음당 토큰(왼쪽)과 총 영상 토큰(오른쪽)
mins = np.array([1, 2, 5, 10, 15, 30, 60, 120])
def q3_rule(dur_min, seq=224_000 / 0.9, max_frames=2048, cap=640):
    r = arith.token_report  # noqa: F841
    n = min(int(dur_min * 60 * 2), max_frames)
    n = max(n // 2 * 2, 2)
    total_pixels = seq * 1024 * 0.9
    mp = max(min(cap * 1024, total_pixels / n * 2), int(128 * 1024 * 1.05))
    hb, wb = arith.smart_resize(1080, 1920, 32, 128 * 1024, int(mp))
    g = (hb // 32) * (wb // 32)
    return g, g * (n // 2)
def q25_cap(dur_min):
    n = min(int(dur_min * 60 * 2), 768)
    groups = n // 2
    return 24576 / groups if groups else 0, min(24576, 24576)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax = axs[0]
ax.plot(mins, [q3_rule(m)[0] for m in mins], "o-", color="#4c72b0", label="Qwen3-VL 평가(프레임 2,048, 총 224K, 프레임당 640)")
ax.plot(mins, [q25_cap(m)[0] for m in mins], "s--", color="#dd8452", label="Qwen2.5-VL 평가 상한(프레임 768, 총 24,576)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("영상 길이(분), 2 fps 표집 후 프레임 상한")
ax.set_ylabel("프레임 묶음(2프레임)당 시각 토큰 상한")
ax.set_title("시간축 해상도: 묶음당 토큰 예산", fontsize=10)
ax.legend(fontsize=7.5)
ax = axs[1]
ax.plot(mins, [q3_rule(m)[1] for m in mins], "o-", color="#4c72b0", label="Qwen3-VL 평가 (총 224K 이하)")
ax.axhline(24576, color="#dd8452", ls="--", lw=1.6, label="Qwen2.5-VL 평가 상한 24,576 (프레임 768 상한)")
ax.axhline(262144, color="k", lw=0.8)
ax.text(1.05, 275000, "학습 최대 문맥 262,144", fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("영상 길이(분)")
ax.set_ylabel("영상 시각 토큰 수(타임스탬프 토큰 제외)")
ax.set_title("총 토큰 예산: 평가 설정 비교 (비율 9.1배)", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "own_video_budget.png", dpi=150)
plt.close(fig)

# 3. DeepStack 절제(표 12): 벤치마크별 차이와 짝 없는 2 SE
rows = B["table12"]["rows"]
fig, ax = plt.subplots(figsize=(8.8, 4.2))
x = np.arange(len(rows))
d = [r["delta"] for r in rows]
e = [2 * r["se_diff_unpaired"] for r in rows]
ax.bar(x, d, color=["#4c72b0" if v > 0 else "#c44e52" for v in d], width=0.6)
ax.errorbar(x, d, yerr=e, fmt="none", ecolor="k", capsize=3, lw=1)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(B["table12"]["mean_delta"], color="#55a868", ls="--", lw=1)
ax.text(len(rows) - 0.5, B["table12"]["mean_delta"] + 0.15, f"평균 +{B['table12']['mean_delta']:.2f}", color="#55a868", ha="right", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([r["bench"] for r in rows], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("DeepStack − 기준선 (점)")
ax.set_title("표 12: 차이와 짝 없는 ±2 SE (문항 수 일부 가정, 단일 실행)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "own_deepstack_delta.png", dpi=150)
plt.close(fig)
print("wrote", [p.name for p in FIG.glob("own_*.png")])
