"""run_checks_results.json 으로 우리가 직접 그리는 그래프 두 장(논문 그림은 쓰지 않는다)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
R = json.loads((HERE / "run_checks_results.json").read_text())

for fam in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
    try:
        matplotlib.font_manager.findfont(fam, fallback_to_default=False)
        plt.rcParams["font.family"] = fam
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#1b6ca8", "#d1495b", "#4a7c59"

# 1. 해상도별 전체 상관 볼륨 저장량과 반복당 룩업·워핑 출력량 (544x960, fp32)
rows = R["E6_memory_compute_arithmetic"]["rows"]
labels = ["1/%d\n(%d화소)" % (r["stride"], r["pixels"]) for r in rows]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xs = range(len(rows))
w = 0.26
ax.bar([x - w for x in xs], [r["full_volume_with_pyramid_gib"] * 1024 for r in rows], w, color=C2, label="전체 상관 볼륨 + 피라미드 (한 번 저장)")
ax.bar(list(xs), [r["lookup_out_mib_per_iter"] for r in rows], w, color=C1, label="부분 룩업 출력, 반복당 (324채널)")
ax.bar([x + w for x in xs], [r["warp_out_mib_per_iter"] for r in rows], w, color=C3, label="워핑 출력, 반복당 (64채널)")
ax.set_yscale("log"); ax.set_xticks(list(xs)); ax.set_xticklabels(labels)
ax.set_ylabel("MiB (로그 축)"); ax.set_xlabel("특징 해상도 (입력 544x960)")
ax.set_title("해상도별 저장량 산술 (직접 계산, fp32)")
for x, r in zip(xs, rows):
    ax.text(x - w, r["full_volume_with_pyramid_gib"] * 1024 * 1.15, "%.2f GiB" % r["full_volume_with_pyramid_gib"], ha="center", fontsize=8)
ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "own_memory_arith.png", dpi=140); plt.close(fig)

# 2. 포착 범위 토이: 변위 D 에 따른 워핑 읽기 오차와 상관 argmax 적중률
g = R["E7_capture_range_toy"]["grid"]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9))
for sigma, col in ((0.0, C2), (1.5, C1), (3.0, C3)):
    pts = [(r["D"], r["warp_median_err_px"]) for r in g if r["sigma"] == sigma]
    a.plot(*zip(*pts), "-o", color=col, label="특징 흐림 σ=%g" % sigma)
a.set_yscale("log"); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("%g" % v))); a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: "")); a.set_xlabel("참 변위 D (화소)"); a.set_ylabel("5회 워핑 읽기 뒤 중앙 오차 (화소)")
a.set_title("워핑만: 선형 읽기의 포착 범위"); a.grid(alpha=.3); a.legend(fontsize=8)
for r_, col, ls in ((4, C1, "-"), (8, C3, "--")):
    pts = [(r["D"], r["corr_r%d_exact_frac" % r_]) for r in g if r["sigma"] == 1.5]
    b.plot(*zip(*pts), ls, marker="o", color=col, label="상관 argmax, 반지름 r=%d" % r_)
b.set_xlabel("참 변위 D (화소)"); b.set_ylabel("정확히 맞춘 화소 비율")
b.set_title("부분 상관 볼륨: 반지름 안은 정확, 밖은 불가 (σ=1.5)"); b.grid(alpha=.3); b.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_capture_range.png", dpi=140); plt.close(fig)
print("ok")
