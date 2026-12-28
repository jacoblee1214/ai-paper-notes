"""run_checks_results.json 으로 우리가 직접 그리는 그래프 두 장(논문 그림은 쓰지 않는다)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
C = ["#1b6ca8", "#d1495b", "#4a7c59", "#8a6d1f"]

# 1. 입력 해상도별 전체 상관 볼륨 저장량(fp32)과 반복당 색인 출력, 온더플라이 f2 피라미드
mem = R["E5_memory"]
names = list(mem)
labels = [n.replace(" (", "\n(") + "\n%d화소" % mem[n]["N"] for n in names]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
xs = range(len(names))
w = 0.26
ax.bar([x - w for x in xs], [mem[n]["pyramid_GiB_fp32"] * 1024 for n in names], w, color=C[1], label="전체 쌍 볼륨 + 피라미드 (O((HW)^2))")
ax.bar(list(xs), [mem[n]["lookup_out_per_iter_MiB"] for n in names], w, color=C[0], label="색인 출력, 반복당 (324채널)")
ax.bar([x + w for x in xs], [mem[n]["alt_f2_pyramid_MiB"] for n in names], w, color=C[2], label="온더플라이: 풀링한 f2 피라미드 (O(HW))")
ax.axhline(11e9 / 2 ** 20, color="gray", ls="--", lw=1)
ax.text(len(names) - 0.55, 11e9 / 2 ** 20 * 1.15, "GTX 1080Ti 11 GB", ha="right", fontsize=8, color="gray")
ax.set_yscale("log"); ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("MiB (로그 축)"); ax.set_title("입력 해상도별 저장량 산술 (직접 계산, 1/8 특징, D=256)")
for x, n in zip(xs, names):
    ax.text(x - w, mem[n]["pyramid_GiB_fp32"] * 1024 * 1.2, "%.2f GiB" % mem[n]["pyramid_GiB_fp32"], ha="center", fontsize=7)
ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "own_memory_arith.png", dpi=140); plt.close(fig)

# 2. 토이: 상관 피라미드 레벨별 argmax 읽기의 적중률(오차 < 한 칸), 반지름 r = 4
toy = R["E9_argmax_toy"]
dxs = sorted(int(k) for k in toy)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for k in range(4):
    ax.plot(dxs, [toy[str(d)]["within_2^k-1"][k] for d in dxs], "-o", ms=4, color=C[k], label="레벨 %d (한 칸 = %d 격자 화소)" % (k, 2 ** k))
ax.axvline(4.5, color="gray", ls=":", lw=1)
ax.text(4.7, 0.05, "레벨 0의 창 밖(r=4)", fontsize=8, color="gray")
ax.set_xlabel("참 변위 D (특징 격자 화소, 1/8 해상도)"); ax.set_ylabel("오차가 한 칸 미만인 화소 비율")
ax.set_title("피라미드 레벨별 argmax 읽기 (매끈한 무작위 특징, 학습 없음)")
ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_pyramid_reach.png", dpi=140); plt.close(fig)
print("ok")
