"""run_checks_results.json으로 우리가 직접 그리는 그래프 세 장(논문 그림은 쓰지 않는다)."""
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
plt.rcParams["mathtext.fontset"] = "dejavusans"
FMT_G = FuncFormatter(lambda v, _: f"{v:g}")
FMT_E = FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
C = ["#1b6ca8", "#d1495b", "#4a7c59", "#8a6d1f", "#6b4c9a"]

# 1. 정리 1: 정확한 f*에서의 증류 손실과 고정점 오차의 N 의존성
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4))
d = R["E3_distillation_theorem1"]["cd_loss_at_exact_f_l2"]
ax = axs[0]
for nm, ls in (("G", "-"), ("A", "--")):
    for order, c in ((1, C[0]), (2, C[1])):
        e = d[nm][f"order{order}"]
        ax.plot(e["N"], e["loss"], color=c, ls=ls, marker="o", ms=4, label=f"토이 {nm}, {'오일러' if order == 1 else '헌'}")
ns = d["G"]["order1"]["N"]
ax.plot(ns, [d["G"]["order1"]["loss"][0] * (ns[0] / n) ** 4 for n in ns], color="gray", lw=0.8, ls=":")
ax.plot(ns, [d["G"]["order2"]["loss"][0] * (ns[0] / n) ** 6 for n in ns], color="gray", lw=0.8, ls=":")
ax.text(ns[-1], d["G"]["order1"]["loss"][0] * (ns[0] / ns[-1]) ** 4 * 3, "점선: N^-4, N^-6", fontsize=8, ha="right")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.xaxis.set_major_formatter(FMT_G); ax.yaxis.set_major_formatter(FMT_E)
ax.set_xticks(ns); ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: '')); ax.set_xlabel("격자 수 N"); ax.set_ylabel("정확한 f*에서의 L_CD (l2, 직접 계산)")
ax.set_title("f*는 이산 L_CD의 0이 아니다: 손실 = (교사 국소 오차)^2", fontsize=10)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
ax = axs[1]
d = R["E3_distillation_theorem1"]["theorem1_fixed_point_error_vs_N"]
for nm, c in (("G", C[0]), ("A", C[1]), ("B", C[2])):
    for order, ls in ((1, "--"), (2, "-")):
        e = d[nm][f"order{order}"]
        ax.plot(e["N"], e["rms_err"], color=c, ls=ls, marker="o", ms=4, label=f"토이 {nm}, {'오일러' if order == 1 else '헌'}")
ns = d["G"]["order1"]["N"]
ax.plot(ns, [0.3 * ns[0] / n for n in ns], color="gray", lw=0.8, ls=":")
ax.plot(ns, [0.3 * (ns[0] / n) ** 2 for n in ns], color="gray", lw=0.8, ls=":")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.xaxis.set_major_formatter(FMT_G); ax.yaxis.set_major_formatter(FMT_E)
ax.set_xlabel("격자 수 N"); ax.set_ylabel("CD 고정점의 한 번 평가 RMS 오차 (p_T 격자)")
ax.set_title("정리 1: 오차는 오일러 N^-1, 헌 N^-2 (점선)", fontsize=10)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "own_cd_theorem1.png", dpi=150); plt.close(fig)

# 2. CT 고정점과 CD 고정점
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
d = R["E4_consistency_training_theorem2"]["fixed_point_one_step_error"]
for ax, nm in zip(axs, ("A", "B")):
    e = d[nm]
    ax.plot(e["N"], e["cd_euler_rms"], color=C[0], marker="o", ms=4, label="CD 오일러")
    ax.plot(e["N"], e["cd_heun_rms"], color=C[2], marker="s", ms=4, label="CD 헌")
    ax.plot(e["N"], e["ct_rms"], color=C[1], marker="^", ms=4, label="CT (l2, 교사 없음)")
    ax.plot(e["N"], d["G"]["ct_rms"], color="gray", ls=":", lw=1, label="가우시안 토이의 CT (= CD 오일러)")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.xaxis.set_major_formatter(FMT_G); ax.yaxis.set_major_formatter(FMT_E)
    ax.set_xlabel("격자 수 N"); ax.set_title(f"토이 {nm}: {'두 봉우리' if nm == 'A' else '세 성분 혼합'}", fontsize=10)
    ax.grid(alpha=.3, which="both")
axs[0].set_ylabel("한 번 평가의 RMS 오차 (f*와의 차이)")
axs[0].legend(fontsize=8)
fig.suptitle("CT의 고정점은 CD 오일러의 고정점에서 사후 평균을 사후 표본으로 바꾼 것이다 (옌센 간극, 직접 계산)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_ct_vs_cd_fixed_point.png", dpi=150); plt.close(fig)

# 3. 다단계 표집
fig, ax = plt.subplots(figsize=(7.4, 4.4))
d = R["E5_multistep_sampling"]["cd_fixed_point_multistep"]
styles = {"N6_order1": (C[3], "o", "-"), "N12_order1": (C[0], "o", "-"), "N24_order1": (C[2], "o", "-"),
          "N6_order2": (C[3], "s", "--"), "N12_order2": (C[0], "s", "--"), "N24_order2": (C[2], "s", "--")}
for k, (c, m, ls) in styles.items():
    e = d[k]
    xs, ys = [1, 2], [e["w2_1step"], e["w2_2step"]]
    if e["w2_3step"] is not None:
        xs.append(3); ys.append(e["w2_3step"])
    ax.plot(xs, ys, color=c, marker=m, ls=ls, label=f"N={k[1:k.index('_')]}, {'오일러' if 'order1' in k else '헌'} 교사")
ax.set_yscale("log"); ax.yaxis.set_major_formatter(FMT_E); ax.set_xticks([1, 2, 3]); ax.set_xlabel("일관성 모델 평가 수 (NFE)"); ax.set_ylabel("p_ε와의 W2 (토이 A, 직접 계산)")
ax.set_title("알고리즘 1의 다단계 표집 (CD 고정점, 시각은 W2를 줄이는 격자점)", fontsize=10)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "own_multistep.png", dpi=150); plt.close(fig)
print("saved 3 figures")
