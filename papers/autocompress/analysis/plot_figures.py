"""그래프 세 장 -> report/figures/own_*.png. recompute.py, arch_calc.py를 먼저 실행할 것. 실행: python3 analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(HERE / "recompute_results.json"))
A = json.load(open(HERE / "arch_calc_results.json"))
FV = json.load(open(HERE / "fig13_vs_bolt.json"))
C = {"ink": "#1b1b1a", "gray": "#8a8982", "blue": "#1f5fae", "orange": "#d9731a", "red": "#b3342b", "green": "#2e8b57"}
BENCH = ["AIME25", "LCB", "MMLU-Pro", "MATH-500", "GSM8K", "IFEval", "IFBench", "GPQA-D"]
CON = ["RTX 5070", "RTX 5080", "8xH100"]

# 1. Avg8 차이의 95% 구간(가정별)과 벤치마크별 차이
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
for k, c in enumerate(CON):
    ax.scatter([R["s1_table3"][c]["per_bench_diff"][b] for b in ["AIME25", "LiveCodeBench", "MMLU-Pro", "MATH-500", "GSM8K", "IFEval", "IFBench", "GPQA-D"]],
               [k] * 8, c=C["blue"], s=22, zorder=3)
    for b, x in zip(BENCH, [R["s1_table3"][c]["per_bench_diff"][bb] for bb in ["AIME25", "LiveCodeBench", "MMLU-Pro", "MATH-500", "GSM8K", "IFEval", "IFBench", "GPQA-D"]]):
        if c == "RTX 5070" and x > 10:
            ax.annotate(b, (x, k), fontsize=6.5, xytext=(0, 6), textcoords="offset points", ha="center")
    ax.scatter([R["s1_table3"][c]["diff"]], [k], marker="D", c=C["orange"], s=40, zorder=4, label="Avg8 차이" if k == 0 else None)
ax.axvline(0, c=C["gray"], lw=0.8)
ax.set_yticks(range(3)); ax.set_yticklabels(CON); ax.invert_yaxis()
ax.set_xlabel("AutoCompress - Minitron++ (%p)"); ax.set_title("벤치마크별 차이(점)와 Avg8(마름모)", fontsize=9.5)
ax.legend(fontsize=7, loc="lower right")
ax = axs[1]
keys = [("rho0_iid_unpaired", "표본 독립(가장 좁음)"), ("rho0.5_paired_r0.5", "문제 상관 0.5, 짝 있음"), ("rho0.5_unpaired", "문제 상관 0.5, 짝 없음"), ("rho1_unpaired_conservative", "문제 단위만(가장 넓음)")]
cols = [C["green"], C["blue"], C["orange"], C["red"]]
for k, c in enumerate(CON):
    for j, (kk, lab) in enumerate(keys):
        s = R["s3_stats"][c][kk]
        y = k + (j - 1.5) * 0.17
        ax.plot(s["ci95_avg8"], [y, y], c=cols[j], lw=2.2, label=lab if k == 0 else None)
        ax.scatter([s["diff_avg8"]], [y], c=cols[j], s=10, zorder=3)
ax.axvline(0, c=C["gray"], lw=0.8)
ax.set_yticks(range(3)); ax.set_yticklabels(CON); ax.invert_yaxis()
ax.set_xlabel("Avg8 차이의 95% 구간 (%p, 평가 표본 오차만)"); ax.set_title("0을 넘는지는 가정에 달림(5080), 5070만 확실", fontsize=9.5)
ax.legend(fontsize=6.5, loc="lower right")
fig.suptitle("표 3 다시 보기: Minitron++ 대비 AutoCompress (단일 실행, 학습 시드 오차는 포함되지 않음)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "own_diff_ci.png", dpi=150); plt.close(fig)

# 2. 탐색 토큰 배수 대 계산량 보정
s5 = R["s5_search_cost"]
fig, ax = plt.subplots(figsize=(6.6, 3.7))
x = range(3)
ratio = [s5["ratio_reported"][c] for c in CON]
ax.bar([i - 0.2 for i in x], ratio, 0.38, color=C["blue"], label="논문의 토큰 배수(Minitron++ / AutoCompress)")
lo = [s5["flops_ratio_MP_over_AC_by_student_active_fraction"][c]["0.3"] for c in CON]
hi = [s5["flops_ratio_MP_over_AC_by_student_active_fraction"][c]["1.0"] for c in CON]
mid = [s5["flops_ratio_MP_over_AC_by_student_active_fraction"][c]["0.5"] for c in CON]
ax.bar([i + 0.2 for i in x], mid, 0.38, color=C["orange"], alpha=0.85, label="토큰당 계산 보정(학생 활성 파라미터 50%)")
for i in x:
    ax.plot([i + 0.2, i + 0.2], [lo[i], hi[i]], c=C["ink"], lw=1.2)
ax.axhline(1, c=C["gray"], lw=0.8, ls="--")
ax.set_xticks(list(x)); ax.set_xticklabels(CON); ax.set_ylabel("Minitron++ 탐색 비용 / AutoCompress")
ax.set_title("탐색 토큰이 2-3.3배 적다는 말을 계산량으로 바꾸면 (선: 학생 30%-100%)", fontsize=9.3)
ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "own_search_cost.png", dpi=150); plt.close(fig)

# 3. 그림 13 대 공개 74B 체크포인트 층별 구조
fig, axs = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True)
L = list(range(1, 41))
axs[0].plot(L, FV["fig13_experts"], c=C["blue"], lw=1.6, label="논문 그림 13(PDF 좌표에서 읽음)")
axs[0].scatter(L, FV["bolt_experts"], c=C["orange"], s=14, zorder=3, label="공개 체크포인트 config")
axs[0].axhline(512, c=C["gray"], ls="--", lw=0.8); axs[0].text(40.3, 512, "부모 512", fontsize=6.5, va="center")
axs[0].set_ylabel("라우팅 전문가 수")
axs[1].plot(L, FV["fig13_widths"], c=C["blue"], lw=1.6)
axs[1].scatter(L, FV["bolt_widths"], c=C["orange"], s=14, zorder=3)
axs[1].axhline(2688, c=C["gray"], ls="--", lw=0.8); axs[1].text(40.3, 2688, "부모 2688", fontsize=6.5, va="center")
axs[1].set_ylabel("MoE 중간 크기"); axs[1].set_xlabel("MoE 층(깊이 순서)")
axs[0].legend(fontsize=7, loc="lower right")
axs[0].set_title(f"사례 연구 구조 = 공개 74B 체크포인트 (전문가 {A['B_fig13_vs_public_checkpoint']['experts_match']}/40, 크기 {A['B_fig13_vs_public_checkpoint']['widths_match']}/40층 일치)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_fig13_vs_public.png", dpi=150); plt.close(fig)
print("figures ok")
