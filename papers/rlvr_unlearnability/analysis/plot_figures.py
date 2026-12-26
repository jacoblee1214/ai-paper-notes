"""그래프 세 장(report/figures/own_*.png). analysis/unlearn_results.json 을 읽는다. 실행: python3 -I plot_figures.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.load(open(HERE / "unlearn_results.json"))
for name in ["Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"]:
    if any(f.name == name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
C_U, C_L = "#b4452c", "#1f5fae"

# (1) 군 평균 학습 곡선 (방문 4회 묶음)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
x = np.arange(4, 41, 4) - 2
for k, c, lab in [("unlearned", C_U, "안 배운 군(분류 구간 기준)"), ("learned", C_L, "배운 군")]:
    ax.plot(x, R["curve_by_visit_block4"][k], "o-", color=c, label=lab)
ax.axhline(0.1, ls=":", color="gray"); ax.text(1, 0.11, "τ=0.1", color="gray", fontsize=8)
ax.set_xlabel("같은 질문의 방문 횟수(4회 묶음)"); ax.set_ylabel("학습 중 정답률(8 rollout 풀링)")
ax.set_title("공개 학습 보상 파일: 두 군 모두 초기 0.02–0.05에서 출발", fontsize=9); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_curves.png", dpi=150); plt.close(fig)

# (2) 초기 k 층화
fig, ax = plt.subplots(figsize=(4.6, 3.4))
s = R["strat_by_early_k"]; labs = ["초기 32 rollout\n정답 0개", "1–2개", "3개"]
v = [s["k0"]["frac_unlearned"], s["k1-2"]["frac_unlearned"], s["k3"]["frac_unlearned"]]
ns = [s["k0"]["n"], s["k1-2"]["n"], s["k3"]["n"]]
ax.bar(labs, v, color=C_U)
for i, (a, n) in enumerate(zip(v, ns)): ax.text(i, a + 0.01, f"{a:.0%}\n(n={n})", ha="center", fontsize=8)
ax.set_ylim(0, 0.85); ax.set_ylabel("'안 배움'으로 분류된 비율")
ax.set_title("초기 성공률이 분류를 크게 가른다", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_strata.png", dpi=150); plt.close(fig)

# (3) 그래디언트 유사도: 정답 rollout 수 n 의존 모델
fig, ax = plt.subplots(figsize=(5.2, 3.5))
n0 = R["grad_noise"]["n0_if_c1_from_ee"]; n = np.arange(1, 41)
ax.plot(n, np.sqrt(n / (n + n0)) ** 2, color=C_L, label=f"모델 cos(n,n), n0={n0:.1f} (그림 6의 쉬운-쉬운 0.75, n=20으로 보정)")
f = R["grad_noise"]["fig6"]
ax.axhline(f["uu"], ls="--", color=C_U); ax.text(26, f["uu"] + 0.015, "관측 안 배움-안 배움 0.46", color=C_U, fontsize=8)
ax.axvline(20, ls=":", color="gray"); ax.text(20.5, 0.2, "코드 상한 n=20", fontsize=8, color="gray")
ax.set_xlabel("정답 rollout 수 n(평균 그래디언트에 들어간 수)"); ax.set_ylabel("기대 코사인(참 정렬 c=1 가정)")
ax.set_title("잡음만으로 0.46이 되려면 n≈6이 필요", fontsize=9); ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.05))
fig.tight_layout(); fig.savefig(FIG / "own_gradnoise.png", dpi=150); plt.close(fig)
print("ok")
