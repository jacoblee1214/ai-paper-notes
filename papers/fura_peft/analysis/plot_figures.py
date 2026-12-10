"""FuRA 분석 그래프 (결과 JSON에서만 그린다). 실행: python3 -I analysis/plot_figures.py"""
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for cand in ("Noto Sans CJK KR", "Noto Sans KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(cand == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False

rec = json.load(open(ROOT / "analysis" / "recompute_results.json"))
pf = json.load(open(ROOT / "analysis" / "param_flops_results.json"))
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3392b"

# 1. 학습 파라미터 비율: 논문 표 대 공식식 재계산 (LLaMA-3-8B, LLaMA-2-7B)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=False)
for ax, model in zip(axes, ("LLaMA-3-8B", "LLaMA-2-7B")):
    pc = pf["param_counts"][model]
    rows = [("LoRA r=64\n(5모듈)", pc["LoRA_r64_5mod"]["of_base"]),
            ("LoRA r=128\n(5모듈)", pc["LoRA_r128_5mod"]["of_base"]),
            ("FuRA\n코드 기본", pc["FuRA_code_default"]["of_base"]),
            ("FuRA\n논문 D.6 글", pc["FuRA_paper_D6_text_default(QKVO=(32,128))"]["of_base"])]
    paper = pf["paper_reported_percent"][model]
    ax.bar(range(len(rows)), [r[1] for r in rows], color=[BLUE, BLUE, ORANGE, GRAY])
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=7.5)
    ax.axhline(paper["LoRA_r64"], color=RED, ls="--", lw=1)
    ax.text(1.5, paper["LoRA_r64"] - 0.04, f'표 LoRA(r=64) {paper["LoRA_r64"]}', color=RED, fontsize=7, va="top", ha="center")
    ax.axhline(paper["FuRA"], color=ORANGE, ls=":", lw=1.2)
    ax.text(1.5, paper["FuRA"] + 0.05, f'표 FuRA {paper["FuRA"]}', color=ORANGE, fontsize=7, va="bottom", ha="center")
    ax.set_title(f"{model}: 학습 파라미터 (% of base)", fontsize=9)
    ax.set_ylim(0, max(r[1] for r in rows) * 1.25)
plt.tight_layout()
plt.savefig(FIG / "own_param_budget.png", dpi=170)
plt.close()

# 2. 토큰당 FLOPs 비율 (LLaMA-3-8B 선형층, 전체 미세조정 = 1)
fl = pf["flops_per_token_LLaMA3_8B_linear_only"]
names = ["Full FT", "LoRA\n(5모듈)", "FuRA\n(S를 작은 활성값에)", "FuRA\n(기본 torch 경로,\nL을 밀집으로 스케일)"]
vals = [fl[k]["ratio_to_full"] for k in ("full", "lora", "fura_eff", "fura_naive")]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(range(4), vals, color=[GRAY, BLUE, ORANGE, RED])
for i, v in enumerate(vals):
    ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=7.5)
ax.set_ylim(0, 1.2); ax.set_ylabel("순전파+역전파 FLOPs 비 (Full FT = 1)", fontsize=8)
ax.set_title("LLaMA-3-8B 선형층의 토큰당 FLOPs (산술 계수)", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "own_flops.png", dpi=170); plt.close()

# 3. 수학 RL: FuRA - Full FT 차이와 Welch 95% 구간 (시드 3개)
rows = rec["D_FuRA_vs_FullFT"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, r in enumerate(rows):
    lo, hi = r["ci95"]
    col = BLUE if r["model"] == "Q3-1.7B" else ORANGE
    ax.plot([lo, hi], [i, i], color=col, lw=2)
    ax.plot([r["diff"]], [i], "o", color=col)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f'{r["model"]} {r["bench"]}' for r in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("FuRA - Full FT (pp), Welch 95% 구간, n=3 시드", fontsize=8)
ax.set_title("표 4/15: 8칸 중 구간이 0을 벗어난 칸은 1개 (Holm 보정 후 0개)", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "own_rl_welch.png", dpi=170); plt.close()

# 4. 상식 8과제 평균: 점은 표 값, 막대는 시험 표본 오차 +-1.96 SE(독립 가정, 시험 크기는 가정값)
import math
names_c = ["Full FT", "LoRA", "DoRA", "PiSSA", "MiLoRA", "RandLoRA", "LIFT*", "FuRA"]
vals_c = [86.64, 83.46, 85.04, 85.90, 84.96, 83.28, 87.88, 88.01]
se = rec["E_avg_se_FuRA_pp"]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for i, (n_, v) in enumerate(zip(names_c, vals_c)):
    col = ORANGE if n_ == "FuRA" else BLUE
    ax.errorbar(i, v, yerr=1.96 * se, fmt="o", color=col, capsize=3)
ax.axhspan(88.01 - 1.96 * 0.107, 88.01 + 1.96 * 0.107, color=ORANGE, alpha=0.12)
ax.set_xticks(range(len(names_c))); ax.set_xticklabels(names_c, fontsize=8)
ax.set_ylabel("8과제 평균 정확도 (%)", fontsize=8)
ax.set_title("LLaMA-3-8B 상식 추론: 시험 표본 오차 +-1.96 SE(약 0.6pp). 음영 = FuRA 시드 3개 +-1.96 sd", fontsize=8.5)
ax.text(0.01, 0.02, "*LIFT 값은 논문 표 1. 기준선은 모두 단일 실행(시드 변동 미보고)", transform=ax.transAxes, fontsize=7, color="#555")
plt.tight_layout(); plt.savefig(FIG / "own_commonsense.png", dpi=170); plt.close()
print("figures ok")
