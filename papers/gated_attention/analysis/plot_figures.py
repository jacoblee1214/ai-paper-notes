"""우리가 그리는 그래프 3장 (matplotlib). 값은 논문 표에서 옮긴 것 + recompute.py의 표본 오차.
실행: python3 analysis/plot_figures.py -> report/figures/own_*.png"""
import json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(name == f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text())

# 1. Table 1: baseline 대비 차이와 95% 구간(문항 수 기반, 시드 잡음 제외)
labels = {5:"G1 elem",10:"G1 head",6:"G2 elem",11:"G2 head",12:"G1 shared",14:"G1 additive",15:"G1 SiLU",
          9:"G5",8:"G4",7:"G3",3:"q=48",2:"k=8",4:"+4 experts",13:"G2 shared"}
order = [5,10,15,14,12,6,11,13,9,8,7,3,2,4]
benches = ["Hellaswag","MMLU","GSM8k","C-eval"]
fig, axes = plt.subplots(1, 4, figsize=(12, 5.2), sharey=True)
by = {(r["row"], r["bench"]): r for r in R["table1_vs_baseline"]}
for ax, b in zip(axes, benches):
    for y, r in enumerate(order):
        d = by[(r, b)]; ci = 1.96 * d["se"]
        col = "#1f5fae" if r in (5,10) else ("#b0512a" if r in (2,3,4) else "#555")
        ax.errorbar(d["diff"], y, xerr=ci, fmt="o", color=col, capsize=2, ms=4)
    ax.axvline(0, color="k", lw=.8); ax.set_title(b); ax.set_xlabel("baseline 대비 점수 차 (점)")
    ax.grid(axis="x", alpha=.3)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([labels[r] for r in order]); axes[0].invert_yaxis()
fig.suptitle("표 1: 변형별 baseline 대비 차이와 95% 구간 (문항 수 기반 비쌍 z, 시드 잡음은 포함되지 않음)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_table1_forest.png", dpi=150); plt.close(fig)

# 2. Table 4: 첫 토큰 attention vs PPL (원 크기 = massive activation)
T4 = {"baseline":(1053,.467,6.026),"G1 elem":(94,.048,5.761),"G1 head":(98,.073,5.792),"G1 head-shared":(286,.301,5.801),
      "G2 v elem":(125,.297,5.820),"G1 input-indep":(471,.364,5.917),"G1 NS-sigmoid":(892,.451,5.900)}
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for k,(m,f,p) in T4.items():
    ax.scatter(f*100, p, s=40+m/4, alpha=.6, color="#1f5fae" if k.startswith("G1 e") or k=="G1 head" else "#999")
    ax.annotate(k, (f*100, p), textcoords="offset points", xytext=(6,4), fontsize=8)
ax.set_xlabel("첫 토큰 attention 비율 F-Attn (%)"); ax.set_ylabel("평균 PPL (낮을수록 좋음)")
ax.set_title("표 4: sink 정도와 PPL (원 크기 = 최대 activation M-Act)\nG2는 sink가 남아도 PPL 이득이 큼", fontsize=9)
ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "own_sink_vs_ppl.png", dpi=150); plt.close(fig)

# 3. Table 5 RULER
L = ["4k","8k","16k","32k","64k","128k"]
yb=[82.90,71.52,61.23,37.94,37.51,31.65]; yg=[88.13,80.01,76.74,72.88,66.60,58.82]
nb=[88.89,85.88,83.15,79.50]; ng=[90.56,87.11,84.61,79.77]
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(L[:4], nb, "o--", color="#999", label="baseline (32k 학습)"); ax.plot(L[:4], ng, "o--", color="#8fb2de", label="gate (32k 학습)")
ax.plot(L, yb, "o-", color="#555", label="baseline + YaRN"); ax.plot(L, yg, "o-", color="#1f5fae", label="gate + YaRN")
ax.axvline(3.5, color="r", lw=.6, ls=":"); ax.text(3.55, 95, "학습 길이(32k) 밖", fontsize=8, color="r")
ax.set_ylabel("RULER 점수"); ax.set_xlabel("평가 문맥 길이"); ax.set_ylim(25, 100); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title("표 5: 학습 길이 안은 차이 0.3–1.7점, YaRN 확장 뒤에는 5–35점", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_ruler.png", dpi=150); plt.close(fig)
print("ok")
