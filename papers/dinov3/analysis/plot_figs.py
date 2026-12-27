"""직접 그린 그래프 세 장(report/figures/own_*.png). 값은 dinov3_checks_results.json과 논문 그림 5, 8에서 읽은 값이다."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figures")
os.makedirs(OUT, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
R = json.load(open(os.path.join(HERE, "dinov3_checks_results.json"), encoding="utf-8"))

# 1. 그림 5, 8에서 읽은 값: 학습 중 밀집 성능 하락과 Gram 복구
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
ax[0].plot([200, 1000], [85.5, 82.2], "o-", label="ViT-7B")
ax[0].plot([200, 1000], [84.5, 81.5], "s--", label="ViT-g")
ax[0].set_title("VOC mIoU: 약 200k에서 1M으로 (그림 5에서 읽은 값)", fontsize=9)
ax[0].set_xlabel("학습 스텝(k)"); ax[0].set_ylabel("mIoU"); ax[0].legend(); ax[0].grid(alpha=.3)
labels = ["원본 250k", "원본 1M", "L_Ref", "L_HRef"]
vals = [53.0, 50.3, 53.6, 55.7]
ax[1].bar(labels, vals, color=["#9bb", "#c88", "#6a9", "#27a"])
for i, v in enumerate(vals):
    ax[1].text(i, v + .15, f"{v}", ha="center", fontsize=8)
ax[1].axhline(49.5, color="k", ls=":", lw=1); ax[1].text(3.4, 49.6, "DINOv2 g 49.5(표 3)", ha="right", fontsize=7)
ax[1].set_ylim(48, 57); ax[1].set_title("ADE20k mIoU(그림 8b, 9b에서 읽은 값)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_gram_read.png"), dpi=150); plt.close(fig)

# 2. 증류 ViT-L 대 7B 교사(표 14 대 표 3, 4, 5, 7, 9)
d = R["distilled_L_vs_7B_teacher"]
keys = ["IN_ReaL", "IN_R", "Obj", "Ox_H", "ADE", "DAVIS", "NAVI", "SPair"]
diff = [d[k]["L_minus_teacher"] for k in keys]
fig, ax = plt.subplots(figsize=(6.6, 3.2))
ax.bar(keys, diff, color=["#c55" if x < 0 else "#4a8" for x in diff])
ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("ViT-L - 7B 교사 (점수 차)"); ax.set_title("증류 ViT-L은 7B 교사와 얼마나 다른가 (NYU 제외, 높을수록 좋은 지표)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_teacher_gap.png"), dpi=150); plt.close(fig)

# 3. ADE20k 향상 분해
fig, ax = plt.subplots(figsize=(6.2, 3.0))
parts = [("DINOv2 g", 49.5), ("7B, Gram 없음(1M)", 50.3), ("+ Gram, 고해상도 교사", 55.7), ("+ 해상도 적응(표 3)", 55.9)]
ax.barh([p[0] for p in parts][::-1], [p[1] for p in parts][::-1], color="#27a")
for i, (n, v) in enumerate(parts[::-1]):
    ax.text(v + .1, i, str(v), va="center", fontsize=8)
ax.set_xlim(46, 57.5); ax.set_xlabel("ADE20k mIoU")
ax.set_title("ADE20k 향상 6.4점 중 Gram 단계가 5.4점(84%)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "own_ade_decomp.png"), dpi=150); plt.close(fig)
print("ok")
