"""우리가 그린 차트: (a) 표 1·2의 FID 변화를 손실 교체 효과와 토크나이저 교체 효과로 나눈 막대, (b) 생성 스텝별 예측 토큰 수. 결과: ../figures/mar_decomposition_schedule.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import minimal_impl as M

for name in ("Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

R = json.loads((Path(__file__).parent / "recompute_results.json").read_text())
D = R["loss_vs_tokenizer_decomposition"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
labels = ["CFG 없음\n(8.79 → 3.50)", "CFG 있음\n(3.69 → 1.98)"]
loss = [D["noCFG"]["loss_same_tokenizer_ln"], D["CFG"]["loss_same_tokenizer_ln"]]
tok = [D["noCFG"]["tokenizer_ln"], D["CFG"]["tokenizer_ln"]]
ax[0].bar(labels, loss, color="#4c78a8", label="손실만 교체 (같은 VQ-16, 표 2 대 표 1)")
ax[0].bar(labels, tok, bottom=loss, color="#f58518", label="토크나이저 교체 (VQ-16 → KL-16, 표 2 대 표 1)")
for i, (a, b) in enumerate(zip(loss, tok)):
    ax[0].text(i, a / 2, f"{100*a/(a+b):.0f}%", ha="center", color="white")
    ax[0].text(i, a + b / 2, f"{100*b/(a+b):.0f}%", ha="center")
ax[0].set_ylabel("ln(FID 비율)")
ax[0].set_title("MAR 기본 설정: 교차 엔트로피 → Diffusion Loss의 FID 감소 분해")
ax[0].legend(fontsize=7, loc="upper right")
ax[0].title.set_fontsize(9)
n = [x[2] for x in M.mask_schedule(256, 64)]
ax[1].bar(range(1, 65), n, color="#54a24b")
ax[1].set_xlabel("자기회귀 스텝")
ax[1].set_ylabel("이번 스텝에 예측하는 토큰 수")
ax[1].set_title("생성 순서 스케줄 (256 토큰, 64 스텝, 코사인)", fontsize=9)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "mar_decomposition_schedule.png", dpi=130)
print("saved")
