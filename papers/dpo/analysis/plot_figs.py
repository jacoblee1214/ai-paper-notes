"""run_checks_results.json의 값으로 03의 그래프 한 장을 그린다(직접 계산한 값, 논문 그림이 아님)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = Path(__file__).parent
d = json.loads((here / "run_checks_results.json").read_text(encoding="utf-8"))

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

traj = d["dpo_logits_10_steps(beta=0.5,lr=5)"]
steps = [t["step"] for t in traj]
J_star = d["J_at_optimum"]
cos = d["cosine_dpo_vs_rlhf_logits_at_ref_by_reward_scale"]
cos_u = d["cosine_dpo_vs_rlhf_logits_uniform_pairs"]

fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.6))

ax[0].plot(steps, [t["KL(pi*||pi)"] for t in traj], "o-", color="#1f6f8b")
ax[0].set_xlabel("DPO 갱신 스텝 (학습률 5, β = 0.5)")
ax[0].set_ylabel("KL(π* ‖ π_θ)")
ax[0].set_title("모집단 DPO 10스텝: 최적해로 단조 접근")

ax[1].plot(steps, [t["J"] for t in traj], "o-", color="#b5532a", label="J(π_θ)")
ax[1].axhline(J_star, color="gray", ls="--", label="J(π*) = β log Z")
ax[1].set_xlabel("DPO 갱신 스텝")
ax[1].set_ylabel("KL 제약 보상 목적 J")
ax[1].set_title("같은 10스텝에서 RLHF 목적 J도 증가")
ax[1].legend(frameon=False)

xs = [float(k) for k in cos]
ax[2].semilogx(xs, [cos[k] for k in cos], "o-", color="#2a7f4f", label="쌍을 π_ref에서 뽑음")
xu = [float(k) for k in cos_u]
ax[2].semilogx(xu, [cos_u[k] for k in cos_u], "s--", color="#8a4f9e", label="쌍을 균등하게 뽑음")
ax[2].set_ylim(0.4, 1.02)
ax[2].set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
ax[2].set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
ax[2].minorticks_off()
ax[2].set_xlabel("보상 규모 s (R → sR)")
ax[2].set_ylabel("코사인(DPO 방향, RLHF 방향)")
ax[2].set_title("참조에서의 두 방향 (시퀀스 로짓)")
ax[2].legend(frameon=False, loc="lower left")

for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("어휘 3, 길이 3 토이(27개 시퀀스)에서 직접 계산한 값 (학습 아님, 표본 없음)", fontsize=10, y=1.02)
fig.tight_layout()
out = here.parent / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "dpo_toy.png", dpi=150, bbox_inches="tight")
