"""우리가 그린 그림 세 장 (matplotlib). 입력: token_results.json, window_results.json, bench_results.json. 출력: report/figures/own_*.png
실행: python3 -I analysis/plot_figures.py"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
T = json.load(open(HERE / "token_results.json"))
W = json.load(open(HERE / "window_results.json"))
B = json.load(open(HERE / "bench_results.json"))
BLUE, RED, GREEN, GRAY = "#4c72b0", "#c44e52", "#55a868", "#999999"


def smart_resize(h, w, factor=28, min_pixels=3136, max_pixels=12845056):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


# ---- 1. 이미지 토큰 수와 영상 프레임 해상도 -----------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
ax = axs[0]
sides = list(range(56, 6001, 28))
for cap, col, lab in [(12845056, BLUE, "Hub 기본 (최대 16,384토큰)"), (28 * 28 * 1280, RED, "코드 기본 (최대 1,280토큰)")]:
    ys = []
    for s in sides:
        h, w = smart_resize(s * 9 // 16 // 28 * 28 or 28, s, max_pixels=cap, min_pixels=3136 if cap > 1e7 else 3136)
        ys.append((h // 28) * (w // 28))
    ax.plot(sides, ys, color=col, label=lab, lw=2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("가로 변 (px, 16:9 이미지)")
ax.set_ylabel("LLM 시각 토큰 수")
for x, lab in [(1920, "1080p"), (3840, "4K")]:
    ax.axvline(x, color=GRAY, ls=":", lw=0.8)
    ax.text(x * 1.03, 70, lab, fontsize=8, color="#555")
ax.set_title("같은 이미지가 설정에 따라 토큰 최대 13배 차이\n1080p: 2,691 대 1,222", fontsize=9.5)
ax.legend(fontsize=8, loc="upper left")
ax = axs[1]
vb = T["video_budget"]
x = [b["seconds"] for b in vb]
y = [b["square_side_px_allowed"] for b in vb]
ax.plot(x, y, "o-", color=BLUE, lw=2)
for b in vb:
    ax.annotate(f'{b["square_side_px_allowed"]}', (b["seconds"], b["square_side_px_allowed"]), textcoords="offset points", xytext=(4, 6), fontsize=8)
ax.axvline(384, color=RED, ls="--", lw=1)
ax.text(400, 1200, "프레임 한도(768)\n2 fps 기준 384초부터", fontsize=8, color=RED)
ax.set_xscale("log")
ax.set_xlabel("영상 길이 (초, 로그)")
ax.set_ylabel("토큰 한도(24,576) 아래 프레임 한 변 (px)")
ax.set_title("영상이 길어지면 프레임이 224×224로 수렴한다\n(정사각 프레임, 프레임 768개 상한, 28 배수 내림)", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "own_token_counts.png", dpi=150)
plt.close(fig)

# ---- 2. 창 어텐션 계산량 ------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
rows = W["rows"]
ax = axs[0]
n = [r["llm_tokens"] for r in rows]
ax.plot(n, [r["vit_gflops_window"] for r in rows], "o-", color=BLUE, lw=2, label="창 28층 + 전체 4층 (논문)")
ax.plot(n, [r["vit_gflops_allfull"] for r in rows], "s--", color=RED, lw=2, label="32층 모두 전체")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("LLM 시각 토큰 수 (ViT 패치 = 4배)")
ax.set_ylabel("ViT 순전파 GFLOPs (7B ViT)")
for r in rows:
    if r["llm_tokens"] in (256, 2691, 10549):
        ax.annotate(f'{r["ratio_allfull_over_window"]:.2f}×', (r["llm_tokens"], r["vit_gflops_allfull"]), textcoords="offset points", xytext=(-6, 8), fontsize=8, color=RED)
ax.set_title("효율 이득은 큰 입력에서만 크다\n448² 1.11×, 1080p 2.03×, 4K 3.83×", fontsize=9.5)
ax.legend(fontsize=8)
ax = axs[1]
ax.plot(n, [100 * r["full_layers_share_of_vit"] for r in rows], "o-", color=GREEN, lw=2)
for r in rows:
    if r["llm_tokens"] in (256, 2691, 10549, 16320):
        ax.annotate(f'{100 * r["full_layers_share_of_vit"]:.0f}%', (r["llm_tokens"], 100 * r["full_layers_share_of_vit"]), textcoords="offset points", xytext=(-4, 7), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("LLM 시각 토큰 수")
ax.set_ylabel("전체 어텐션 4층의 어텐션이 ViT FLOPs에서 차지하는 비율 (%)")
ax.set_title("'선형'은 근사: 기본 최대 해상도에서 전체 4층이 절반\n(로그-로그 기울기 1.01 → 1.44)", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "own_window_flops.png", dpi=150)
plt.close(fig)

# ---- 3. 표 6 grounding: 72B 대 1위 모델, 그리고 표본 오차 ------------------------
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6))
ax = axs[0]
g = B["table6_rank"]
labels = [r["bench"] for r in g]
diffs = [r["diff"] for r in g]
ax.barh(range(len(g)), diffs, color=[RED if d < 0 else BLUE for d in diffs])
ax.set_yticks(range(len(g)))
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlim(-13.5, 6)
for i, r in enumerate(g):
    ax.text(0.2, i, f'{r["diff"]:+.1f} vs {r["best_other_name"][:15]}', ha="left", va="center", fontsize=7)
ax.set_xlabel("Qwen2.5-VL-72B − 표 안의 최고 비교 모델 (점)")
ax.set_title("표 6: 10행 모두 2위 (1위 0행)\n본문 'leading performance'와 다름", fontsize=9.5)
ax = axs[1]
iv = [r for r in B["intervals"] if r["bench"].startswith("RefCOCO") or r["bench"] in ("CountBench", "ScreenSpot", "ScreenSpot Pro")]
y = list(range(len(iv)))
ax.barh(y, [r["diff_pts"] for r in iv], color=[RED if r["diff_pts"] < 0 else BLUE for r in iv])
ax.errorbar([0] * len(iv), y, xerr=[r["mde_d02"] for r in iv], fmt="none", ecolor="k", capsize=3, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([f'{r["bench"]} (n={r["n"]})' for r in iv], fontsize=7.5)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("72B − 최고 기준선 (점). 검은 막대 = ±MDE (d = 0.2)")
ax.set_title("grounding·GUI 차이와 MDE\n(문항 수는 기억한 값 recalled, 참고)", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG / "own_grounding.png", dpi=150)
plt.close(fig)
print("ok")
