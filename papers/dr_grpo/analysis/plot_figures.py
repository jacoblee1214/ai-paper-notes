"""결과 JSON(bias_results.json, tables_results.json)을 읽어 report/figures/own_*.png 세 장을 그린다.

  own_bias.png  : (a) 응답 4개 예에서 한 걸음 뒤 오답 평균 길이 변화 / 정답률 변화, (b) 참 기울기와의 코사인, (c) std 나눔의 질문 난이도 가중(기대 기울기 비)
  own_seeds.png : 그림 9 곡선 재작도(3개 시드 평균±표준편차)와 그림 5 단일 실행의 정확도 차이(Dr.GRPO - GRPO)를 시드 표준편차 대와 비교
  own_table.png : Oat-Zero-7B의 AIME(13/30) Wilson 구간과 평균 점수 차이의 95% 구간(비짝)
실행: python3 -I plot_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
RED, GREY, BLUE, GREEN = "#a02b2b", "#7f7f7f", "#1f5fae", "#2e7d32"

bias = json.loads((HERE / "bias_results.json").read_text(encoding="utf-8"))
tab = json.loads((HERE / "tables_results.json").read_text(encoding="utf-8"))


def fig_bias():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    rows = {(r["estimator"], r["ddof"]): r for r in bias["example_G4"]}
    order = [("dr", 1, "Dr. GRPO"), ("no_len", 1, "길이 나눔 제거\n(std 나눔만)"), ("no_std", 1, "std 나눔 제거\n(길이 나눔만)"),
             ("grpo", 1, "GRPO"), ("tokmean", 1, "그룹 토큰 평균")]
    vals = [rows[(k, d)]["dLwrong_per_dJ"] for k, d, _ in order]
    cols = [RED, RED, GREY, GREY, BLUE]
    ax[0].bar(range(len(order)), vals, color=cols)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xticks(range(len(order)))
    ax[0].set_xticklabels([o[2] for o in order], fontsize=7.5)
    ax[0].set_title("(a) 정답률 +1점당 오답 평균 길이 변화(토큰)\n응답 4개 예, G=4 정확 열거", fontsize=9.5)
    for i, v in enumerate(vals):
        ax[0].text(i, v + 12 if v >= 0 else v + 12, f"{v:+.0f}", ha="center", fontsize=8, color="w" if v < 0 else "k", va="bottom" if v >= 0 else "bottom")
    cs = [rows[(k, d)]["cos_with_gradJ"] for k, d, _ in order]
    ax[1].bar(range(len(order)), cs, color=cols)
    ax[1].set_ylim(0.85, 1.005)
    ax[1].set_xticks(range(len(order)))
    ax[1].set_xticklabels([o[2] for o in order], fontsize=7.5)
    ax[1].set_title("(b) 기대 기울기와 참 기울기 ∇J의 코사인", fontsize=9.5)
    for i, v in enumerate(cs):
        ax[1].text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    for Gn, c in (("G2", GREY), ("G8", BLUE), ("G16", RED)):
        rr = bias["difficulty_weight_ratio"][Gn]
        ax[2].plot([r["p"] for r in rr], [r["ratio_ddof1"] for r in rr], "o-", color=c, label=Gn.replace("G", "G = "))
    ax[2].set_xlabel("질문의 성공 확률 p")
    ax[2].set_ylabel("GRPO 기대 기울기 / Dr. GRPO 기대 기울기")
    ax[2].set_title("(c) std 나눔이 주는 질문별 가중(길이 동일, 이진 보상)", fontsize=9.5)
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "own_bias.png", dpi=170)
    plt.close(fig)


def fig_seeds():
    d9 = tab["digitized"]["fig9"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, a, ylab in (("acc", ax[0], "평균 벤치마크 정확도(%)"), ("len", ax[1], "평균 출력 길이")):
        for nm, c, lab in (("grpo", GREY, "GRPO"), ("dr_grpo", RED, "Dr. GRPO")):
            s = d9[k][nm]
            m = s["mean"]
            sd = [0] + s["std_half_width"][1:]
            a.plot(s["step"], m, "-o", ms=3, color=c, label=lab)
            a.fill_between(s["step"], [x - y for x, y in zip(m, sd)], [x + y for x, y in zip(m, sd)], color=c, alpha=0.25)
        a.set_xlabel("정책 반복 스텝")
        a.set_ylabel(ylab)
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    ax[0].set_title("(a) 그림 9 재작도: 정확도, 3개 시드 평균±표준편차\n점별 Welch p<0.05: 2/8, Holm 후 0/8", fontsize=9.5)
    ax[1].set_title("(b) 그림 9 재작도: 길이\n점별 p<0.05: 6/8, Holm 후 3/8", fontsize=9.5)
    fs = tab["figure_stats"]
    steps = fs["fig5_acc_steps"]
    diff = fs["fig5_acc_diff_pts"]
    sd = fs["fig9_acc_sd_median_pts"]
    ax[2].bar(steps, diff, width=9, color=[RED if x >= 0 else GREY for x in diff])
    ax[2].axhspan(-sd, sd, color=BLUE, alpha=0.15, label=f"그림 9 시드 표준편차 중앙값 ±{sd}점")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_xlabel("정책 반복 스텝")
    ax[2].set_ylabel("Dr. GRPO - GRPO 평균 정확도(점)")
    ax[2].set_title("(c) 그림 5(단일 실행) 정확도 차이: 부호가 뒤바뀜", fontsize=9.5)
    ax[2].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "own_seeds.png", dpi=170)
    plt.close(fig)


def fig_table():
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    w = tab["wilson_aime"]
    t4 = {"SimpleRL-Zero-7B": 8, "PRIME-Zero-7B": 5, "OpenReasoner-Zero-7B @3k": 4, "R1-Distill-Qwen-7B @8k": 10, "Oat-Zero-7B": 13}
    ys = list(range(len(t4)))
    for y, (nm, k) in zip(ys, t4.items()):
        lo, hi = w[f"{k}/30"] if f"{k}/30" in w else (None, None)
        ax[0].plot([lo, hi], [y, y], color=RED if nm == "Oat-Zero-7B" else GREY, lw=3)
        ax[0].plot([100 * k / 30], [y], "o", color="k")
        ax[0].text(hi + 1, y, f"{k}/30 = {100 * k / 30:.1f}", va="center", fontsize=8)
    ax[0].set_yticks(ys)
    ax[0].set_yticklabels(list(t4), fontsize=8)
    ax[0].set_xlim(0, 85)
    ax[0].set_xlabel("AIME 2024 정확도(%) 와 Wilson 95% 구간 (30문항)")
    ax[0].set_title("(a) AIME24(30문항) Wilson 구간: 대부분 서로 겹침", fontsize=9.5)
    ax[0].grid(alpha=0.3)
    hh = tab["headline_vs_oat_zero_7b"]
    names = ["SimpleRL-Zero-7B", "PRIME-Zero-7B", "OpenReasoner-Zero-7B @3k", "R1-Distill-Qwen-7B @8k", "Qwen2.5-Math-7B-Instruct", "Qwen2.5-Math-7B*"]
    for i, nm in enumerate(names):
        r = hh[nm]
        lo, hi = r["avg_diff_ci95_pts"]
        sig = lo > 0 or hi < 0
        ax[1].plot([lo, hi], [i, i], color=RED if sig else GREY, lw=3)
        ax[1].plot([r["avg_diff_pts"]], [i], "o", color="k")
        ax[1].text(hi + 0.4, i, f"{r['avg_diff_pts']:+.1f}", va="center", fontsize=8)
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set_yticks(range(len(names)))
    ax[1].set_yticklabels([n.replace("Qwen2.5-Math-7B*", "Qwen2.5-Math-7B (무템플릿)") for n in names], fontsize=8)
    ax[1].set_xlabel("5개 벤치마크 평균 차이, Oat-Zero-7B - 상대 (점), 비짝 95% 구간")
    ax[1].set_title("(b) 평균 차이: 구간이 0을 지나는 쪽은 회색", fontsize=9.5)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "own_table.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_bias()
    fig_seeds()
    fig_table()
    print("wrote", [p.name for p in sorted(FIG.glob("own_*.png"))])
