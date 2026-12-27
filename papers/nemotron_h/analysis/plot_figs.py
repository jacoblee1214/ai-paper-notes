"""nemotron_checks_results.json 과 analysis/nemotron_checks_results.json 의 layout.pattern 으로 우리 그래프를 그린다 (report/figures/own_*.png).

  own_layout.png   : 8B, 56B, 47B의 층 구성(공개 config 의 hybrid_override_pattern)
  own_cache.png    : 시퀀스 하나당 캐시(KV + SSM 상태) 대 문맥 길이
  own_table4.png   : 표 4에서 Nemotron-H-56B와 Qwen-2.5-72B의 차이와 표본 오차 구간
  own_table6.png   : 표 6의 후보 세 개, 증류 전후 평균
  own_roofline.png : 처리량 배수 대 메모리 roofline 추정 범위

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figs.py   (matplotlib)
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "nemotron_checks_results.json").read_text())

for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, GREY, GREEN, ORANGE = "#1f5fae", "#c0392b", "#7a7a75", "#2e8b57", "#d98324"


def fig_layout():
    cfg = {f"{k} ({R['layout'][k]['total']}층)": R["layout"][k]["pattern"] for k in ("8B", "47B", "56B")}
    col = {"M": "#7fb77e", "-": "#9db8e8", "*": "#d8574f"}
    fig, ax = plt.subplots(figsize=(11, 3.0))
    for row, (name, pat) in enumerate(cfg.items()):
        y = len(cfg) - 1 - row
        for i, ch in enumerate(pat):
            ax.add_patch(plt.Rectangle((i, y), 0.9, 0.8, color=col[ch], lw=0))
        ax.text(-1.5, y + 0.4, name, ha="right", va="center", fontsize=10)
    ax.set_xlim(-14, 120)
    ax.set_ylim(-0.2, 3.1)
    ax.axis("off")
    for ch, lab in (("M", "Mamba-2"), ("-", "FFN"), ("*", "attention")):
        ax.add_patch(plt.Rectangle((0 + {"M": 0, "-": 12, "*": 20}[ch], 2.95), 3, 0.25, color=col[ch], lw=0))
        ax.text(4 + {"M": 0, "-": 12, "*": 20}[ch], 3.07, lab, va="center", fontsize=9)
    ax.set_title("공개 config 의 층 구성: 47B는 Mamba 연속(MM)과 FFN 연속(---)이 있어 '번갈아' 규칙이 깨짐", fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "own_layout.png", dpi=170)
    plt.close(fig)


def fig_cache():
    Ls = [2 ** i for i in range(10, 21)]
    c = R["cache"]["kv_elems_per_token"]
    GiB = 2 ** 30
    cross = R["cache"]["kv_equals_ssm_tokens"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    # 비교: bf16 KV 만
    for m, colr, ls in (("Llama-3.1-405B", GREY, "--"), ("Qwen2.5-72B", RED, "-"), ("Llama-3.1-8B", ORANGE, ":")):
        ax.plot(Ls, [c[m] * L * 2 / GiB for L in Ls], color=colr, ls=ls, label=f"{m} (KV, bf16)")
    for k, colr in (("56B", BLUE), ("47B", GREEN), ("8B", "#6a3d9a")):
        ssm = cross[k]["ssm_elems"] * 2 / GiB
        ax.plot(Ls, [ssm + c[f"NemotronH-{k}"] * L * 2 / GiB for L in Ls], color=colr, lw=2, label=f"Nemotron-H-{k} (KV + SSM 상태, bf16)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.axvline(65536 + 512, color="#bbbbbb", lw=0.8)
    ax.text(65536 + 512, 0.4, " 논문 처리량 측정 길이(입력 65,536)", fontsize=7.5, color=GREY, va="bottom", rotation=90)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("문맥 길이 (토큰)")
    ax.set_ylabel("시퀀스 하나의 캐시 (GiB)")
    ax.set_title("캐시는 attention 층 수에 비례해 자라고 Mamba 상태는 길이와 무관", fontsize=10.5)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "own_cache.png", dpi=170)
    plt.close(fig)


def fig_table4():
    t = R["table4"]["per_task"]
    names = list(t.keys())
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    for i, n in enumerate(names):
        d = t[n]["NH56-Qwen72"]
        diff, se = d["diff"], d["se_unpaired"]
        ax.plot([diff - 1.96 * se, diff + 1.96 * se], [i, i], color=GREY, lw=2, alpha=0.7)
        ax.plot(diff, i, "o", color=BLUE if diff > 0 else RED, ms=6)
        ax.text(max(diff + 1.96 * se, 0) + 1.0, i, f"z={d['z_unpaired']:+.1f}", va="center", fontsize=7.5, color=GREY)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{n} (n={t[n]['n_items(가정)']})" for n in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-14, 36)
    ax.set_xlabel("Nemotron-H-56B - Qwen-2.5-72B (정확도 %p), 막대는 독립 표본 95% 구간(짝지음이면 더 좁음)")
    ax.set_title("표 4: 17개 과제 중 8개는 구간이 0을 덮음(코드, ARC, Winogrande, PIQA, OBQA)", fontsize=10.5)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "own_table4.png", dpi=170)
    plt.close(fig)


def fig_table6():
    t6 = R["table6"]
    pre, post = t6["avg_pre"], t6["avg_post"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, (a, b) in enumerate(zip(pre, post)):
        ax.plot([0, 1], [a, b], "-o", color=[BLUE, GREEN, ORANGE][i], label=f"후보 {i + 1}")
        ax.text(-0.03, a, f"{a}", ha="right", va="center", fontsize=9)
        ax.text(1.03, b + [-0.45, 0.45, 0.0][i], f"{b}", ha="left", va="center", fontsize=9)
    ax.axhline(70.6, color=GREY, ls="--", lw=1)
    ax.text(0.5, 70.9, "부모 56B 70.6", ha="center", fontsize=8, color=GREY)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["짧은 증류 전(≈7B 토큰)", "짧은 증류 후"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("표 6 AVERAGE")
    ax.set_title("순위가 뒤집힘: 증류 전 점수는 증류 후 순위를 예측하지 못함\n(Spearman -0.5, 증류 후 세 후보 차이 0.3)", fontsize=9.5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "own_table6.png", dpi=170)
    plt.close(fig)


def fig_roofline():
    rat = R["roofline"]["ratios"]
    groups = {"56B 대 Qwen-72B": ("56B/Qwen72B", 2.4), "56B 대 Llama-70B": ("56B/Llama70B", 2.4),
              "47B 대 Qwen-72B": ("47B/Qwen72B", 2.9), "47B 대 56B": ("47B/56B", 1.2), "56B 대 Llama-405B": ("56B/405B", 19.6)}
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    for i, (lab, (key, meas)) in enumerate(groups.items()):
        vals = [v for tag in rat for k, v in rat[tag].items() if k.startswith(key) and v is not None]
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [i, i], color=BLUE, lw=7, alpha=0.55, solid_capstyle="butt")
        ax.plot(meas, i, "D", color=RED, ms=8)
        ax.text(max(hi, meas) * 1.12, i, f"{lo:.1f}-{hi:.1f}", va="center", fontsize=8, color=BLUE)
    ax.set_xscale("log")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(list(groups.keys()))
    ax.invert_yaxis()
    ax.set_xlim(0.8, 120)
    ax.set_xlabel("처리량 배수 (파랑: 가정 8가지에서의 roofline 범위, 빨강: 논문 측정)")
    ax.set_title("측정 배수는 범위의 안쪽이거나 아래쪽(47B 대 Qwen)이고, 범위가 넓어 산술이 확인해 주지는 못함", fontsize=10)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "own_roofline.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_layout()
    fig_cache()
    fig_table4()
    fig_table6()
    fig_roofline()
    print("wrote figures to", OUT)
