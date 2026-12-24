"""verify_claims_results.json 으로 우리 그래프 세 장을 그린다(논문 그림 아님).

  own_serial_depth.png : 층 L, 토큰 T에서 가장 긴 직렬 경로(샘플링 있음/없음)
  own_baker_recall.png : Baker 표 1 재현율과 사례 수 가정에 따른 Wilson 구간
  own_claim_matrix.png : 주장 C1-C13의 판정과 확인 수준

실행: OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py   (논문 폴더 안에서)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "analysis" / "verify_claims_results.json").read_text(encoding="utf-8"))

names = {f.name for f in font_manager.fontManager.ttflist}
for cand in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if cand in names:
        plt.rcParams["font.family"] = cand
        break
plt.rcParams["axes.unicode_minus"] = False
C1, C2, C3 = "#1f5fae", "#d9822b", "#777777"


def fig_serial_depth():
    cs = R["A_information_flow"]["cases"]
    x = list(range(len(cs)))
    lab = [f'L={c["L"]}, T={c["T"]}' for c in cs]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.38
    no = [c["longest_serial_without_sampling"] for c in cs]
    yes = [c["longest_serial_with_sampling"] for c in cs]
    ax.bar([i - w / 2 for i in x], no, w, color=C3, label="샘플링 간선 없음 (= L)")
    ax.bar([i + w / 2 for i in x], yes, w, color=C1, label="샘플링 간선 있음 (= L x T)")
    for i, (a, b) in enumerate(zip(no, yes)):
        ax.text(i - w / 2, a + 3, str(a), ha="center", fontsize=9)
        ax.text(i + w / 2, b + 3, str(b), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(lab)
    ax.set_ylabel("가장 긴 직렬 경로의 노드 수")
    ax.set_title("직렬 깊이는 샘플링된 토큰 수에 비례해서만 늘어난다")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_serial_depth.png", dpi=170)
    plt.close(fig)


def fig_baker():
    rows = R["C_wilson_sensitivity"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    labs = ["exit(0)", "raise SkipTest", "합산"]
    act, cot = [40, 80, 60], [93, 97, 95]
    xs = range(3)
    a.bar([i - 0.2 for i in xs], act, 0.4, color=C3, label="행동 감시")
    a.bar([i + 0.2 for i in xs], cot, 0.4, color=C1, label="CoT 감시(GPT-4o)")
    for i in xs:
        a.text(i - 0.2, act[i] + 1.5, str(act[i]), ha="center", fontsize=9)
        a.text(i + 0.2, cot[i] + 1.5, str(cot[i]), ha="center", fontsize=9)
    a.set_xticks(list(xs))
    a.set_xticklabels(labs)
    a.set_ylim(0, 125)
    a.set_ylabel("재현율 (%, 정규식 라벨 대비)")
    a.set_title("Baker 외 표 1 (인쇄값)")
    a.legend(frameon=False, loc="upper left", fontsize=8, ncol=1)
    ns = [r["n_hacks"] for r in rows]
    for k, (key, col, off) in enumerate([("action_60", C3, -0.06), ("cot_95", C1, 0.06)]):
        for i, r in enumerate(rows):
            lo, hi = r[key]
            x = i + off
            b.plot([x, x], [lo * 100, hi * 100], color=col, lw=3)
            b.plot([x], [(60 if k == 0 else 95)], "o", color=col, ms=4)
    b.set_xticks(range(len(ns)))
    b.set_xticklabels([str(n) for n in ns])
    b.set_xlabel("가정한 해킹 사례 수 n (논문에 없음)")
    b.set_ylabel("Wilson 95% 구간 (%)")
    b.set_title("60% 대 95%: n이 30 이상이면 구간이 갈린다")
    for a_ in (a, b):
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "own_baker_recall.png", dpi=170)
    plt.close(fig)


# 주장별 판정(04와 같은 값)과 확인 수준
VERDICT = [
    ("C1", "지지하나 단서", "계산+초록"),
    ("C2", "일부 지지, 일부 반례", "초록"),
    ("C3", "지지하나 단서", "원문 일부"),
    ("C4", "지지", "원문 일부+저장소"),
    ("C5", "근거가 간접(당시)", "초록"),
    ("C6", "지지하나 단서", "원문 일부"),
    ("C7", "당시 추측, 이후 지지", "초록"),
    ("C8", "방향 맞음, 크기 불명", "초록"),
    ("C9", "지지", "저장소"),
    ("C10", "검증 불가(규범)", "미확인"),
    ("C11", "단서(제안)", "저장소+초록"),
    ("C12", "규범, 이행 부분적", "초록"),
    ("C13", "지지", "저장소+초록"),
]
COL = {"지지": "#2f7d4f", "지지하나 단서": "#7aa95c", "일부 지지, 일부 반례": "#d9a441", "근거가 간접(당시)": "#d9822b",
       "당시 추측, 이후 지지": "#d9822b", "방향 맞음, 크기 불명": "#d9a441", "검증 불가(규범)": "#999999",
       "단서(제안)": "#d9a441", "규범, 이행 부분적": "#999999"}


def fig_claims():
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (c, v, lvl) in enumerate(VERDICT):
        y = len(VERDICT) - 1 - i
        ax.barh(y, 1, color=COL[v], height=0.78)
        ax.text(0.03, y, f"{c}  {v}", va="center", fontsize=9.5, color="white" if COL[v] in ("#2f7d4f", "#7aa95c", "#999999") else "black")
        ax.text(1.03, y, lvl, va="center", fontsize=9, color="#444")
    ax.set_xlim(0, 1.6)
    ax.set_ylim(-1.8, len(VERDICT) + 0.4)
    ax.axis("off")
    ax.text(1.03, len(VERDICT) - 0.1, "확인 수준", fontsize=9, fontweight="bold")
    ax.set_title("주장 C1-C13의 판정", fontsize=11, loc="left")
    ax.text(0, -1.4, "색: 진녹 지지, 연두 지지하나 단서, 노랑 일부·제안, 주황 간접·추측, 회색 검증 불가", fontsize=8.5, color="#444")
    fig.tight_layout()
    fig.savefig(OUT / "own_claim_matrix.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_serial_depth()
    fig_baker()
    fig_claims()
    print("ok")
