"""recompute_results.json에서 그래프 두 장을 그린다 (matplotlib, 수 초).
own_r20_gap.png : R@20 집계값과 '같은 검색기' 비교, 차이의 95% 구간(가정 격자)
own_source_mix.png : 정답·hard negative·코퍼스의 출처/연도 구성
"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "analysis" / "recompute_results.json").read_text())
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
for f in ("Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"):
    try:
        from matplotlib import font_manager as fm
        if any(f in x.name for x in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    except Exception: pass
plt.rcParams["axes.unicode_minus"] = False

# --- 1. R@20 집계 ---
agg = R["table3_aggregate_R@20"]
names = ["Qwen3-Emb-8B", "Gemini-Emb-2", "GPT-4.1 tool-calling", "Fable5.1 deep research"]
labels = ["Qwen3-Emb-8B\n(검색기)", "Gemini-Emb-2\n(에이전트가 부르는 검색기)", "GPT-4.1\ntool-calling", "Fable 5.1\ndeep research*"]
cols = ["#1f5fae", "#6b9bd1", "#c0504d", "#8a8a85"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
v = [agg[n]["macro_by_query"] for n in names]
lo = [agg[n]["round_range"][0] for n in names]; hi = [agg[n]["round_range"][1] for n in names]
ax[0].bar(range(4), v, color=cols, yerr=[[a - b for a, b in zip(v, lo)], [b - a for a, b in zip(v, hi)]], capsize=3)
for i, x in enumerate(v): ax[0].text(i, x + 0.015, f"{x:.3f}", ha="center", fontsize=9)
ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels, fontsize=7.5)
ax[0].set_ylim(0, 0.62); ax[0].set_ylabel("Recall@20 (894개 쿼리 평균)")
ax[0].set_title("Table 3을 쿼리 수로 가중해 재계산\n(막대 끝 선 = 표의 소수 둘째 자리 반올림 범위)", fontsize=9)
ax[0].text(0.02, 0.57, "*사후 학습 모델, 비교 전용", fontsize=7.5, color="#55544f")
# --- 2. 차이의 z, 가정 격자(deff 2) ---
tests = R["diff_tests"]
keys = list(tests)
short = ["agent - Qwen3-8B\n(초록의 0.42 대 0.48)", "agent - Gemini-Emb-2\n(같은 검색기)", "Fable DR - Qwen3-8B", "Fable DR - Gemini-Emb-2"]
phis = [0.3, 0.5, 0.7, 0.9]
for i, k in enumerate(keys):
    d = tests[k]["diff"]
    for j, ph in enumerate(phis):
        g = tests[k]["grid"][f"phi{ph}_deff2"]
        ax[1].plot([g["ci95"][0], g["ci95"][1]], [i + (j - 1.5) * 0.15] * 2, color="#1f5fae", lw=2, alpha=0.35 + 0.2 * j)
    ax[1].plot([d], [i], "k|", ms=12)
ax[1].axvline(0, color="#55544f", lw=0.8)
ax[1].set_yticks(range(4)); ax[1].set_yticklabels(short, fontsize=7.5); ax[1].invert_yaxis()
ax[1].set_xlabel("R@20 차이 (95% 구간, 진한 선일수록 두 시스템의 적중이 더 겹친다고 가정)", fontsize=7.5)
ax[1].set_title("차이의 불확실성: 쿼리별 결과가 비공개라 가정 격자", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_r20_gap.png", dpi=170); plt.close(fig)

# --- 3. 출처 구성 ---
mix = R["source_year_mix"]
cats = ["non_arxiv", "pre2020", "2020_2024", "2025plus"]
cn = ["arXiv 밖(S2/OA)", "2020년 이전", "2020–2024", "2025년 이후"]
rows = [("코퍼스 전체", mix["corpus_base_rate_(paper Tables 9,10)"]), ("hard negative", mix["hard_neg"]),
        ("SubQ 정답", mix["pos_sub"]), ("CoreQ 정답", mix["pos_core"])]
fig, ax = plt.subplots(figsize=(8, 3.2))
colors = ["#c0504d", "#e0a458", "#b8c4d6", "#1f5fae"]
for i, (nm, d) in enumerate(rows):
    left = 0
    for c, col in zip(cats, colors):
        ax.barh(i, d[c], left=left, color=col, label=cn[cats.index(c)] if i == 0 else None)
        if d[c] > 0.045: ax.text(left + d[c] / 2, i, f"{d[c]*100:.0f}%", ha="center", va="center", fontsize=8, color="white" if col in ("#1f5fae", "#c0504d") else "black")
        left += d[c]
ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 1)
ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
ax.set_xlabel("문서 id로 본 출처·연도 비율 (위 두 줄이 정답)", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "own_source_mix.png", dpi=170); plt.close(fig)
print("ok")
