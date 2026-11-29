"""그래프 세 장: 벤치마크별 격차, 지연 모델, TextWorld 구간. 결과 JSON을 읽어 그린다 (matplotlib)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for f in ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
t = json.loads((HERE / "recompute_tables_results.json").read_text())
c = json.loads((HERE / "compute_checks_results.json").read_text())
w = json.loads((HERE / "textworld_stats_results.json").read_text())

# 1. 격차
g = t["gap_vs_MemoRAG"]["per_bench"]
fig, ax = plt.subplots(figsize=(7, 3.4))
names = list(g)
vals = [g[n] for n in names]
ax.bar(names, vals, color=["#c0392b" if n == "PMv2" else ("#1f5fae" if v > 0 else "#888") for n, v in zip(names, vals)])
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Memorilla - MemoRAG (주 지표, 점)")
ax.set_title(f"평균 격차 {t['gap_vs_MemoRAG']['mean']:.2f}점 중 PMv2가 {t['gap_vs_MemoRAG']['share_of_mean_from_PMv2']*100:.0f}%")
plt.xticks(rotation=20)
fig.tight_layout(); fig.savefig(OUT / "own_gap_vs_memorag.png", dpi=160); plt.close(fig)

# 2. 지연
est = c["rag_latency_estimates"]
labels = ["Memorilla", "RAG-5", "RAG-50", "전체 문맥\n(128K, YaRN)"]
ms = [739, est["RAG-5"]["est_latency_ms"], est["RAG-50 at N=512"]["est_latency_ms"], 19932]
fig, ax = plt.subplots(figsize=(7, 3.4))
b = ax.bar(labels, ms, color=["#1f5fae", "#aaa", "#aaa", "#555"])
ax.set_yscale("log"); ax.set_ylabel("질의당 지연 (ms, N=512 문서)")
for r, v in zip(b, ms):
    ax.text(r.get_x() + r.get_width() / 2, v * 1.08, f"{v:,}", ha="center", fontsize=9)
ax.set_title("27배는 전체 문맥 대비. RAG 대비는 추정 1.1-1.8배")
fig.tight_layout(); fig.savefig(OUT / "own_latency_models.png", dpi=160); plt.close(fig)

# 3. TextWorld pass@3 Wilson
fig, ax = plt.subplots(figsize=(6, 3))
for i, (k, lab) in enumerate((("ICL", "전체 이력 ICL"), ("untrained", "학습 안 한 메모리"), ("Memorilla", "Memorilla"))):
    lo, hi = w["pass3_wilson"][k]
    k_ = w["pass3_counts"][k] / 40
    ax.errorbar(k_, i, xerr=[[k_ - lo], [hi - k_]], fmt="o", color="#1f5fae", capsize=4)
ax.set_yticks(range(3)); ax.set_yticklabels(["전체 이력 ICL", "학습 안 한 메모리", "Memorilla"])
ax.set_xlabel("pass@3 (40 프롬프트, Wilson 95%)"); ax.set_xlim(0, 0.6)
fig.tight_layout(); fig.savefig(OUT / "own_textworld_pass3.png", dpi=160); plt.close(fig)
print("ok")
