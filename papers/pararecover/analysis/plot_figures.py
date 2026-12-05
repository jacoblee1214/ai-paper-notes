"""재계산 결과 JSON에서 그래프 네 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RT = json.loads((HERE / "recompute_tables_results.json").read_text(encoding="utf-8"))
RC = json.loads((HERE / "recount_tables_results.json").read_text(encoding="utf-8"))
DS = json.loads((HERE / "difficulty_stats_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f"
T2 = RT["T2_raw"]
k1 = "L1(SI,DR,ES,Avg,Pass@1)"

# 1) 모델 수준 진단(DR) 대 복구(ES), LEVEL-1
fig, ax = plt.subplots(figsize=(7.2, 4.8))
for m, v in T2.items():
    si, dr, es = v[k1][0], v[k1][1], v[k1][2]
    ax.scatter(dr, es, color=BLUE, s=32, zorder=3)
    ax.annotate(m.replace("Claude ", "").replace("DeepSeek-", "DS-"), (dr, es), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
r = RT["model_level_corr"]["L1 DR-ES"]
ax.set_xlabel("진단 점수 DR (LLM 판정 루브릭)")
ax.set_ylabel("복구 점수 ES")
ax.set_title(f"표 2 (LEVEL-1) 17개 모델: DR-ES 상관 {r['pearson']:.2f} (95% {r['ci95_fisher'][0]:.2f}~{r['ci95_fisher'][1]:.2f})", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_dr_vs_es.png", dpi=160); plt.close(fig)

# 2) Pass@1은 좁고 ES는 넓다
fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0))
for ax, key, lab, col in ((axs[0], 4, "Pass@1", GREY), (axs[1], 2, "ES", BLUE)):
    for lv, off, c in (("LEVEL-1", 0, BLUE), ("LEVEL-2", 1, ORANGE)):
        vals = sorted(v[("L1" if off == 0 else "L2") + "(SI,DR,ES,Avg,Pass@1)"][key] for v in T2.values())
        ax.plot(range(len(vals)), vals, marker="o", ms=3.5, color=c, label=lv)
    ax.set_title(f"{lab} (17개 모델, 오름차순)", fontsize=9.5)
    ax.set_xlabel("모델 순위"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylim(20, 100); axs[1].set_ylim(20, 100); axs[0].set_ylabel("점수 (같은 세로 범위)")
axs[0].legend(fontsize=8)
fig.suptitle("Pass@1은 88.8~94.8로 좁고 ES는 22.6~58.2로 넓다 (표 2)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "own_pass1_vs_es.png", dpi=160); plt.close(fig)

# 3) 인스턴스 대 고유 쿼리
fig, ax = plt.subplots(figsize=(7.0, 4.0))
labels = ["LEVEL-1\n증강", "LEVEL-1\n실제", "LEVEL-2\n증강", "LEVEL-2\n실제"]
keys = ["L1a", "L1r", "L2a", "L2r"]
rows = [DS[k]["n"] for k in keys]; uq = [DS[k]["unique_query_id"] for k in keys]
x = range(4)
ax.bar([i - 0.2 for i in x], rows, 0.4, color=BLUE, label="인스턴스 수")
ax.bar([i + 0.2 for i in x], uq, 0.4, color=ORANGE, label="고유 쿼리 수")
for i in x:
    ax.text(i - 0.2, rows[i] + 80, str(rows[i]), ha="center", fontsize=8)
    ax.text(i + 0.2, uq[i] + 80, str(uq[i]), ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(labels)
ax.set_title("증강 7,814행은 고유 쿼리 212개에서 나왔다 (공개 JSONL 재집계)", fontsize=9.5)
ax.legend(fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_query_reuse.png", dpi=160); plt.close(fig)

# 4) 표 11 Round2: 논문 대 공개 데이터
rows = RC["T11"]["rows(type,paper(R1,R2,R3),data(R1,R2,R3))"]
names = [r[0] for r in rows]; diff = [r[1][1] - r[2][1] for r in rows]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.barh(names[::-1], diff[::-1], color=RED)
ax.set_xlabel("논문 표 11 Round2 - 공개 데이터 tag_2 (인스턴스 수)")
ax.set_title("Round2 열은 오류가 하나뿐인 944개 실제 궤적의 오류를 한 번 더 센 값과 정확히 일치", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "own_table11_round2.png", dpi=160); plt.close(fig)
print("wrote 4 figures")
