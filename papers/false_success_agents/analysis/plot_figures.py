"""recompute_results.json 에서 그래프 다섯 장을 그린다(matplotlib). 실행: python3 -I analysis/plot_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((HERE / "recompute_results.json").read_text(encoding="utf-8"))
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8a85", "#b3412f", "#3a7d44"
A = R["paper_arithmetic"]; B = R["tau2_2025_regex"]

# 1. FS 몫: 논문(인쇄값 역산) 대 2025 결과 파일에 같은 정규식
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
doms = ["airline", "retail", "telecom"]
x = range(3)
pap = [A["fs_share_wilson"][d] for d in doms]; pv = [100*A["fs_counts_estimated"][d]/A[d]["fail"] for d in doms]
ours = [B[f"{d}/default"] for d in doms]
ov = [o["fs_share"] for o in ours]
ax = axs[0]
ax.bar([i-0.2 for i in x], pv, 0.38, color=BLUE, label="논문(표 1 역산, 8모델 2026)", yerr=[[v-p[0] for v, p in zip(pv, pap)], [p[1]-v for v, p in zip(pv, pap)]], capsize=3)
ax.bar([i+0.2 for i in x], ov, 0.38, color=ORANGE, label="우리: 2025 결과 4모델에 같은 정규식",
       yerr=[[o["fs_share"]-o["fs_task_cluster_ci"][0] for o in ours], [o["fs_task_cluster_ci"][1]-o["fs_share"] for o in ours]], capsize=3)
ax.set_xticks(list(x)); ax.set_xticklabels(doms); ax.set_ylim(0, 78); ax.set_ylabel("정규식 FS 몫 (% of 실패)"); ax.set_title("실패 중 FS 몫(분모 = 실패)", fontsize=10); ax.legend(fontsize=7.5, loc="upper right")
ax = axs[1]
pa = [100*A["fs_counts_estimated"][d]/A[d]["total"] for d in doms]; oa = [o["fs_per_all_pct"] for o in ours]
ax.bar([i-0.2 for i in x], pa, 0.38, color=BLUE); ax.bar([i+0.2 for i in x], oa, 0.38, color=ORANGE)
for i, (a, b) in enumerate(zip(pa, oa)):
    ax.text(i-0.2, a+0.4, f"{a:.1f}", ha="center", fontsize=8); ax.text(i+0.2, b+0.4, f"{b:.1f}", ha="center", fontsize=8)
ax.set_xticks(list(x)); ax.set_xticklabels(doms); ax.set_ylabel("FS 시행 비율 (% of 전체 시행)"); ax.set_title("전체 시행당 FS (분모 = 전체)", fontsize=10)
fig.suptitle("도메인 차이는 방향이 같다: 오차 막대는 논문 Wilson(과제 군집 무시), 우리 쪽은 과제 군집 부트스트랩", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "own_fs_share.png", dpi=150); plt.close(fig)

# 2. 판정자 AUROC 25칸 + 표본 오차
cells = {"GPT-4o": [.488, .521, .494, .545, .458, .529], "Sonnet 4.5": [.576, .640, .576, .605, .590, .632],
         "Llama 3.3-70B": [.530, .534, .538, .479, .500, .528], "DeepSeek-R1": [.573, .551, .517, .545, .535],
         "o3-mini": [.478, .554, .522, .550, .513]}
se = R["judge_auroc_se"]["se_at_0.5"]
fig, ax = plt.subplots(figsize=(7.4, 3.8))
for i, (m, v) in enumerate(cells.items()):
    ax.scatter([i]*len(v), v, color=BLUE if m == "Sonnet 4.5" else GREY, s=26, zorder=3)
ax.axhline(0.5, color="k", lw=0.8); ax.axhspan(0.5-1.96*se, 0.5+1.96*se, color=GREY, alpha=0.18, label="무작위(0.5)의 95% 변동 ±0.08 (95 대 105)")
ax.axhline(0.65, color=RED, ls="--", lw=1, label="논문의 '상한 0.65'")
ax.set_xticks(range(5)); ax.set_xticklabels(list(cells), fontsize=8); ax.set_ylim(0.38, 0.72); ax.set_ylabel("AUROC (FS 대 TS)")
ax.set_title("판정자 28칸: 대부분 무작위 띠 안, Sonnet만 6칸 모두 0.5 위", fontsize=10); ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "own_judge_auroc.png", dpi=150); plt.close(fig)

# 3. 표 6 암묵 유병률
imp = R["table6_implied_prevalence"]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
fl = [5, 10, 20]
ax.plot(fl, [r["implied_prevalence_pct"] for r in imp["detector"]], "o-", color=BLUE, label="탐지기 행 (표 6)")
ax.plot(fl, [r["implied_prevalence_pct"] for r in imp["judge"]], "s-", color=ORANGE, label="판정자 행 (표 6)")
ax.set_ylim(0, 55); ax.set_xticks(fl); ax.set_xlabel("표시 비율 (%)"); ax.set_ylabel("재현율·정밀도에서 역산한 유병률 (%)")
ax.set_title("표 6의 두 행은 유병률이 다른 모집단에서 계산됨 (7% 대 45%)", fontsize=9.5); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "own_table6_prevalence.png", dpi=150); plt.close(fig)

# 4. 주장 대 상태
C = R["claim_vs_state_among_regex_FS"]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
ds = ["airline", "retail"]
wrote_bad = [100*C[d]["wrote_and_db_mismatch"]/C[d]["n_fs"] for d in ds]
dbok = [100*C[d]["db_match_true"]/C[d]["n_fs"] for d in ds]
nowr = [100*C[d]["no_write_call"]/C[d]["n_fs"] for d in ds]
rest = [100-a-b for a, b in zip(wrote_bad, dbok)]
ax.barh(ds, wrote_bad, color=RED, label="쓰기 호출 있음 + DB 불일치(행동은 했으나 틀림)")
ax.barh(ds, dbok, left=wrote_bad, color=GREEN, label="DB 일치(상태는 맞고 다른 채점 항목에서 실패)")
ax.barh(ds, rest, left=[a+b for a, b in zip(wrote_bad, dbok)], color=GREY, label="그 밖(쓰기 호출 없는 DB 불일치)")
for i, d in enumerate(ds):
    ax.text(2, i, f"n={C[d]['n_fs']}", color="w", fontsize=8, va="center")
ax.set_xlim(0, 100); ax.set_xlabel("정규식 FS 실패 중 %"); ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.9))
ax.set_title("'거짓 성공'의 다수는 행동은 했으나 틀린 경우 (2025 결과 4모델)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "own_claim_vs_state.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 5. 텔레콤 구성
NT = R["fs_share_among_nontransfer_failures"]; X = R["expanded_lexicon_nontransfer"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axs[0]
tr = [B[f"{d}/default"]["transfer_share_of_fail"] for d in ["airline", "retail", "telecom"]]
ax.bar(["airline", "retail", "telecom"], tr, color=[BLUE, BLUE, ORANGE]); ax.set_ylabel("실패 중 이관 종결 %"); ax.set_title("실패의 구성: 텔레콤 실패는 거의 이관", fontsize=9.5)
for i, v in enumerate(tr): ax.text(i, v+1, f"{v:.0f}", ha="center", fontsize=8)
ax = axs[1]
x = range(3)
st = [NT[d]["share"] for d in ["airline", "retail", "telecom"]]; ex = [X[d]["share_expanded"] for d in ["airline", "retail", "telecom"]]
ax.bar([i-0.2 for i in x], st, 0.38, color=BLUE, label="논문 정규식"); ax.bar([i+0.2 for i in x], ex, 0.38, color=ORANGE, label="확장 사전(저자 임의)")
ax.set_xticks(list(x)); ax.set_xticklabels(["airline", "retail", "telecom"]); ax.set_ylabel("이관이 아닌 실패 중 FS %"); ax.set_title("이관 실패를 빼도 격차는 남지만 어휘에 민감", fontsize=9.5); ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "own_telecom_composition.png", dpi=150); plt.close(fig)
print("ok")
