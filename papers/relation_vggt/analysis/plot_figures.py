"""RelationVGGT 분석 그래프 네 장(report/figures/own_*.png). 인쇄된 표 값과 *_results.json만 읽는다.
실행: python3 -I analysis/plot_figures.py  (benchmark_stats_results.json, recompute_results.json, compute_check_results.json 필요)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GREY, RED, GREEN = "#1f5fae", "#d9822b", "#8a8984", "#b23a48", "#3a8f5c"
rec = json.loads((HERE / "recompute_results.json").read_text())
bench = json.loads((HERE / "benchmark_stats_results.json").read_text())
comp = json.loads((HERE / "compute_check_results.json").read_text())

# 1. 표 사이 일치 점검
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9))
B = rec["B_cross_checks"]
A = rec["A_table1_averages"]["Ours"]
ax[0].bar([0, 1], [A["macro_recomputed"][0], A["micro_query_weighted"][0]], color=[BLUE, ORANGE], width=0.55)
for i, v in enumerate([A["macro_recomputed"][0], A["micro_query_weighted"][0]]):
    ax[0].text(i, v + 0.006, f"{v:.3f}", ha="center", fontsize=10)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["데이터셋 평균\n(표 1 'Avg.')", "질의 가중 평균\n(119 질의)"])
ax[0].set_ylim(0.3, 0.43); ax[0].set_ylabel("mIoU"); ax[0].set_title("표 1의 평균은 데이터셋 3개의 단순 평균\nLERF(31 질의)가 1/3을 차지")
vals = [B["ours_table1_query_weighted"][1], B["ours_table2_query_weighted"][1]]
ax[1].bar([0, 1], vals, color=[BLUE, RED], width=0.55)
for i, v in enumerate(vals):
    ax[1].text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=10)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["표 1에서\n질의 가중", "표 2에서\n질의 가중"])
ax[1].set_ylim(0.54, 0.61); ax[1].set_ylabel("Ours mAcc")
ax[1].set_title(f"같은 119 질의인데 mAcc가 {B['gap_mAcc']:.3f} 다름\n(약 {B['gap_mAcc_in_queries']:.1f} 질의, mIoU는 일치)")
t = B["table11_to_table1_ScanNet++"]
labels = ["Ours\nmIoU", "Ours\nmAcc", "RF\nmIoU", "RF\nmAcc"]
keys = ["ours_mIoU", "ours_mAcc", "RF_mIoU", "RF_mAcc"]
x = np.arange(4)
ax[2].bar(x - 0.18, [t[k][0] for k in keys], 0.36, color=GREY, label="표 11 시점 가중 결합")
ax[2].bar(x + 0.18, [t[k][1] for k in keys], 0.36, color=BLUE, label="표 1 ScanNet++ 열")
ax[2].set_xticks(x); ax[2].set_xticklabels(labels); ax[2].set_ylim(0.25, 0.72)
ax[2].set_title("표 11(280 시점)을 합치면 Ours는 표 1과 일치,\nRelationField는 반올림 범위 밖"); ax[2].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "own_table_consistency.png", dpi=150); plt.close(fig)

# 2. 벤치마크 구성
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
fams = ["support/contact", "containment/enclosure", "composition", "vertical", "proximity", "similarity"]
fam_ko = {"support/contact": "지지·접촉", "containment/enclosure": "포함·둘러쌈", "composition": "부분-전체", "vertical": "수직 위치", "proximity": "근접", "similarity": "유사(같은 종류)"}
cols = [BLUE, GREEN, ORANGE, "#7b5ea7", GREY, RED]
dsn = [("lerf_rel_easy", "LERF"), ("replica_rel", "Replica"), ("scannetpp_rel_ver2", "ScanNet++")]
bottom = np.zeros(3)
for f, c in zip(fams, cols):
    vals = np.array([bench["family_by_dataset"][d].get(f, 0) for d, _ in dsn])
    ax[0].bar(range(3), vals, bottom=bottom, color=c, label=fam_ko[f], width=0.6)
    bottom += vals
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"{n}\n{bench['per_dataset'][d]['n_queries']} 질의·{bench['per_dataset'][d]['n_scenes']} 장면" for d, n in dsn])
ax[0].set_ylabel("질의 수"); ax[0].set_title("질의의 관계 가족(동사 33종을 직접 분류)\n유사 18건, 부분-전체 8건은 위치 배치 관계가 아님"); ax[0].legend(frameon=False, fontsize=8)
cm = [bench["per_dataset"][d]["const_all_pixels_mIoU"] for d, _ in dsn]
paper = {"LERF": 0.254, "Replica": 0.446, "ScanNet++": 0.445}
x = np.arange(3)
ax[1].bar(x - 0.18, cm, 0.36, color=GREY, label="전체 화소를 칠하는 상수 예측기의 mIoU")
ax[1].bar(x + 0.18, [paper[n] for _, n in dsn], 0.36, color=BLUE, label="논문 Ours mIoU (표 1)")
for i, v in enumerate(cm):
    ax[1].text(i - 0.18, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
ax[1].set_xticks(x); ax[1].set_xticklabels([n for _, n in dsn]); ax[1].set_ylabel("mIoU")
ax[1].set_title("대상 마스크는 화면의 평균 10%: 상수 기준선 0.07–0.16\n(주석 zip 마스크로 계산)"); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "own_benchmark.png", dpi=150); plt.close(fig)

# 3. 표본 오차 민감도 (표 1 Ours vs RelationField, mIoU z)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
E = rec["E_sampling_error"]["table1_mIoU_z"]
names = [("RelationField_replica_mIoU", "Replica\n(+0.120)"), ("RelationField_lerf_mIoU", "LERF\n(-0.022)"), ("RelationField_scannetpp_mIoU", "ScanNet++\n(+0.138)"), ("RelationField_macro_mIoU", "평균\n(+0.079)")]
scen = [("sd0.27_rho0.0", "상관 0", BLUE), ("sd0.27_rho0.1", "상관 0.1", ORANGE), ("sd0.27_rho0.3", "상관 0.3", RED)]
w = 0.26
for j, (k, lab, c) in enumerate(scen):
    ax[0].bar(np.arange(4) + (j - 1) * w, [E[n]["z"][k] for n, _ in names], w, color=c, label=lab)
ax[0].axhline(1.96, color="k", lw=0.8, ls="--"); ax[0].axhline(-1.96, color="k", lw=0.8, ls="--")
ax[0].set_xticks(range(4)); ax[0].set_xticklabels([l for _, l in names]); ax[0].set_ylabel("z (Ours - RelationField)")
ax[0].set_title("mIoU 차이의 z (질의 SD 0.27 가정, 장면 내 상관별)\n점선은 |z|=1.96"); ax[0].legend(frameon=False, fontsize=8, loc="lower right")
T3 = rec["E_sampling_error"]["table3_ablations"]
ks = list(T3.keys())
ax[1].barh(range(len(ks)), [T3[k]["delta_mIoU"] for k in ks], color=GREY)
crit = rec["E_sampling_error"]["table3_critical_abs_delta_mIoU_p05"]
ax[1].axvline(-crit["sd0.27_rho0.0"], color=BLUE, ls="--", lw=1, label=f"유의 경계 ±{crit['sd0.27_rho0.0']:.3f} (상관 0)")
ax[1].axvline(-crit["sd0.27_rho0.1"], color=ORANGE, ls="--", lw=1, label=f"±{crit['sd0.27_rho0.1']:.3f} (상관 0.1)")
ax[1].set_yticks(range(len(ks))); ax[1].set_yticklabels(ks, fontsize=8); ax[1].invert_yaxis()
ax[1].set_xlabel("표 3 mIoU 변화 (Ours 대비)"); ax[1].set_title("절제 표 3: 40 질의 한 번 학습\n어느 변화도 경계에 못 미침 (SD 0.27 가정)"); ax[1].set_xlim(-0.115, 0.0); ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout(); fig.savefig(OUT / "own_sampling_error.png", dpi=150); plt.close(fig)

# 4. 26 ms 검산
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
fl = comp["flops"]
Ns = [2, 4, 8]
ax[0].bar(np.arange(3) - 0.2, [fl[f"N{n}"]["head_side_total_TF"] for n in Ns], 0.4, color=BLUE, label="관계 디코더+믹서+DPT(추정)")
ax[0].bar(np.arange(3) + 0.2, [fl[f"N{n}"]["frozen_backbones_TF"] for n in Ns], 0.4, color=ORANGE, label="동결 줄기(Pi3X: DINOv2-L + 36블록, 별도 DINOv2-L)")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"시점 {n}개" for n in Ns]); ax[0].set_ylabel("순전파 TFLOP (곱셈-덧셈 2 FLOPs)")
ax[0].set_title("518×336 입력의 계산량\n(상세 가정은 03 §6)"); ax[0].legend(frameon=False, fontsize=8)
t = comp["time_check_26ms"]
for j, (name, c, lab) in enumerate([("head_side", BLUE, "디코더 쪽만"), ("all", ORANGE, "줄기 포함 전체")]):
    ax[1].bar(np.arange(3) + (j - 0.5) * 0.36, [t[f"N{n}_{name}"]["ms_at_100pct_peak"] for n in Ns], 0.36, color=c, label=f"{lab}: 최대 성능 100%")
    ax[1].plot(np.arange(3) + (j - 0.5) * 0.36, [t[f"N{n}_{name}"]["ms_at_50pct"] for n in Ns], "k_", ms=14, mew=2)
ax[1].axhline(26, color=RED, ls="--", lw=1.2, label="논문 표 9: 26 ms")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"시점 {n}개" for n in Ns]); ax[1].set_ylabel("L40S에서의 시간 하한 (ms)")
ax[1].set_title("검은 막대는 활용률 50%일 때. 시점 8개 줄기 포함 시\n100%여도 26 ms를 넘음 (L40S BF16 362 TFLOPS 가정)"); ax[1].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "own_time_check.png", dpi=150); plt.close(fig)
print("wrote 4 figures")
