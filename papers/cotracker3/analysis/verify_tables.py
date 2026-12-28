"""CoTracker3 (arXiv:2410.11831 v1) 표 1-10 재계산, 표 사이 일관성, 이득의 분해, 표본 오차 민감도. 표준 라이브러리만 쓴다.

실행: python3 -I analysis/verify_tables.py   -> analysis/verify_tables_results.json
입력은 논문 PDF(v1)의 표에서 옮긴 값이다. 영상 수는 논문 §4 (Kinetics 1,144, DAVIS 30, RoboTAP 265, Dynamic Replica 20)에서
가져왔고 RGB-Stacking 50영상은 논문에 없어 TAP-Vid 원논문 값(EXTERNAL)이다. 영상 단위 결과가 공개되어 있지 않아
표본 오차는 "짝지음 차이의 영상 간 표준편차 sigma_d 가정"에 대한 민감도로만 낸다.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}
r1 = lambda x: round(x, 1)
r2 = lambda x: round(x, 2)

# 표 1: (Kinetics AJ, d, OA), (RGB-S AJ, d, OA), (DAVIS AJ, d, OA), 표의 Mean d. None = 표의 "-"
T1 = {
    "PIPs++": ((None, 63.5, None), (None, 58.5, None), (None, 73.7, None), 65.2),
    "TAPIR": ((49.6, 64.2, 85.0), (55.5, 69.7, 88.0), (56.2, 70.0, 86.5), 68.0),
    "CoTracker": ((49.6, 64.3, 83.3), (67.4, 78.9, 85.2), (61.8, 76.1, 88.3), 73.1),
    "TAPTR": ((49.0, 64.4, 85.2), (60.8, 76.2, 87.0), (63.0, 76.1, 91.1), 72.2),
    "LocoTrack": ((52.9, 66.8, 85.3), (69.7, 83.2, 89.5), (62.9, 75.3, 87.2), 75.1),
    "CT3 online Kub": ((54.1, 66.6, 87.1), (71.1, 81.9, 90.3), (64.5, 76.7, 89.7), 75.1),
    "CT3 offline Kub": ((53.5, 66.5, 86.4), (74.0, 84.9, 90.5), (63.3, 76.2, 88.0), 75.9),
    "BootsTAPIR Kub+15M": ((54.6, 68.4, 86.5), (70.8, 83.0, 89.9), (61.4, 73.6, 88.7), 75.0),
    "CT3 online Kub+15k": ((55.8, 68.5, 88.3), (71.7, 83.6, 91.1), (63.8, 76.3, 90.2), 76.1),
    "CT3 offline Kub+15k": ((54.7, 67.8, 87.4), (74.3, 85.2, 92.4), (64.4, 76.9, 91.2), 76.6),
}
# 표 2: size(M), time(us), DR vis, DR occ, RoboTAP (AJ, d, OA), Mean d
T2 = {
    "PIPs++": (25, None, 64.0, 28.5, (None, 63.0, None), 63.5),
    "TAPIR": (31, 293, 66.1, 27.2, (59.6, 73.4, 87.0), 69.8),
    "CoTracker": (45, 472, 68.9, 37.6, (58.6, 70.6, 87.0), 69.8),
    "TAPTR": (None, None, 69.5, 34.1, (60.1, 75.3, 86.9), 72.4),
    "LocoTrack": (12, 290, 71.4, 29.8, (62.3, 76.2, 87.1), 73.8),
    "CT3 online Kub": (25, 405, 72.9, 41.0, (60.8, 73.7, 87.1), 73.3),
    "CT3 offline Kub": (25, 209, 69.8, 41.8, (59.9, 73.4, 87.1), 71.6),
    "BootsTAPIR Kub+15M": (78, 303, 69.0, 28.0, (64.9, 80.1, 86.3), 74.6),
    "CT3 online Kub+15k": (25, 405, 73.3, 40.1, (66.4, 78.8, 90.8), 76.1),
    "CT3 offline Kub+15k": (25, 209, 72.2, 42.3, (64.7, 78.0, 89.4), 75.1),
}

# --- A. 평균 열 재계산
A = {}
for m, (k, g, d, mean) in T1.items():
    ds = [k[1], g[1], d[1]]
    A[m] = {"table1_mean_d_paper": mean, "recomputed_3set": r2(sum(ds) / 3)}
    A[m]["diff"] = r2(A[m]["recomputed_3set"] - mean)
R["A_table1_mean_recompute (Kinetics, RGB-S, DAVIS)"] = A
B = {}
for m, (sz, tm, dv, do, rt, mean) in T2.items():
    re = (dv + rt[1]) / 2
    B[m] = {"table2_mean_d_paper": mean, "recomputed_2set (DR vis, RoboTAP d)": r2(re), "diff": r2(re - mean)}
R["A_table2_mean_recompute (Dynamic Replica vis, RoboTAP)"] = B
bad = [m for m, v in A.items() if abs(v["diff"]) > 0.051] + [m for m, v in B.items() if abs(v["diff"]) > 0.051]
R["A_mean_columns_all_consistent_within_rounding"] = not bad
R["A_mean_columns_inconsistent_rows"] = bad


# --- A2. 표 1·2 캡션/본문의 "모든 지표에서 최고" 주장: 외부 방법(CoTracker3 제외) 최고값과 비교
cols = [("Kinetics AJ", 0, 0), ("Kinetics d", 0, 1), ("Kinetics OA", 0, 2), ("RGB-S AJ", 1, 0), ("RGB-S d", 1, 1), ("RGB-S OA", 1, 2),
        ("DAVIS AJ", 2, 0), ("DAVIS d", 2, 1), ("DAVIS OA", 2, 2)]
ext = [m for m in T1 if not m.startswith("CT3")]
A2 = {}
for label, di, mi in cols:
    cand = {m: T1[m][di][mi] for m in ext if T1[m][di][mi] is not None}
    best_m = max(cand, key=cand.get)
    A2[label] = {"best_external": [best_m, cand[best_m]], "CT3 online +15k": T1["CT3 online Kub+15k"][di][mi], "CT3 offline +15k": T1["CT3 offline Kub+15k"][di][mi],
                 "online_margin": r1(T1["CT3 online Kub+15k"][di][mi] - cand[best_m]), "offline_margin": r1(T1["CT3 offline Kub+15k"][di][mi] - cand[best_m])}
ext2 = [m for m in T2 if not m.startswith("CT3")]
for label, getter in (("RoboTAP AJ", lambda v: v[4][0]), ("RoboTAP d", lambda v: v[4][1]), ("RoboTAP OA", lambda v: v[4][2]), ("DynRep vis", lambda v: v[2]), ("DynRep occ", lambda v: v[3])):
    cand = {m: getter(T2[m]) for m in ext2 if getter(T2[m]) is not None}
    best_m = max(cand, key=cand.get)
    on, off = getter(T2["CT3 online Kub+15k"]), getter(T2["CT3 offline Kub+15k"])
    A2[label] = {"best_external": [best_m, cand[best_m]], "CT3 online +15k": on, "CT3 offline +15k": off, "online_margin": r1(on - cand[best_m]), "offline_margin": r1(off - cand[best_m])}
R["A2_best_external_vs_CT3_plus15k (margin = CT3 - best external)"] = A2
R["A2_columns_where_online_plus15k_is_not_best"] = [k for k, v in A2.items() if v["online_margin"] <= 0]
R["A2_columns_where_offline_plus15k_is_not_best"] = [k for k, v in A2.items() if v["offline_margin"] <= 0]
R["A2_columns_where_online_margin_below_0.5"] = [k for k, v in A2.items() if 0 < v["online_margin"] < 0.5]

# 세 가지 "평균": 표 1(3개 데이터셋), 표 2(2개), 표 5-10과 그림 1(4개: Kinetics, RGB-S, DAVIS, RoboTAP)로 추정
def four_set(m):
    k, g, d = T1[m][0], T1[m][1], T1[m][2]
    rt = T2[m][4]
    out = {}
    for j, name in ((0, "AJ"), (1, "d"), (2, "OA")):
        vals = [k[j], g[j], d[j], rt[j]]
        out[name] = None if None in vals else r2(sum(vals) / 4)
    return out
FS = {m: four_set(m) for m in T1}
R["B_four_dataset_mean (Kinetics, RGB-S, DAVIS, RoboTAP) from tables 1+2"] = FS

# --- C. 이득의 분해: Kubric만 -> +15k, 그리고 BootsTAPIR 대비
def gain(a, b, j):
    return r1(b - a)
G = {}
for kind in ("online", "offline"):
    ka, kb = f"CT3 {kind} Kub", f"CT3 {kind} Kub+15k"
    ds = {}
    for name, idx in (("Kinetics", 0), ("RGB-S", 1), ("DAVIS", 2)):
        ds[name] = {"AJ": r1(T1[kb][idx][0] - T1[ka][idx][0]), "d": r1(T1[kb][idx][1] - T1[ka][idx][1]), "OA": r1(T1[kb][idx][2] - T1[ka][idx][2])}
    ds["RoboTAP"] = {"AJ": r1(T2[kb][4][0] - T2[ka][4][0]), "d": r1(T2[kb][4][1] - T2[ka][4][1]), "OA": r1(T2[kb][4][2] - T2[ka][4][2])}
    ds["DynamicReplica"] = {"d_vis": r1(T2[kb][2] - T2[ka][2]), "d_occ": r1(T2[kb][3] - T2[ka][3])}
    ds["mean_d_3set"] = r2(T1[kb][3] - T1[ka][3])
    ds["mean_d_4set"] = r2(FS[kb]["d"] - FS[ka]["d"])
    G[kind] = ds
R["C_gain_from_15k_pseudo_labels (Kub -> Kub+15k)"] = G

boots4 = FS["BootsTAPIR Kub+15M"]["d"]
D = {"BootsTAPIR mean_d_3set": T1["BootsTAPIR Kub+15M"][3], "BootsTAPIR mean_d_4set": boots4}
for m in ("CT3 online Kub", "CT3 offline Kub", "CT3 online Kub+15k", "CT3 offline Kub+15k"):
    D[m] = {"minus_Boots_3set": r2(T1[m][3] - T1["BootsTAPIR Kub+15M"][3]), "minus_Boots_4set": r2(FS[m]["d"] - boots4)}
D["LocoTrack Kub vs CT3 Kub (3set d)"] = {"online": r2(T1["CT3 online Kub"][3] - T1["LocoTrack"][3]), "offline": r2(T1["CT3 offline Kub"][3] - T1["LocoTrack"][3])}
D["LocoTrack Kub vs CT3 Kub per dataset d (online/offline)"] = {
    n: [r1(T1["CT3 online Kub"][i][1] - T1["LocoTrack"][i][1]), r1(T1["CT3 offline Kub"][i][1] - T1["LocoTrack"][i][1])]
    for n, i in (("Kinetics", 0), ("RGB-S", 1), ("DAVIS", 2))}
D["BootsTAPIR gain over TAPIR from 15M videos (3set d)"] = r1(T1["BootsTAPIR Kub+15M"][3] - T1["TAPIR"][3])
D["note"] = ("3개 데이터셋 평균(표 1)에서는 Kubric만 학습한 CoTracker3가 이미 BootsTAPIR와 같거나 앞서고, RoboTAP을 넣은 4개 평균에서는 "
             "Kubric만으로는 BootsTAPIR에 못 미치며 15k 의사 라벨이 필요하다. 15k의 이득은 RoboTAP(+4.6~+5.1)에 몰려 있고 DAVIS·RGB-S에서는 0 근처다.")
R["D_decomposition_vs_BootsTAPIR"] = D

# --- E. 절제 표 (모두 TAP-Vid 평균: AJ, d, OA)
T3 = {"cross-track off": (71.3, 35.9), "cross-track on": (72.9, 41.0)}               # DR vis, occ
T4 = {"no self-training": (62.2, 74.5, 88.2), "self-training": (63.5, 75.7, 89.5)}   # 10k real videos
T5 = {  # (RT onl, RT offl, TAPIR, CoTr) -> (AJ, d, OA)
    "none (Kub only)": (62.2, 74.5, 88.2), "onl": (63.5, 75.7, 89.5), "onl+offl": (64.5, 76.4, 89.9),
    "onl+TAPIR": (63.6, 76.2, 89.7), "onl+CoTr": (64.2, 76.5, 90.1), "onl+offl+TAPIR": (64.0, 76.6, 89.9),
    "onl+TAPIR+CoTr": (64.2, 76.6, 90.1), "onl+offl+CoTr": (64.0, 76.6, 90.0), "all four": (64.0, 76.8, 90.2)}
T6 = {"Uniform": (67.9, 76.9, 78.4, 84.0), "SuperPoint": (68.1, 76.7, 78.9, 81.9), "DISK": (68.0, 76.7, 78.6, 82.7), "SIFT": (68.2, 77.0, 78.8, 83.3)}
T7 = {"head not frozen": (63.2, 76.6, 86.3), "frozen": (64.0, 76.8, 90.2)}
T8 = {"Random": (68.2, 77.0, 78.8, 83.3), "Averaging": (67.4, 76.5, 77.9, 82.4), "Median": (67.3, 76.3, 77.3, 81.1)}
T9 = {"Kub+15k": (64.0, 76.8, 90.2), "Kub+15k+15k": (64.2, 76.9, 89.7)}
T10 = {"1k": (63.3, 75.6, 87.5), "15k": (64.0, 76.8, 90.2), "30k": (64.4, 76.8, 89.7), "60k": (64.4, 77.0, 89.5)}
E = {}
E["T6_mean_d_4set (Kinetics, DAVIS, RoboTAP, RGB-S)"] = {k: r2(sum(v) / 4) for k, v in T6.items()}
E["T6_range_of_means"] = r2(max(sum(v) / 4 for v in T6.values()) - min(sum(v) / 4 for v in T6.values()))
E["T8_mean_d_4set"] = {k: r2(sum(v) / 4) for k, v in T8.items()}
E["T8_random_minus_others"] = {k: r2(sum(T8["Random"]) / 4 - sum(v) / 4) for k, v in T8.items() if k != "Random"}
E["T6_SIFT_equals_T8_Random"] = T6["SIFT"] == T8["Random"]
E["T4_gain"] = {"AJ": r1(T4["self-training"][0] - T4["no self-training"][0]), "d": r1(T4["self-training"][1] - T4["no self-training"][1]), "OA": r1(T4["self-training"][2] - T4["no self-training"][2])}
E["T4_row2_equals_T5_row2"] = T4["self-training"] == T5["onl"]
E["T4_row1_equals_T5_row1"] = T4["no self-training"] == T5["none (Kub only)"]
E["T7_last_equals_T5_last_equals_T9_first_equals_T10_15k"] = T7["frozen"] == T5["all four"] == T9["Kub+15k"] == T10["15k"]
E["T7_gain"] = {"AJ": r1(T7["frozen"][0] - T7["head not frozen"][0]), "d": r1(T7["frozen"][1] - T7["head not frozen"][1]), "OA": r1(T7["frozen"][2] - T7["head not frozen"][2])}
E["T3_gain"] = {"vis": r1(T3["cross-track on"][0] - T3["cross-track off"][0]), "occ": r1(T3["cross-track on"][1] - T3["cross-track off"][1])}
last = T5["all four"]
E["T5_each_row_minus_all_four (AJ, d, OA)"] = {k: tuple(r1(a - b) for a, b in zip(v, last)) for k, v in T5.items()}
E["T5_best_AJ_row"] = max(T5.items(), key=lambda kv: kv[1][0])[0]
E["T5_rows_with_AJ_above_all_four"] = [k for k, v in T5.items() if v[0] > last[0]]
E["T5_marginal_teacher_gain_d (over self-training 75.7)"] = {"+offline": r1(76.4 - 75.7), "+TAPIR": r1(76.2 - 75.7), "+CoTracker": r1(76.5 - 75.7), "sum_if_additive": r1((76.4 - 75.7) + (76.2 - 75.7) + (76.5 - 75.7)), "all_three_actual": r1(76.8 - 75.7)}
E["T10_diminishing_returns"] = {"1k->15k": tuple(r1(T10["15k"][i] - T10["1k"][i]) for i in range(3)), "15k->60k": tuple(r1(T10["60k"][i] - T10["15k"][i]) for i in range(3))}
E["T9_second_round_gain"] = tuple(r1(T9["Kub+15k+15k"][i] - T9["Kub+15k"][i]) for i in range(3))
R["E_ablation_tables"] = E

# --- F. 표 사이 일관성: 같은 모델의 서로 다른 표 값
F = {}
F["online Kub: tables 4/5 row 1 vs tables 1+2 4-set mean (AJ, d, OA)"] = {"ablation": T4["no self-training"], "main": (FS["CT3 online Kub"]["AJ"], FS["CT3 online Kub"]["d"], FS["CT3 online Kub"]["OA"]),
    "diff": tuple(r2(a - b) for a, b in zip(T4["no self-training"], (FS["CT3 online Kub"]["AJ"], FS["CT3 online Kub"]["d"], FS["CT3 online Kub"]["OA"])))}
F["online Kub+15k: table 5 last row vs tables 1+2 4-set mean"] = {"ablation": last, "main": (FS["CT3 online Kub+15k"]["AJ"], FS["CT3 online Kub+15k"]["d"], FS["CT3 online Kub+15k"]["OA"]),
    "diff": tuple(r2(a - b) for a, b in zip(last, (FS["CT3 online Kub+15k"]["AJ"], FS["CT3 online Kub+15k"]["d"], FS["CT3 online Kub+15k"]["OA"])))}
F["offline Kub+15k: tables 9/10 row (labelled offline) vs tables 1+2 4-set mean"] = {"ablation": T10["15k"], "main": (FS["CT3 offline Kub+15k"]["AJ"], FS["CT3 offline Kub+15k"]["d"], FS["CT3 offline Kub+15k"]["OA"]),
    "diff": tuple(r2(a - b) for a, b in zip(T10["15k"], (FS["CT3 offline Kub+15k"]["AJ"], FS["CT3 offline Kub+15k"]["d"], FS["CT3 offline Kub+15k"]["OA"])))}
F["note"] = ("표 5 마지막 행(학생 = online)과 표 9·10의 15k 행(offline이라고 표기)이 세 지표 모두 64.0/76.8/90.2로 같다. "
             "online과 offline의 주 표 평균은 AJ 64.4/64.5, d 76.8/77.0, OA 90.1/90.1로 서로 다르므로 라벨이 느슨하거나 우연이다. "
             "같은 모델 설정이 표마다 AJ 0.2-0.4, d 0.0-0.2 다르게 나와 이 크기가 표 간 불일치의 하한 규모다.")
R["F_cross_table_consistency"] = F

# --- G. README 재현값(공식 저장소, 현재 코드·공개 체크포인트·결합 평가)과 논문
paper = {"offline": {"Kinetics": 67.8, "DAVIS": 76.9, "RoboTAP": 78.0, "RGB-S": 85.2}, "online": {"Kinetics": 68.5, "DAVIS": 76.3, "RoboTAP": 78.8, "RGB-S": 83.6}}
readme = {"offline": {"Kinetics": 67.8, "DAVIS": 76.9, "RoboTAP": 78.0, "RGB-S": 85.0}, "online": {"Kinetics": 68.3, "DAVIS": 76.7, "RoboTAP": 78.8, "RGB-S": 82.7}}
Gd = {}
for k in paper:
    Gd[k] = {ds: r1(readme[k][ds] - paper[k][ds]) for ds in paper[k]}
    Gd[k]["mean4"] = r2(sum(readme[k].values()) / 4 - sum(paper[k].values()) / 4)
R["G_readme_reproduction_minus_paper (d_vis_avg)"] = Gd
# README "CoTracker2.1" 행과 논문 표 1·2의 "CoTracker" 행 비교
r21 = {"Kinetics": 63.0, "DAVIS": 76.1, "RoboTAP": 70.6, "RGB-S": 79.6}
r2_ = {"Kinetics": 61.8, "DAVIS": 74.6, "RoboTAP": 69.6, "RGB-S": 73.4}
ct = {"Kinetics": 64.3, "DAVIS": 76.1, "RoboTAP": 70.6, "RGB-S": 78.9}
R["G_paper_CoTracker_row_vs_README"] = {"paper table1/2 'CoTracker' row": ct, "README CoTracker2 (27.12.23)": r2_, "README CoTracker2.1 (25.09.24)": r21,
    "paper minus CoTracker2": {k: r1(ct[k] - r2_[k]) for k in ct}, "paper minus CoTracker2.1": {k: r1(ct[k] - r21[k]) for k in ct}}

# --- H. 표본 오차 민감도: 4개 평균의 표준오차(sigma_d: 영상 간 짝지음 차이 표준편차 가정)
n = {"Kinetics": 1144, "DAVIS": 30, "RGB-S": 50, "RoboTAP": 265}
tracks = {"Kinetics": 26, "DAVIS": 22}
def se_mean(sigma, sets):
    return math.sqrt(sum(sigma ** 2 / n[s] for s in sets)) / len(sets)
H = {"n_videos": n, "n_videos_note": "RGB-S 50는 EXTERNAL(TAP-Vid 원논문). 논문 본문: Kinetics 1,144, DAVIS 30, RoboTAP 265, Dynamic Replica 20.",
     "avg_tracks_per_video": tracks}
H["se_equal_weight_mean"] = {}
for sg in (2, 3, 5, 8):
    s4 = se_mean(sg, ["Kinetics", "DAVIS", "RGB-S", "RoboTAP"])
    s3 = se_mean(sg, ["Kinetics", "DAVIS", "RGB-S"])
    H["se_equal_weight_mean"][f"sigma_d={sg}"] = {"se_4set": r2(s4), "mde_4set (2.8*se)": r2(2.8 * s4), "se_3set": r2(s3), "mde_3set": r2(2.8 * s3)}
H["se_single_dataset (sigma_d=5)"] = {k: r2(5 / math.sqrt(v)) for k, v in n.items()}
H["se_dynamic_replica (n=20)"] = {f"sigma_d={sg}": r2(sg / math.sqrt(20)) for sg in (3, 5, 8, 12)}
effects = {
    "표 4 self-training d +1.2": 1.2, "표 5 모든 교사 대 self-training d +1.1": 1.1, "표 5 교사 한 개 추가 d +0.5-0.8": 0.7,
    "표 5 전체 대 한 개 뺀 행 d -0.2~-0.4": 0.3, "표 6 샘플링 방식 사이 d 범위": 0.4, "표 7 head 동결 d +0.2": 0.2, "표 7 head 동결 AJ +0.8": 0.8,
    "표 8 random 대 averaging d +0.8": 0.8, "표 9 2차 의사 라벨 d +0.1": 0.1, "표 10 15k 대 60k d -0.2": 0.2, "표 10 1k 대 15k d +1.2": 1.2,
    "주 표 15k 이득(4개 평균, online) +2.1": 2.1}
H["z_for_effects_4set"] = {k: {f"sigma_d={sg}": r1(v / se_mean(sg, ["Kinetics", "DAVIS", "RGB-S", "RoboTAP"])) for sg in (3, 5, 8)} for k, v in effects.items()}
H["dynamic_replica_z"] = {"표 3 occ +5.1": {f"sigma_d={sg}": r1(5.1 / (sg / math.sqrt(20))) for sg in (5, 8, 12)},
                          "표 3 vis +1.6": {f"sigma_d={sg}": r1(1.6 / (sg / math.sqrt(20))) for sg in (5, 8, 12)}}
H["note"] = ("DAVIS(30)와 RGB-S(50)가 4개 평균의 표준오차를 정한다. sigma_d 5라면 평균의 SE 약 0.3, 검출 가능한 최소 차이 약 0.8점이다. "
             "표 5-9의 d 차이(0.1-0.4)는 영상 표본만으로도 분리되지 않고, 학습 시드 분산은 따로 없다.")
R["H_sampling_error_sensitivity"] = H

# --- I. 파라미터·속도 요약은 arch_cost_results.json 참조
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
