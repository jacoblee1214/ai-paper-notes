"""DUSt3R (arXiv:2312.14132v3) 표 재계산. 표준 라이브러리만 쓴다. 실행: cd analysis && python3 verify_tables.py
결과는 verify_tables_results.json. 논문 수치는 paper/paper.txt 의 표를 옮긴 것이다."""
import json
import math
import statistics as st

R = {}

# ---------- 표 3: 다시점 깊이 (rel, tau) x (KITTI, ScanNet, ETH3D, DTU, T&T), 평균 열 ----------
# (이름, 설정, [(rel,tau)*5], (평균 rel, 평균 tau))  설정: a 고전, b 정답 자세+범위, c 정답 자세, d 자세 없음(정렬 있음)
T3 = [
    ("COLMAP", "a", [(12.0, 58.2), (14.6, 34.2), (16.4, 55.1), (0.7, 96.5), (2.7, 95.0)], (9.3, 67.8)),
    ("COLMAP Dense", "a", [(26.9, 52.7), (38.0, 22.5), (89.8, 23.2), (20.8, 69.3), (25.7, 76.4)], (40.2, 48.8)),
    ("MVSNet", "b", [(22.7, 36.1), (24.6, 20.4), (35.4, 31.4), (1.8, 86.0), (8.3, 73.0)], (18.6, 49.4)),
    ("MVSNet Inv.Depth", "b", [(18.6, 30.7), (22.7, 20.9), (21.6, 35.6), (1.8, 86.7), (6.5, 74.6)], (14.2, 49.7)),
    ("Vis-MVSSNet", "b", [(9.5, 55.4), (8.9, 33.5), (10.8, 43.3), (1.8, 87.4), (4.1, 87.2)], (7.0, 61.4)),
    ("MVS2D ScanNet", "b", [(21.2, 8.7), (27.2, 5.3), (27.4, 4.8), (17.2, 9.8), (29.2, 4.4)], (24.4, 6.6)),
    ("MVS2D DTU", "b", [(226.6, 0.7), (32.3, 11.1), (99.0, 11.6), (3.6, 64.2), (25.8, 28.0)], (77.5, 23.1)),
    ("DeMon", "b", [(16.7, 13.4), (75.0, 0.0), (19.0, 16.2), (23.7, 11.5), (17.6, 18.3)], (30.4, 11.9)),
    ("DeepV2D KITTI", "b", [(20.4, 16.3), (25.8, 8.1), (30.1, 9.4), (24.6, 8.2), (38.5, 9.6)], (27.9, 10.3)),
    ("DeepV2D ScanNet", "b", [(61.9, 5.2), (3.8, 60.2), (18.7, 28.7), (9.2, 27.4), (33.5, 38.0)], (25.4, 31.9)),
    ("MVSNet (c)", "c", [(14.0, 35.8), (1568.0, 5.7), (507.7, 8.3), (4429.1, 0.1), (118.2, 50.7)], (1327.4, 20.1)),
    ("MVSNet Inv.Depth (c)", "c", [(29.6, 8.1), (65.2, 28.5), (60.3, 5.8), (28.7, 48.9), (51.4, 14.6)], (47.0, 21.2)),
    ("Vis-MVSNet (c)", "c", [(10.3, 54.4), (84.9, 15.6), (51.5, 17.4), (374.2, 1.7), (21.1, 65.6)], (108.4, 31.0)),
    ("MVS2D ScanNet (c)", "c", [(73.4, 0.0), (4.5, 54.1), (30.7, 14.4), (5.0, 57.9), (56.4, 11.1)], (34.0, 27.5)),
    ("MVS2D DTU (c)", "c", [(93.3, 0.0), (51.5, 1.6), (78.0, 0.0), (1.6, 92.3), (87.5, 0.0)], (62.4, 18.8)),
    ("Robust MVD Baseline", "c", [(7.1, 41.9), (7.4, 38.4), (9.0, 42.6), (2.7, 82.0), (5.0, 75.1)], (6.3, 56.0)),
    ("DeMoN (no pose)", "d", [(15.5, 15.2), (12.0, 21.0), (17.4, 15.4), (21.8, 16.6), (13.0, 23.2)], (16.0, 18.3)),
    ("DeepV2D KITTI (no pose, med)", "d", [(3.1, 74.9), (23.7, 11.1), (27.1, 10.1), (24.8, 8.1), (34.1, 9.1)], (22.6, 22.7)),
    ("DeepV2D ScanNet (no pose, med)", "d", [(10.0, 36.2), (4.4, 54.8), (11.8, 29.3), (7.7, 33.0), (8.9, 46.4)], (8.6, 39.9)),
    ("DUSt3R 224-NoCroCo", "d", [(15.14, 21.16), (7.54, 40.00), (9.51, 40.07), (3.56, 62.83), (11.12, 37.90)], (9.37, 40.39)),
    ("DUSt3R 224", "d", [(15.39, 26.69), (5.86, 50.84), (4.71, 61.74), (2.76, 77.32), (5.54, 56.38)], (6.85, 54.59)),
    ("DUSt3R 512", "d", [(9.11, 39.49), (4.93, 60.20), (2.91, 76.91), (3.52, 69.33), (3.17, 76.68)], (4.73, 64.52)),
]
rows = []
for name, setting, vals, avg in T3:
    rel = st.mean(v[0] for v in vals)
    tau = st.mean(v[1] for v in vals)
    rows.append(dict(name=name, setting=setting, mean_rel=round(rel, 2), paper_rel=avg[0], mean_tau=round(tau, 2),
                     paper_tau=avg[1], rel_match=bool(abs(rel - avg[0]) <= 0.065),
                     tau_match=bool(abs(tau - avg[1]) <= 0.065)))
R["table3_average_recompute"] = rows
R["table3_max_abs_diff_vs_paper_average"] = round(max(max(abs(r["mean_rel"] - r["paper_rel"]), abs(r["mean_tau"] - r["paper_tau"])) for r in rows), 3)
R["table3_mismatch_rows"] = [r["name"] for r in rows if not (r["rel_match"] and r["tau_match"])]

# 표 3에서 DUSt3R 512 대 다른 행: 평균과 데이터셋별 순위 (괄호 = 같은 영역 학습, 제외하고 센다)
paren = {  # 괄호 처리된 (행, 데이터셋 인덱스)
    ("MVSNet", 3), ("MVSNet Inv.Depth", 3), ("Vis-MVSSNet", 3), ("MVS2D ScanNet", 1), ("MVS2D DTU", 3), ("DeepV2D KITTI", 0),
    ("DeepV2D ScanNet", 1), ("MVSNet (c)", 3), ("MVSNet Inv.Depth (c)", 3), ("Vis-MVSNet (c)", 3), ("MVS2D ScanNet (c)", 1),
    ("MVS2D DTU (c)", 3), ("DeepV2D KITTI (no pose, med)", 0), ("DeepV2D ScanNet (no pose, med)", 1),
    ("DUSt3R 224", 1), ("DUSt3R 512", 1)}
ds = ["KITTI", "ScanNet", "ETH3D", "DTU", "T&T"]
dust = [v for n, s, v, a in T3 if n == "DUSt3R 512"][0]
rank = {}
for i, d in enumerate(ds):
    others = [(n, v[i][0]) for n, s, v, a in T3 if not n.startswith("DUSt3R") and (n, i) not in paren]
    best = min(others, key=lambda x: x[1])
    rank[d] = dict(dust3r_rel=dust[i][0], best_other=best[0], best_other_rel=best[1],
                   dust3r_better=bool(dust[i][0] < best[1]),
                   n_others_better=sum(1 for n, r in others if r < dust[i][0]))
R["table3_dust3r512_vs_best_other_per_dataset_rel"] = rank
# 평균 rel 이 DUSt3R 512 보다 낮은 비-DUSt3R 행이 있는가
R["table3_avg_rel_better_than_dust3r512"] = [n for n, s, v, a in T3 if not n.startswith("DUSt3R") and a[0] < 4.73]
R["table3_avg_tau_better_than_dust3r512"] = [(n, a[1]) for n, s, v, a in T3 if not n.startswith("DUSt3R") and a[1] > 64.52]
# 정렬(정답 스케일 사용 여부)의 크기: 같은 DeepV2D 계열에서 정렬 있음/없음
R["alignment_effect_deepv2d_scannet"] = dict(unaligned_with_gt_pose=(25.4, 31.9), median_aligned_no_pose=(8.6, 39.9),
                                             rel_ratio=round(25.4 / 8.6, 2))
R["alignment_effect_deepv2d_kitti"] = dict(unaligned_with_gt_pose=(27.9, 10.3), median_aligned_no_pose=(22.6, 22.7),
                                           rel_ratio=round(27.9 / 22.6, 2))
# 순수 스케일 오차만 있는 예측의 rel: 예측 = s * 정답 이면 rel = |s-1| (정의에서 바로). 로그정규 s 의 평균 rel
sc = {}
for sigma in (0.02, 0.05, 0.10, 0.20):
    # E|exp(e)-1|, e~N(0,sigma^2). 수치적분(사다리꼴)
    n = 20001
    lo, hi = -8 * sigma, 8 * sigma
    h = (hi - lo) / (n - 1)
    tot = 0.0
    for k in range(n):
        e = lo + k * h
        w = math.exp(-0.5 * (e / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        tot += abs(math.exp(e) - 1) * w * (h if 0 < k < n - 1 else h / 2)
    sc[str(sigma)] = round(100 * tot, 2)
R["pure_scale_error_mean_rel_percent_by_sigma_log"] = sc


# 데이터셋 하나를 빼고 평균을 다시 낸 DUSt3R 512 대 가까운 기준선 (평균 순위가 한 데이터셋에 달렸는지)
loo = {}
byname = {n: v for n, sset, v, a in T3}
for other in ("Robust MVD Baseline", "Vis-MVSSNet", "COLMAP"):
    out = []
    for k in range(5):
        keep = [i for i in range(5) if i != k]
        d_rel = st.mean(byname["DUSt3R 512"][i][0] for i in keep)
        o_rel = st.mean(byname[other][i][0] for i in keep)
        d_tau = st.mean(byname["DUSt3R 512"][i][1] for i in keep)
        o_tau = st.mean(byname[other][i][1] for i in keep)
        out.append(dict(dropped=ds[k], dust3r_rel=round(d_rel, 2), other_rel=round(o_rel, 2), dust3r_tau=round(d_tau, 2), other_tau=round(o_tau, 2)))
    loo[other] = out
R["table3_leave_one_dataset_out"] = loo
R["table3_dust3r512_rel_lower_in_all_loo_vs"] = [o for o, rows_ in loo.items() if all(r["dust3r_rel"] < r["other_rel"] for r in rows_)]
R["table3_dust3r512_tau_higher_in_all_loo_vs"] = [o for o, rows_ in loo.items() if all(r["dust3r_tau"] > r["other_tau"] for r in rows_)]

# ---------- 표 4: DTU Overall = (Acc+Comp)/2 ----------
T4 = [("Camp", 0.835, 0.554, 0.695), ("Furu", 0.613, 0.941, 0.777), ("Tola", 0.342, 1.190, 0.766), ("Gipuma", 0.283, 0.873, 0.578),
      ("MVSNet", 0.396, 0.527, 0.462), ("CVP-MVSNet", 0.296, 0.406, 0.351), ("UCS-Net", 0.338, 0.349, 0.344),
      ("CER-MVS", 0.359, 0.305, 0.332), ("CIDER", 0.417, 0.437, 0.427), ("CasMVSNet", 0.325, 0.385, 0.355),
      ("PatchmatchNet", 0.427, 0.277, 0.352), ("GeoMVSNet", 0.331, 0.259, 0.295), ("DUSt3R 512", 2.677, 0.805, 1.741)]
R["table4_overall_recompute"] = [dict(name=n, mean=round((a + c) / 2, 4), paper=o, ok=bool(abs((a + c) / 2 - o) <= 0.0006))
                                 for n, a, c, o in T4]
R["table4_mismatch"] = [r["name"] for r in R["table4_overall_recompute"] if not r["ok"]]
# VGGT 논문 표 2 의 PatchmatchNet 행 (107번 vggt/paper): Acc 0.427, Comp 0.377, Overall 0.417
R["vggt_table2_patchmatchnet_row_vs_dust3r_table4"] = dict(
    dust3r_table4=(0.427, 0.277, 0.352), vggt_table2=(0.427, 0.377, 0.417),
    note="DUSt3R 표 4는 평균과 일치. VGGT 표 2는 Comp 가 0.100, Overall 이 0.065 크다. VGGT 0.382 대 0.352 이면 VGGT 가 진다")
R["dtu_dust3r_vs_best_gt_cam"] = dict(dust3r=1.741, geomvsnet=0.295, ratio=round(1.741 / 0.295, 2),
                                       acc_ratio_vs_best_acc=round(2.677 / 0.283, 2), comp_ratio_vs_best_comp=round(0.805 / 0.259, 2),
                                       n_gt_cam_methods_beating_dust3r=sum(1 for n, a, c, o in T4[:-1] if o < 1.741),
                                       n_gt_cam_methods=len(T4) - 1)

# ---------- 표 2 오른쪽 / 표 5: 다시점 자세 ----------
# (방법, 프레임 수, RRA@15, RTA@15, mAA30 co3d, mAA30 re10k)  - 는 None. ∼ 는 근사값(PoseDiffusion 논문의 그림에서 읽음)
T5 = {
    3: {"COLMAP+SPSG": (22, 14, 15, 23), "PixSfM": (18, 8, 10, 17), "PoseDiffusion": (75, 75, 61, None), "DUSt3R 512 GA": (95.3, 88.3, 77.5, 69.5)},
    5: {"COLMAP+SPSG": (21, 17, 17, 34), "PixSfM": (21, 16, 15, 30), "PoseDiffusion": (77, 76, 63, None), "DUSt3R 512 GA": (95.5, 86.7, 76.5, 67.4)},
    10: {"COLMAP+SPSG": (31.6, 27.3, 25.3, 45.2), "PixSfM": (33.7, 32.9, 30.1, 49.4), "PoseDiffusion": (80.5, 79.8, 66.5, 48.0),
         "DUSt3R 512 PnP": (94.3, 88.4, 77.2, 61.2), "DUSt3R 512 GA": (96.2, 86.8, 76.7, 67.7)},
}
# 괄호 (PoseDiffusion 을 RealEstate10K 로도 학습한 값, 근사): 3프레임 ~77, 5프레임 ~78, 10프레임 ~80
pd_re10k_trained = {3: 77, 5: 78, 10: 80}
gaps = {}
for n, t in T5.items():
    dg = t["DUSt3R 512 GA"]
    gaps[str(n)] = dict(
        co3d_mAA_gap_vs_PoseDiffusion=round(dg[2] - t["PoseDiffusion"][2], 1),
        re10k_gap_vs_PoseDiffusion_trained_on_CO3Dv2=(round(dg[3] - t["PoseDiffusion"][3], 1) if t["PoseDiffusion"][3] else None),
        re10k_gap_vs_PoseDiffusion_trained_on_re10k_approx=round(dg[3] - pd_re10k_trained[n], 1))
R["table5_gaps"] = gaps
R["table2_right_GA_vs_PnP"] = dict(co3d_RRA=(96.2, 94.3), co3d_RTA=(86.8, 88.4), co3d_mAA=(76.7, 77.2), re10k_mAA=(67.7, 61.2),
                                   note="GA 가 RRA 와 Re10K 에서 낫고 RTA 와 CO3D mAA 에서는 PnP 가 같거나 낫다")
# 평가 표본: 논문이 적은 것은 CO3Dv2 41개 범주, RealEstate10K 1.8K 클립, 시퀀스당 10프레임 -> 45쌍
# 클립당 mAA 의 표준편차 sd 를 가정해 평균의 표준오차 (n=1800)
se = {}
for sd in (20, 30, 40):
    se[str(sd)] = round(sd / math.sqrt(1800), 2)
R["re10k_se_of_mean_mAA_assuming_clip_sd"] = se
R["re10k_gap_dust3r_vs_posediffusion_co3d_trained"] = 67.7 - 48.0
R["re10k_gap_dust3r_vs_posediffusion_re10k_trained_approx"] = 67.7 - 80
R["pairs_per_sequence_10_frames"] = 10 * 9 // 2

# ---------- 표 2 왼쪽: 단안 깊이 (Rel, delta1.25) ----------
MD = {  # 데이터셋 -> {방법: (Rel, d1)}  - 없는 값 생략
    "DDAD": {"DPT-BEiT(D)": (10.70, 84.63), "NeWCRFs(D)": (9.59, 82.92), "Monodepth2(SS)": (23.91, 75.22), "SC-SfM(SS)": (16.92, 77.28),
             "SC-DepthV3(SS)": (14.20, 81.27), "SlowTv(T)": (12.63, 79.34), "DUSt3R 512": (13.88, 81.17)},
    "KITTI": {"DPT-BEiT(D)": (9.45, 89.27), "NeWCRFs(D)": (5.43, 91.54), "Monodepth2(SS)": (11.42, 86.90), "SC-SfM(SS)": (11.83, 86.61),
              "SC-DepthV3(SS)": (11.79, 86.39), "MonoViT(SS)": (9.92, 90.01), "RobustMIX(T)": (18.25, 76.95), "DUSt3R 512": (10.74, 86.60)},
    "NYUD-v2": {"DPT-BEiT(D)": (5.40, 96.54), "NeWCRFs(D)": (6.22, 95.58), "Monodepth2(SS)": (16.19, 74.50), "SC-SfM(SS)": (13.79, 79.57),
                "SC-DepthV3(SS)": (12.34, 84.80), "RobustMIX(T)": (11.77, 90.45), "SlowTv(T)": (11.59, 87.23), "DUSt3R 512": (6.50, 94.09)},
    "TUM": {"DPT-BEiT(D)": (10.45, 89.68), "NeWCRFs(D)": (14.63, 82.95), "Monodepth2(SS)": (31.20, 47.42), "SC-SfM(SS)": (22.29, 64.30),
            "SC-DepthV3(SS)": (16.28, 79.67), "RobustMIX(T)": (15.65, 86.59), "SlowTv(T)": (15.02, 80.86), "DUSt3R 512": (14.17, 79.89)},
    "BONN": {"SC-SfM(SS)": (21.11, 71.40), "SC-DepthV3(SS)": (12.58, 88.92), "Monodepth2(SS)": (56.49, 35.18), "DUSt3R 512": (8.08, 93.56)},
}
md_out = {}
for d, t in MD.items():
    mine = t["DUSt3R 512"]
    sup = {k: v for k, v in t.items() if k.endswith("(D)")}
    zs = {k: v for k, v in t.items() if k.endswith("(T)")}
    ent = dict(dust3r_rel=mine[0])
    if sup:
        b = min(sup.items(), key=lambda kv: kv[1][0])
        ent["best_supervised"] = (b[0], b[1][0])
        ent["rel_vs_best_supervised_pct"] = round(100 * (mine[0] / b[1][0] - 1), 1)
    if zs:
        b = min(zs.items(), key=lambda kv: kv[1][0])
        ent["best_other_transfer"] = (b[0], b[1][0])
        ent["rel_vs_best_transfer_pct"] = round(100 * (mine[0] / b[1][0] - 1), 1)
    md_out[d] = ent
R["table2_left_monocular"] = md_out

# ---------- 표 1: 절대 자세 (중앙값 cm) 7Scenes 7개, Cambridge 5개 ----------
t7 = {"HLoc": [2, 2, 2, 3, 5, 4, 6], "AS": [4, 3, 2, 9, 8, 7, 3], "PixLoc": [2, 2, 1, 3, 4, 3, 5], "DUSt3R 512": [3, 3, 2, 3, 4, 4, 11],
      "DUSt3R 224": [3, 3, 1, 4, 5, 4, 21], "DUSt3R 224-NoCroCo": [5, 6, 3, 5, 9, 6, 34]}
tc = {"HLoc": [4, 15, 12, 7, 11], "AS": [4, 20, 13, 8, 24], "PixLoc": [5, 16, 14, 10, 30], "DUSt3R 512": [6, 17, 11, 7, 38],
      "DUSt3R 224": [9, 26, 20, 11, 36], "DUSt3R 224-NoCroCo": [24, 79, 69, 46, 143]}
R["table1_mean_translation_cm"] = {"7Scenes": {k: round(st.mean(v), 2) for k, v in t7.items()},
                                   "Cambridge": {k: round(st.mean(v), 2) for k, v in tc.items()}}
R["table1_dust3r512_vs_hloc_scenes_leq"] = dict(
    sevenscenes=sum(1 for a, b in zip(t7["DUSt3R 512"], t7["HLoc"]) if a <= b), cambridge=sum(1 for a, b in zip(tc["DUSt3R 512"], tc["HLoc"]) if a <= b))
R["table1_crocoablation_ratio_7scenes"] = round(st.mean(t7["DUSt3R 224-NoCroCo"]) / st.mean(t7["DUSt3R 224"]), 2)
R["table1_crocoablation_ratio_cambridge"] = round(st.mean(tc["DUSt3R 224-NoCroCo"]) / st.mean(tc["DUSt3R 224"]), 2)
R["table1_res_ablation_ratio_7scenes_224_to_512"] = round(st.mean(t7["DUSt3R 224"]) / st.mean(t7["DUSt3R 512"]), 2)
R["table1_res_ablation_ratio_cambridge_224_to_512"] = round(st.mean(tc["DUSt3R 224"]) / st.mean(tc["DUSt3R 512"]), 2)
# 표 6: 초점거리 모름 -> 스케일된 상대 자세
t6 = {"7Scenes": ([3, 3, 2, 3, 4, 4, 11], [5, 5, 4, 6, 7, 6, 26]), "Cambridge": ([6, 17, 11, 7, 38], [64, 151, 102, 79, 245])}
R["table6_focal_unknown_ratio"] = {k: round(st.mean(b) / st.mean(a), 2) for k, (a, b) in t6.items()}

# ---------- 표 7, 8: 학습 산술 ----------
t8 = dict(Habitat=1000, CO3Dv2=941, ScanNetpp=224, ARKitScenes=2040, StaticThings3D=337, MegaDepth=1761, BlendedMVS=1062, Waymo=1100)
R["table8_sum_kpairs"] = sum(t8.values())
t7_ = [("224 linear", 700_000, 128, 50), ("512 linear", 70_000, 64, 100), ("512 DPT", 70_000, 64, 90)]
tot_pairs = 0
steps = []
for n, ppe, bs, ep in t7_:
    steps.append(dict(stage=n, pairs_per_epoch=ppe, batch=bs, epochs=ep, pairs_seen=ppe * ep, iterations=round(ppe / bs * ep)))
    tot_pairs += ppe * ep
R["table7_training"] = dict(stages=steps, total_pairs_seen=tot_pairs, passes_over_8_5M=round(tot_pairs / (sum(t8.values()) * 1000), 2))
# 공식 README 의 학습 명령 (224 단계: 8개 데이터셋 x 100,000 쌍 x 100 epoch)
readme = [("224 linear", 8 * 100_000, 128, 100), ("512 linear", 8 * 10_000, 64, 100), ("512 DPT", 8 * 10_000, 64, 90)]
R["readme_training"] = [dict(stage=n, pairs_per_epoch=p, batch=b, epochs=e, pairs_seen=p * e) for n, p, b, e in readme]
R["readme_vs_table7_224_pairs_seen_ratio"] = round(8 * 100_000 * 100 / (700_000 * 50), 2)

json.dump(R, open("verify_tables_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("table3_mismatch_rows", "table4_mismatch", "table3_avg_rel_better_than_dust3r512",
                                    "table3_avg_tau_better_than_dust3r512", "table5_gaps", "table2_left_monocular",
                                    "table1_mean_translation_cm", "table7_training", "table8_sum_kpairs",
                                    "pure_scale_error_mean_rel_percent_by_sigma_log", "alignment_effect_deepv2d_scannet")},
                 ensure_ascii=False, indent=1))
print(json.dumps(R["table3_dust3r512_vs_best_other_per_dataset_rel"], ensure_ascii=False, indent=1))
